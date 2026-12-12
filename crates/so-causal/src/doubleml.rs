//! Double/Debiased Machine Learning (Chernozhukov et al. 2018, *Econometrics Journal*):
//! PLR (single & multi-treatment, Partialling-Out & IV-type scores), PLIV, IRM (ATE & ATTE),
//! IIVM (LATE), Panel & Repeated Cross-Section DoubleML DiD (Sant'Anna & Zhao 2020),
//! Sample Selection under MAR (Bia, Huber & Lafférs 2023), repeated cross-fitting median
//! aggregation, cluster-grouped cross-fitting & clustered SEs, and simultaneous multiplier
//! bootstrap with uniform confidence bands & Romano–Wolf stepdown p-values.

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SoRng, validate_finite_slice};
use so_learners::{ClassifierFactory, RegressorFactory};
use so_linalg::{LuSolver, Mat, MatRef, col_ref_from_slice, col_to_vec, validate_finite_mat};

use crate::utils::{
    build_folds, cross_fit_classifier, cross_fit_regressor, cross_fit_subset_classifier,
    cross_fit_subset_regressor, median_in_place, normal_crit, normal_two_sided_p, serde_mat,
    validate_alpha, validate_binary_slice, validate_propensity_clip, validate_vec_len,
    validate_x_and_y,
};

/// Unified configuration shared across all DoubleML models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlConfig {
    /// Number of cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Number of independent cross-fitting repetitions $S \ge 1$ aggregated via
    /// Chernozhukov et al. (2018) Eq. 3.10 median aggregation (default `1`).
    pub n_rep: usize,
    /// Symmetric propensity clipping margin in `(0, 0.5)` (default `0.01`).
    pub propensity_clip: f64,
    /// Significance level $\alpha \in (0, 1)$ for confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Deterministic master RNG seed (default `42`).
    pub seed: u64,
    /// Optional cluster identifiers (length `n`) enabling cluster-grouped cross-fitting
    /// and cluster-robust orthogonal score standard errors.
    pub clusters: Option<Vec<usize>>,
}

impl Default for DmlConfig {
    fn default() -> Self {
        Self {
            n_folds: 5,
            n_rep: 1,
            propensity_clip: 0.01,
            alpha: 0.05,
            seed: 42,
            clusters: None,
        }
    }
}

impl DmlConfig {
    fn validate(&self, context: &str, n: usize) -> SoResult<()> {
        if self.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "{context}: DmlConfig::n_folds must be >= 2, got {}",
                self.n_folds
            )));
        }
        if self.n_rep == 0 {
            return Err(SoError::InvalidInput(format!(
                "{context}: DmlConfig::n_rep must be >= 1, got 0"
            )));
        }
        validate_propensity_clip(context, self.propensity_clip)?;
        validate_alpha(context, self.alpha)?;
        if let Some(ref cl) = self.clusters {
            validate_vec_len(&format!("{context} clusters"), cl.len(), n)?;
            let mut uniq = cl.clone();
            uniq.sort_unstable();
            uniq.dedup();
            if uniq.len() < self.n_folds {
                return Err(SoError::InsufficientObservations {
                    context: format!("{context} distinct clusters"),
                    required: self.n_folds,
                    actual: uniq.len(),
                });
            }
        }
        Ok(())
    }
}

/// Fitted Double/Debiased Machine Learning result supporting single or multiple treatments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlResult {
    /// Point estimates $\hat{\theta} \in \mathbb{R}^{p_d}$ (median across `n_rep`).
    pub coef: Vec<f64>,
    /// Asymptotic Neyman-orthogonal standard errors $\widehat{\mathrm{SE}}(\hat{\theta})$.
    pub std_error: Vec<f64>,
    /// Asymptotic $t / z$-statistics $\hat{\theta}_k / \widehat{\mathrm{SE}}_k$.
    pub t_stat: Vec<f64>,
    /// Two-sided asymptotic $p$-values.
    pub p_value: Vec<f64>,
    /// Pointwise `(1 - alpha)` normal confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Joint asymptotic covariance matrix $\hat{V} \in \mathbb{R}^{p_d \times p_d}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Exact orthogonal score evaluations $\psi_k(W_i; \hat{\theta}, \hat{\eta})$ (shape `p_d x n`).
    pub psi: Vec<Vec<f64>>,
    /// Linear score Jacobian terms $\psi_{a,k}(W_i; \hat{\eta})$ (shape `p_d x n`).
    pub psi_a: Vec<Vec<f64>>,
    /// Linear score intercept terms $\psi_{b,k}(W_i; \hat{\eta})$ (shape `p_d x n`).
    pub psi_b: Vec<Vec<f64>>,
    /// Per-repetition point estimates (shape `n_rep x p_d`).
    pub all_rep_coefs: Vec<Vec<f64>>,
    /// Per-repetition standard errors (shape `n_rep x p_d`).
    pub all_rep_ses: Vec<Vec<f64>>,
    /// Sample size $n$.
    pub n_obs: usize,
    /// Number of cross-fitting repetitions $S$.
    pub n_rep: usize,
}

impl DmlResult {
    /// Convenience accessor for the scalar point estimate (`coef[0]`).
    #[must_use]
    pub fn estimate(&self) -> f64 {
        self.coef.first().copied().unwrap_or(0.0)
    }

    /// Convenience accessor for the scalar standard error (`std_error[0]`).
    #[must_use]
    pub fn se(&self) -> f64 {
        self.std_error.first().copied().unwrap_or(0.0)
    }

    /// Run simultaneous multiplier bootstrap directly on this fitted [`DmlResult`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid bootstrap parameters or degenerate scores.
    pub fn multiplier_bootstrap(
        &self,
        n_boot: usize,
        method: MultiplierBootMethod,
        alpha: f64,
        seed: u64,
    ) -> SoResult<MultiplierBootstrapResult> {
        multiplier_bootstrap(
            &self.coef,
            &self.psi,
            &self.psi_a,
            n_boot,
            method,
            alpha,
            seed,
        )
    }
}

struct SingleRepOutput {
    coef: Vec<f64>,
    std_error: Vec<f64>,
    vcov: Mat<f64>,
    psi: Vec<Vec<f64>>,
    psi_a: Vec<Vec<f64>>,
    psi_b: Vec<Vec<f64>>,
}

/// Solve a scalar linear Neyman-orthogonal score $\psi(W; \theta, \eta) = \psi_a \theta + \psi_b$.
fn solve_scalar_score(
    context: &str,
    psi_a: Vec<f64>,
    psi_b: Vec<f64>,
    clusters: Option<&[usize]>,
) -> SoResult<SingleRepOutput> {
    let n = psi_a.len();
    let nf = n as f64;
    let j_mean = psi_a.iter().sum::<f64>() / nf;
    if !j_mean.is_finite() || j_mean.abs() <= 1e-10 {
        return Err(SoError::SingularMatrix(format!(
            "{context}: orthogonal score Jacobian E[psi_a] = {j_mean:.3e} is numerically singular"
        )));
    }
    let b_mean = psi_b.iter().sum::<f64>() / nf;
    let theta = -b_mean / j_mean;
    let psi: Vec<f64> = psi_a
        .iter()
        .zip(psi_b.iter())
        .map(|(&a, &b)| a * theta + b)
        .collect();

    let variance = match clusters {
        None => {
            let sum_sq: f64 = psi.iter().map(|&v| v * v).sum();
            sum_sq / (nf * nf * j_mean * j_mean)
        }
        Some(cl) => {
            let mut sums: BTreeMap<usize, f64> = BTreeMap::new();
            for (&gid, &p_val) in cl.iter().zip(psi.iter()) {
                *sums.entry(gid).or_insert(0.0) += p_val;
            }
            let g = sums.len();
            if g < 2 {
                return Err(SoError::InsufficientObservations {
                    context: format!("{context} clustered variance"),
                    required: 2,
                    actual: g,
                });
            }
            let gf = g as f64;
            let cl_sq: f64 = sums.values().map(|&s| s * s).sum();
            (gf / (gf - 1.0)) * cl_sq / (nf * nf * j_mean * j_mean)
        }
    };

    let se = variance.max(0.0).sqrt();
    let mut vcov = Mat::<f64>::zeros(1, 1);
    vcov[(0, 0)] = variance.max(0.0);

    Ok(SingleRepOutput {
        coef: vec![theta],
        std_error: vec![se],
        vcov,
        psi: vec![psi],
        psi_a: vec![psi_a],
        psi_b: vec![psi_b],
    })
}

/// Aggregate `S >= 1` repeated cross-fitting estimates using exact Chernozhukov et al. (2018)
/// Definition 3.3 / Eq. 3.10 median aggregation.
fn aggregate_dml_reps(reps: Vec<SingleRepOutput>, alpha: f64) -> SoResult<DmlResult> {
    let n_rep = reps.len();
    let Some(first) = reps.first() else {
        return Err(SoError::InvalidInput(
            "aggregate_dml_reps received zero repetitions".to_owned(),
        ));
    };
    let p_d = first.coef.len();
    let n_obs = first.psi.first().map_or(0, Vec::len);

    let all_rep_coefs: Vec<Vec<f64>> = reps.iter().map(|r| r.coef.clone()).collect();
    let all_rep_ses: Vec<Vec<f64>> = reps.iter().map(|r| r.std_error.clone()).collect();

    let (coef, std_error, rep_idx) = if n_rep == 1 {
        (first.coef.clone(), first.std_error.clone(), 0usize)
    } else {
        let mut med_coef = Vec::with_capacity(p_d);
        let mut med_se = Vec::with_capacity(p_d);
        for k in 0..p_d {
            let mut vals: Vec<f64> = all_rep_coefs.iter().map(|c| c[k]).collect();
            let c_med = median_in_place(&mut vals);
            let mut adj_vars: Vec<f64> = (0..n_rep)
                .map(|r| {
                    let se_r = all_rep_ses[r][k];
                    let diff = all_rep_coefs[r][k] - c_med;
                    se_r * se_r + diff * diff
                })
                .collect();
            let var_med = median_in_place(&mut adj_vars).max(0.0);
            med_coef.push(c_med);
            med_se.push(var_med.sqrt());
        }

        // Select representative repetition closest to the median vector.
        let mut best_r = 0usize;
        let mut best_dist = f64::INFINITY;
        for (r, c_r) in all_rep_coefs.iter().enumerate() {
            let d: f64 = c_r
                .iter()
                .zip(med_coef.iter())
                .map(|(&a, &b)| (a - b).powi(2))
                .sum();
            if d < best_dist {
                best_dist = d;
                best_r = r;
            }
        }
        (med_coef, med_se, best_r)
    };

    let rep = &reps[rep_idx];
    let mut vcov = rep.vcov.clone();
    if n_rep > 1 {
        // Rescale representative covariance matrix so diagonal matches exact median SEs.
        let scales: Vec<f64> = (0..p_d)
            .map(|k| {
                let old_se = rep.std_error[k];
                if old_se > 1e-15 {
                    std_error[k] / old_se
                } else {
                    1.0
                }
            })
            .collect();
        for i in 0..p_d {
            for j in 0..p_d {
                vcov[(i, j)] *= scales[i] * scales[j];
            }
            vcov[(i, i)] = std_error[i] * std_error[i];
        }
    }

    let crit = normal_crit(alpha);
    let mut t_stat = Vec::with_capacity(p_d);
    let mut p_value = Vec::with_capacity(p_d);
    let mut conf_int = Vec::with_capacity(p_d);

    for (&c, &se) in coef.iter().zip(std_error.iter()) {
        let stat = if se > 0.0 {
            c / se
        } else if c.abs() <= 1e-15 {
            0.0
        } else {
            f64::INFINITY * c.signum()
        };
        let pval = normal_two_sided_p(stat);
        let half = crit * se;
        t_stat.push(stat);
        p_value.push(pval);
        conf_int.push(ConfInt::new(c - half, c + half, 1.0 - alpha)?);
    }

    Ok(DmlResult {
        coef,
        std_error,
        t_stat,
        p_value,
        conf_int,
        vcov,
        psi: rep.psi.clone(),
        psi_a: rep.psi_a.clone(),
        psi_b: rep.psi_b.clone(),
        all_rep_coefs,
        all_rep_ses,
        n_obs,
        n_rep,
    })
}

// ============================================================================
// 1. DmlPlr (Partially Linear Regression — Single & Multi-Treatment)
// ============================================================================

/// Orthogonal score specification for [`DmlPlr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlrScore {
    /// Robinson (1988) partialling-out orthogonal score:
    /// $\psi(W; \theta, \eta) = (D - m(X)) \bigl(Y - \ell(X) - (D - m(X))^\top \theta\bigr)$.
    #[default]
    PartiallingOut,
    /// Neyman-orthogonal IV-type score:
    /// $\psi(W; \theta, \eta) = (D - m(X)) \bigl(Y - g(X) - D^\top \theta\bigr)$.
    IvType,
}

/// DoubleML Partially Linear Regression (PLR) estimator supporting single or multiple
/// continuous/binary treatments $D \in \mathbb{R}^{n \times p_d}$.
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlPlr;

fn solve_plr_system(
    y_tilde: &[f64],
    v_cols: &[Vec<f64>],
    a_cols: &[Vec<f64>],
    clusters: Option<&[usize]>,
) -> SoResult<SingleRepOutput> {
    let n = y_tilde.len();
    let p_d = v_cols.len();
    if p_d == 1 {
        let v = &v_cols[0];
        let a = &a_cols[0];
        let psi_a: Vec<f64> = v.iter().zip(a.iter()).map(|(&vi, &ai)| -vi * ai).collect();
        let psi_b: Vec<f64> = v
            .iter()
            .zip(y_tilde.iter())
            .map(|(&vi, &yi)| vi * yi)
            .collect();
        return solve_scalar_score("DmlPlr", psi_a, psi_b, clusters);
    }

    let nf = n as f64;
    let mut j_mat = Mat::<f64>::zeros(p_d, p_d);
    let mut rhs = vec![0.0_f64; p_d];
    for r in 0..p_d {
        let mut b_acc = 0.0_f64;
        for (i, &yi) in y_tilde.iter().enumerate() {
            b_acc += v_cols[r][i] * yi;
        }
        rhs[r] = -b_acc / nf;
        for (c, a_col) in a_cols.iter().enumerate() {
            let mut j_acc = 0.0_f64;
            for (&vr, &ac) in v_cols[r].iter().zip(a_col.iter()) {
                j_acc -= vr * ac;
            }
            j_mat[(r, c)] = j_acc / nf;
        }
    }

    let lu = LuSolver::factor(j_mat.as_ref())?;
    let theta = col_to_vec(lu.solve(col_ref_from_slice(&rhs))?.as_ref());
    let j_inv = lu.inverse();

    // Score rows psi_raw[i][k] = v_{ik} * (y_tilde_i - sum_l a_{il} * theta_l).
    let mut psi_raw = vec![vec![0.0_f64; p_d]; n];
    for (i, (raw_row, &yi)) in psi_raw.iter_mut().zip(y_tilde.iter()).enumerate() {
        let mut lin = 0.0_f64;
        for (l, &th) in theta.iter().enumerate() {
            lin += a_cols[l][i] * th;
        }
        let resid = yi - lin;
        for (slot, v_col) in raw_row.iter_mut().zip(v_cols.iter()) {
            *slot = v_col[i] * resid;
        }
    }

    // Sandwich meat M.
    let mut meat = Mat::<f64>::zeros(p_d, p_d);
    match clusters {
        None => {
            for row in &psi_raw {
                for r in 0..p_d {
                    for c in 0..p_d {
                        meat[(r, c)] += row[r] * row[c];
                    }
                }
            }
        }
        Some(cl) => {
            let mut grouped: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
            for (&gid, row) in cl.iter().zip(psi_raw.iter()) {
                let entry = grouped.entry(gid).or_insert_with(|| vec![0.0_f64; p_d]);
                for (slot, &val) in entry.iter_mut().zip(row.iter()) {
                    *slot += val;
                }
            }
            let g = grouped.len();
            if g < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "DmlPlr multi-treatment clustered variance".to_owned(),
                    required: 2,
                    actual: g,
                });
            }
            let gf = g as f64;
            let scale = gf / (gf - 1.0);
            for s_vec in grouped.values() {
                for r in 0..p_d {
                    for c in 0..p_d {
                        meat[(r, c)] += scale * s_vec[r] * s_vec[c];
                    }
                }
            }
        }
    }

    // V = (1 / n^2) * J^{-1} M (J^{-1})^T.
    let mut tmp = Mat::<f64>::zeros(p_d, p_d);
    for r in 0..p_d {
        for c in 0..p_d {
            let mut acc = 0.0_f64;
            for l in 0..p_d {
                acc += j_inv[(r, l)] * meat[(l, c)];
            }
            tmp[(r, c)] = acc;
        }
    }
    let inv_n2 = 1.0 / (nf * nf);
    let mut vcov = Mat::<f64>::zeros(p_d, p_d);
    for r in 0..p_d {
        for c in 0..p_d {
            let mut acc = 0.0_f64;
            for l in 0..p_d {
                acc += tmp[(r, l)] * j_inv[(c, l)];
            }
            vcov[(r, c)] = acc * inv_n2;
        }
    }

    let std_error: Vec<f64> = (0..p_d).map(|k| vcov[(k, k)].max(0.0).sqrt()).collect();

    // Linearized influence representation matching exact joint Vcov & multiplier bootstrap:
    // psi_eff[k][i] = -(J^{-1} psi_raw[i])_k, psi_a_eff[k][i] = -1.0, psi_b_eff[k][i] = theta_k + psi_eff[k][i].
    let mut psi_eff = vec![vec![0.0_f64; n]; p_d];
    let psi_a_eff = vec![vec![-1.0_f64; n]; p_d];
    let mut psi_b_eff = vec![vec![0.0_f64; n]; p_d];
    for (i, row) in psi_raw.iter().enumerate() {
        for k in 0..p_d {
            let mut u_k = 0.0_f64;
            for (l, &pl) in row.iter().enumerate() {
                u_k -= j_inv[(k, l)] * pl;
            }
            psi_eff[k][i] = u_k;
            psi_b_eff[k][i] = theta[k] + u_k;
        }
    }

    Ok(SingleRepOutput {
        coef: theta,
        std_error,
        vcov,
        psi: psi_eff,
        psi_a: psi_a_eff,
        psi_b: psi_b_eff,
    })
}

impl DmlPlr {
    /// Fit a Partially Linear Regression DoubleML model for treatment matrix `d` ($n \times p_d$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, non-finite inputs, singular orthogonalized
    /// treatment covariance, or nuisance learner failure.
    pub fn fit(
        y: &[f64],
        d: MatRef<'_, f64>,
        x: MatRef<'_, f64>,
        ml_l: &dyn RegressorFactory,
        ml_m: &dyn RegressorFactory,
        score: PlrScore,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlPlr::fit", x, y)?;
        if d.nrows() != n || d.ncols() == 0 {
            return Err(SoError::DimensionMismatch {
                context: "DmlPlr::fit treatment matrix d".to_owned(),
                expected: n,
                actual: d.nrows(),
            });
        }
        validate_finite_mat("DmlPlr::fit d", d)?;
        config.validate("DmlPlr::fit", n)?;

        let p_d = d.ncols();
        let d_cols: Vec<Vec<f64>> = (0..p_d)
            .map(|k| (0..n).map(|i| d[(i, k)]).collect())
            .collect();

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                None,
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;

            let l_hat =
                cross_fit_regressor(x, y, &folds, ml_l, rep_rng.split_stream(1).seed_value())?;
            let mut v_cols = Vec::with_capacity(p_d);
            for (k, dk) in d_cols.iter().enumerate() {
                let m_hat = cross_fit_regressor(
                    x,
                    dk,
                    &folds,
                    ml_m,
                    rep_rng.split_stream((k + 2) as u64).seed_value(),
                )?;
                let vk: Vec<f64> = dk
                    .iter()
                    .zip(m_hat.iter())
                    .map(|(&di, &mi)| di - mi)
                    .collect();
                v_cols.push(vk);
            }

            let y_tilde: Vec<f64> = y
                .iter()
                .zip(l_hat.iter())
                .map(|(&yi, &li)| yi - li)
                .collect();

            let rep_out = match score {
                PlrScore::PartiallingOut => {
                    solve_plr_system(&y_tilde, &v_cols, &v_cols, config.clusters.as_deref())?
                }
                PlrScore::IvType => {
                    let pilot =
                        solve_plr_system(&y_tilde, &v_cols, &v_cols, config.clusters.as_deref())?;
                    let y_minus_dtheta: Vec<f64> = (0..n)
                        .map(|i| {
                            let mut dt = 0.0_f64;
                            for (k, &th) in pilot.coef.iter().enumerate() {
                                dt += d_cols[k][i] * th;
                            }
                            y[i] - dt
                        })
                        .collect();
                    let g_hat = cross_fit_regressor(
                        x,
                        &y_minus_dtheta,
                        &folds,
                        ml_l,
                        rep_rng.split_stream((p_d + 10) as u64).seed_value(),
                    )?;
                    let y_minus_g: Vec<f64> = y
                        .iter()
                        .zip(g_hat.iter())
                        .map(|(&yi, &gi)| yi - gi)
                        .collect();
                    solve_plr_system(&y_minus_g, &v_cols, &d_cols, config.clusters.as_deref())?
                }
            };
            reps.push(rep_out);
        }

        aggregate_dml_reps(reps, config.alpha)
    }

    /// Convenience wrapper for single-treatment [`DmlPlr::fit`] accepting `d: &[f64]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or estimation failure.
    pub fn fit_single(
        y: &[f64],
        d: &[f64],
        x: MatRef<'_, f64>,
        ml_l: &dyn RegressorFactory,
        ml_m: &dyn RegressorFactory,
        score: PlrScore,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        validate_vec_len("DmlPlr::fit_single d", d.len(), x.nrows())?;
        Self::fit(
            y,
            col_ref_from_slice(d).as_mat(),
            x,
            ml_l,
            ml_m,
            score,
            config,
        )
    }
}

// ============================================================================
// 2. DmlPliv (Partially Linear Instrumental Variable Model)
// ============================================================================

/// DoubleML Partially Linear Instrumental Variable (PLIV) estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlPliv;

impl DmlPliv {
    /// Fit a Partially Linear IV DoubleML model with endogenous treatment `d` and instrument `z`.
    ///
    /// Orthogonal score: $\psi(W; \theta, \eta) = (Z - m(X))\bigl[(Y - \ell(X)) - (D - r(X))\theta\bigr]$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, weak/zero first stage, or nuisance learner failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical DoubleML PLIV signature accepting y, d, z, x and 3 pluggable nuisance learners"
    )]
    pub fn fit(
        y: &[f64],
        d: &[f64],
        z: &[f64],
        x: MatRef<'_, f64>,
        ml_l: &dyn RegressorFactory,
        ml_m: &dyn RegressorFactory,
        ml_r: &dyn RegressorFactory,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlPliv::fit", x, y)?;
        validate_vec_len("DmlPliv::fit d", d.len(), n)?;
        validate_vec_len("DmlPliv::fit z", z.len(), n)?;
        validate_finite_slice("DmlPliv::fit d", d)?;
        validate_finite_slice("DmlPliv::fit z", z)?;
        config.validate("DmlPliv::fit", n)?;

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                None,
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;
            let l_hat =
                cross_fit_regressor(x, y, &folds, ml_l, rep_rng.split_stream(1).seed_value())?;
            let m_hat =
                cross_fit_regressor(x, z, &folds, ml_m, rep_rng.split_stream(2).seed_value())?;
            let r_hat =
                cross_fit_regressor(x, d, &folds, ml_r, rep_rng.split_stream(3).seed_value())?;

            let mut psi_a = Vec::with_capacity(n);
            let mut psi_b = Vec::with_capacity(n);
            for i in 0..n {
                let u_i = y[i] - l_hat[i];
                let v_i = z[i] - m_hat[i];
                let w_i = d[i] - r_hat[i];
                psi_a.push(-v_i * w_i);
                psi_b.push(v_i * u_i);
            }
            reps.push(solve_scalar_score(
                "DmlPliv",
                psi_a,
                psi_b,
                config.clusters.as_deref(),
            )?);
        }

        aggregate_dml_reps(reps, config.alpha)
    }
}

// ============================================================================
// 3. DmlIrm (Interactive Regression Model — Binary Treatment ATE & ATTE)
// ============================================================================

/// Target estimand score for [`DmlIrm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IrmScore {
    /// Average Treatment Effect (ATE).
    #[default]
    Ate,
    /// Average Treatment Effect on the Treated (ATTE).
    Atte,
}

/// DoubleML Interactive Regression Model (IRM) for binary treatments (ATE & ATTE).
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlIrm;

impl DmlIrm {
    /// Fit a DoubleML Interactive Regression Model for binary treatment `d` ($0/1$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary treatment, insufficient treated/control
    /// observations, or nuisance fitting failure.
    pub fn fit(
        y: &[f64],
        d: &[f64],
        x: MatRef<'_, f64>,
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        score: IrmScore,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlIrm::fit", x, y)?;
        validate_vec_len("DmlIrm::fit d", d.len(), n)?;
        validate_binary_slice("DmlIrm::fit d", d)?;
        config.validate("DmlIrm::fit", n)?;

        let n_treated = d.iter().filter(|&&v| v >= 0.5).count();
        if n_treated < 4 || n - n_treated < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlIrm::fit treatment arms".to_owned(),
                required: 4,
                actual: n_treated.min(n - n_treated),
            });
        }

        let strata: Vec<i32> = d.iter().map(|&v| i32::from(v >= 0.5)).collect();
        let mask0: Vec<bool> = d.iter().map(|&v| v < 0.5).collect();
        let mask1: Vec<bool> = d.iter().map(|&v| v >= 0.5).collect();
        let p_hat = (n_treated as f64) / (n as f64);

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                Some(&strata),
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;

            let m_hat = cross_fit_classifier(
                x,
                d,
                &folds,
                ml_m,
                config.propensity_clip,
                rep_rng.split_stream(1).seed_value(),
            )?;
            let g0_hat = cross_fit_subset_regressor(
                x,
                y,
                Some(&mask0),
                &folds,
                ml_g,
                rep_rng.split_stream(2).seed_value(),
            )?;

            let (psi_a, psi_b) = match score {
                IrmScore::Ate => {
                    let g1_hat = cross_fit_subset_regressor(
                        x,
                        y,
                        Some(&mask1),
                        &folds,
                        ml_g,
                        rep_rng.split_stream(3).seed_value(),
                    )?;
                    let psi_a = vec![-1.0_f64; n];
                    let psi_b: Vec<f64> = (0..n)
                        .map(|i| {
                            let di = d[i];
                            let mi = m_hat[i];
                            g1_hat[i] - g0_hat[i] + di * (y[i] - g1_hat[i]) / mi
                                - (1.0 - di) * (y[i] - g0_hat[i]) / (1.0 - mi)
                        })
                        .collect();
                    (psi_a, psi_b)
                }
                IrmScore::Atte => {
                    let psi_a: Vec<f64> = d.iter().map(|&di| -di / p_hat).collect();
                    let psi_b: Vec<f64> = (0..n)
                        .map(|i| {
                            let di = d[i];
                            let mi = m_hat[i];
                            (di * (y[i] - g0_hat[i])
                                - mi * (1.0 - di) * (y[i] - g0_hat[i]) / (1.0 - mi))
                                / p_hat
                        })
                        .collect();
                    (psi_a, psi_b)
                }
            };

            reps.push(solve_scalar_score(
                "DmlIrm",
                psi_a,
                psi_b,
                config.clusters.as_deref(),
            )?);
        }

        aggregate_dml_reps(reps, config.alpha)
    }
}

// ============================================================================
// 4. DmlIivm (Interactive Instrumental Variable Model — Binary Z & D LATE)
// ============================================================================

/// DoubleML Interactive Instrumental Variable Model (IIVM) for Local Average Treatment
/// Effects (LATE) with binary instrument $Z$ and binary treatment $D$.
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlIivm;

impl DmlIivm {
    /// Fit a DoubleML Interactive IV Model estimating LATE under binary $Z$ and binary $D$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary `d`/`z`, weak compliance first stage,
    /// or nuisance fitting failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical DoubleML IIVM signature accepting y, d, z, x and 3 pluggable nuisance learners"
    )]
    pub fn fit(
        y: &[f64],
        d: &[f64],
        z: &[f64],
        x: MatRef<'_, f64>,
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        ml_r: &dyn ClassifierFactory,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlIivm::fit", x, y)?;
        validate_vec_len("DmlIivm::fit d", d.len(), n)?;
        validate_vec_len("DmlIivm::fit z", z.len(), n)?;
        validate_binary_slice("DmlIivm::fit d", d)?;
        validate_binary_slice("DmlIivm::fit z", z)?;
        config.validate("DmlIivm::fit", n)?;

        let n_z1 = z.iter().filter(|&&v| v >= 0.5).count();
        if n_z1 < 4 || n - n_z1 < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlIivm::fit instrument arms".to_owned(),
                required: 4,
                actual: n_z1.min(n - n_z1),
            });
        }

        let strata: Vec<i32> = z
            .iter()
            .zip(d.iter())
            .map(|(&zi, &di)| 2 * i32::from(zi >= 0.5) + i32::from(di >= 0.5))
            .collect();
        let z0_mask: Vec<bool> = z.iter().map(|&zi| zi < 0.5).collect();
        let z1_mask: Vec<bool> = z.iter().map(|&zi| zi >= 0.5).collect();

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                Some(&strata),
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;

            let m_hat = cross_fit_classifier(
                x,
                z,
                &folds,
                ml_m,
                config.propensity_clip,
                rep_rng.split_stream(1).seed_value(),
            )?;
            let g0_hat = cross_fit_subset_regressor(
                x,
                y,
                Some(&z0_mask),
                &folds,
                ml_g,
                rep_rng.split_stream(2).seed_value(),
            )?;
            let g1_hat = cross_fit_subset_regressor(
                x,
                y,
                Some(&z1_mask),
                &folds,
                ml_g,
                rep_rng.split_stream(3).seed_value(),
            )?;
            let r0_hat = cross_fit_subset_classifier(
                x,
                d,
                Some(&z0_mask),
                &folds,
                ml_r,
                config.propensity_clip,
                rep_rng.split_stream(4).seed_value(),
            )?;
            let r1_hat = cross_fit_subset_classifier(
                x,
                d,
                Some(&z1_mask),
                &folds,
                ml_r,
                config.propensity_clip,
                rep_rng.split_stream(5).seed_value(),
            )?;

            let mut psi_a = Vec::with_capacity(n);
            let mut psi_b = Vec::with_capacity(n);
            for i in 0..n {
                let zi = z[i];
                let mi = m_hat[i];
                let comp_i = r1_hat[i] - r0_hat[i] + zi * (d[i] - r1_hat[i]) / mi
                    - (1.0 - zi) * (d[i] - r0_hat[i]) / (1.0 - mi);
                let itt_i = g1_hat[i] - g0_hat[i] + zi * (y[i] - g1_hat[i]) / mi
                    - (1.0 - zi) * (y[i] - g0_hat[i]) / (1.0 - mi);
                psi_a.push(-comp_i);
                psi_b.push(itt_i);
            }

            reps.push(solve_scalar_score(
                "DmlIivm",
                psi_a,
                psi_b,
                config.clusters.as_deref(),
            )?);
        }

        aggregate_dml_reps(reps, config.alpha)
    }
}

// ============================================================================
// 5. DmlDid (Panel) & DmlDidCs (Repeated Cross-Section) DoubleML DiD
// ============================================================================

/// Panel DoubleML Difference-in-Differences (Sant'Anna & Zhao 2020; Chang 2020)
/// estimating the Average Treatment Effect on the Treated (ATT) under conditional
/// parallel trends.
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlDid;

impl DmlDid {
    /// Fit Panel DoubleML DiD given pre-period outcome `y0`, post-period outcome `y1`,
    /// binary treatment-group indicator `d`, and covariates `x`.
    ///
    /// When `in_sample_normalization` is `true`, uses exact Hajek-normalized inverse-propensity
    /// weights (Sant'Anna–Zhao DRDID / `DoubleMLDID` default).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary `d`, or nuisance fitting failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical DoubleML Panel DiD signature accepting y0, y1, d, x, learners, normalization, and config"
    )]
    pub fn fit(
        y0: &[f64],
        y1: &[f64],
        d: &[f64],
        x: MatRef<'_, f64>,
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        in_sample_normalization: bool,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlDid::fit", x, y0)?;
        validate_vec_len("DmlDid::fit y1", y1.len(), n)?;
        validate_finite_slice("DmlDid::fit y1", y1)?;
        validate_vec_len("DmlDid::fit d", d.len(), n)?;
        validate_binary_slice("DmlDid::fit d", d)?;
        config.validate("DmlDid::fit", n)?;

        let n_treated = d.iter().filter(|&&v| v >= 0.5).count();
        if n_treated < 4 || n - n_treated < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlDid::fit treatment groups".to_owned(),
                required: 4,
                actual: n_treated.min(n - n_treated),
            });
        }

        let dy: Vec<f64> = y1.iter().zip(y0.iter()).map(|(&a, &b)| a - b).collect();
        let strata: Vec<i32> = d.iter().map(|&v| i32::from(v >= 0.5)).collect();
        let mask0: Vec<bool> = d.iter().map(|&v| v < 0.5).collect();
        let nf = n as f64;
        let p_hat = (n_treated as f64) / nf;

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                Some(&strata),
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;
            let m_hat = cross_fit_classifier(
                x,
                d,
                &folds,
                ml_m,
                config.propensity_clip,
                rep_rng.split_stream(1).seed_value(),
            )?;
            let g0_hat = cross_fit_subset_regressor(
                x,
                &dy,
                Some(&mask0),
                &folds,
                ml_g,
                rep_rng.split_stream(2).seed_value(),
            )?;

            let psi_a: Vec<f64> = d.iter().map(|&di| -di / p_hat).collect();
            let psi_b: Vec<f64> = if in_sample_normalization {
                let w0: Vec<f64> = (0..n)
                    .map(|i| m_hat[i] * (1.0 - d[i]) / (1.0 - m_hat[i]))
                    .collect();
                let bar_w0 = (w0.iter().sum::<f64>() / nf).max(1e-12);
                (0..n)
                    .map(|i| (d[i] / p_hat - w0[i] / bar_w0) * (dy[i] - g0_hat[i]))
                    .collect()
            } else {
                (0..n)
                    .map(|i| ((d[i] - m_hat[i]) / (p_hat * (1.0 - m_hat[i]))) * (dy[i] - g0_hat[i]))
                    .collect()
            };

            reps.push(solve_scalar_score(
                "DmlDid",
                psi_a,
                psi_b,
                config.clusters.as_deref(),
            )?);
        }

        aggregate_dml_reps(reps, config.alpha)
    }
}

/// Repeated Cross-Section DoubleML Difference-in-Differences (Sant'Anna & Zhao 2020,
/// Theorem 3.4) estimating the locally efficient Doubly Robust ATT.
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlDidCs;

impl DmlDidCs {
    /// Fit Repeated Cross-Section DoubleML DiD given outcome `y`, binary treatment-group
    /// indicator `d`, binary post-period indicator `t_post`, and covariates `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary `d`/`t_post`, empty `(d, t)` cells,
    /// or nuisance fitting failure.
    pub fn fit(
        y: &[f64],
        d: &[f64],
        t_post: &[f64],
        x: MatRef<'_, f64>,
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlDidCs::fit", x, y)?;
        validate_vec_len("DmlDidCs::fit d", d.len(), n)?;
        validate_vec_len("DmlDidCs::fit t_post", t_post.len(), n)?;
        validate_binary_slice("DmlDidCs::fit d", d)?;
        validate_binary_slice("DmlDidCs::fit t_post", t_post)?;
        config.validate("DmlDidCs::fit", n)?;

        let mask00: Vec<bool> = (0..n).map(|i| d[i] < 0.5 && t_post[i] < 0.5).collect();
        let mask01: Vec<bool> = (0..n).map(|i| d[i] < 0.5 && t_post[i] >= 0.5).collect();
        let mask10: Vec<bool> = (0..n).map(|i| d[i] >= 0.5 && t_post[i] < 0.5).collect();
        let mask11: Vec<bool> = (0..n).map(|i| d[i] >= 0.5 && t_post[i] >= 0.5).collect();
        let min_cell = [&mask00, &mask01, &mask10, &mask11]
            .iter()
            .map(|m| m.iter().filter(|&&b| b).count())
            .min()
            .unwrap_or(0);
        if min_cell < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlDidCs::fit (d, t_post) cells".to_owned(),
                required: 4,
                actual: min_cell,
            });
        }

        let strata: Vec<i32> = d
            .iter()
            .zip(t_post.iter())
            .map(|(&di, &ti)| 2 * i32::from(di >= 0.5) + i32::from(ti >= 0.5))
            .collect();
        let nf = n as f64;
        let p_hat = (d.iter().filter(|&&v| v >= 0.5).count() as f64) / nf;

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                Some(&strata),
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;

            let m_hat = cross_fit_classifier(
                x,
                d,
                &folds,
                ml_m,
                config.propensity_clip,
                rep_rng.split_stream(1).seed_value(),
            )?;
            let g00 = cross_fit_subset_regressor(
                x,
                y,
                Some(&mask00),
                &folds,
                ml_g,
                rep_rng.split_stream(2).seed_value(),
            )?;
            let g01 = cross_fit_subset_regressor(
                x,
                y,
                Some(&mask01),
                &folds,
                ml_g,
                rep_rng.split_stream(3).seed_value(),
            )?;
            let g10 = cross_fit_subset_regressor(
                x,
                y,
                Some(&mask10),
                &folds,
                ml_g,
                rep_rng.split_stream(4).seed_value(),
            )?;
            let g11 = cross_fit_subset_regressor(
                x,
                y,
                Some(&mask11),
                &folds,
                ml_g,
                rep_rng.split_stream(5).seed_value(),
            )?;

            let mut w11 = Vec::with_capacity(n);
            let mut w10 = Vec::with_capacity(n);
            let mut w01 = Vec::with_capacity(n);
            let mut w00 = Vec::with_capacity(n);
            for i in 0..n {
                let di = d[i];
                let ti = t_post[i];
                let odds = m_hat[i] / (1.0 - m_hat[i]);
                w11.push(di * ti);
                w10.push(di * (1.0 - ti));
                w01.push(odds * (1.0 - di) * ti);
                w00.push(odds * (1.0 - di) * (1.0 - ti));
            }
            let bar_w11 = (w11.iter().sum::<f64>() / nf).max(1e-12);
            let bar_w10 = (w10.iter().sum::<f64>() / nf).max(1e-12);
            let bar_w01 = (w01.iter().sum::<f64>() / nf).max(1e-12);
            let bar_w00 = (w00.iter().sum::<f64>() / nf).max(1e-12);

            let psi_a: Vec<f64> = d.iter().map(|&di| -di / p_hat).collect();
            let psi_b: Vec<f64> = (0..n)
                .map(|i| {
                    (w11[i] / bar_w11) * (y[i] - g11[i])
                        - (w10[i] / bar_w10) * (y[i] - g10[i])
                        - (w01[i] / bar_w01) * (y[i] - g01[i])
                        + (w00[i] / bar_w00) * (y[i] - g00[i])
                        + (d[i] / p_hat) * ((g11[i] - g10[i]) - (g01[i] - g00[i]))
                })
                .collect();

            reps.push(solve_scalar_score(
                "DmlDidCs",
                psi_a,
                psi_b,
                config.clusters.as_deref(),
            )?);
        }

        aggregate_dml_reps(reps, config.alpha)
    }
}

// ============================================================================
// 6. DmlSsm (DoubleML Sample Selection Model under MAR)
// ============================================================================

/// DoubleML Sample Selection Model under Missing-At-Random (MAR) outcome selection
/// (Bia, Huber & Lafférs 2023, *JBES*): identifies the population ATE when outcome $Y$
/// is observed only for selected units ($S_i = 1$).
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlSsm;

impl DmlSsm {
    /// Fit DoubleML Sample Selection under MAR given outcome `y` (entries with `s_selected == 0`
    /// are ignored during outcome regression and score evaluation), binary treatment `d`,
    /// binary outcome-selection indicator `s_selected`, and covariates `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary `d`/`s_selected`, insufficient
    /// observed observations per arm, or nuisance fitting failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical DoubleML SSM signature accepting y, d, s_selected, x and 3 pluggable nuisance learners"
    )]
    pub fn fit(
        y: &[f64],
        d: &[f64],
        s_selected: &[f64],
        x: MatRef<'_, f64>,
        ml_g: &dyn RegressorFactory,
        ml_pi: &dyn ClassifierFactory,
        ml_m: &dyn ClassifierFactory,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlSsm::fit", x, y)?;
        validate_vec_len("DmlSsm::fit d", d.len(), n)?;
        validate_vec_len("DmlSsm::fit s_selected", s_selected.len(), n)?;
        validate_binary_slice("DmlSsm::fit d", d)?;
        validate_binary_slice("DmlSsm::fit s_selected", s_selected)?;
        config.validate("DmlSsm::fit", n)?;

        let mask_d0: Vec<bool> = d.iter().map(|&di| di < 0.5).collect();
        let mask_d1: Vec<bool> = d.iter().map(|&di| di >= 0.5).collect();
        let mask_d0_s1: Vec<bool> = (0..n).map(|i| d[i] < 0.5 && s_selected[i] >= 0.5).collect();
        let mask_d1_s1: Vec<bool> = (0..n)
            .map(|i| d[i] >= 0.5 && s_selected[i] >= 0.5)
            .collect();

        let n_d0_s1 = mask_d0_s1.iter().filter(|&&b| b).count();
        let n_d1_s1 = mask_d1_s1.iter().filter(|&&b| b).count();
        if n_d0_s1 < 4 || n_d1_s1 < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlSsm::fit selected treated/control outcomes".to_owned(),
                required: 4,
                actual: n_d0_s1.min(n_d1_s1),
            });
        }

        let strata: Vec<i32> = d
            .iter()
            .zip(s_selected.iter())
            .map(|(&di, &si)| 2 * i32::from(di >= 0.5) + i32::from(si >= 0.5))
            .collect();

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                Some(&strata),
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;

            let m_hat = cross_fit_classifier(
                x,
                d,
                &folds,
                ml_m,
                config.propensity_clip,
                rep_rng.split_stream(1).seed_value(),
            )?;
            let pi0_hat = cross_fit_subset_classifier(
                x,
                s_selected,
                Some(&mask_d0),
                &folds,
                ml_pi,
                config.propensity_clip,
                rep_rng.split_stream(2).seed_value(),
            )?;
            let pi1_hat = cross_fit_subset_classifier(
                x,
                s_selected,
                Some(&mask_d1),
                &folds,
                ml_pi,
                config.propensity_clip,
                rep_rng.split_stream(3).seed_value(),
            )?;
            let g0_hat = cross_fit_subset_regressor(
                x,
                y,
                Some(&mask_d0_s1),
                &folds,
                ml_g,
                rep_rng.split_stream(4).seed_value(),
            )?;
            let g1_hat = cross_fit_subset_regressor(
                x,
                y,
                Some(&mask_d1_s1),
                &folds,
                ml_g,
                rep_rng.split_stream(5).seed_value(),
            )?;

            let psi_a = vec![-1.0_f64; n];
            let psi_b: Vec<f64> = (0..n)
                .map(|i| {
                    let di = d[i];
                    let si = s_selected[i];
                    let mi = m_hat[i];
                    g1_hat[i] - g0_hat[i] + di * si * (y[i] - g1_hat[i]) / (mi * pi1_hat[i])
                        - (1.0 - di) * si * (y[i] - g0_hat[i]) / ((1.0 - mi) * pi0_hat[i])
                })
                .collect();

            reps.push(solve_scalar_score(
                "DmlSsm",
                psi_a,
                psi_b,
                config.clusters.as_deref(),
            )?);
        }

        aggregate_dml_reps(reps, config.alpha)
    }
}

// ============================================================================
// 7. Simultaneous Multiplier Bootstrap & Romano–Wolf Stepdown Inference
// ============================================================================

/// Multiplier distribution used in [`multiplier_bootstrap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MultiplierBootMethod {
    /// Standard Gaussian multipliers $\xi_i \sim \mathcal{N}(0, 1)$.
    #[default]
    Normal,
    /// Rademacher multipliers $\xi_i \in \{-1, +1\}$ with probability $1/2$.
    Rademacher,
    /// Mammen (1993) two-point wild multipliers ($\mathbb{E}[\xi] = 0, \mathbb{E}[\xi^2] = \mathbb{E}[\xi^3] = 1$).
    Wild,
}

/// Simultaneous inference result returned by [`multiplier_bootstrap`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiplierBootstrapResult {
    /// Simultaneous $(1 - \alpha)$ critical value $c_{1 - \alpha}$ from $\max_k |t_k^*|$.
    pub critical_value: f64,
    /// Marginal score-based standard errors per target coordinate $k \in 0..K$.
    pub std_errors: Vec<f64>,
    /// Observed marginal test statistics $t_k = \hat{\theta}_k / \widehat{\mathrm{SE}}_k$.
    pub t_stats: Vec<f64>,
    /// Simultaneous uniform $(1 - \alpha)$ confidence bands $[\hat{\theta}_k \pm c_{1 - \alpha}\widehat{\mathrm{SE}}_k]$.
    pub joint_conf_int: Vec<ConfInt>,
    /// Romano–Wolf (2005) stepdown FWER-adjusted two-sided $p$-values.
    pub romano_wolf_p_values: Vec<f64>,
    /// Marginal unadjusted asymptotic two-sided $p$-values.
    pub unadjusted_p_values: Vec<f64>,
    /// Number of bootstrap replications executed.
    pub n_boot: usize,
    /// Family-wise significance level $\alpha$.
    pub alpha: f64,
}

/// Simultaneous Gaussian / Rademacher / Mammen Wild multiplier bootstrap across $K$
/// DoubleML estimates, computing the exact simultaneous critical value $c_{1-\alpha}$,
/// joint uniform confidence bands, and Romano–Wolf (2005) stepdown adjusted $p$-values.
///
/// # Errors
///
/// Returns [`SoError`] on mismatched dimensions, empty inputs, `n_boot == 0`, invalid `alpha`,
/// or singular orthogonal score Jacobians.
pub fn multiplier_bootstrap(
    estimates: &[f64],
    psi_list: &[Vec<f64>],
    psi_a_list: &[Vec<f64>],
    n_boot: usize,
    method: MultiplierBootMethod,
    alpha: f64,
    seed: u64,
) -> SoResult<MultiplierBootstrapResult> {
    let k_dim = estimates.len();
    if k_dim == 0 {
        return Err(SoError::InvalidInput(
            "multiplier_bootstrap requires at least 1 estimate".to_owned(),
        ));
    }
    validate_vec_len("multiplier_bootstrap psi_list", psi_list.len(), k_dim)?;
    validate_vec_len("multiplier_bootstrap psi_a_list", psi_a_list.len(), k_dim)?;
    validate_finite_slice("multiplier_bootstrap estimates", estimates)?;
    if n_boot == 0 {
        return Err(SoError::InvalidInput(
            "multiplier_bootstrap requires n_boot >= 1".to_owned(),
        ));
    }
    validate_alpha("multiplier_bootstrap", alpha)?;

    let n = psi_list[0].len();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "multiplier_bootstrap".to_owned(),
            required: 2,
            actual: n,
        });
    }

    let nf = n as f64;
    let mut std_errors = Vec::with_capacity(k_dim);
    let mut t_stats = Vec::with_capacity(k_dim);
    let mut unadjusted_p_values = Vec::with_capacity(k_dim);
    let mut norm_scores: Vec<Vec<f64>> = Vec::with_capacity(k_dim);

    for k in 0..k_dim {
        validate_vec_len("multiplier_bootstrap psi_k", psi_list[k].len(), n)?;
        validate_vec_len("multiplier_bootstrap psi_a_k", psi_a_list[k].len(), n)?;
        validate_finite_slice("multiplier_bootstrap psi_k", &psi_list[k])?;
        validate_finite_slice("multiplier_bootstrap psi_a_k", &psi_a_list[k])?;

        let j_k = psi_a_list[k].iter().sum::<f64>() / nf;
        if j_k.abs() <= 1e-12 {
            return Err(SoError::SingularMatrix(format!(
                "multiplier_bootstrap coordinate {k}: E[psi_a] = {j_k:.3e} is singular"
            )));
        }
        let ss_psi: f64 = psi_list[k].iter().map(|&v| v * v).sum();
        let se_k = (ss_psi / (nf * nf * j_k * j_k)).max(0.0).sqrt();
        let t_k = if se_k > 0.0 { estimates[k] / se_k } else { 0.0 };
        std_errors.push(se_k);
        t_stats.push(t_k);
        unadjusted_p_values.push(normal_two_sided_p(t_k));

        let denom = nf * j_k * se_k;
        let scaled: Vec<f64> = if denom.abs() > 1e-15 {
            psi_list[k].iter().map(|&v| v / denom).collect()
        } else {
            vec![0.0_f64; n]
        };
        norm_scores.push(scaled);
    }

    let sqrt5 = 5.0_f64.sqrt();
    let wild_lo = -0.5 * (sqrt5 - 1.0);
    let wild_hi = 0.5 * (sqrt5 + 1.0);
    let wild_p_lo = (sqrt5 + 1.0) / (2.0 * sqrt5);

    let streams = SoRng::seed(seed).split_streams(n_boot);
    let boot_abs_t: Vec<Vec<f64>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let mut xi = Vec::with_capacity(n);
            for _ in 0..n {
                let w = match method {
                    MultiplierBootMethod::Normal => rng.standard_normal(),
                    MultiplierBootMethod::Rademacher => {
                        if rng.next_u64() & 1 == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    MultiplierBootMethod::Wild => {
                        if rng.next_f64() < wild_p_lo {
                            wild_lo
                        } else {
                            wild_hi
                        }
                    }
                };
                xi.push(w);
            }
            let mut row = Vec::with_capacity(k_dim);
            for s_k in &norm_scores {
                let mut acc = 0.0_f64;
                for (&x_i, &s_i) in xi.iter().zip(s_k.iter()) {
                    acc += x_i * s_i;
                }
                row.push(acc.abs());
            }
            row
        })
        .collect();

    // Simultaneous critical value c_{1 - alpha} = quantile_{1 - alpha}(max_k |t_{b, k}^*|).
    let mut max_stats: Vec<f64> = boot_abs_t
        .iter()
        .map(|row| row.iter().copied().fold(0.0_f64, f64::max))
        .collect();
    max_stats.sort_by(f64::total_cmp);
    let q_idx = (((1.0 - alpha) * (n_boot as f64)).ceil() as usize)
        .saturating_sub(1)
        .min(n_boot - 1);
    let critical_value = max_stats[q_idx];

    let mut joint_conf_int = Vec::with_capacity(k_dim);
    for (&est, &se) in estimates.iter().zip(std_errors.iter()) {
        let half = critical_value * se;
        joint_conf_int.push(ConfInt::new(est - half, est + half, 1.0 - alpha)?);
    }

    // Romano-Wolf (2005) stepdown FWER-adjusted p-values.
    let mut order: Vec<usize> = (0..k_dim).collect();
    order.sort_by(|&a, &b| {
        t_stats[b]
            .abs()
            .total_cmp(&t_stats[a].abs())
            .then_with(|| a.cmp(&b))
    });

    let mut romano_wolf_p_values = vec![1.0_f64; k_dim];
    let mut running_max_p = 0.0_f64;
    for step in 0..k_dim {
        let idx = order[step];
        let active = &order[step..];
        let obs_abs_t = t_stats[idx].abs();
        let exceed = boot_abs_t
            .iter()
            .filter(|row| {
                let step_max = active.iter().map(|&j| row[j]).fold(0.0_f64, f64::max);
                step_max >= obs_abs_t
            })
            .count();
        let raw_p = ((exceed + 1) as f64) / ((n_boot + 1) as f64);
        running_max_p = running_max_p.max(raw_p).clamp(0.0, 1.0);
        romano_wolf_p_values[idx] = running_max_p;
    }

    Ok(MultiplierBootstrapResult {
        critical_value,
        std_errors,
        t_stats,
        joint_conf_int,
        romano_wolf_p_values,
        unadjusted_p_values,
        n_boot,
        alpha,
    })
}
