//! Linear Mixed-Effects Models (`LmmModel`, exact Bates–Mächler–Bolker–Walker `lme4` profiled
//! REML/ML via block-diagonal Woodbury factorization with zero $n \times n$ matrices) and
//! Generalized Linear Mixed Models (`GlmmModel`, Laplace & Adaptive Gauss–Hermite Quadrature).

use std::collections::BTreeMap;
use std::f64::consts::{PI, SQRT_2};

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SummaryTable};
use so_linalg::{
    CholeskySolver, Mat, MatRef, col_ref_from_slice, col_to_vec, gram_xtx, validate_finite_mat,
};
use so_optim::{
    Bounds, FiniteDiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, TwiceDiffObjective,
    brent_min, minimize_lbfgs_b,
};
use so_special::{expit, gauss_hermite_nodes_weights, lgamma, logsumexp, softplus};

use crate::glm::{GlmConfig, GlmFamily, GlmModel};
use crate::utils::{
    CoefTableInput, build_summary_table, invert_symmetric_matrix, mat_mul, mat_mul_t, mat_t_mul,
    mat_t_vec_mul, mat_vec_mul, normal_inference, resolve_col_names, serde_mat,
    std_errors_from_vcov, symmetrize, t_inference, validate_xy,
};

// ============================================================================
// 1. Linear Mixed-Effects Model (lme4 Profiled REML / ML)
// ============================================================================

/// Configuration for [`LmmModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LmmConfig {
    /// Estimate variance components by REML (`true`, default) or full ML (`false`).
    pub reml: bool,
    /// Optimizer stopping criteria for multi-dimensional random-effects Cholesky factors ($q \ge 2$).
    pub optim: OptimConfig,
    /// Significance level for fixed-effect confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for LmmConfig {
    fn default() -> Self {
        Self {
            reml: true,
            optim: OptimConfig {
                max_iter: 300,
                grad_tol: 1e-7,
                f_tol: 1e-12,
                x_tol: 1e-12,
            },
            alpha: 0.05,
        }
    }
}

/// Fitted Linear Mixed-Effects Model ($y_g = X_g \beta + Z_g b_g + \varepsilon_g$,
/// $b_g \sim \mathcal{N}(0, G)$, $\varepsilon_g \sim \mathcal{N}(0, \sigma^2 I)$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LmmFit {
    /// Estimated fixed-effect coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub beta: Vec<f64>,
    /// Fixed-effect covariance matrix $\hat{\sigma}^2 (X^\top V^{-1} X)^{-1}$.
    #[serde(with = "serde_mat")]
    pub vcov_beta: Mat<f64>,
    /// Fixed-effect standard errors.
    pub std_errors: Vec<f64>,
    /// Fixed-effect $t$-statistics.
    pub t_values: Vec<f64>,
    /// Approximate two-sided $p$-values (using residual df `n - p`).
    pub p_values: Vec<f64>,
    /// Confidence intervals for fixed effects.
    pub conf_int: Vec<ConfInt>,
    /// Estimated random-effects covariance matrix $\hat{G} = \hat{\sigma}^2 \hat{\Lambda} \hat{\Lambda}^\top$ ($q \times q$).
    #[serde(with = "serde_mat")]
    pub random_cov: Mat<f64>,
    /// Estimated residual variance $\hat{\sigma}^2$.
    pub sigma2: f64,
    /// Relative covariance factor Cholesky parameter vector $\hat{\theta}$.
    pub theta: Vec<f64>,
    /// Conditional modes (BLUPs) $\hat{b}_g = E[b_g \mid y]$ of shape `(n_groups, q)`.
    #[serde(with = "serde_mat")]
    pub blups: Mat<f64>,
    /// Sorted unique group identifiers corresponding to the rows of `blups`.
    pub group_ids: Vec<usize>,
    /// Marginal fixed-effect fitted values $X \hat{\beta}$.
    pub fitted_fixed: Vec<f64>,
    /// Conditional fitted values $X \hat{\beta} + Z \hat{b}$.
    pub fitted_conditional: Vec<f64>,
    /// Maximized REML or ML log-likelihood ($\ell = -\frac{1}{2} d$).
    pub log_likelihood: f64,
    /// Minimized REML criterion or ML deviance ($-2 \ell$).
    pub deviance: f64,
    /// Whether REML (`true`) or ML (`false`) was used.
    pub reml: bool,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Intraclass Correlation Coefficient (ICC = $\sigma_r^2 / (\sigma_r^2 + \hat{\sigma}^2)$).
    pub icc: f64,
    /// Nakagawa & Schielzeth (2013) marginal $R^2$ (variance explained by fixed effects alone).
    pub r2_marginal: f64,
    /// Nakagawa & Schielzeth (2013) conditional $R^2$ (variance explained by fixed + random effects).
    pub r2_conditional: f64,
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Number of distinct groups $G$.
    pub n_groups: usize,
    /// Whether variance-component optimization converged.
    pub converged: bool,
    /// Fixed-effect predictor names.
    pub col_names: Vec<String>,
}

impl LmmFit {
    /// Format fixed-effects and variance-component results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let method = if self.reml { "REML" } else { "ML" };
        let metadata = vec![
            ("Method".to_owned(), method.to_owned()),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Groups".to_owned(), format!("{}", self.n_groups)),
            (
                "Log-Likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
            (
                "Residual Var (sigma^2)".to_owned(),
                format!("{:.4}", self.sigma2),
            ),
            ("ICC".to_owned(), format!("{:.4}", self.icc)),
            (
                "Marginal R^2".to_owned(),
                format!("{:.4}", self.r2_marginal),
            ),
            (
                "Conditional R^2".to_owned(),
                format!("{:.4}", self.r2_conditional),
            ),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.beta,
            std_errors: &self.std_errors,
            statistics: &self.t_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            "Linear Mixed-Effects Model (LMM) Results",
            metadata,
            &coefs,
            vec![format!(
                "Random-effect dimension q = {}, variance cov G[0,0] = {:.4}",
                self.random_cov.nrows(),
                self.random_cov[(0, 0)]
            )],
        )
    }
}

/// Precomputed per-group cross-products $(Z_g^\top Z_g, Z_g^\top X_g, Z_g^\top y_g)$ enabling
/// $O(G(q^3 + q^2 p + q p^2))$ profiled REML/ML evaluations independent of $n$.
struct GroupSufficientStats {
    rows: Vec<usize>,
    ztz: Mat<f64>,
    ztx: Mat<f64>,
    zty: Vec<f64>,
}

struct LmmProfileEval {
    criterion: f64,
    beta: Vec<f64>,
    sigma2: f64,
    xt_vinv_x_inv: Mat<f64>,
    blups: Mat<f64>,
}

struct LmmProfileContext<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    q: usize,
    reml: bool,
    xtx: Mat<f64>,
    xty: Vec<f64>,
    groups: Vec<GroupSufficientStats>,
}

fn unpack_lower_tri(theta: &[f64], q: usize) -> Mat<f64> {
    let mut lam = Mat::<f64>::zeros(q, q);
    let mut idx = 0usize;
    for i in 0..q {
        for j in 0..=i {
            lam[(i, j)] = theta[idx];
            idx += 1;
        }
    }
    lam
}

impl LmmProfileContext<'_> {
    fn evaluate(&self, theta: &[f64], compute_blups: bool) -> SoResult<LmmProfileEval> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let q = self.q;
        let lam = unpack_lower_tri(theta, q);

        let mut xt_vinv_x = self.xtx.clone();
        let mut xt_vinv_y = self.xty.clone();
        let mut log_det_v = 0.0_f64;

        let mut group_chols: Vec<CholeskySolver> = if compute_blups {
            Vec::with_capacity(self.groups.len())
        } else {
            Vec::new()
        };

        for g in &self.groups {
            // M_g = I_q + Lambda^T (Z_g^T Z_g) Lambda (strictly SPD even when Lambda = 0).
            let a_lam = mat_mul(g.ztz.as_ref(), lam.as_ref());
            let mut m_g = mat_t_mul(lam.as_ref(), a_lam.as_ref());
            for k in 0..q {
                m_g[(k, k)] += 1.0;
            }
            symmetrize(&mut m_g);
            let chol_m = CholeskySolver::factor(m_g.as_ref())?;
            log_det_v += chol_m.log_det();

            // U_g = L_g^{-1} Lambda^T B_g (q x p), w_g = L_g^{-1} Lambda^T c_g (q).
            let lt_b = mat_t_mul(lam.as_ref(), g.ztx.as_ref());
            let u_g = chol_m.solve_lower_mat(lt_b.as_ref())?;
            let lt_c = mat_t_vec_mul(lam.as_ref(), &g.zty);
            let w_g = col_to_vec(chol_m.solve_lower(col_ref_from_slice(&lt_c))?.as_ref());

            // Subtract U_g^T U_g from X^T V^{-1} X and U_g^T w_g from X^T V^{-1} y.
            for c in 0..p {
                let mut uw_c = 0.0_f64;
                for k in 0..q {
                    uw_c += u_g[(k, c)] * w_g[k];
                }
                xt_vinv_y[c] -= uw_c;
                for r in c..p {
                    let mut uu = 0.0_f64;
                    for k in 0..q {
                        uu += u_g[(k, r)] * u_g[(k, c)];
                    }
                    xt_vinv_x[(r, c)] -= uu;
                    if r != c {
                        xt_vinv_x[(c, r)] -= uu;
                    }
                }
            }

            if compute_blups {
                group_chols.push(chol_m);
            }
        }
        symmetrize(&mut xt_vinv_x);

        let chol_x = CholeskySolver::factor(xt_vinv_x.as_ref())?;
        let beta = col_to_vec(chol_x.solve(col_ref_from_slice(&xt_vinv_y))?.as_ref());

        // Cancellation-free penalized weighted RSS:
        // r^2 = ||y - X beta||_2^2 - sum_g ||L_g^{-1} Lambda^T (Z_g^T (y_g - X_g beta))||_2^2.
        let xb = mat_vec_mul(self.x, &beta);
        let e_norm2: f64 = self
            .y
            .iter()
            .zip(xb.iter())
            .map(|(&yi, &fi)| (yi - fi).powi(2))
            .sum();

        let mut corr_term = 0.0_f64;
        let mut blups = Mat::<f64>::zeros(if compute_blups { self.groups.len() } else { 0 }, q);

        for (g_idx, g) in self.groups.iter().enumerate() {
            // d_g = Z_g^T (y_g - X_g beta) = c_g - B_g beta.
            let b_beta = mat_vec_mul(g.ztx.as_ref(), &beta);
            let d_g: Vec<f64> = g
                .zty
                .iter()
                .zip(b_beta.iter())
                .map(|(&ci, &bi)| ci - bi)
                .collect();
            let lt_d = mat_t_vec_mul(lam.as_ref(), &d_g);

            if compute_blups {
                let chol_m = &group_chols[g_idx];
                let z_vec = col_to_vec(chol_m.solve_lower(col_ref_from_slice(&lt_d))?.as_ref());
                corr_term += z_vec.iter().map(|&v| v * v).sum::<f64>();

                let u_hat = col_to_vec(chol_m.solve(col_ref_from_slice(&lt_d))?.as_ref());
                let b_hat = mat_vec_mul(lam.as_ref(), &u_hat);
                for (k, &bk) in b_hat.iter().enumerate() {
                    blups[(g_idx, k)] = bk;
                }
            } else {
                // Re-factor small q x q M_g (q is typically 1..5).
                let a_lam = mat_mul(g.ztz.as_ref(), lam.as_ref());
                let mut m_g = mat_t_mul(lam.as_ref(), a_lam.as_ref());
                for k in 0..q {
                    m_g[(k, k)] += 1.0;
                }
                symmetrize(&mut m_g);
                let chol_m = CholeskySolver::factor(m_g.as_ref())?;
                let z_vec = col_to_vec(chol_m.solve_lower(col_ref_from_slice(&lt_d))?.as_ref());
                corr_term += z_vec.iter().map(|&v| v * v).sum::<f64>();
            }
        }

        let r2_quad = (e_norm2 - corr_term).max(1e-300);
        let nf = n as f64;
        let pf = p as f64;
        let (sigma2, criterion) = if self.reml {
            let dfr = nf - pf;
            let s2 = r2_quad / dfr;
            let crit = log_det_v + chol_x.log_det() + dfr * (1.0 + (2.0 * PI * s2).ln());
            (s2, crit)
        } else {
            let s2 = r2_quad / nf;
            let crit = log_det_v + nf * (1.0 + (2.0 * PI * s2).ln());
            (s2, crit)
        };

        let xt_vinv_x_inv = if compute_blups {
            let mut inv = chol_x.inverse();
            symmetrize(&mut inv);
            inv
        } else {
            Mat::<f64>::zeros(0, 0)
        };

        Ok(LmmProfileEval {
            criterion,
            beta,
            sigma2,
            xt_vinv_x_inv,
            blups,
        })
    }
}

impl ScalarObjective for LmmProfileContext<'_> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        Ok(self.evaluate(theta, false)?.criterion)
    }
}

/// Linear Mixed-Effects Model estimator using exact Bates et al. (`lme4`) profiled REML / ML.
#[derive(Debug, Clone, Copy, Default)]
pub struct LmmModel;

impl LmmModel {
    /// Fit a Linear Mixed-Effects Model with fixed-effect design `x` ($n \times p$),
    /// random-effect design `z` ($n \times q$), and group identifiers `groups` (length $n$).
    ///
    /// For a random-intercept model, pass an $n \times 1$ column of ones as `z`.
    /// For random intercept + random slope, pass `[1, x_slope]` ($n \times 2$) as `z`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if dimensions mismatch, inputs are non-finite, fewer than 2 groups
    /// exist, or $n \le p$.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        z: MatRef<'_, f64>,
        groups: &[usize],
        config: &LmmConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<LmmFit> {
        let (n, p) = validate_xy("LmmModel::fit", x, y)?;
        let q = z.ncols();
        if z.nrows() != n || q == 0 {
            return Err(SoError::DimensionMismatch {
                context: "LmmModel::fit random-effect design Z".to_owned(),
                expected: n,
                actual: z.nrows(),
            });
        }
        validate_finite_mat("z", z)?;
        if groups.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "LmmModel::fit groups".to_owned(),
                expected: n,
                actual: groups.len(),
            });
        }
        if n <= p {
            return Err(SoError::InsufficientObservations {
                context: "LmmModel::fit".to_owned(),
                required: p + 1,
                actual: n,
            });
        }
        config.optim.validate()?;
        let names = resolve_col_names(p, col_names)?;

        // Partition rows deterministically by group id and precompute sufficient cross-products.
        let mut group_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &gid) in groups.iter().enumerate() {
            group_map.entry(gid).or_default().push(i);
        }
        let n_groups = group_map.len();
        if n_groups < 2 {
            return Err(SoError::InsufficientObservations {
                context: "LmmModel::fit requires at least 2 groups".to_owned(),
                required: 2,
                actual: n_groups,
            });
        }

        let mut group_ids = Vec::with_capacity(n_groups);
        let mut group_stats = Vec::with_capacity(n_groups);
        for (gid, rows) in group_map {
            let ng = rows.len();
            let zg = Mat::from_fn(ng, q, |r, c| z[(rows[r], c)]);
            let xg = Mat::from_fn(ng, p, |r, c| x[(rows[r], c)]);
            let yg: Vec<f64> = rows.iter().map(|&idx| y[idx]).collect();
            let ztz = gram_xtx(zg.as_ref());
            let ztx = mat_t_mul(zg.as_ref(), xg.as_ref());
            let zty = mat_t_vec_mul(zg.as_ref(), &yg);
            group_ids.push(gid);
            group_stats.push(GroupSufficientStats {
                rows,
                ztz,
                ztx,
                zty,
            });
        }

        let xtx = gram_xtx(x);
        let xty = mat_t_vec_mul(x, y);
        let ctx = LmmProfileContext {
            x,
            y,
            q,
            reml: config.reml,
            xtx,
            xty,
            groups: group_stats,
        };

        // Optimize profiled deviance over packed lower-triangular Lambda (theta).
        let (best_theta, converged) = if q == 1 {
            // 1D exact multi-bracket scan + Brent parabolic minimization (global optimum!).
            let grid = [
                0.0_f64, 0.01, 0.05, 0.15, 0.4, 1.0, 2.5, 6.0, 15.0, 40.0, 120.0,
            ];
            let mut best_idx = 0usize;
            let mut best_val = f64::INFINITY;
            for (idx, &t) in grid.iter().enumerate() {
                if let Ok(v) = ctx.value(&[t])
                    && v < best_val
                {
                    best_val = v;
                    best_idx = idx;
                }
            }
            let lo = if best_idx == 0 {
                0.0
            } else {
                grid[best_idx - 1]
            };
            let hi = if best_idx + 1 < grid.len() {
                grid[best_idx + 1]
            } else {
                grid[best_idx] * 4.0
            };
            let (t_brent, f_brent) = brent_min(
                |t| ctx.value(&[t]).unwrap_or(f64::INFINITY),
                lo,
                hi,
                1e-11,
                200,
            )?;
            let f_zero = ctx.value(&[0.0])?;
            if f_zero <= f_brent {
                (vec![0.0], true)
            } else {
                (vec![t_brent.max(0.0)], true)
            }
        } else {
            let n_theta = q * (q + 1) / 2;
            let mut bound_pairs = Vec::with_capacity(n_theta);
            let mut theta0 = vec![0.0_f64; n_theta];
            let mut idx = 0usize;
            for i in 0..q {
                for j in 0..=i {
                    if i == j {
                        bound_pairs.push((Some(0.0), Some(1e4)));
                        theta0[idx] = 0.5;
                    } else {
                        bound_pairs.push((Some(-1e4), Some(1e4)));
                        theta0[idx] = 0.0;
                    }
                    idx += 1;
                }
            }
            let bounds = Bounds::new(bound_pairs)?;
            let fd = FiniteDiffObjective::new(&ctx);
            let lbfgs_cfg = LbfgsConfig {
                optim: config.optim.clone(),
                ..LbfgsConfig::default()
            };
            let res = minimize_lbfgs_b(&fd, &theta0, &bounds, &lbfgs_cfg)?;
            (res.x, res.converged)
        };

        let eval = ctx.evaluate(&best_theta, true)?;
        let lam = unpack_lower_tri(&best_theta, q);
        let mut random_cov = mat_mul_t(lam.as_ref(), lam.as_ref());
        for j in 0..q {
            for i in 0..q {
                random_cov[(i, j)] *= eval.sigma2;
            }
        }
        symmetrize(&mut random_cov);

        let mut vcov_beta = Mat::from_fn(p, p, |i, j| eval.sigma2 * eval.xt_vinv_x_inv[(i, j)]);
        symmetrize(&mut vcov_beta);
        let std_errors = std_errors_from_vcov(vcov_beta.as_ref());
        let df_approx = (n - p) as f64;
        let (t_values, p_values, conf_int) =
            t_inference(&eval.beta, &std_errors, df_approx, config.alpha)?;

        let fitted_fixed = mat_vec_mul(x, &eval.beta);
        let mut fitted_conditional = fitted_fixed.clone();
        for (g_idx, g) in ctx.groups.iter().enumerate() {
            for &row_idx in &g.rows {
                let mut zb = 0.0_f64;
                for k in 0..q {
                    zb += z[(row_idx, k)] * eval.blups[(g_idx, k)];
                }
                fitted_conditional[row_idx] += zb;
            }
        }

        // Nakagawa & Schielzeth (2013) marginal & conditional R^2 and ICC.
        let nf = n as f64;
        let mean_fix = fitted_fixed.iter().sum::<f64>() / nf;
        let var_fixed = fitted_fixed
            .iter()
            .map(|&v| (v - mean_fix).powi(2))
            .sum::<f64>()
            / nf;

        let mut var_random = 0.0_f64;
        for i in 0..n {
            let mut z_g_z = 0.0_f64;
            for a in 0..q {
                let zia = z[(i, a)];
                for b in 0..q {
                    z_g_z += zia * random_cov[(a, b)] * z[(i, b)];
                }
            }
            var_random += z_g_z.max(0.0);
        }
        var_random /= nf;

        let total_var = var_fixed + var_random + eval.sigma2;
        let r2_marginal = if total_var > 0.0 {
            (var_fixed / total_var).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let r2_conditional = if total_var > 0.0 {
            ((var_fixed + var_random) / total_var).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let icc = if var_random + eval.sigma2 > 0.0 {
            (var_random / (var_random + eval.sigma2)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let log_likelihood = -0.5 * eval.criterion;
        let n_params = (p + best_theta.len() + 1) as f64;
        let aic = eval.criterion + 2.0 * n_params;
        let bic = eval.criterion + nf.ln() * n_params;

        Ok(LmmFit {
            beta: eval.beta,
            vcov_beta,
            std_errors,
            t_values,
            p_values,
            conf_int,
            random_cov,
            sigma2: eval.sigma2,
            theta: best_theta,
            blups: eval.blups,
            group_ids,
            fitted_fixed,
            fitted_conditional,
            log_likelihood,
            deviance: eval.criterion,
            reml: config.reml,
            aic,
            bic,
            icc,
            r2_marginal,
            r2_conditional,
            n_obs: n,
            n_groups,
            converged,
            col_names: names,
        })
    }
}

// ============================================================================
// 2. Generalized Linear Mixed Model (Random-Intercept Laplace & AGQ)
// ============================================================================

/// Supported exponential families for random-intercept [`GlmmModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlmmFamily {
    /// Bernoulli / Binomial logistic GLMM ($\operatorname{logit}(\mu_{gi}) = x_{gi}^\top \beta + b_g$).
    #[default]
    Binomial,
    /// Poisson log-link GLMM ($\ln(\mu_{gi}) = x_{gi}^\top \beta + b_g$).
    Poisson,
}

/// Configuration for [`GlmmModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlmmConfig {
    /// Outer optimization configuration for marginal log-likelihood maximization.
    pub optim: OptimConfig,
    /// Significance level for fixed-effect confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for GlmmConfig {
    fn default() -> Self {
        Self {
            optim: OptimConfig {
                max_iter: 200,
                grad_tol: 1e-6,
                f_tol: 1e-11,
                x_tol: 1e-11,
            },
            alpha: 0.05,
        }
    }
}

/// Fitted random-intercept Generalized Linear Mixed Model (Laplace or Adaptive Gauss–Hermite).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlmmFit {
    /// Active family (`Binomial` or `Poisson`).
    pub family: GlmmFamily,
    /// Number of Gauss–Hermite quadrature nodes (`1` = Laplace, `>= 3` = AGQ).
    pub n_agq: usize,
    /// Estimated fixed-effect coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub beta: Vec<f64>,
    /// Estimated random-intercept standard deviation $\hat{\tau} > 0$.
    pub tau: f64,
    /// Estimated random-intercept variance $\hat{\tau}^2$.
    pub tau2: f64,
    /// Conditional modes (BLUPs) $\hat{b}_g$ for each group.
    pub blups: Vec<f64>,
    /// Sorted unique group identifiers aligned with `blups`.
    pub group_ids: Vec<usize>,
    /// Observed Hessian covariance for $(\hat{\beta}, \ln \hat{\tau})$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Asymptotic standard errors for $\hat{\beta}$.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics for $\hat{\beta}$.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values for $\hat{\beta}$.
    pub p_values: Vec<f64>,
    /// Confidence intervals for $\hat{\beta}$.
    pub conf_int: Vec<ConfInt>,
    /// Maximized marginal log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of groups.
    pub n_groups: usize,
    /// Whether marginal likelihood optimization converged.
    pub converged: bool,
    /// Outer optimizer iterations.
    pub iterations: usize,
    /// Predictor column names.
    pub col_names: Vec<String>,
}

impl GlmmFit {
    /// Format GLMM estimation results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let quad_label = if self.n_agq == 1 {
            "Laplace (n_agq=1)".to_owned()
        } else {
            format!("Adaptive Gauss-Hermite (n_agq={})", self.n_agq)
        };
        let metadata = vec![
            ("Family".to_owned(), format!("{:?}", self.family)),
            ("Quadrature".to_owned(), quad_label),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Groups".to_owned(), format!("{}", self.n_groups)),
            ("Random Intercept SD".to_owned(), format!("{:.4}", self.tau)),
            (
                "Log-Likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.beta,
            std_errors: &self.std_errors,
            statistics: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            "Generalized Linear Mixed Model (GLMM) Results",
            metadata,
            &coefs,
            Vec::new(),
        )
    }
}

struct GlmmObj<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    groups: Vec<Vec<usize>>,
    family: GlmmFamily,
    gh_z: Vec<f64>,
    gh_log_w: Vec<f64>,
}

impl GlmmObj<'_> {
    fn group_loglik(&self, rows: &[usize], eta_fixed: &[f64], b: f64) -> f64 {
        let mut ll = 0.0_f64;
        for &idx in rows {
            let eta = (eta_fixed[idx] + b).clamp(-30.0, 30.0);
            let yi = self.y[idx];
            match self.family {
                GlmmFamily::Binomial => {
                    ll += yi * eta - softplus(eta);
                }
                GlmmFamily::Poisson => {
                    ll += yi * eta - eta.exp() - lgamma(yi + 1.0);
                }
            }
        }
        ll
    }

    /// Safeguarded 1D Newton–Raphson to locate conditional mode $\hat{b}_g$ and curvature $H_g > 0$.
    fn find_group_mode(&self, rows: &[usize], eta_fixed: &[f64], inv_tau2: f64) -> (f64, f64) {
        let mut b = 0.0_f64;
        let mut curv = inv_tau2;

        for _ in 0..40 {
            let mut g1 = -b * inv_tau2;
            let mut h2 = inv_tau2;
            for &idx in rows {
                let eta = (eta_fixed[idx] + b).clamp(-30.0, 30.0);
                let yi = self.y[idx];
                match self.family {
                    GlmmFamily::Binomial => {
                        let mu = expit(eta);
                        g1 += yi - mu;
                        h2 += mu * (1.0 - mu);
                    }
                    GlmmFamily::Poisson => {
                        let mu = eta.exp();
                        g1 += yi - mu;
                        h2 += mu;
                    }
                }
            }
            curv = h2.max(1e-12);
            let step = (g1 / curv).clamp(-3.0, 3.0);
            b += step;
            if step.abs() <= 1e-12 * (1.0 + b.abs()) {
                break;
            }
        }
        (b, curv)
    }

    fn eval_marginal_nll_and_blups(&self, params: &[f64]) -> (f64, Vec<f64>) {
        let p = self.x.ncols();
        let beta = &params[..p];
        let log_tau = params[p].clamp(-8.0, 6.0);
        let tau = log_tau.exp();
        let tau2 = tau * tau;
        let inv_tau2 = 1.0 / tau2;
        let eta_fixed = mat_vec_mul(self.x, beta);

        let n_q = self.gh_z.len();
        let mut total_ll = 0.0_f64;
        let mut blups = Vec::with_capacity(self.groups.len());
        let mut terms = vec![0.0_f64; n_q];

        for rows in &self.groups {
            let (b_hat, h_g) = self.find_group_mode(rows, &eta_fixed, inv_tau2);
            blups.push(b_hat);
            let s_g = h_g.powf(-0.5);

            if n_q == 1 {
                // Exact Laplace approximation.
                let ll_mode = self.group_loglik(rows, &eta_fixed, b_hat);
                let g_ll = ll_mode - 0.5 * b_hat * b_hat * inv_tau2 - log_tau - 0.5 * h_g.ln();
                total_ll += g_ll;
            } else {
                // Adaptive Gauss-Hermite Quadrature in log-space.
                let prefix = s_g.ln() - 0.5 * PI.ln() - log_tau;
                for ((&zk, &lwk), slot) in self
                    .gh_z
                    .iter()
                    .zip(self.gh_log_w.iter())
                    .zip(terms.iter_mut())
                {
                    let b_k = b_hat + SQRT_2 * s_g * zk;
                    let ll_k = self.group_loglik(rows, &eta_fixed, b_k);
                    *slot = lwk + zk * zk + ll_k - 0.5 * b_k * b_k * inv_tau2;
                }
                total_ll += prefix + logsumexp(&terms);
            }
        }
        (-total_ll, blups)
    }
}

impl ScalarObjective for GlmmObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let (nll, _) = self.eval_marginal_nll_and_blups(params);
        if !nll.is_finite() {
            return Err(SoError::NumericalInstability(
                "GlmmModel marginal log-likelihood became non-finite".to_owned(),
            ));
        }
        Ok(nll)
    }
}

/// Random-intercept Generalized Linear Mixed Model via Laplace (`n_agq = 1`) or
/// Adaptive Gauss–Hermite Quadrature (`n_agq >= 3`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GlmmModel;

impl GlmmModel {
    /// Fit a random-intercept Binomial or Poisson GLMM using `n_agq` quadrature points.
    ///
    /// - `n_agq == 1`: exact Laplace approximation.
    /// - `n_agq >= 3`: Adaptive Gauss–Hermite Quadrature centered and scaled at each group's
    ///   conditional mode $(\hat{b}_g, H_g^{-1/2})$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `n_agq == 0`, inputs are invalid, or fewer than 2 groups exist.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[usize],
        family: GlmmFamily,
        n_agq: usize,
        config: &GlmmConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<GlmmFit> {
        let (n, p) = validate_xy("GlmmModel::fit", x, y)?;
        if groups.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GlmmModel::fit groups".to_owned(),
                expected: n,
                actual: groups.len(),
            });
        }
        if n_agq == 0 {
            return Err(SoError::InvalidInput(
                "GlmmModel::fit requires n_agq >= 1 (1 = Laplace, >= 3 = AGQ)".to_owned(),
            ));
        }
        config.optim.validate()?;
        let glm_fam = match family {
            GlmmFamily::Binomial => GlmFamily::Binomial,
            GlmmFamily::Poisson => GlmFamily::Poisson,
        };
        glm_fam.validate_response(y)?;
        let names = resolve_col_names(p, col_names)?;

        let mut group_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &gid) in groups.iter().enumerate() {
            group_map.entry(gid).or_default().push(i);
        }
        let n_groups = group_map.len();
        if n_groups < 2 {
            return Err(SoError::InsufficientObservations {
                context: "GlmmModel::fit requires at least 2 groups".to_owned(),
                required: 2,
                actual: n_groups,
            });
        }
        let group_ids: Vec<usize> = group_map.keys().copied().collect();
        let group_rows: Vec<Vec<usize>> = group_map.into_values().collect();

        let (gh_z, gh_w) = if n_agq == 1 {
            (vec![0.0], vec![PI.sqrt()])
        } else {
            gauss_hermite_nodes_weights(n_agq)
        };
        let gh_log_w: Vec<f64> = gh_w.iter().map(|&w| w.max(1e-300).ln()).collect();

        // Warm-start beta from pooled GLM and log_tau = -0.5.
        let glm_init = GlmModel::fit(x, y, &GlmConfig::new(glm_fam), None)?;
        let mut x0 = Vec::with_capacity(p + 1);
        x0.extend_from_slice(&glm_init.coefficients);
        x0.push(-0.5_f64);

        let mut bound_pairs = vec![(None, None); p];
        bound_pairs.push((Some(-6.0), Some(4.0)));
        let bounds = Bounds::new(bound_pairs)?;

        let obj = GlmmObj {
            x,
            y,
            groups: group_rows,
            family,
            gh_z,
            gh_log_w,
        };
        let fd = FiniteDiffObjective::new(&obj);
        let lbfgs_cfg = LbfgsConfig {
            optim: config.optim.clone(),
            ..LbfgsConfig::default()
        };
        let res = minimize_lbfgs_b(&fd, &x0, &bounds, &lbfgs_cfg)?;

        let beta = res.x[..p].to_vec();
        let tau = res.x[p].exp();
        let tau2 = tau * tau;
        let (nll, blups) = obj.eval_marginal_nll_and_blups(&res.x);
        let log_likelihood = -nll;

        let fd_hess = FiniteDiffObjective::new(&obj).with_richardson_hessian(true);
        let hess = fd_hess.hessian(&res.x)?;
        let vcov = invert_symmetric_matrix(hess.as_ref())?;
        let std_errors = std_errors_from_vcov(vcov.as_ref())[..p].to_vec();
        let (z_values, p_values, conf_int) = normal_inference(&beta, &std_errors, config.alpha)?;

        let n_params = (p + 1) as f64;
        let aic = -2.0 * log_likelihood + 2.0 * n_params;
        let bic = -2.0 * log_likelihood + (n as f64).ln() * n_params;

        Ok(GlmmFit {
            family,
            n_agq,
            beta,
            tau,
            tau2,
            blups,
            group_ids,
            vcov,
            std_errors,
            z_values,
            p_values,
            conf_int,
            log_likelihood,
            aic,
            bic,
            n_obs: n,
            n_groups,
            converged: res.converged,
            iterations: res.iterations,
            col_names: names,
        })
    }
}
