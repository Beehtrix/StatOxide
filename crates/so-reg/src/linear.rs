//! Rank-revealing linear regression models: OLS, WLS, GLS, GLSAR (Prais–Winsten /
//! Cochrane–Orcutt), Restricted Least Squares, Rolling OLS, and Recursive Least Squares
//! (Brown–Durbin–Evans CUSUM).
//!
//! All estimators preserve full rank-revealing accuracy via [`so_linalg::ColPivQrSolver`] on
//! ill-conditioned or rank-deficient designs (achieving 10–12 digit parity on NIST StRD Longley,
//! Wampler, and Filip), while accelerating well-conditioned tall-skinny problems ($n \ge 4 p$)
//! through a strictly condition-guarded, diagonally equilibrated Cholesky fast path with
//! iterative refinement.

use serde::{Deserialize, Serialize};
use so_core::{
    ConfInt, HypothesisTest, MissingPolicy, SoError, SoResult, SummaryTable, TableView, VcovKind,
    validate_finite_slice, validate_positive,
};
use so_dist::{ContinuousDist, FisherF, StudentT};
use so_formula::{Formula, FormulaEncoding};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, col_ref_from_slice, col_to_vec, gram_xtx,
    validate_finite_mat,
};
use so_special::norm_isf;

use crate::utils::{
    CoefTableInput, HALF_LN_2PI, build_summary_table, has_constant_column, mat_mul, mat_mul_t,
    mat_t_vec_mul, mat_vec_mul, quad_form, resolve_col_names, serde_mat, serde_opt_mat,
    std_errors_from_vcov, symmetrize, t_inference, validate_xy, wald_linear_test,
};
use crate::vcov::{VcovRequest, compute_sandwich_vcov};

/// Point predictions paired with $(1 - \alpha)$ mean confidence intervals and
/// new-observation prediction intervals, returned by [`LinearFit::predict_with_intervals`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearPrediction {
    /// Point predictions $\hat{y}_{\text{new}} = X_{\text{new}} \hat{\beta}$.
    pub mean: Vec<f64>,
    /// Standard errors of the conditional mean $\sqrt{x_i^\top \hat{V} x_i}$.
    pub se_mean: Vec<f64>,
    /// Lower $(1 - \alpha)$ confidence bounds for the conditional mean.
    pub ci_lower: Vec<f64>,
    /// Upper $(1 - \alpha)$ confidence bounds for the conditional mean.
    pub ci_upper: Vec<f64>,
    /// Standard errors for a new observation $\sqrt{\hat{\sigma}^2 + x_i^\top \hat{V} x_i}$.
    pub se_obs: Vec<f64>,
    /// Lower $(1 - \alpha)$ prediction bounds for a new observation.
    pub pi_lower: Vec<f64>,
    /// Upper $(1 - \alpha)$ prediction bounds for a new observation.
    pub pi_upper: Vec<f64>,
}

/// Fitted linear regression result returned by [`OlsModel`], [`WlsModel`], and [`GlsModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearFit {
    /// Estimated regression coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Parameter covariance matrix $\widehat{\operatorname{Cov}}(\hat{\beta}) \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Active covariance estimator specification.
    pub vcov_kind: VcovKind,
    /// Parameter standard errors $\sqrt{\operatorname{diag}(\text{vcov})}$.
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics $\hat{\beta}_j / \widehat{\operatorname{SE}}_j$.
    pub t_values: Vec<f64>,
    /// Two-sided $t$-test p-values with `df_resid` degrees of freedom.
    pub p_values: Vec<f64>,
    /// Confidence intervals at the configured significance level (default 95%).
    pub conf_int: Vec<ConfInt>,
    /// In-sample fitted values $\hat{y} = X \hat{\beta}$.
    pub fitted: Vec<f64>,
    /// In-sample residuals $e = y - \hat{y}$.
    pub residuals: Vec<f64>,
    /// Leverage diagonal $h_{ii}$ of the (weighted/whitened) projection hat matrix.
    pub hat_diag: Vec<f64>,
    /// Cook's distance influence measure $D_i$ for each observation.
    pub cooks_distance: Vec<f64>,
    /// Belsley–Kuh–Welsch DFFITS influence statistic for each observation.
    pub dffits: Vec<f64>,
    /// Externally studentized (deleted) residuals $t_i^*$.
    pub studentized_residuals: Vec<f64>,
    /// Variance Inflation Factors (VIF) per predictor (`1.0` for constant intercept column).
    pub vif: Vec<f64>,
    /// Residual sum of squares (weighted for WLS, whitened for GLS).
    pub rss: f64,
    /// Total sum of squares (centered if intercept present, uncentered otherwise).
    pub tss: f64,
    /// Explained sum of squares $\text{TSS} - \text{RSS}$.
    pub ess: f64,
    /// Coefficient of determination $R^2$.
    pub r_squared: f64,
    /// Adjusted $R^2$.
    pub adj_r_squared: f64,
    /// Overall model $F$-statistic.
    pub f_statistic: f64,
    /// Overall model $F$-test p-value.
    pub f_p_value: f64,
    /// Profile Gaussian log-likelihood (matching `statsmodels` convention).
    pub log_likelihood: f64,
    /// Akaike Information Criterion $\text{AIC} = -2 \ell + 2 r$.
    pub aic: f64,
    /// Bayesian Information Criterion $\text{BIC} = -2 \ell + r \ln n$.
    pub bic: f64,
    /// Residual standard error $\hat{\sigma} = \sqrt{\text{RSS} / \text{df\_resid}}$.
    pub sigma: f64,
    /// Model degrees of freedom (`rank - 1` with intercept, `rank` without intercept).
    pub df_model: f64,
    /// Residual degrees of freedom `n_obs - rank`.
    pub df_resid: f64,
    /// Numerical rank of the design matrix detected by column-pivoted QR.
    pub rank: usize,
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Predictor column names.
    pub col_names: Vec<String>,
    /// Fitted formula encoding when constructed via `fit_formula`.
    pub encoding: Option<FormulaEncoding>,
    /// Bread matrix $(X^\top X)^+$ or $(X^\top W X)^+$ retained for instant `with_vcov`.
    #[serde(with = "serde_mat")]
    xtx_pinv: Mat<f64>,
    /// Optional WLS observation weights retained for `with_vcov`.
    weights: Option<Vec<f64>>,
    /// Precomputed whitened score matrix $X_w \odot e_w$ retained for GLS / GLSAR so
    /// `with_vcov` evaluates exact whitened sandwich covariances matching `statsmodels.GLS`.
    #[serde(default, with = "serde_opt_mat")]
    whitened_scores: Option<Mat<f64>>,
    /// Significance level for confidence intervals (default `0.05`).
    alpha: f64,
}

impl LinearFit {
    /// Recompute covariance matrix, standard errors, $t$-values, $p$-values, and confidence
    /// intervals using an alternative robust/HAC/cluster covariance request without refitting.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x` dimensions mismatch or covariance computation fails.
    pub fn with_vcov(&self, x: MatRef<'_, f64>, req: &VcovRequest<'_>) -> SoResult<Self> {
        let n = x.nrows();
        let p = x.ncols();
        if n != self.n_obs || p != self.coefficients.len() {
            return Err(SoError::DimensionMismatch {
                context: "LinearFit::with_vcov design matrix".to_owned(),
                expected: self.n_obs,
                actual: n,
            });
        }
        validate_finite_mat("x", x)?;

        let scores_storage;
        let scores_ref = if let Some(ws) = &self.whitened_scores {
            ws.as_ref()
        } else {
            scores_storage = Mat::from_fn(n, p, |i, j| {
                let wi = self.weights.as_ref().map_or(1.0, |w| w[i]);
                wi * x[(i, j)] * self.residuals[i]
            });
            scores_storage.as_ref()
        };

        let mut req_eff = req.clone();
        if req_eff.hat_diag.is_none() {
            req_eff.hat_diag = Some(&self.hat_diag);
        }
        if req_eff.sigma2.is_none() {
            req_eff.sigma2 = Some(self.sigma * self.sigma);
        }
        if req_eff.df_resid <= 0.0 {
            req_eff.df_resid = self.df_resid;
        }

        let vcov = compute_sandwich_vcov(self.xtx_pinv.as_ref(), scores_ref, &req_eff)?;
        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (t_values, p_values, conf_int) =
            t_inference(&self.coefficients, &std_errors, self.df_resid, self.alpha)?;

        let mut updated = self.clone();
        updated.vcov = vcov;
        updated.vcov_kind = req.kind;
        updated.std_errors = std_errors;
        updated.t_values = t_values;
        updated.p_values = p_values;
        updated.conf_int = conf_int;
        Ok(updated)
    }

    /// Predict responses $\hat{y}_{\text{new}} = X_{\text{new}} \hat{\beta}$ on a new design matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] if `x_new` is invalid.
    pub fn predict(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let p = self.coefficients.len();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "LinearFit::predict columns".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        Ok(mat_vec_mul(x_new, &self.coefficients))
    }

    /// Predict responses along with $(1 - \alpha)$ mean confidence intervals and new-observation
    /// prediction intervals (matching `statsmodels` `get_prediction().summary_frame(alpha)` and
    /// R `predict.lm(..., interval = "confidence" | "prediction")`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x_new.ncols() != p`,
    /// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::InvalidInput`] if
    /// `alpha` is outside `(0, 1)`.
    pub fn predict_with_intervals(
        &self,
        x_new: MatRef<'_, f64>,
        alpha: f64,
    ) -> SoResult<LinearPrediction> {
        let p = self.coefficients.len();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "LinearFit::predict_with_intervals columns".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "LinearFit::predict_with_intervals requires alpha in (0, 1), got {alpha}"
            )));
        }

        let m = x_new.nrows();
        let mean = mat_vec_mul(x_new, &self.coefficients);
        let crit = if self.df_resid.is_finite() && self.df_resid > 0.0 {
            StudentT::new(self.df_resid)?.isf(0.5 * alpha)
        } else {
            norm_isf(0.5 * alpha)
        };
        let sigma2 = self.sigma * self.sigma;

        let mut se_mean = Vec::with_capacity(m);
        let mut ci_lower = Vec::with_capacity(m);
        let mut ci_upper = Vec::with_capacity(m);
        let mut se_obs = Vec::with_capacity(m);
        let mut pi_lower = Vec::with_capacity(m);
        let mut pi_upper = Vec::with_capacity(m);
        let mut row = vec![0.0_f64; p];

        for (i, &mu_i) in mean.iter().enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = x_new[(i, j)];
            }
            let var_m = quad_form(&row, self.vcov.as_ref()).max(0.0);
            let sm = var_m.sqrt();
            let so = (sigma2 + var_m).max(0.0).sqrt();
            se_mean.push(sm);
            ci_lower.push(mu_i - crit * sm);
            ci_upper.push(mu_i + crit * sm);
            se_obs.push(so);
            pi_lower.push(mu_i - crit * so);
            pi_upper.push(mu_i + crit * so);
        }

        Ok(LinearPrediction {
            mean,
            se_mean,
            ci_lower,
            ci_upper,
            se_obs,
            pi_lower,
            pi_upper,
        })
    }

    /// Borrow the stored bread matrix $(X^\top X)^+$ (or $(X^\top W X)^+$) for internal diagnostics.
    pub(crate) fn xtx_pinv(&self) -> MatRef<'_, f64> {
        self.xtx_pinv.as_ref()
    }

    /// Borrow optional WLS weights for internal influence diagnostics.
    pub(crate) fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    /// Predict responses on a new [`TableView`] using the stored [`FormulaEncoding`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] if this model was not fit via a formula, or
    /// propagates encoding/prediction errors.
    pub fn predict_table(&self, table: &TableView<'_>) -> SoResult<Vec<f64>> {
        let enc = self.encoding.as_ref().ok_or_else(|| {
            SoError::UnsupportedOperation(
                "LinearFit::predict_table requires a model fit via `fit_formula`".to_owned(),
            )
        })?;
        let dm = enc.transform(table)?;
        self.predict(dm.x.as_ref())
    }

    /// Perform a linear Wald $F$-test for $H_0: R \beta = q$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if dimensions mismatch or $R V R^\top$ is singular.
    pub fn wald_test(&self, r: MatRef<'_, f64>, q: &[f64]) -> SoResult<HypothesisTest> {
        wald_linear_test(
            &self.coefficients,
            self.vcov.as_ref(),
            r,
            q,
            Some(self.df_resid),
        )
    }

    /// Construct a formatted, serializable [`SummaryTable`] of estimation results.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Rank".to_owned(), format!("{}", self.rank)),
            ("Df Residuals".to_owned(), format!("{:.0}", self.df_resid)),
            ("R-squared".to_owned(), format!("{:.4}", self.r_squared)),
            (
                "Adj. R-squared".to_owned(),
                format!("{:.4}", self.adj_r_squared),
            ),
            ("F-statistic".to_owned(), format!("{:.4}", self.f_statistic)),
            (
                "Prob (F-stat)".to_owned(),
                format!("{:.4e}", self.f_p_value),
            ),
            (
                "Log-Likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
            (
                "Residual Std. Err.".to_owned(),
                format!("{:.4}", self.sigma),
            ),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.t_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        let mut notes = vec![format!("Covariance estimator: {}", self.vcov_kind)];
        if self.rank < self.coefficients.len() {
            notes.push(format!(
                "Design matrix is rank-deficient (rank {} < {} columns); aliased coefficients set to 0.",
                self.rank,
                self.coefficients.len()
            ));
        }
        build_summary_table("Linear Regression Results", metadata, &coefs, notes)
    }
}

/// Exact per-column QR fallback for rank-deficient / collinear design matrices so that
/// every column participating in a linear dependence receives `f64::INFINITY` while
/// orthogonal independent columns retain exact finite VIFs.
fn compute_vif_collinear_qr(x: MatRef<'_, f64>, tss: &[f64]) -> Vec<f64> {
    let n = x.nrows();
    let p = x.ncols();
    let mut vifs = Vec::with_capacity(p);
    for (target, &tss_t) in tss.iter().enumerate() {
        if tss_t <= 1e-24 {
            vifs.push(1.0);
            continue;
        }
        let x_other = Mat::from_fn(n, p - 1, |i, j| {
            let src = if j < target { j } else { j + 1 };
            x[(i, src)]
        });
        let y_t: Vec<f64> = (0..n).map(|i| x[(i, target)]).collect();
        let r2 = match ColPivQrSolver::factor(x_other.as_ref(), None)
            .and_then(|qr| qr.solve_ls(col_ref_from_slice(&y_t)))
        {
            Ok(beta_t) => {
                let b_vec = col_to_vec(beta_t.as_ref());
                let fit_t = mat_vec_mul(x_other.as_ref(), &b_vec);
                let rss_t: f64 = y_t
                    .iter()
                    .zip(fit_t.iter())
                    .map(|(&yi, &fi)| {
                        let d = yi - fi;
                        d * d
                    })
                    .sum();
                (1.0 - rss_t / tss_t).clamp(0.0, 1.0)
            }
            Err(_) => 1.0,
        };
        let om_r2 = 1.0 - r2;
        if om_r2 <= 1e-15 {
            vifs.push(f64::INFINITY);
        } else {
            vifs.push(1.0 / om_r2);
        }
    }
    vifs
}

/// Convert a raw `TSS_j / RSS_j` ratio into a sanitized VIF value matching `1 / (1 - R_j^2)`.
#[inline]
fn finalize_vif_ratio(ratio: f64) -> f64 {
    if !ratio.is_finite() || ratio >= 1e15 {
        f64::INFINITY
    } else {
        ratio.max(1.0)
    }
}

/// Compute Variance Inflation Factors (VIF) for every column of `x`.
///
/// - **Fast $O(n p)$ path (full-rank OLS):** When `xtx_inv_full_rank` is supplied
///   ($(X^\top X)^{-1}$ already obtained from $R^{-1} R^{-\top}$), the exact
///   Schur-complement identity gives $\operatorname{RSS}(x_j \sim X_{-j}) = 1 / (X^\top X)^{-1}_{jj}$,
///   so $\operatorname{VIF}_j = S_{jj} \cdot (X^\top X)^{-1}_{jj}$ for every non-constant column
///   with zero extra matrix factorizations.
/// - **Fast $O(n p^2 + p^3)$ Gram/Correlation path (WLS/GLS/GLSAR):** Computes a single
///   scale-invariant Gram matrix (`gram_xtx`) plus one $p \times p$ Cholesky inverse.
/// - **Collinear fallback:** Falls back to exact per-column `ColPivQrSolver` when the
///   predictor matrix is rank-deficient.
fn compute_vif(
    x: MatRef<'_, f64>,
    xtx_inv_full_rank: Option<MatRef<'_, f64>>,
    has_intercept: bool,
) -> Vec<f64> {
    let n = x.nrows();
    let p = x.ncols();
    if p <= 1 {
        return vec![1.0; p];
    }

    // Single cache-friendly column-major pass for column means and centered sum-of-squares S_jj.
    let nf = n as f64;
    let mut means = vec![0.0_f64; p];
    let mut tss = vec![0.0_f64; p];
    for (j, (mean_slot, tss_slot)) in means.iter_mut().zip(tss.iter_mut()).enumerate() {
        let mut s = 0.0_f64;
        for i in 0..n {
            s += x[(i, j)];
        }
        let m = s / nf;
        *mean_slot = m;
        let mut ss = 0.0_f64;
        for i in 0..n {
            let d = x[(i, j)] - m;
            ss += d * d;
        }
        *tss_slot = ss;
    }

    // Path 1: O(n p) exact Schur-complement reuse of QR-derived (X^T X)^{-1}.
    if let Some(xtx_inv) = xtx_inv_full_rank {
        let mut vifs = Vec::with_capacity(p);
        for (j, &tss_j) in tss.iter().enumerate() {
            if tss_j <= 1e-24 {
                vifs.push(1.0);
            } else {
                vifs.push(finalize_vif_ratio(tss_j * xtx_inv[(j, j)]));
            }
        }
        return vifs;
    }

    // Path 2: O(n p^2 + p^3) single scale-invariant Gram matrix + Cholesky inverse.
    if has_intercept {
        let nonconst: Vec<usize> = (0..p).filter(|&j| tss[j] > 1e-24).collect();
        let q = nonconst.len();
        if q <= 1 {
            return vec![1.0; p];
        }
        let inv_sds: Vec<f64> = nonconst.iter().map(|&j| 1.0 / tss[j].sqrt()).collect();
        let z_std = Mat::from_fn(n, q, |i, c| {
            let j = nonconst[c];
            (x[(i, j)] - means[j]) * inv_sds[c]
        });
        let r_xx = gram_xtx(z_std.as_ref());
        if let Ok(chol) = CholeskySolver::factor(r_xx.as_ref()) {
            let r_inv = chol.inverse();
            let mut vifs = vec![1.0; p];
            for (c, &j) in nonconst.iter().enumerate() {
                vifs[j] = finalize_vif_ratio(r_inv[(c, c)]);
            }
            return vifs;
        }
    } else {
        let mut col_norms = vec![0.0_f64; p];
        let mut all_nonzero = true;
        for (j, slot) in col_norms.iter_mut().enumerate() {
            let mut s2 = 0.0_f64;
            for i in 0..n {
                let v = x[(i, j)];
                s2 += v * v;
            }
            let norm = s2.sqrt();
            if norm <= 1e-24 {
                all_nonzero = false;
                break;
            }
            *slot = norm;
        }
        if all_nonzero {
            let x_norm = Mat::from_fn(n, p, |i, j| x[(i, j)] / col_norms[j]);
            let g_norm = gram_xtx(x_norm.as_ref());
            if let Ok(chol) = CholeskySolver::factor(g_norm.as_ref()) {
                let g_inv = chol.inverse();
                let mut vifs = Vec::with_capacity(p);
                for (j, (&tss_j, &norm_j)) in tss.iter().zip(col_norms.iter()).enumerate() {
                    if tss_j <= 1e-24 {
                        vifs.push(1.0);
                    } else {
                        let ratio = tss_j * g_inv[(j, j)] / (norm_j * norm_j);
                        vifs.push(finalize_vif_ratio(ratio));
                    }
                }
                return vifs;
            }
        }
    }

    // Path 3: Rank-deficient / collinear fallback.
    compute_vif_collinear_qr(x, &tss)
}

/// Condition-guarded, diagonally equilibrated Cholesky factor of a symmetric positive
/// definite Gram matrix $G = S^{-1} \tilde{L} \tilde{L}^\top S^{-1}$ where
/// $S = \operatorname{diag}(G_{jj}^{-1/2})$.
///
/// Guarantees $\kappa_2(\tilde{A}) < 10^3$ whenever constructed, preventing normal-equation
/// precision loss on ill-conditioned or rank-deficient designs (falling back to
/// [`ColPivQrSolver`] whenever any guard triggers).
pub(crate) struct EquilibratedChol {
    chol: CholeskySolver,
    inv_scale: Vec<f64>,
    g_eq_inv: Mat<f64>,
}

impl EquilibratedChol {
    /// Attempt equilibrated Cholesky factorization of symmetric Gram matrix `gram` ($p \times p$).
    ///
    /// Returns `None` if `gram` is not strictly SPD, has extreme/non-positive diagonal entries,
    /// fails the equilibrated Cholesky diagonal-ratio guard ($\min_j \tilde{L}_{jj} / \max_j \tilde{L}_{jj} \le 10^{-3}$),
    /// or fails the operator-norm condition bound $\|\tilde{G}\|_\infty \|\tilde{G}^{-1}\|_\infty \ge 10^6$.
    pub(crate) fn try_factor(gram: MatRef<'_, f64>) -> Option<Self> {
        let p = gram.nrows();
        if p < 2 || gram.ncols() != p {
            return None;
        }

        let mut inv_scale = Vec::with_capacity(p);
        for j in 0..p {
            let diag = gram[(j, j)];
            if !diag.is_finite() || diag <= 1e-280 || diag >= 1e280 {
                return None;
            }
            let inv_s = 1.0 / diag.sqrt();
            if !inv_s.is_finite() {
                return None;
            }
            inv_scale.push(inv_s);
        }

        let mut g_eq = Mat::<f64>::zeros(p, p);
        for i in 0..p {
            g_eq[(i, i)] = 1.0;
            let si = inv_scale[i];
            for j in (i + 1)..p {
                let val = 0.5 * (gram[(i, j)] + gram[(j, i)]) * si * inv_scale[j];
                if !val.is_finite() {
                    return None;
                }
                g_eq[(i, j)] = val;
                g_eq[(j, i)] = val;
            }
        }

        let mut g_eq_inf_norm = 0.0_f64;
        for i in 0..p {
            let mut row_sum = 0.0_f64;
            for j in 0..p {
                row_sum += g_eq[(i, j)].abs();
            }
            g_eq_inf_norm = g_eq_inf_norm.max(row_sum);
        }

        let chol = CholeskySolver::factor(g_eq.as_ref()).ok()?;
        let l_eq = chol.lower_factor();
        let mut min_diag = f64::INFINITY;
        let mut max_diag = 0.0_f64;
        for j in 0..p {
            let d = l_eq[(j, j)];
            if !d.is_finite() || d <= 0.0 {
                return None;
            }
            min_diag = min_diag.min(d);
            max_diag = max_diag.max(d);
        }
        if max_diag <= 0.0 || min_diag / max_diag <= 1e-3 {
            return None;
        }

        let g_eq_inv = chol.inverse();
        let mut g_eq_inv_inf_norm = 0.0_f64;
        for i in 0..p {
            let mut row_sum = 0.0_f64;
            for j in 0..p {
                let v = g_eq_inv[(i, j)];
                if !v.is_finite() {
                    return None;
                }
                row_sum += v.abs();
            }
            g_eq_inv_inf_norm = g_eq_inv_inf_norm.max(row_sum);
        }

        // Exact spectral bound: kappa_2(A_eq)^2 = kappa_2(G_eq) <= ||G_eq||_inf * ||G_eq^{-1}||_inf.
        // Requiring < 1e6 guarantees kappa_2(A_eq) < 1e3 (>= 12-13 digits precision before refinement).
        let cond_sq_bound = g_eq_inf_norm * g_eq_inv_inf_norm;
        if !cond_sq_bound.is_finite() || cond_sq_bound >= 1e6 {
            return None;
        }

        Some(Self {
            chol,
            inv_scale,
            g_eq_inv,
        })
    }

    /// Solve $G x = b$ via the equilibrated Cholesky factor.
    pub(crate) fn solve(&self, rhs: &[f64]) -> Option<Vec<f64>> {
        let p = self.inv_scale.len();
        if rhs.len() != p {
            return None;
        }
        let mut rhs_eq = Vec::with_capacity(p);
        for (&r_j, &s_j) in rhs.iter().zip(self.inv_scale.iter()) {
            let v = r_j * s_j;
            if !v.is_finite() {
                return None;
            }
            rhs_eq.push(v);
        }
        let sol_eq = self.chol.solve(col_ref_from_slice(&rhs_eq)).ok()?;
        let mut sol = Vec::with_capacity(p);
        for (j, &s_j) in self.inv_scale.iter().enumerate() {
            let v = sol_eq[j] * s_j;
            if !v.is_finite() {
                return None;
            }
            sol.push(v);
        }
        Some(sol)
    }

    /// Reconstruct the symmetric inverse $G^{-1} = S \tilde{G}^{-1} S$.
    pub(crate) fn inverse(&self) -> Option<Mat<f64>> {
        let p = self.inv_scale.len();
        let mut inv = Mat::<f64>::zeros(p, p);
        for i in 0..p {
            let si = self.inv_scale[i];
            let diag = self.g_eq_inv[(i, i)] * si * si;
            if !diag.is_finite() {
                return None;
            }
            inv[(i, i)] = diag;
            for j in (i + 1)..p {
                let val =
                    0.5 * (self.g_eq_inv[(i, j)] + self.g_eq_inv[(j, i)]) * si * self.inv_scale[j];
                if !val.is_finite() {
                    return None;
                }
                inv[(i, j)] = val;
                inv[(j, i)] = val;
            }
        }
        Some(inv)
    }

    /// Compute lower-triangular inverse Cholesky factor $L^{-1} = \tilde{L}^{-1} S$
    /// satisfying $(L^{-1})^\top L^{-1} = G^{-1}$.
    pub(crate) fn lower_inverse(&self) -> Option<Mat<f64>> {
        let p = self.inv_scale.len();
        let eye = Mat::<f64>::identity(p, p);
        let mut l_inv = self.chol.solve_lower_mat(eye.as_ref()).ok()?;
        for (j, &sj) in self.inv_scale.iter().enumerate() {
            for i in j..p {
                let v = l_inv[(i, j)] * sj;
                if !v.is_finite() {
                    return None;
                }
                l_inv[(i, j)] = v;
            }
        }
        Some(l_inv)
    }
}

/// Compute the leverage diagonal $h_i = \|L^{-1} a_i\|_2^2$ directly from lower-triangular
/// $L^{-1}$ in cache-blocked $\frac{1}{2} n p^2$ flops with zero $n \times p$ temporary allocation.
pub(crate) fn compute_hat_diag_from_lower_inv(
    a: MatRef<'_, f64>,
    l_inv: MatRef<'_, f64>,
) -> Vec<f64> {
    const BLOCK: usize = 256;
    let n = a.nrows();
    let p = a.ncols();
    let mut hat_diag = vec![0.0_f64; n];
    if n == 0 || p == 0 {
        return hat_diag;
    }

    let mut z_block = [0.0_f64; BLOCK];
    let mut row0 = 0usize;
    while row0 < n {
        let len = (n - row0).min(BLOCK);
        let z_slice = &mut z_block[..len];
        let h_slice = &mut hat_diag[row0..(row0 + len)];
        for k in 0..p {
            let m_k0 = l_inv[(k, 0)];
            for (bi, z_slot) in z_slice.iter_mut().enumerate() {
                *z_slot = m_k0 * a[(row0 + bi, 0)];
            }
            for j in 1..=k {
                let m_kj = l_inv[(k, j)];
                if m_kj != 0.0 {
                    for (bi, z_slot) in z_slice.iter_mut().enumerate() {
                        *z_slot += m_kj * a[(row0 + bi, j)];
                    }
                }
            }
            for (h_slot, &zv) in h_slice.iter_mut().zip(z_slice.iter()) {
                *h_slot += zv * zv;
            }
        }
        row0 += len;
    }
    hat_diag
}

type CholLsSolution = (Vec<f64>, Mat<f64>, Option<Vec<f64>>);

/// Attempt tall-skinny well-conditioned least-squares solve via equilibrated Cholesky
/// with one step of normal-equation iterative refinement.
///
/// Only activates when $p \ge 2$ and $n \ge 4 p$; returns `None` on any condition or
/// numerical guard failure so callers seamlessly fall back to [`ColPivQrSolver`].
fn try_equilibrated_cholesky_ls(
    a: MatRef<'_, f64>,
    b: &[f64],
    compute_hat: bool,
) -> Option<CholLsSolution> {
    let n = a.nrows();
    let p = a.ncols();
    if p < 2 || n < 4 * p {
        return None;
    }

    let gram = gram_xtx(a);
    let eq_chol = EquilibratedChol::try_factor(gram.as_ref())?;
    let atb = mat_t_vec_mul(a, b);
    let mut coefficients = eq_chol.solve(&atb)?;

    // One step of fixed-precision iterative refinement removes residual-amplified
    // normal-equation rounding error even in low-R^2 regimes.
    let fitted_0 = mat_vec_mul(a, &coefficients);
    let resid_0: Vec<f64> = b
        .iter()
        .zip(fitted_0.iter())
        .map(|(&bi, &fi)| bi - fi)
        .collect();
    let atr = mat_t_vec_mul(a, &resid_0);
    if let Some(delta) = eq_chol.solve(&atr) {
        let mut refined = Vec::with_capacity(p);
        let mut all_finite = true;
        for (&c, &d) in coefficients.iter().zip(delta.iter()) {
            let v = c + d;
            if !v.is_finite() {
                all_finite = false;
                break;
            }
            refined.push(v);
        }
        if all_finite {
            coefficients = refined;
        }
    }

    let xtx_pinv = eq_chol.inverse()?;
    let hat_diag = if compute_hat {
        let l_inv = eq_chol.lower_inverse()?;
        Some(compute_hat_diag_from_lower_inv(a, l_inv.as_ref()))
    } else {
        None
    };

    Some((coefficients, xtx_pinv, hat_diag))
}

/// Core diagnostic assembly for OLS / WLS / GLS after solving the whitened linear system.
struct LinearFitComponents<'a> {
    x_orig: MatRef<'a, f64>,
    y_orig: &'a [f64],
    x_eff: MatRef<'a, f64>,
    y_eff: &'a [f64],
    is_unweighted: bool,
    col_names: Vec<String>,
    weights: Option<Vec<f64>>,
    log_lik_adjust: f64,
    encoding: Option<FormulaEncoding>,
}

fn assemble_linear_fit(comp: LinearFitComponents<'_>) -> SoResult<LinearFit> {
    let n = comp.x_orig.nrows();
    let p = comp.x_orig.ncols();

    let (rank, coefficients, xtx_pinv, hat_diag) = if let Some((coeffs, xtx_inv, Some(hat))) =
        try_equilibrated_cholesky_ls(comp.x_eff, comp.y_eff, true)
    {
        (p, coeffs, xtx_inv, hat)
    } else {
        let qr = ColPivQrSolver::factor(comp.x_eff, None)?;
        let rank = qr.rank();
        if rank == 0 {
            return Err(SoError::SingularMatrix(
                "design matrix has numerical rank 0".to_owned(),
            ));
        }
        if n <= rank {
            return Err(SoError::InsufficientObservations {
                context: "linear regression residual degrees of freedom".to_owned(),
                required: rank + 1,
                actual: n,
            });
        }

        let coefficients = col_to_vec(qr.solve_ls(col_ref_from_slice(comp.y_eff))?.as_ref());
        let xtx_pinv = qr.xtx_pinv()?;
        let hat_diag = qr.hat_diag();
        (rank, coefficients, xtx_pinv, hat_diag)
    };

    let fitted = mat_vec_mul(comp.x_orig, &coefficients);
    let residuals: Vec<f64> = comp
        .y_orig
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();

    let resid_eff_storage = if comp.is_unweighted {
        None
    } else {
        let fitted_eff = mat_vec_mul(comp.x_eff, &coefficients);
        Some(
            comp.y_eff
                .iter()
                .zip(fitted_eff.iter())
                .map(|(&yi, &fi)| yi - fi)
                .collect::<Vec<f64>>(),
        )
    };
    let resid_eff: &[f64] = resid_eff_storage.as_deref().unwrap_or(&residuals);
    let rss: f64 = resid_eff.iter().map(|&r| r * r).sum();

    let has_intercept = has_constant_column(comp.x_orig);
    let nf = n as f64;
    let rf = rank as f64;
    let df_resid = nf - rf;
    let df_model = if has_intercept {
        (rf - 1.0).max(0.0)
    } else {
        rf
    };

    let tss: f64 = if has_intercept {
        if let Some(w) = &comp.weights {
            let w_sum: f64 = w.iter().sum();
            let y_bar: f64 = w
                .iter()
                .zip(comp.y_orig.iter())
                .map(|(&wi, &yi)| wi * yi)
                .sum::<f64>()
                / w_sum;
            w.iter()
                .zip(comp.y_orig.iter())
                .map(|(&wi, &yi)| wi * (yi - y_bar).powi(2))
                .sum()
        } else {
            let y_bar = comp.y_eff.iter().sum::<f64>() / nf;
            comp.y_eff.iter().map(|&yi| (yi - y_bar).powi(2)).sum()
        }
    } else {
        comp.y_eff.iter().map(|&yi| yi * yi).sum()
    };

    let ess = (tss - rss).max(0.0_f64);
    let r_squared = if tss > 0.0 {
        (1.0 - rss / tss).clamp(0.0, 1.0)
    } else if rss == 0.0 {
        1.0
    } else {
        0.0
    };
    let adj_r_squared = if has_intercept {
        if df_resid > 0.0 && n > 1 {
            1.0 - (1.0 - r_squared) * ((nf - 1.0) / df_resid)
        } else {
            r_squared
        }
    } else if df_resid > 0.0 {
        1.0 - (1.0 - r_squared) * (nf / df_resid)
    } else {
        r_squared
    };

    let sigma2 = rss / df_resid;
    let sigma = sigma2.sqrt();

    let (f_statistic, f_p_value) = if df_model > 0.0 && sigma2 > 0.0 {
        let f_stat = (ess / df_model) / sigma2;
        let p_val = FisherF::new(df_model, df_resid)?.sf(f_stat).clamp(0.0, 1.0);
        (f_stat, p_val)
    } else if df_model > 0.0 && ess > 0.0 {
        (f64::INFINITY, 0.0)
    } else {
        (0.0, 1.0)
    };

    let mut vcov = Mat::from_fn(p, p, |i, j| sigma2 * xtx_pinv[(i, j)]);
    symmetrize(&mut vcov);
    let std_errors = std_errors_from_vcov(vcov.as_ref());
    let alpha = 0.05;
    let (t_values, p_values, conf_int) = t_inference(&coefficients, &std_errors, df_resid, alpha)?;

    // Influence diagnostics: Cook's distance, externally studentized residuals, DFFITS.
    let mut cooks_distance = Vec::with_capacity(n);
    let mut studentized_residuals = Vec::with_capacity(n);
    let mut dffits = Vec::with_capacity(n);

    for (&ei, &hi) in resid_eff.iter().zip(hat_diag.iter()) {
        let om_h = 1.0 - hi;
        if om_h <= 1e-12 || sigma2 <= 0.0 {
            cooks_distance.push(0.0);
            studentized_residuals.push(0.0);
            dffits.push(0.0);
            continue;
        }
        let cook = (ei * ei / (rf * sigma2)) * (hi / (om_h * om_h));
        cooks_distance.push(cook);

        let stud = if df_resid > 1.0 {
            let rss_del = (rss - ei * ei / om_h).max(0.0);
            let s_del = (rss_del / (df_resid - 1.0)).sqrt();
            if s_del > 0.0 {
                ei / (s_del * om_h.sqrt())
            } else {
                0.0
            }
        } else {
            ei / (sigma * om_h.sqrt())
        };
        studentized_residuals.push(stud);
        dffits.push(stud * (hi / om_h).sqrt());
    }

    let xtx_inv_opt = (comp.is_unweighted && rank == p).then_some(xtx_pinv.as_ref());
    let vif = compute_vif(comp.x_orig, xtx_inv_opt, has_intercept);

    let rss_per_n = (rss / nf).max(1e-300);
    let log_likelihood =
        -nf * HALF_LN_2PI - 0.5 * nf * (1.0 + rss_per_n.ln()) + comp.log_lik_adjust;
    let aic = -2.0 * log_likelihood + 2.0 * rf;
    let bic = -2.0 * log_likelihood + nf.ln() * rf;

    let whitened_scores = if !comp.is_unweighted && comp.weights.is_none() {
        Some(Mat::from_fn(n, p, |i, j| comp.x_eff[(i, j)] * resid_eff[i]))
    } else {
        None
    };

    Ok(LinearFit {
        coefficients,
        vcov,
        vcov_kind: VcovKind::Homoskedastic,
        std_errors,
        t_values,
        p_values,
        conf_int,
        fitted,
        residuals,
        hat_diag,
        cooks_distance,
        dffits,
        studentized_residuals,
        vif,
        rss,
        tss,
        ess,
        r_squared,
        adj_r_squared,
        f_statistic,
        f_p_value,
        log_likelihood,
        aic,
        bic,
        sigma,
        df_model,
        df_resid,
        rank,
        n_obs: n,
        col_names: comp.col_names,
        encoding: comp.encoding,
        xtx_pinv,
        weights: comp.weights,
        whitened_scores,
        alpha,
    })
}

/// Ordinary Least Squares (OLS) estimator backed by column-pivoted QR (`ColPivQrSolver`).
#[derive(Debug, Clone, Copy, Default)]
pub struct OlsModel;

impl OlsModel {
    /// Fit OLS on design matrix `x` ($n \times p$) and response vector `y` (length $n$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, non-finite inputs, zero-rank design, or
    /// insufficient observations ($n \le \operatorname{rank}(X)$).
    pub fn fit(x: MatRef<'_, f64>, y: &[f64], col_names: Option<&[String]>) -> SoResult<LinearFit> {
        let (_, p) = validate_xy("OlsModel::fit", x, y)?;
        let names = resolve_col_names(p, col_names)?;
        assemble_linear_fit(LinearFitComponents {
            x_orig: x,
            y_orig: y,
            x_eff: x,
            y_eff: y,
            is_unweighted: true,
            col_names: names,
            weights: None,
            log_lik_adjust: 0.0,
            encoding: None,
        })
    }

    /// Parse a Wilkinson–Rogers `formula`, materialize it against `table`, and fit OLS.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on formula syntax/materialization errors, missing LHS response, or
    /// regression estimation errors.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        missing: MissingPolicy,
    ) -> SoResult<LinearFit> {
        let parsed = Formula::parse(formula)?;
        let dm = parsed.materialize(table, missing)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError(
                "OlsModel::fit_formula requires a two-sided formula with a response variable"
                    .to_owned(),
            )
        })?;
        let y = col_to_vec(y_col.as_ref());
        assemble_linear_fit(LinearFitComponents {
            x_orig: dm.x.as_ref(),
            y_orig: &y,
            x_eff: dm.x.as_ref(),
            y_eff: &y,
            is_unweighted: true,
            col_names: dm.col_names,
            weights: None,
            log_lik_adjust: 0.0,
            encoding: Some(dm.encoding),
        })
    }
}

/// Weighted Least Squares (WLS) estimator solving $\min_\beta \sum_i w_i (y_i - x_i^\top \beta)^2$
/// via column-pivoted QR on $(\sqrt{W} X, \sqrt{W} y)$.
#[derive(Debug, Clone, Copy, Default)]
pub struct WlsModel;

impl WlsModel {
    /// Fit WLS with non-negative precision weights `weights` (length $n$, positive sum).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs are invalid, any weight is negative, or weights sum to zero.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: &[f64],
        col_names: Option<&[String]>,
    ) -> SoResult<LinearFit> {
        let (n, p) = validate_xy("WlsModel::fit", x, y)?;
        if weights.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "WlsModel::fit weights".to_owned(),
                expected: n,
                actual: weights.len(),
            });
        }
        validate_finite_slice("weights", weights)?;

        let mut sqrt_w = Vec::with_capacity(n);
        let mut w_sum = 0.0_f64;
        let mut log_w_sum = 0.0_f64;
        for (i, &wi) in weights.iter().enumerate() {
            if wi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "WlsModel::fit: weight at index {i} is negative ({wi})"
                )));
            }
            w_sum += wi;
            if wi > 0.0 {
                log_w_sum += wi.ln();
            }
            sqrt_w.push(wi.sqrt());
        }
        if w_sum <= 0.0 || !w_sum.is_finite() {
            return Err(SoError::InvalidInput(
                "WlsModel::fit: weights must have a strictly positive finite sum".to_owned(),
            ));
        }

        let x_w = Mat::from_fn(n, p, |i, j| sqrt_w[i] * x[(i, j)]);
        let y_w: Vec<f64> = y
            .iter()
            .zip(sqrt_w.iter())
            .map(|(&yi, &sw)| sw * yi)
            .collect();
        let names = resolve_col_names(p, col_names)?;

        assemble_linear_fit(LinearFitComponents {
            x_orig: x,
            y_orig: y,
            x_eff: x_w.as_ref(),
            y_eff: &y_w,
            is_unweighted: false,
            col_names: names,
            weights: Some(weights.to_vec()),
            log_lik_adjust: 0.5 * log_w_sum,
            encoding: None,
        })
    }
}

/// Generalized Least Squares (GLS) estimator with known SPD error covariance $\Sigma = L L^\top$
/// via exact Cholesky whitening $(L^{-1} X, L^{-1} y)$ followed by column-pivoted QR.
#[derive(Debug, Clone, Copy, Default)]
pub struct GlsModel;

impl GlsModel {
    /// Fit GLS given SPD error covariance matrix `sigma_cov` ($n \times n$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `sigma_cov` is not $n \times n$ SPD or inputs are invalid.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        sigma_cov: MatRef<'_, f64>,
        col_names: Option<&[String]>,
    ) -> SoResult<LinearFit> {
        let (n, p) = validate_xy("GlsModel::fit", x, y)?;
        if sigma_cov.nrows() != n || sigma_cov.ncols() != n {
            return Err(SoError::DimensionMismatch {
                context: "GlsModel::fit sigma_cov".to_owned(),
                expected: n,
                actual: if sigma_cov.nrows() != n {
                    sigma_cov.nrows()
                } else {
                    sigma_cov.ncols()
                },
            });
        }
        let chol = CholeskySolver::factor(sigma_cov)?;
        let x_white = chol.solve_lower_mat(x)?;
        let y_white = col_to_vec(chol.solve_lower(col_ref_from_slice(y))?.as_ref());
        let names = resolve_col_names(p, col_names)?;

        assemble_linear_fit(LinearFitComponents {
            x_orig: x,
            y_orig: y,
            x_eff: x_white.as_ref(),
            y_eff: &y_white,
            is_unweighted: false,
            col_names: names,
            weights: None,
            log_lik_adjust: -0.5 * chol.log_det(),
            encoding: None,
        })
    }
}

/// Fitted GLSAR (iterated Prais–Winsten / Cochrane–Orcutt AR($p$) GLS) result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlsarFit {
    /// Underlying GLS linear regression fit evaluated at the terminal $\hat{\rho}$.
    pub fit: LinearFit,
    /// Estimated autoregressive error coefficients $\hat{\rho} = (\hat{\rho}_1, \dots, \hat{\rho}_p)$.
    pub rho: Vec<f64>,
    /// Number of feasible-GLS iterations completed.
    pub iterations: usize,
    /// Whether $\|\hat{\rho}^{(t)} - \hat{\rho}^{(t-1)}\|_\infty \le \text{tol}$ was achieved.
    pub converged: bool,
}

/// Generalized Least Squares with AR($p$) errors via iterated Prais–Winsten ($p = 1$) or
/// Cochrane–Orcutt ($p \ge 2$).
#[derive(Debug, Clone, Copy, Default)]
pub struct GlsarModel;

impl GlsarModel {
    /// Fit GLS with AR(`rho_order`) disturbances iteratively.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `rho_order == 0`, `max_iter == 0`, `tol <= 0`, or sample size is
    /// insufficient.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        rho_order: usize,
        max_iter: usize,
        tol: f64,
    ) -> SoResult<GlsarFit> {
        let (n, p) = validate_xy("GlsarModel::fit", x, y)?;
        if rho_order == 0 {
            return Err(SoError::InvalidInput(
                "GlsarModel::fit requires rho_order >= 1".to_owned(),
            ));
        }
        if max_iter == 0 {
            return Err(SoError::InvalidInput(
                "GlsarModel::fit requires max_iter >= 1".to_owned(),
            ));
        }
        validate_positive("tol", tol)?;
        let min_obs = p + rho_order + 2;
        if n < min_obs {
            return Err(SoError::InsufficientObservations {
                context: "GlsarModel::fit".to_owned(),
                required: min_obs,
                actual: n,
            });
        }

        let initial = OlsModel::fit(x, y, None)?;
        let mut resid = initial.residuals;
        let mut rho = vec![0.0_f64; rho_order];
        let mut converged = false;
        let mut iterations = 0usize;
        let names = resolve_col_names(p, None)?;

        let mut last_fit = None;
        for iter in 0..max_iter {
            iterations = iter + 1;

            // Estimate AR(rho_order) on current residuals via ColPivQR.
            let m = n - rho_order;
            let lag_x = Mat::from_fn(m, rho_order, |t, k| resid[t + rho_order - 1 - k]);
            let lag_y = &resid[rho_order..];
            let ar_qr = ColPivQrSolver::factor(lag_x.as_ref(), None)?;
            let mut rho_new = col_to_vec(ar_qr.solve_ls(col_ref_from_slice(lag_y))?.as_ref());
            if rho_order == 1 {
                rho_new[0] = rho_new[0].clamp(-0.999, 0.999);
            }

            let diff = rho_new
                .iter()
                .zip(rho.iter())
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
            rho = rho_new;

            // Apply Prais-Winsten (order 1, exact full sample) or Cochrane-Orcutt (order >= 2).
            let (fit_now, new_resid) = if rho_order == 1 {
                let r1 = rho[0];
                let scale0 = (1.0 - r1 * r1).sqrt();
                let x_star = Mat::from_fn(n, p, |t, j| {
                    if t == 0 {
                        scale0 * x[(0, j)]
                    } else {
                        x[(t, j)] - r1 * x[(t - 1, j)]
                    }
                });
                let mut y_star = Vec::with_capacity(n);
                y_star.push(scale0 * y[0]);
                for t in 1..n {
                    y_star.push(y[t] - r1 * y[t - 1]);
                }
                let fit = assemble_linear_fit(LinearFitComponents {
                    x_orig: x,
                    y_orig: y,
                    x_eff: x_star.as_ref(),
                    y_eff: &y_star,
                    is_unweighted: false,
                    col_names: names.clone(),
                    weights: None,
                    log_lik_adjust: 0.5 * (1.0 - r1 * r1).ln(),
                    encoding: None,
                })?;
                let res = fit.residuals.clone();
                (fit, res)
            } else {
                let x_sub = Mat::from_fn(m, p, |t, j| x[(t + rho_order, j)]);
                let y_sub = &y[rho_order..];
                let x_star = Mat::from_fn(m, p, |t, j| {
                    let idx = t + rho_order;
                    let mut val = x[(idx, j)];
                    for (k, &rk) in rho.iter().enumerate() {
                        val -= rk * x[(idx - 1 - k, j)];
                    }
                    val
                });
                let mut y_star = Vec::with_capacity(m);
                for t in 0..m {
                    let idx = t + rho_order;
                    let mut val = y[idx];
                    for (k, &rk) in rho.iter().enumerate() {
                        val -= rk * y[idx - 1 - k];
                    }
                    y_star.push(val);
                }
                let fit = assemble_linear_fit(LinearFitComponents {
                    x_orig: x_sub.as_ref(),
                    y_orig: y_sub,
                    x_eff: x_star.as_ref(),
                    y_eff: &y_star,
                    is_unweighted: false,
                    col_names: names.clone(),
                    weights: None,
                    log_lik_adjust: 0.0,
                    encoding: None,
                })?;
                let full_fitted = mat_vec_mul(x, &fit.coefficients);
                let res: Vec<f64> = y
                    .iter()
                    .zip(full_fitted.iter())
                    .map(|(&yi, &fi)| yi - fi)
                    .collect();
                (fit, res)
            };

            resid = new_resid;
            last_fit = Some(fit_now);
            if diff <= tol {
                converged = true;
                break;
            }
        }

        let fit = last_fit.ok_or_else(|| {
            SoError::NumericalInstability("GlsarModel failed to produce a fit".to_owned())
        })?;
        Ok(GlsarFit {
            fit,
            rho,
            iterations,
            converged,
        })
    }
}

/// Fitted equality-constrained Restricted Least Squares ($\min \|y - X \beta\|_2^2$ s.t. $R \beta = q$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestrictedLsFit {
    /// Constrained parameter estimates $\hat{\beta}_R$.
    pub coefficients: Vec<f64>,
    /// Lagrange multipliers $\hat{\lambda}$ for the $m$ linear constraints.
    pub lagrange_multipliers: Vec<f64>,
    /// Asymptotic covariance matrix $\hat{\sigma}_R^2 (B - B R^\top (R B R^\top)^{-1} R B)$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Standard errors of $\hat{\beta}_R$.
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics.
    pub t_values: Vec<f64>,
    /// Two-sided p-values.
    pub p_values: Vec<f64>,
    /// 95% confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Restricted fitted values $X \hat{\beta}_R$.
    pub fitted: Vec<f64>,
    /// Restricted residuals $y - X \hat{\beta}_R$.
    pub residuals: Vec<f64>,
    /// Restricted residual sum of squares.
    pub rss: f64,
    /// Restricted residual standard error $\hat{\sigma}_R$.
    pub sigma: f64,
    /// Restricted residual degrees of freedom `n - rank + n_restrictions`.
    pub df_resid: f64,
    /// Exact $F$-test comparing the restricted fit against unrestricted OLS.
    pub restriction_test: HypothesisTest,
}

/// Equality-constrained Restricted Least Squares solver ($R \beta = q$).
#[derive(Debug, Clone, Copy, Default)]
pub struct RestrictedLsModel;

impl RestrictedLsModel {
    /// Fit OLS subject to exact linear equality constraints $R \beta = q$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs are invalid, $R$ has incompatible dimensions, or
    /// $R (X^\top X)^+ R^\top$ is singular.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        r_mat: MatRef<'_, f64>,
        q_vec: &[f64],
    ) -> SoResult<RestrictedLsFit> {
        let (n, p) = validate_xy("RestrictedLsModel::fit", x, y)?;
        let m = r_mat.nrows();
        if m == 0 {
            return Err(SoError::InvalidInput(
                "RestrictedLsModel::fit requires at least one constraint row".to_owned(),
            ));
        }
        if r_mat.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "RestrictedLsModel::fit R columns".to_owned(),
                expected: p,
                actual: r_mat.ncols(),
            });
        }
        if q_vec.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "RestrictedLsModel::fit q length".to_owned(),
                expected: m,
                actual: q_vec.len(),
            });
        }
        validate_finite_mat("r_mat", r_mat)?;
        validate_finite_slice("q_vec", q_vec)?;

        let (rank, beta_ols, bread) =
            if let Some((coeffs, xtx_inv, _)) = try_equilibrated_cholesky_ls(x, y, false) {
                (p, coeffs, xtx_inv)
            } else {
                let qr = ColPivQrSolver::factor(x, None)?;
                let rank = qr.rank();
                let df_check = (n as f64) - (rank as f64);
                if df_check <= 0.0 {
                    return Err(SoError::InsufficientObservations {
                        context: "RestrictedLsModel::fit unrestricted baseline".to_owned(),
                        required: rank + 1,
                        actual: n,
                    });
                }
                let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(y))?.as_ref());
                let bread = qr.xtx_pinv()?;
                (rank, beta, bread)
            };
        let df_unres = (n as f64) - (rank as f64);
        if df_unres <= 0.0 {
            return Err(SoError::InsufficientObservations {
                context: "RestrictedLsModel::fit unrestricted baseline".to_owned(),
                required: rank + 1,
                actual: n,
            });
        }

        // M = R B R^T (m x m SPD).
        let rb = mat_mul(r_mat, bread.as_ref());
        let mut m_mat = mat_mul_t(rb.as_ref(), r_mat);
        symmetrize(&mut m_mat);
        let chol_m = CholeskySolver::factor(m_mat.as_ref())?;

        let r_beta = mat_vec_mul(r_mat, &beta_ols);
        let gap: Vec<f64> = r_beta
            .iter()
            .zip(q_vec.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let lambda = col_to_vec(chol_m.solve(col_ref_from_slice(&gap))?.as_ref());

        // beta_R = beta_OLS - B R^T lambda = beta_OLS - (R B)^T lambda.
        let mut coefficients = beta_ols.clone();
        for (j, coef) in coefficients.iter_mut().enumerate() {
            let mut adj = 0.0_f64;
            for (k, &lk) in lambda.iter().enumerate() {
                adj += rb[(k, j)] * lk;
            }
            *coef -= adj;
        }

        let fitted_u = mat_vec_mul(x, &beta_ols);
        let rss_u: f64 = y
            .iter()
            .zip(fitted_u.iter())
            .map(|(&yi, &fi)| (yi - fi).powi(2))
            .sum();

        let fitted = mat_vec_mul(x, &coefficients);
        let residuals: Vec<f64> = y
            .iter()
            .zip(fitted.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();
        let rss: f64 = residuals.iter().map(|&r| r * r).sum();

        let df_resid = df_unres + (m as f64);
        let sigma2 = rss / df_resid;
        let sigma = sigma2.sqrt();

        // Exact restricted covariance: sigma2 * (B - (R B)^T M^{-1} (R B)).
        let m_inv_rb = chol_m.solve_mat(rb.as_ref())?;
        let mut vcov = Mat::<f64>::zeros(p, p);
        for i in 0..p {
            for j in i..p {
                let mut proj = 0.0_f64;
                for k in 0..m {
                    proj += rb[(k, i)] * m_inv_rb[(k, j)];
                }
                let val = sigma2 * (bread[(i, j)] - proj);
                vcov[(i, j)] = val;
                vcov[(j, i)] = val;
            }
        }

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (t_values, p_values, conf_int) =
            t_inference(&coefficients, &std_errors, df_resid, 0.05)?;

        let mf = m as f64;
        let f_stat = if rss_u > 0.0 {
            ((rss - rss_u).max(0.0) / mf) / (rss_u / df_unres)
        } else if rss > 1e-24 {
            f64::INFINITY
        } else {
            0.0
        };
        let f_p = FisherF::new(mf, df_unres)?.sf(f_stat).clamp(0.0, 1.0);
        let restriction_test = HypothesisTest {
            test_name: "Linear restriction F-test".to_owned(),
            statistic: f_stat,
            p_value: f_p,
            df: Some(mf),
            alternative: so_core::Alternative::Greater,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        };

        Ok(RestrictedLsFit {
            coefficients,
            lagrange_multipliers: lambda,
            vcov,
            std_errors,
            t_values,
            p_values,
            conf_int,
            fitted,
            residuals,
            rss,
            sigma,
            df_resid,
            restriction_test,
        })
    }
}

/// Rolling-window OLS estimation results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollingOlsResult {
    /// Rolling coefficient estimates of shape `(n - window + 1, p)`.
    #[serde(with = "serde_mat")]
    pub params: Mat<f64>,
    /// Rolling homoskedastic standard errors of shape `(n - window + 1, p)`.
    #[serde(with = "serde_mat")]
    pub std_errors: Mat<f64>,
    /// Rolling $R^2$ per window.
    pub r_squared: Vec<f64>,
    /// Rolling residual standard error $\hat{\sigma}$ per window.
    pub sigma: Vec<f64>,
    /// Rolling window length.
    pub window: usize,
}

/// Sliding-window Ordinary Least Squares estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct RollingOls;

impl RollingOls {
    /// Fit OLS across every contiguous window of length `window`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `window <= p`, `window > n`, or any window fit fails.
    pub fn fit(x: MatRef<'_, f64>, y: &[f64], window: usize) -> SoResult<RollingOlsResult> {
        let (n, p) = validate_xy("RollingOls::fit", x, y)?;
        if window <= p {
            return Err(SoError::InvalidInput(format!(
                "RollingOls::fit requires window > n_features ({p}), got {window}"
            )));
        }
        if window > n {
            return Err(SoError::InsufficientObservations {
                context: "RollingOls::fit".to_owned(),
                required: window,
                actual: n,
            });
        }

        let n_win = n - window + 1;
        let mut params = Mat::<f64>::zeros(n_win, p);
        let mut std_errors = Mat::<f64>::zeros(n_win, p);
        let mut r_squared = Vec::with_capacity(n_win);
        let mut sigma = Vec::with_capacity(n_win);

        for start in 0..n_win {
            let x_win = Mat::from_fn(window, p, |i, j| x[(start + i, j)]);
            let y_win = &y[start..start + window];
            let fit = OlsModel::fit(x_win.as_ref(), y_win, None)?;
            for j in 0..p {
                params[(start, j)] = fit.coefficients[j];
                std_errors[(start, j)] = fit.std_errors[j];
            }
            r_squared.push(fit.r_squared);
            sigma.push(fit.sigma);
        }

        Ok(RollingOlsResult {
            params,
            std_errors,
            r_squared,
            sigma,
            window,
        })
    }
}

/// Exact Recursive Least Squares (RLS) and Brown–Durbin–Evans (1975) CUSUM diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecursiveLsResult {
    /// Index $t_0 \ge p$ of the first recursive prediction step.
    pub start_index: usize,
    /// Recursive parameter estimates of shape `(n - start_index + 1, p)` (row 0 = initial fit).
    #[serde(with = "serde_mat")]
    pub params: Mat<f64>,
    /// Standardized recursive residuals $w_t = (y_t - x_t^\top \hat{\beta}_{t-1}) / \sqrt{1 + x_t^\top P_{t-1} x_t}$
    /// for $t = t_0, \dots, n - 1$.
    pub recursive_residuals: Vec<f64>,
    /// Brown–Durbin–Evans cumulative sum statistic $W_t = \hat{\sigma}_w^{-1} \sum_{j=t_0}^t w_j$.
    pub cusum: Vec<f64>,
    /// Upper 5% Brown–Durbin–Evans significance boundary $+0.948 \sqrt{T}(1 + 2 (t - t_0)/T)$.
    pub cusum_upper_5pct: Vec<f64>,
    /// Lower 5% Brown–Durbin–Evans significance boundary $-0.948 \sqrt{T}(1 + 2 (t - t_0)/T)$.
    pub cusum_lower_5pct: Vec<f64>,
    /// Cumulative sum of squares $S_t = \frac{\sum_{j=t_0}^t w_j^2}{\sum_{j=t_0}^{n-1} w_j^2}$.
    pub cusum_squares: Vec<f64>,
    /// Whether `cusum` ever breaches the 5% stability band.
    pub cusum_rejects_5pct: bool,
}

/// Exact Brown–Durbin–Evans (1975) Recursive Least Squares estimator with Sherman–Morrison updates.
#[derive(Debug, Clone, Copy, Default)]
pub struct RecursiveLs;

impl RecursiveLs {
    /// Run exact expanding-window Recursive Least Squares and CUSUM / CUSUM-SQ tests.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if $n \le p + 1$ or the initial prefix never reaches full column rank.
    pub fn fit(x: MatRef<'_, f64>, y: &[f64]) -> SoResult<RecursiveLsResult> {
        let (n, p) = validate_xy("RecursiveLs::fit", x, y)?;
        if n <= p + 1 {
            return Err(SoError::InsufficientObservations {
                context: "RecursiveLs::fit".to_owned(),
                required: p + 2,
                actual: n,
            });
        }

        // Find smallest prefix t0 >= p with full column rank p.
        let mut init_opt = None;
        for t0 in p..n {
            let x0 = Mat::from_fn(t0, p, |i, j| x[(i, j)]);
            let qr0 = ColPivQrSolver::factor(x0.as_ref(), None)?;
            if qr0.rank() == p {
                let beta0 = col_to_vec(qr0.solve_ls(col_ref_from_slice(&y[..t0]))?.as_ref());
                let p_mat = qr0.xtx_pinv()?;
                init_opt = Some((t0, beta0, p_mat));
                break;
            }
        }
        let (start_index, mut beta, mut p_mat) = init_opt.ok_or_else(|| {
            SoError::SingularMatrix(
                "RecursiveLs::fit: no prefix of design matrix achieved full column rank".to_owned(),
            )
        })?;

        let n_steps = n - start_index;
        let mut params = Mat::<f64>::zeros(n_steps + 1, p);
        for (j, &bj) in beta.iter().enumerate() {
            params[(0, j)] = bj;
        }

        let mut recursive_residuals = Vec::with_capacity(n_steps);
        let mut xt = vec![0.0_f64; p];

        for step in 0..n_steps {
            let t = start_index + step;
            for (j, slot) in xt.iter_mut().enumerate() {
                *slot = x[(t, j)];
            }
            let pred: f64 = xt.iter().zip(beta.iter()).map(|(&a, &b)| a * b).sum();
            let v_t = y[t] - pred;
            let px = mat_vec_mul(p_mat.as_ref(), &xt);
            let f_t = 1.0 + xt.iter().zip(px.iter()).map(|(&a, &b)| a * b).sum::<f64>();
            if !f_t.is_finite() || f_t <= 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "RecursiveLs::fit encountered non-positive forecast variance factor {f_t} at step {t}"
                )));
            }
            let w_t = v_t / f_t.sqrt();
            recursive_residuals.push(w_t);

            // Exact Sherman-Morrison-Woodbury rank-1 covariance & coefficient update.
            let inv_f = 1.0 / f_t;
            for (j, bj) in beta.iter_mut().enumerate() {
                *bj += px[j] * inv_f * v_t;
                params[(step + 1, j)] = *bj;
            }
            for i in 0..p {
                let pxi_inv = px[i] * inv_f;
                for j in i..p {
                    let updated = p_mat[(i, j)] - pxi_inv * px[j];
                    p_mat[(i, j)] = updated;
                    p_mat[(j, i)] = updated;
                }
            }
        }

        let rss_w: f64 = recursive_residuals.iter().map(|&w| w * w).sum();
        let sigma_w = (rss_w / (n_steps as f64)).sqrt();
        let sqrt_t = (n_steps as f64).sqrt();

        let mut cusum = Vec::with_capacity(n_steps);
        let mut cusum_upper_5pct = Vec::with_capacity(n_steps);
        let mut cusum_lower_5pct = Vec::with_capacity(n_steps);
        let mut cusum_squares = Vec::with_capacity(n_steps);
        let mut acc_w = 0.0_f64;
        let mut acc_w2 = 0.0_f64;
        let mut cusum_rejects_5pct = false;

        for (idx, &wt) in recursive_residuals.iter().enumerate() {
            acc_w += wt;
            acc_w2 += wt * wt;
            let c = if sigma_w > 0.0 { acc_w / sigma_w } else { 0.0 };
            let bound = 0.948 * sqrt_t * (1.0 + 2.0 * ((idx + 1) as f64) / (n_steps as f64));
            if c.abs() > bound {
                cusum_rejects_5pct = true;
            }
            cusum.push(c);
            cusum_upper_5pct.push(bound);
            cusum_lower_5pct.push(-bound);
            cusum_squares.push(if rss_w > 0.0 { acc_w2 / rss_w } else { 0.0 });
        }

        Ok(RecursiveLsResult {
            start_index,
            params,
            recursive_residuals,
            cusum,
            cusum_upper_5pct,
            cusum_lower_5pct,
            cusum_squares,
            cusum_rejects_5pct,
        })
    }
}
