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
    ColumnView, ConfInt, HypothesisTest, MissingPolicy, SoError, SoResult, SummaryTable, TableView,
    VcovKind, validate_finite_slice, validate_positive,
};
use so_dist::{ContinuousDist, FisherF, StudentT};
use so_formula::{Factor, Formula, FormulaEncoding};
use so_infer::{Estimate, Rows};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, SvdSolver, accurate_mean_and_residuals,
    col_ref_from_slice, col_to_vec, dd_add_with_err, gram_xtx, l2_norm, mean_estimate_parts,
    two_sum, validate_finite_mat,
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
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct OlsSolverCounts {
    pub(crate) scalar_solves: usize,
    pub(crate) stage_fits: usize,
    pub(crate) full_fits: usize,
    pub(crate) cholesky_attempts: usize,
    pub(crate) qr_fallbacks: usize,
}

#[cfg(test)]
std::thread_local! {
    static OLS_SOLVER_COUNTS: std::cell::Cell<OlsSolverCounts> =
        const { std::cell::Cell::new(OlsSolverCounts {
            scalar_solves: 0,
            stage_fits: 0,
            full_fits: 0,
            cholesky_attempts: 0,
            qr_fallbacks: 0,
        }) };
}

#[cfg(test)]
pub(crate) fn reset_ols_solver_counts() {
    OLS_SOLVER_COUNTS.with(|c| c.set(OlsSolverCounts::default()));
}

#[cfg(test)]
pub(crate) fn ols_solver_counts() -> OlsSolverCounts {
    OLS_SOLVER_COUNTS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn bump_solver_count(f: impl FnOnce(&mut OlsSolverCounts)) {
    OLS_SOLVER_COUNTS.with(|cell| {
        let mut counts = cell.get();
        f(&mut counts);
        cell.set(counts);
    });
}

pub(crate) fn try_equilibrated_cholesky_ls(
    a: MatRef<'_, f64>,
    b: &[f64],
    compute_hat: bool,
) -> Option<CholLsSolution> {
    #[cfg(test)]
    bump_solver_count(|c| c.cholesky_attempts += 1);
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

/// Return the index of the first exact all-ones column (`x[(i, j)] == 1.0` for all rows),
/// or `None` when no exact unit intercept column exists.
pub(crate) fn exact_unit_intercept_column(x: MatRef<'_, f64>) -> Option<usize> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 {
        return None;
    }
    (0..p).find(|&j| (0..n).all(|i| x[(i, j)] == 1.0))
}

/// Select an error-free common response shift `a = y[0]` when subtracting `a` loses zero
/// low-order bits on every observation (`two_sum(y_i, -a).1 == 0.0`) and strictly reduces
/// the maximum response magnitude.
///
/// Mixed-sign or widely separated inputs where subtracting `y[0]` would round away low bits
/// return `None` so no information is discarded.
pub(crate) fn select_exact_response_shift(y: &[f64]) -> Option<(f64, Vec<f64>)> {
    let &shift = y.first()?;
    if !shift.is_finite() || shift == 0.0 {
        return None;
    }
    let mut max_orig = 0.0_f64;
    let mut max_shifted = 0.0_f64;
    let mut shifted = Vec::with_capacity(y.len());
    for &yi in y {
        max_orig = max_orig.max(yi.abs());
        let (hi, lo) = two_sum(yi, -shift);
        if !hi.is_finite() || lo != 0.0 {
            return None;
        }
        max_shifted = max_shifted.max(hi.abs());
        shifted.push(hi);
    }
    if max_shifted < max_orig {
        Some((shift, shifted))
    } else {
        None
    }
}

fn assemble_linear_fit(comp: LinearFitComponents<'_>) -> SoResult<LinearFit> {
    #[cfg(test)]
    bump_solver_count(|c| c.full_fits += 1);
    let n = comp.x_orig.nrows();
    let p = comp.x_orig.ncols();
    let intercept_col = comp
        .is_unweighted
        .then(|| exact_unit_intercept_column(comp.x_orig))
        .flatten();

    // Unweighted intercept-only OLS (`X = [1, ..., 1]^T`): reuse exact TwoSum mean & residuals
    // so constant vectors (e.g. `[1, 1, 1]`) never emit spurious ~1e-16 QR residuals.
    let (rank, coefficients, xtx_pinv, hat_diag, fitted, residuals, shift_y_for_tss) =
        if comp.is_unweighted && p == 1 && intercept_col == Some(0) {
            if n <= 1 {
                return Err(SoError::InsufficientObservations {
                    context: "linear regression residual degrees of freedom".to_owned(),
                    required: 2,
                    actual: n,
                });
            }
            let parts = accurate_mean_and_residuals(comp.y_orig)?;
            let mu = parts.mean;
            let residuals = parts.residuals;
            let inv_n = 1.0 / (n as f64);
            let xtx_pinv = Mat::from_fn(1, 1, |_, _| inv_n);
            let hat_diag = vec![inv_n; n];
            let fitted = vec![mu; n];
            (
                1usize,
                vec![mu],
                xtx_pinv,
                hat_diag,
                fitted,
                residuals,
                None,
            )
        } else {
            let exact_shift = intercept_col
                .and_then(|j0| select_exact_response_shift(comp.y_orig).map(|(s, ys)| (j0, s, ys)));
            let y_solve_candidate = exact_shift
                .as_ref()
                .map_or(comp.y_eff, |(_, _, ys)| ys.as_slice());

            let (rank, mut coefficients, xtx_pinv, hat_diag, shift_applied) =
                if let Some((coeffs, xtx_inv, Some(hat))) =
                    try_equilibrated_cholesky_ls(comp.x_eff, y_solve_candidate, true)
                {
                    (p, coeffs, xtx_inv, hat, exact_shift.is_some())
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

                    // Only apply the exact response shift to full-column-rank OLS designs.
                    let use_shift = exact_shift.is_some() && rank == p;
                    let rhs = if use_shift {
                        y_solve_candidate
                    } else {
                        comp.y_eff
                    };
                    let coefficients = col_to_vec(qr.solve_ls(col_ref_from_slice(rhs))?.as_ref());
                    let xtx_pinv = qr.xtx_pinv()?;
                    let hat_diag = qr.hat_diag();
                    (rank, coefficients, xtx_pinv, hat_diag, use_shift)
                };

            let (fitted, residuals, shift_y_for_tss) =
                if shift_applied && let Some((j0, shift, y_shifted)) = exact_shift {
                    let fitted_shifted = mat_vec_mul(comp.x_orig, &coefficients);
                    let residuals: Vec<f64> = y_shifted
                        .iter()
                        .zip(fitted_shifted.iter())
                        .map(|(&yi, &fi)| yi - fi)
                        .collect();
                    coefficients[j0] += shift;
                    let fitted: Vec<f64> = fitted_shifted.iter().map(|&fi| fi + shift).collect();
                    (fitted, residuals, Some(y_shifted))
                } else {
                    let fitted = mat_vec_mul(comp.x_orig, &coefficients);
                    let residuals: Vec<f64> = comp
                        .y_orig
                        .iter()
                        .zip(fitted.iter())
                        .map(|(&yi, &fi)| yi - fi)
                        .collect();
                    (fitted, residuals, None)
                };

            (
                rank,
                coefficients,
                xtx_pinv,
                hat_diag,
                fitted,
                residuals,
                shift_y_for_tss,
            )
        };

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
        } else if comp.is_unweighted && p == 1 && intercept_col == Some(0) {
            rss
        } else {
            let y_tss = shift_y_for_tss.as_deref().unwrap_or(comp.y_eff);
            let y_bar = y_tss.iter().sum::<f64>() / nf;
            y_tss.iter().map(|&yi| (yi - y_bar).powi(2)).sum()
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

    /// Estimate a single full-column-rank OLS coefficient and its root-aligned signed
    /// unit contributions $c_i = e_j^\top (X^\top X)^{-1} x_i e_i$ as an [`Estimate`].
    ///
    /// Uses a single factorization (condition-guarded equilibrated Cholesky with automatic
    /// [`ColPivQrSolver`] fallback), requires full column rank ($r = p$) and $m > p$,
    /// and checks target-specific leave-one-cluster-out estimability when `rows` carries
    /// cluster labels (deferring any CR0 restriction until CR0 inference is requested so
    /// point estimates and HC0 remain valid).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.nrows() != rows.len()` or
    /// `y.len() != x.nrows()`, [`SoError::InvalidInput`] if `column_index >= x.ncols()`,
    /// [`SoError::InsufficientObservations`] if `x.nrows() <= x.ncols()`,
    /// [`SoError::SingularMatrix`] if `x` is rank-deficient, [`SoError::NonFiniteInput`]
    /// on non-finite entries, or [`SoError::NumericalInstability`] on overflow, nonzero
    /// contribution underflow, or unrepresentable intercept point precision.
    ///
    /// Leave-one-cluster-out CR0 estimability failures (whether structural single-cluster
    /// dependence or numerical rank ambiguity) are deferred onto leaf provenance and reported
    /// only when CR0 inference or explanation is requested, keeping point values and HC0 intact.
    pub fn estimate(
        rows: &Rows,
        x: MatRef<'_, f64>,
        y: &[f64],
        column_index: usize,
    ) -> SoResult<Estimate> {
        let label = format!("ols[{column_index}]");
        solve_ols_estimate(rows, x, y, column_index, &label)
    }

    /// Materialize a raw-numeric Wilkinson–Rogers `formula` once against `table` under
    /// [`MissingPolicy::Raise`], compose `kept_rows` onto `rows`, and return the selected
    /// `term` coefficient as an [`Estimate`].
    ///
    /// The first slice supports only two-sided raw numeric predictor formulas with optional
    /// intercept (no absorbed fixed effects, IV blocks, random effects, offsets, `.` wildcards,
    /// interactions, categorical predictors, or formula transforms). Callers carrying an
    /// explicit unit-ID column should validate row alignment with [`Rows::verify_table_ids`]
    /// before invoking this method.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `table.nrows() != rows.len()`,
    /// [`SoError::FormulaError`] on syntax errors or missing LHS response,
    /// [`SoError::UnsupportedOperation`] on formula features outside the first raw-numeric
    /// slice, [`SoError::InvalidInput`] if `term` does not uniquely match a design column,
    /// or propagates estimation errors from [`OlsModel::estimate`].
    pub fn estimate_formula(
        rows: &Rows,
        table: &TableView<'_>,
        formula: &str,
        term: &str,
    ) -> SoResult<Estimate> {
        if table.nrows() != rows.len() {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::estimate_formula table rows".to_owned(),
                expected: rows.len(),
                actual: table.nrows(),
            });
        }

        let parsed = Formula::parse(formula)?;
        validate_raw_numeric_ols_formula("OlsModel::estimate_formula", &parsed, table)?;

        let dm = parsed.materialize(table, MissingPolicy::Raise)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError(
                "OlsModel::estimate_formula requires a two-sided formula with a response variable"
                    .to_owned(),
            )
        })?;
        let kept_rows = rows.select_local_indices(&dm.kept_rows)?;

        let mut matched_idx = None;
        for (idx, col_name) in dm.col_names.iter().enumerate() {
            if col_name == term {
                if matched_idx.is_some() {
                    return Err(SoError::InvalidInput(format!(
                        "OlsModel::estimate_formula: term `{term}` matched multiple design columns"
                    )));
                }
                matched_idx = Some(idx);
            }
        }
        let Some(column_index) = matched_idx else {
            return Err(SoError::InvalidInput(format!(
                "OlsModel::estimate_formula: term `{term}` not found in design columns {:?}",
                dm.col_names
            )));
        };

        let y = col_to_vec(y_col.as_ref());
        let label = format!("ols[{term}]");
        solve_ols_estimate(&kept_rows, dm.x.as_ref(), &y, column_index, &label)
    }
}

/// Validate that `parsed` stays strictly within the first-slice raw-numeric OLS subset
/// (two-sided variable LHS, optional intercept, and single raw numeric column RHS terms).
pub(crate) fn validate_raw_numeric_ols_formula(
    caller: &str,
    parsed: &Formula,
    table: &TableView<'_>,
) -> SoResult<()> {
    match &parsed.lhs {
        None => {
            return Err(SoError::FormulaError(format!(
                "{caller} requires a two-sided formula with a response variable"
            )));
        }
        Some(Factor::Var(lhs_name)) => {
            if matches!(table.column(lhs_name), Ok(ColumnView::Categorical { .. })) {
                return Err(SoError::UnsupportedOperation(format!(
                    "{caller} does not support categorical response `{lhs_name}`"
                )));
            }
        }
        Some(other) => {
            return Err(SoError::UnsupportedOperation(format!(
                "{caller} does not yet support transformed response `{}`",
                other.canonical_name()
            )));
        }
    }

    if !parsed.fe_terms.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support absorbed fixed effects"
        )));
    }
    if parsed.iv.is_some() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support instrumental variables"
        )));
    }
    if !parsed.random_effects.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support random effects"
        )));
    }
    if !parsed.offsets.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support offset terms"
        )));
    }
    if parsed.contains_dot() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support `.` wildcard expansion"
        )));
    }

    for term in &parsed.terms {
        if term.factors.len() != 1 {
            return Err(SoError::UnsupportedOperation(format!(
                "{caller} does not yet support interaction term `{}`",
                term.name()
            )));
        }
        match &term.factors[0] {
            Factor::Var(col_name) => {
                if matches!(table.column(col_name), Ok(ColumnView::Categorical { .. })) {
                    return Err(SoError::UnsupportedOperation(format!(
                        "{caller} does not yet support categorical predictor `{col_name}`"
                    )));
                }
            }
            other => {
                return Err(SoError::UnsupportedOperation(format!(
                    "{caller} does not yet support formula transform `{}`",
                    other.canonical_name()
                )));
            }
        }
    }

    Ok(())
}

/// Outcome of target-specific leave-one-cluster-out estimability analysis for CR0.
pub(crate) enum Cr0Estimability {
    /// Target contrast remained unambiguously estimable across every candidate cluster drop.
    Estimable,
    /// Target contrast is structurally unidentifiable without at least one cluster.
    StructuralDependence(String),
    /// At least one candidate cluster drop was numerically ambiguous or had conflicting
    /// scale/rank evidence, with no definite structural dependence found on any cluster.
    NumericalUncertainty(String),
}

/// Stage-2 OLS quantities retained solely when computing generated-column row adjoints
/// $\alpha_i = h_k e_i - \hat{\gamma}_k z_{W,i}$ without refitting or extra factorization.
pub(crate) struct Stage2AdjointContext {
    pub(crate) coefficients: Vec<f64>,
    pub(crate) residuals: Vec<f64>,
    pub(crate) proj_target: Vec<f64>,
    pub(crate) h_entries: Vec<(usize, f64)>,
    pub(crate) h_diag_entries: Vec<(usize, f64)>,
}

/// Raw single-fit OLS outputs returned prior to [`Estimate`] assembly so Stage-2 generated-column
/// callers can fold predictor quantization error bounds into `value_err_bound`.
pub(crate) struct OlsLocalParts {
    pub(crate) beta_hi: f64,
    pub(crate) beta_lo: f64,
    pub(crate) beta_err: f64,
    pub(crate) signed: Vec<f64>,
    pub(crate) cr0: Cr0Estimability,
    pub(crate) ctx: Option<Stage2AdjointContext>,
}

/// Pre-screened candidate-cluster state shared by single-stage OLS and multi-stage CR0 checks.
pub(crate) struct Cr0PreScreen {
    pub(crate) cluster_counts: Vec<usize>,
    pub(crate) candidates: Vec<usize>,
    pub(crate) col_max_abs: Vec<f64>,
    pub(crate) col_rms_scale: Vec<f64>,
    pub(crate) base_uncertainty: Option<String>,
}

/// Detect unweighted binary-treatment OLS (`p == 2`, one exact all-ones column and the
/// other column `j1` strictly in `{0.0, 1.0}`), returning `Some(j1)`.
pub(crate) fn detect_binary_treatment_design(
    x: MatRef<'_, f64>,
    intercept_col: Option<usize>,
) -> Option<usize> {
    if x.ncols() != 2 {
        return None;
    }
    let j0 = intercept_col?;
    let j1 = 1 - j0;
    let m = x.nrows();
    for i in 0..m {
        let v = x[(i, j1)];
        if v != 0.0 && v != 1.0 {
            return None;
        }
    }
    Some(j1)
}

/// Analytical two-arm OLS producer for exact `[1, t]` / `[t, 1]` binary-treatment designs.
///
/// Computes arm means and centered residuals in exact-shifted coordinates via the shared
/// TwoSum mean kernel so swapping control/treated row order within paired clusters preserves
/// bit-exact slope contributions `-(y_i - ybar_0) / n_0` (control) and `(y_i - ybar_1) / n_1`
/// (treated), avoiding spurious QR/Cholesky rounding noise on degenerate CR0 designs.
fn solve_binary_treatment_ols_estimate(
    rows: &Rows,
    x: MatRef<'_, f64>,
    y: &[f64],
    j1: usize,
    column_index: usize,
    gen_col_indices: &[usize],
    need_h_diag: bool,
) -> SoResult<OlsLocalParts> {
    let m = y.len();
    let j0 = 1 - j1;
    let exact_shift = select_exact_response_shift(y);
    let y_work = exact_shift.as_ref().map_or(y, |(_, ys)| ys.as_slice());

    let mut y0 = Vec::new();
    let mut y1 = Vec::new();
    for (i, &yi) in y_work.iter().enumerate() {
        if x[(i, j1)] == 0.0 {
            y0.push(yi);
        } else {
            y1.push(yi);
        }
    }
    if y0.is_empty() || y1.is_empty() {
        return Err(SoError::SingularMatrix(
            "OlsModel::estimate requires a full-column-rank design matrix (rank 1 < 2 columns)"
                .to_owned(),
        ));
    }

    let m0 = accurate_mean_and_residuals(&y0)?;
    let m1 = accurate_mean_and_residuals(&y1)?;
    let n0_f = y0.len() as f64;
    let n1_f = y1.len() as f64;
    let need_ctx = !gen_col_indices.is_empty();
    let mut residuals_all = if need_ctx {
        Vec::with_capacity(m)
    } else {
        Vec::new()
    };
    let mut proj_target = if need_ctx {
        Vec::with_capacity(m)
    } else {
        Vec::new()
    };

    let (beta_hi, beta_lo, beta_err, signed) = if column_index == j1 {
        let ((b_hi, b_lo), step_err) = dd_add_with_err(m1.mean, m1.mean_lo, -m0.mean, -m0.mean_lo)?;
        let err = m0.err_bound + m1.err_bound + step_err;
        if !err.is_finite() {
            return Err(SoError::NumericalInstability(
                "OlsModel::estimate: binary-treatment slope error bound overflowed".to_owned(),
            ));
        }
        let mut signed = Vec::with_capacity(m);
        let mut k0 = 0usize;
        let mut k1 = 0usize;
        for i in 0..m {
            let (r, z, c) = if x[(i, j1)] == 0.0 {
                let r0 = m0.residuals[k0];
                k0 += 1;
                let c0 = if r0 == 0.0 { 0.0 } else { -r0 / n0_f };
                (r0, -1.0 / n0_f, c0)
            } else {
                let r1 = m1.residuals[k1];
                k1 += 1;
                let c1 = if r1 == 0.0 { 0.0 } else { r1 / n1_f };
                (r1, 1.0 / n1_f, c1)
            };
            if !c.is_finite() || (r != 0.0 && c == 0.0) {
                return Err(SoError::NumericalInstability(format!(
                    "OlsModel::estimate: nonzero contribution not representable at local index {i}"
                )));
            }
            signed.push(c);
            if need_ctx {
                residuals_all.push(r);
                proj_target.push(z);
            }
        }
        (b_hi, b_lo, err, signed)
    } else {
        let (b_hi, b_lo, err) = if let Some((shift, _)) = exact_shift {
            let ((hi, lo), step_err) = dd_add_with_err(shift, 0.0, m0.mean, m0.mean_lo)?;
            let total_err = m0.err_bound + step_err;
            if !total_err.is_finite() {
                return Err(SoError::NumericalInstability(
                    "OlsModel::estimate: binary-treatment intercept error bound overflowed"
                        .to_owned(),
                ));
            }
            (hi, lo, total_err)
        } else {
            (m0.mean, m0.mean_lo, m0.err_bound)
        };
        let mut signed = Vec::with_capacity(m);
        let mut k0 = 0usize;
        let mut k1 = 0usize;
        for i in 0..m {
            if x[(i, j1)] == 0.0 {
                let r0 = m0.residuals[k0];
                k0 += 1;
                let c0 = if r0 == 0.0 { 0.0 } else { r0 / n0_f };
                if !c0.is_finite() || (r0 != 0.0 && c0 == 0.0) {
                    return Err(SoError::NumericalInstability(format!(
                        "OlsModel::estimate: nonzero contribution not representable at local index {i}"
                    )));
                }
                signed.push(c0);
                if need_ctx {
                    residuals_all.push(r0);
                    proj_target.push(1.0 / n0_f);
                }
            } else {
                signed.push(0.0);
                if need_ctx {
                    let r1 = m1.residuals[k1];
                    k1 += 1;
                    residuals_all.push(r1);
                    proj_target.push(0.0);
                }
            }
        }
        (b_hi, b_lo, err, signed)
    };

    let ctx = if need_ctx {
        let intercept_val = if let Some((shift, _)) = exact_shift {
            shift + m0.mean
        } else {
            m0.mean
        };
        let slope_val = m1.mean - m0.mean;
        let mut coeffs = vec![0.0_f64; 2];
        coeffs[j0] = intercept_val;
        coeffs[j1] = slope_val;
        let h_entries = gen_col_indices
            .iter()
            .map(|&k| {
                let h = if k == j0 && column_index == j0 {
                    1.0 / n0_f
                } else if k == j1 && column_index == j1 {
                    1.0 / n0_f + 1.0 / n1_f
                } else {
                    -1.0 / n0_f
                };
                (k, h)
            })
            .collect();
        let h_diag_entries = if need_h_diag {
            gen_col_indices
                .iter()
                .map(|&k| {
                    let h_kk = if k == j0 {
                        1.0 / n0_f
                    } else {
                        1.0 / n0_f + 1.0 / n1_f
                    };
                    (k, h_kk)
                })
                .collect()
        } else {
            Vec::new()
        };
        Some(Stage2AdjointContext {
            coefficients: coeffs,
            residuals: residuals_all,
            proj_target,
            h_entries,
            h_diag_entries,
        })
    } else {
        None
    };

    let cr0 = if let (Some(root_n_clusters), Some(cluster_codes)) =
        (rows.root_n_clusters(), rows.cluster_codes())
    {
        let inv_n0 = 1.0 / n0_f;
        let inv_n1 = 1.0 / n1_f;
        let hat_diag: Vec<f64> = (0..m)
            .map(|i| if x[(i, j1)] == 0.0 { inv_n0 } else { inv_n1 })
            .collect();
        check_ols_cr0_estimability(
            x,
            &hat_diag,
            root_n_clusters,
            cluster_codes,
            column_index,
            false,
        )?
    } else {
        Cr0Estimability::Estimable
    };

    Ok(OlsLocalParts {
        beta_hi,
        beta_lo,
        beta_err,
        signed,
        cr0,
        ctx,
    })
}

/// Core single-fit OLS producer shared by [`OlsModel::estimate`] and [`OlsModel::estimate_formula`].
fn solve_ols_estimate(
    rows: &Rows,
    x: MatRef<'_, f64>,
    y: &[f64],
    column_index: usize,
    label: &str,
) -> SoResult<Estimate> {
    let parts = solve_ols_local_parts(rows, x, y, column_index, &[], false)?;
    let mut est = Estimate::from_contributions_two_part(
        rows,
        parts.beta_hi,
        parts.beta_lo,
        parts.beta_err,
        &parts.signed,
        label,
    )?;
    match parts.cr0 {
        Cr0Estimability::Estimable => {}
        Cr0Estimability::StructuralDependence(reason) => {
            est = est.with_cr0_restriction(reason, 1)?;
        }
        Cr0Estimability::NumericalUncertainty(reason) => {
            est = est.with_cr0_numerical_uncertainty(reason)?;
        }
    }
    Ok(est)
}

/// Core single-fit OLS producer returning raw local estimate parts plus optional
/// [`Stage2AdjointContext`] for generated regressor column indices `gen_col_indices`
/// without refitting or duplicating the factorization.
pub(crate) fn solve_ols_local_parts(
    rows: &Rows,
    x: MatRef<'_, f64>,
    y: &[f64],
    column_index: usize,
    gen_col_indices: &[usize],
    need_h_diag: bool,
) -> SoResult<OlsLocalParts> {
    #[cfg(test)]
    bump_solver_count(|c| c.scalar_solves += 1);
    let (m, p) = validate_xy("OlsModel::estimate", x, y)?;
    if m != rows.len() {
        return Err(SoError::DimensionMismatch {
            context: "OlsModel::estimate rows".to_owned(),
            expected: rows.len(),
            actual: m,
        });
    }
    if column_index >= p {
        return Err(SoError::InvalidInput(format!(
            "OlsModel::estimate: column_index {column_index} out of bounds for {p} column(s)"
        )));
    }
    if m <= p {
        return Err(SoError::InsufficientObservations {
            context: "OlsModel::estimate residual degrees of freedom".to_owned(),
            required: p + 1,
            actual: m,
        });
    }

    let need_ctx = !gen_col_indices.is_empty();
    let intercept_col = exact_unit_intercept_column(x);

    // Single exact unit-intercept column (`X = [1, ..., 1]^T`): reuse the shared accurate
    // TwoSum mean & contribution path directly so constant/paired designs retain exact zeros
    // and two-part scalar precision.
    if p == 1 && intercept_col == Some(0) {
        let parts = mean_estimate_parts(y)?;
        let ctx = if need_ctx {
            let residuals: Vec<f64> = parts
                .contributions
                .iter()
                .map(|&c| c * (m as f64))
                .collect();
            let inv_m = 1.0 / (m as f64);
            let h_diag_entries = if need_h_diag {
                gen_col_indices.iter().map(|&k| (k, inv_m)).collect()
            } else {
                Vec::new()
            };
            Some(Stage2AdjointContext {
                coefficients: vec![parts.mean],
                residuals,
                proj_target: vec![inv_m; m],
                h_entries: gen_col_indices.iter().map(|&k| (k, inv_m)).collect(),
                h_diag_entries,
            })
        } else {
            None
        };
        return Ok(OlsLocalParts {
            beta_hi: parts.mean,
            beta_lo: parts.mean_lo,
            beta_err: parts.err_bound,
            signed: parts.contributions,
            cr0: Cr0Estimability::Estimable,
            ctx,
        });
    }

    // Exact binary-treatment design (`[1, t]` or `[t, 1]` with `t in {0, 1}`): use analytical
    // two-arm means and residuals in exact-shifted coordinates so within-cluster row swaps
    // preserve exact CR0 cancellation without QR/Cholesky residual drift.
    if let Some(j1) = detect_binary_treatment_design(x, intercept_col) {
        return solve_binary_treatment_ols_estimate(
            rows,
            x,
            y,
            j1,
            column_index,
            gen_col_indices,
            need_h_diag,
        );
    }

    let has_clusters = rows.root_n_clusters().is_some();
    let exact_shift =
        intercept_col.and_then(|j0| select_exact_response_shift(y).map(|(s, ys)| (j0, s, ys)));
    let y_work = exact_shift.as_ref().map_or(y, |(_, _, ys)| ys.as_slice());

    let mut chol_result = None;
    if let Some((coeffs, xtx_inv, hat_opt)) = try_equilibrated_cholesky_ls(x, y_work, has_clusters)
    {
        let dir: Vec<f64> = (0..p).map(|k| xtx_inv[(k, column_index)]).collect();
        let proj = mat_vec_mul(x, &dir);
        let h_entries: Vec<(usize, f64)> = gen_col_indices
            .iter()
            .map(|&k| (k, xtx_inv[(k, column_index)]))
            .collect();
        let h_diag_entries: Vec<(usize, f64)> = if need_h_diag {
            gen_col_indices
                .iter()
                .map(|&k| (k, xtx_inv[(k, k)]))
                .collect()
        } else {
            Vec::new()
        };
        if coeffs.iter().all(|v| v.is_finite())
            && proj.iter().all(|v| v.is_finite())
            && h_entries.iter().all(|(_, h)| h.is_finite())
            && h_diag_entries.iter().all(|(_, h)| h.is_finite())
            && hat_opt
                .as_ref()
                .is_none_or(|hat| hat.iter().all(|v| v.is_finite()))
        {
            chol_result = Some((coeffs, proj, hat_opt, h_entries, h_diag_entries));
        }
    }

    let (coefficients, proj, hat_diag, h_entries, h_diag_entries, used_qr_fallback) = if let Some(
        (coeffs, proj, hat_opt, h_entries, h_diag_entries),
    ) =
        chol_result
    {
        (coeffs, proj, hat_opt, h_entries, h_diag_entries, false)
    } else {
        #[cfg(test)]
        bump_solver_count(|c| c.qr_fallbacks += 1);
        let qr = ColPivQrSolver::factor(x, None)?;
        if qr.rank() < p {
            return Err(SoError::SingularMatrix(format!(
                "OlsModel::estimate requires a full-column-rank design matrix (rank {} < {p} columns)",
                qr.rank()
            )));
        }
        let coefficients = col_to_vec(qr.solve_ls(col_ref_from_slice(y_work))?.as_ref());
        let mut e_j = vec![0.0_f64; p];
        e_j[column_index] = 1.0;
        let proj = qr.solve_x_xtx_inv_contrast(&e_j)?;
        let mut h_entries = Vec::with_capacity(gen_col_indices.len());
        let mut h_diag_entries = if need_h_diag {
            Vec::with_capacity(gen_col_indices.len())
        } else {
            Vec::new()
        };
        for &k in gen_col_indices {
            let mut e_k = vec![0.0_f64; p];
            e_k[k] = 1.0;
            let h_k = qr.solve_xtx_inv_bilinear(&e_k, &e_j)?;
            h_entries.push((k, h_k));
            if need_h_diag {
                let h_kk = if k == column_index {
                    h_k
                } else {
                    qr.solve_xtx_inv_bilinear(&e_k, &e_k)?
                };
                h_diag_entries.push((k, h_kk));
            }
        }
        let hat_diag = has_clusters.then(|| qr.hat_diag());
        (
            coefficients,
            proj,
            hat_diag,
            h_entries,
            h_diag_entries,
            true,
        )
    };

    // Compute residuals strictly in shifted coordinates when an exact intercept shift was applied.
    let fitted_work = mat_vec_mul(x, &coefficients);
    let mut signed = Vec::with_capacity(m);
    let mut residuals = if need_ctx {
        Vec::with_capacity(m)
    } else {
        Vec::new()
    };
    for (i, (&yi, (&fi, &zi))) in y_work
        .iter()
        .zip(fitted_work.iter().zip(proj.iter()))
        .enumerate()
    {
        let ei = yi - fi;
        if !ei.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "OlsModel::estimate: non-finite residual at local index {i}"
            )));
        }
        let ci = zi * ei;
        if !ci.is_finite() || (zi != 0.0 && ei != 0.0 && ci == 0.0) {
            return Err(SoError::NumericalInstability(format!(
                "OlsModel::estimate: nonzero contribution not representable at local index {i}"
            )));
        }
        signed.push(ci);
        if need_ctx {
            residuals.push(ei);
        }
    }

    let (beta_hi, beta_lo) = match &exact_shift {
        Some((j0, shift, _)) if *j0 == column_index => two_sum(*shift, coefficients[column_index]),
        _ => (coefficients[column_index], 0.0),
    };
    if !beta_hi.is_finite() || !beta_lo.is_finite() {
        return Err(SoError::NumericalInstability(
            "OlsModel::estimate: target coefficient is non-finite".to_owned(),
        ));
    }

    let ctx = if need_ctx {
        let mut unshifted = coefficients;
        if let Some((j0, shift, _)) = &exact_shift {
            unshifted[*j0] += *shift;
        }
        Some(Stage2AdjointContext {
            coefficients: unshifted,
            residuals,
            proj_target: proj,
            h_entries,
            h_diag_entries,
        })
    } else {
        None
    };

    let cr0 = if let (Some(hat), Some(root_n_clusters), Some(cluster_codes)) = (
        hat_diag.as_deref(),
        rows.root_n_clusters(),
        rows.cluster_codes(),
    ) {
        check_ols_cr0_estimability(
            x,
            hat,
            root_n_clusters,
            cluster_codes,
            column_index,
            used_qr_fallback,
        )?
    } else {
        Cr0Estimability::Estimable
    };

    Ok(OlsLocalParts {
        beta_hi,
        beta_lo,
        beta_err: 0.0,
        signed,
        cr0,
        ctx,
    })
}

/// Compute $\|P_{\operatorname{null}} u\|_2$ from thin SVD right singular vectors $V$
/// at numerical rank `rank` for any unit direction vector `dir_unit` without catastrophic
/// cancellation near $1$.
pub(crate) fn target_null_distance_dir(v: MatRef<'_, f64>, rank: usize, dir_unit: &[f64]) -> f64 {
    let p = v.nrows();
    let k = v.ncols();
    if rank == 0 {
        return 1.0;
    }
    if k == p {
        if rank >= p {
            return 0.0;
        }
        let mut tail = Vec::with_capacity(p - rank);
        for q in rank..p {
            let mut dot = 0.0_f64;
            for (i, &di) in dir_unit.iter().enumerate() {
                dot += v[(i, q)] * di;
            }
            tail.push(dot);
        }
        return l2_norm(&tail);
    }
    let mut residual = dir_unit.to_vec();
    for q in 0..rank {
        let mut coeff = 0.0_f64;
        for (i, &di) in dir_unit.iter().enumerate() {
            coeff += v[(i, q)] * di;
        }
        for (i, slot) in residual.iter_mut().enumerate() {
            *slot -= v[(i, q)] * coeff;
        }
    }
    l2_norm(&residual)
}

/// Compute $\|P_{\operatorname{null}} e_j\|_2$ from thin SVD right singular vectors $V$
/// at numerical rank `rank` without catastrophic cancellation near $1$.
fn target_null_distance(v: MatRef<'_, f64>, rank: usize, column_index: usize) -> f64 {
    let mut e_j = vec![0.0_f64; v.nrows()];
    e_j[column_index] = 1.0;
    target_null_distance_dir(v, rank, &e_j)
}

/// Complementary unit-column-norm rank-drop check on the exact nonzero columns of $X_{-g}$.
///
/// When $X_{-g}$ drops rank under full-sample scaling yet $\|P_{\operatorname{null}} e_j\|_2$
/// looks small (e.g., because another column is tiny nonzero $2^{-36}$ rather than exact zero),
/// unit-normalizing each exact nonzero column tests the equivalent condition
/// $\operatorname{rank}(A) - \operatorname{rank}(A_{\setminus j}) = 1$ (target column outside
/// the span of the remaining nonzero columns). Returns `Ok(true)` only when both rank-drop
/// and unit-scaled null distance unambiguously confirm estimability; otherwise returns
/// `Ok(false)` (evidence conflict → deferred CR0 numerical uncertainty).
fn confirm_estimable_unit_scaled_complement(
    x: MatRef<'_, f64>,
    codes: &[usize],
    dropped_cluster: usize,
    remaining: usize,
    column_index: usize,
    dist_in_row_max: f64,
) -> Result<bool, String> {
    let m = x.nrows();
    let p = x.ncols();

    let mut nonzero_cols = Vec::with_capacity(p);
    let mut nz_max_abs = Vec::with_capacity(p);
    let mut nz_scaled_norm = Vec::with_capacity(p);
    let mut col_buf = vec![0.0_f64; remaining];

    for j in 0..p {
        let mut max_abs = 0.0_f64;
        for (i, &code) in codes.iter().enumerate() {
            if code != dropped_cluster {
                max_abs = max_abs.max(x[(i, j)].abs());
            }
        }
        if max_abs == 0.0 {
            continue;
        }
        if !max_abs.is_finite() {
            return Err("non-finite entry in leave-one-cluster-out submatrix".to_owned());
        }
        let mut dst = 0usize;
        for (i, &code) in codes.iter().enumerate() {
            if code != dropped_cluster {
                col_buf[dst] = x[(i, j)] / max_abs;
                dst += 1;
            }
        }
        let snorm = l2_norm(&col_buf);
        if !snorm.is_finite() || snorm == 0.0 {
            return Err("degenerate nonzero column norm in leave-one-cluster-out check".to_owned());
        }
        nonzero_cols.push(j);
        nz_max_abs.push(max_abs);
        nz_scaled_norm.push(snorm);
    }

    let Some(target_pos) = nonzero_cols.iter().position(|&c| c == column_index) else {
        return Ok(false);
    };
    let k_nz = nonzero_cols.len();
    if k_nz == 1 {
        // Every other column vanished identically to exact zero on X_{-g}.
        return Ok(true);
    }

    let mut a_unit = Mat::<f64>::zeros(remaining, k_nz);
    let mut a_drop = Mat::<f64>::zeros(remaining, k_nz - 1);
    let mut dst = 0usize;
    for (i, &code) in codes.iter().enumerate() {
        if code == dropped_cluster {
            continue;
        }
        let mut dcol = 0usize;
        for (pos, &orig_j) in nonzero_cols.iter().enumerate() {
            let val = (x[(i, orig_j)] / nz_max_abs[pos]) / nz_scaled_norm[pos];
            a_unit[(dst, pos)] = val;
            if pos != target_pos {
                a_drop[(dst, dcol)] = val;
                dcol += 1;
            }
        }
        dst += 1;
    }

    let svd_u = SvdSolver::factor_thin(a_unit.as_ref())
        .map_err(|err| format!("unit-scaled leave-one-cluster-out SVD failed: {err}"))?;
    let svd_d = SvdSolver::factor_thin(a_drop.as_ref())
        .map_err(|err| format!("unit-scaled complement SVD failed: {err}"))?;

    let s_u = svd_u.singular_values();
    let s_d = svd_d.singular_values();
    let s_max_u = s_u.first().copied().unwrap_or(0.0);
    if s_max_u <= 0.0 || !s_max_u.is_finite() {
        return Ok(false);
    }

    let base_rel = (m.max(k_nz) as f64) * f64::EPSILON;
    let s_ref = s_max_u.max(1.0);
    let tol_lo = base_rel * s_ref;
    let tol_hi = (1e3 * base_rel) * s_ref;

    let r_u_lo = s_u.iter().filter(|&&sv| sv > tol_lo).count();
    let r_u_hi = s_u.iter().filter(|&&sv| sv > tol_hi).count();
    let r_d_lo = s_d.iter().filter(|&&sv| sv > tol_lo).count();
    let r_d_hi = s_d.iter().filter(|&&sv| sv > tol_hi).count();

    let dr_lo = r_u_lo.saturating_sub(r_d_lo);
    let dr_hi = r_u_hi.saturating_sub(r_d_hi);
    if dr_lo != 1 || dr_hi != 1 {
        return Ok(false);
    }

    let u_dist_lo = target_null_distance(svd_u.v(), r_u_lo, target_pos);
    let u_dist_hi = target_null_distance(svd_u.v(), r_u_hi, target_pos);
    Ok(u_dist_lo <= dist_in_row_max && u_dist_hi <= dist_in_row_max)
}

/// Pre-screen candidate clusters for leave-one-cluster-out CR0 estimability.
///
/// On well-conditioned branches (`InterceptOnly`, `BinaryTreatment`, `EquilibratedChol`,
/// where $\kappa_2(\tilde{X}) < 10^3$), uses the certified fixed threshold
/// $\ell_g \ge 1 - 10^{-6}$ with zero column-scaling or SVD overhead when no high-leverage
/// cluster exists. On the `ColPivQrSolver` fallback branch, computes $\sigma_{\min}(\tilde{X})$
/// of the column-RMS-equilibrated full design and tightens the threshold dynamically to
/// $\tau(\tilde{X}) = \max(0,\, 1 - \max(10^{-6},\, 4 m p (\text{tol\_hi}/\sigma_{\min}(\tilde{X}))^2))$,
/// guaranteeing both $|\hat{\ell}_g - \ell_g| \ll 1 - \tau$ and $\sigma_{\min}(\tilde{X}_{-g}) > \text{tol\_hi}$
/// for every skipped cluster (or recording a fallback `base_uncertainty` when $\tilde{X}$ lies
/// inside the rank-ambiguity band).
pub(crate) fn prescreen_cr0_clusters(
    context: &str,
    x: MatRef<'_, f64>,
    hat_diag: &[f64],
    root_n_clusters: usize,
    codes: &[usize],
    used_qr_fallback: bool,
) -> SoResult<Option<Cr0PreScreen>> {
    const LEVERAGE_MARGIN: f64 = 1.0 - 1e-6;
    const DYNAMIC_FLOOR: f64 = 0.1;

    let m = x.nrows();
    let p = x.ncols();
    if codes.len() != m || hat_diag.len() != m {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} cluster leverage alignment"),
            expected: m,
            actual: codes.len().min(hat_diag.len()),
        });
    }

    let mut cluster_counts = vec![0usize; root_n_clusters];
    let mut cluster_leverage = vec![0.0_f64; root_n_clusters];
    for (&g, &h_i) in codes.iter().zip(hat_diag.iter()) {
        if !h_i.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "{context}: non-finite leverage diagonal"
            )));
        }
        let Some(count_slot) = cluster_counts.get_mut(g) else {
            return Err(SoError::InvalidInput(format!(
                "{context}: cluster code {g} out of bounds for {root_n_clusters} root cluster(s)"
            )));
        };
        *count_slot += 1;
        cluster_leverage[g] += h_i;
    }

    let active_clusters = cluster_counts.iter().filter(|&&c| c > 0).count();
    if active_clusters < 2 {
        // Fewer than 2 active clusters is already rejected by `so-infer` on CR0 requests.
        return Ok(None);
    }

    let compute_col_scales = || -> SoResult<(Vec<f64>, Vec<f64>)> {
        let sqrt_m = (m as f64).sqrt();
        let mut col_max_abs = vec![0.0_f64; p];
        let mut col_rms_scale = vec![0.0_f64; p];
        let mut col_buf = vec![0.0_f64; m];
        for j in 0..p {
            let mut max_abs = 0.0_f64;
            for i in 0..m {
                max_abs = max_abs.max(x[(i, j)].abs());
            }
            if !max_abs.is_finite() || max_abs == 0.0 {
                return Err(SoError::SingularMatrix(format!(
                    "{context}: design column {j} is identically zero"
                )));
            }
            for (i, slot) in col_buf.iter_mut().enumerate() {
                *slot = x[(i, j)] / max_abs;
            }
            let scaled_norm = l2_norm(&col_buf);
            if !scaled_norm.is_finite() || scaled_norm == 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "{context}: non-finite column norm at column {j}"
                )));
            }
            col_max_abs[j] = max_abs;
            col_rms_scale[j] = sqrt_m / scaled_norm;
        }
        Ok((col_max_abs, col_rms_scale))
    };

    if !used_qr_fallback {
        let candidates: Vec<usize> = (0..root_n_clusters)
            .filter(|&g| cluster_counts[g] > 0 && cluster_leverage[g] >= LEVERAGE_MARGIN)
            .collect();
        if candidates.is_empty() {
            return Ok(None);
        }
        let (col_max_abs, col_rms_scale) = compute_col_scales()?;
        return Ok(Some(Cr0PreScreen {
            cluster_counts,
            candidates,
            col_max_abs,
            col_rms_scale,
            base_uncertainty: None,
        }));
    }

    // ColPivQrSolver fallback branch: guard against Householder QR subspace rotation and
    // condition-number amplification depressing `hat_diag` below `1 - 1e-6`.
    let (col_max_abs, col_rms_scale) = compute_col_scales()?;
    let inv_sqrt_m = 1.0 / (m as f64).sqrt();
    let mut x_tilde = Mat::<f64>::zeros(m, p);
    for j in 0..p {
        let inv_norm = col_rms_scale[j] * inv_sqrt_m;
        for i in 0..m {
            x_tilde[(i, j)] = (x[(i, j)] / col_max_abs[j]) * inv_norm;
        }
    }

    let select_all_or_top = |counts: &[usize], lev: &[f64]| -> Vec<usize> {
        if active_clusters <= 10 * p {
            (0..root_n_clusters).filter(|&g| counts[g] > 0).collect()
        } else {
            (0..root_n_clusters)
                .filter(|&g| counts[g] > 0 && lev[g] >= DYNAMIC_FLOOR)
                .collect()
        }
    };

    let (candidates, base_uncertainty) = match SvdSolver::factor_thin(x_tilde.as_ref()) {
        Err(err) => (
            select_all_or_top(&cluster_counts, &cluster_leverage),
            Some(format!(
                "{context}: full-sample equilibrated SVD failed during CR0 pre-screen: {err}"
            )),
        ),
        Ok(svd) => {
            let s = svd.singular_values();
            let s_max = s.first().copied().unwrap_or(0.0);
            let s_min = if s.len() == p { s[p - 1] } else { 0.0 };
            let base_rel = (m.max(p) as f64) * f64::EPSILON;
            let s_ref = s_max.max(1.0);
            let tol_hi = (1e3 * base_rel) * s_ref;

            if !s_min.is_finite() || !s_max.is_finite() || s_min <= tol_hi {
                (
                    select_all_or_top(&cluster_counts, &cluster_leverage),
                    Some(format!(
                        "{context}: ill-conditioned design sits inside the CR0 rank-ambiguity band (sigma_min={s_min:.3e} <= tol_hi={tol_hi:.3e})"
                    )),
                )
            } else {
                let ratio = tol_hi / s_min;
                let slack = (1e-6_f64).max(4.0 * (m as f64) * (p as f64) * ratio * ratio);
                let tau = (1.0 - slack).max(0.0);
                if tau >= DYNAMIC_FLOOR {
                    let cands: Vec<usize> = (0..root_n_clusters)
                        .filter(|&g| cluster_counts[g] > 0 && cluster_leverage[g] >= tau)
                        .collect();
                    if cands.is_empty() {
                        return Ok(None);
                    }
                    (cands, None)
                } else if active_clusters <= 10 * p {
                    let cands: Vec<usize> = (0..root_n_clusters)
                        .filter(|&g| cluster_counts[g] > 0)
                        .collect();
                    (cands, None)
                } else {
                    let cands: Vec<usize> = (0..root_n_clusters)
                        .filter(|&g| cluster_counts[g] > 0 && cluster_leverage[g] >= DYNAMIC_FLOOR)
                        .collect();
                    (
                        cands,
                        Some(format!(
                            "{context}: ill-conditioned design (sigma_min={s_min:.3e}, dynamic CR0 margin {tau:.3e}) cannot certify all {active_clusters} clusters"
                        )),
                    )
                }
            }
        }
    };

    if candidates.is_empty() && base_uncertainty.is_none() {
        return Ok(None);
    }

    Ok(Some(Cr0PreScreen {
        cluster_counts,
        candidates,
        col_max_abs,
        col_rms_scale,
        base_uncertainty,
    }))
}

/// Target-specific leave-one-cluster-out estimability check for CR0 inference.
///
/// For any cluster $g$ below the certified leverage threshold $\tau$,
/// $I - Q_g^\top Q_g \succ 0$ so $X_{-g}$ retains full column rank $p$ and every contrast
/// is estimable. Candidate clusters above $\tau$ are inspected with thin SVD.
///
/// Evidence across candidate clusters is merged in an order-independent priority lattice:
/// definite structural dependence takes priority over numerical uncertainty, which in turn
/// takes priority over estimability. Both non-estimable outcomes are deferred strictly to
/// CR0 inference/explanation so point estimates and HC0 remain available.
pub(crate) fn check_ols_cr0_estimability(
    x: MatRef<'_, f64>,
    hat_diag: &[f64],
    root_n_clusters: usize,
    cluster_codes: impl ExactSizeIterator<Item = usize>,
    column_index: usize,
    used_qr_fallback: bool,
) -> SoResult<Cr0Estimability> {
    const DIST_IN_ROW_MAX: f64 = 1e-10;
    const DIST_OUT_ROW_MIN: f64 = 1e-6;

    let m = x.nrows();
    let p = x.ncols();
    let codes: Vec<usize> = cluster_codes.collect();
    let Some(prescreen) = prescreen_cr0_clusters(
        "OlsModel::estimate",
        x,
        hat_diag,
        root_n_clusters,
        &codes,
        used_qr_fallback,
    )?
    else {
        return Ok(Cr0Estimability::Estimable);
    };

    let base_rel = (m.max(p) as f64) * f64::EPSILON;
    let mut first_uncertainty = prescreen.base_uncertainty;

    for g in prescreen.candidates {
        let remaining = m.saturating_sub(prescreen.cluster_counts[g]);
        if remaining == 0 {
            return Ok(Cr0Estimability::StructuralDependence(
                "OLS target coefficient depends on a single cluster (no observations remain without that cluster)"
                    .to_owned(),
            ));
        }

        // Exact-zero target column on X_{-g} is immediate structural dependence.
        let target_nonzero = codes
            .iter()
            .enumerate()
            .any(|(i, &code)| code != g && x[(i, column_index)] != 0.0);
        if !target_nonzero {
            return Ok(Cr0Estimability::StructuralDependence(format!(
                "OLS target coefficient (column {column_index}) is not estimable when one cluster is removed (target column vanishes outside that cluster)"
            )));
        }

        let inv_sqrt_rem = 1.0 / (remaining as f64).sqrt();
        let mut x_minus_g = Mat::<f64>::zeros(remaining, p);
        let mut dst = 0usize;
        for (i, &code) in codes.iter().enumerate() {
            if code == g {
                continue;
            }
            for j in 0..p {
                x_minus_g[(dst, j)] = (x[(i, j)] / prescreen.col_max_abs[j])
                    * prescreen.col_rms_scale[j]
                    * inv_sqrt_rem;
            }
            dst += 1;
        }

        let svd = match SvdSolver::factor_thin(x_minus_g.as_ref()) {
            Ok(s) => s,
            Err(err) => {
                first_uncertainty.get_or_insert_with(|| {
                    format!("leave-one-cluster-out SVD failed for column {column_index}: {err}")
                });
                continue;
            }
        };
        let s = svd.singular_values();
        let s_max = s.first().copied().unwrap_or(0.0);
        let s_ref = s_max.max(1.0);
        let tol_lo = base_rel * s_ref;
        let tol_hi = (1e3 * base_rel) * s_ref;

        let rank_lo = if s_max > 0.0 {
            s.iter().filter(|&&sv| sv > tol_lo).count()
        } else {
            0
        };
        let rank_hi = if s_max > 0.0 {
            s.iter().filter(|&&sv| sv > tol_hi).count()
        } else {
            0
        };

        let dist_lo = target_null_distance(svd.v(), rank_lo, column_index);
        let dist_hi = target_null_distance(svd.v(), rank_hi, column_index);

        if dist_lo >= DIST_OUT_ROW_MIN && dist_hi >= DIST_OUT_ROW_MIN {
            return Ok(Cr0Estimability::StructuralDependence(format!(
                "OLS target coefficient (column {column_index}) is not estimable when one cluster is removed (single-cluster structural dependence)"
            )));
        }

        if dist_lo <= DIST_IN_ROW_MAX && dist_hi <= DIST_IN_ROW_MAX {
            if rank_lo == p && rank_hi == p {
                continue;
            }
            // Deleted design dropped rank (or sits near full-rank cutoff): cross-check
            // unit-norm-balanced nonzero columns via rank(A) - rank(A_{\j}) == 1 so a tiny
            // nonzero link (e.g. 2^-36) cannot mask single-cluster dependence.
            match confirm_estimable_unit_scaled_complement(
                x,
                &codes,
                g,
                remaining,
                column_index,
                DIST_IN_ROW_MAX,
            ) {
                Ok(true) => continue,
                Ok(false) => {
                    first_uncertainty.get_or_insert_with(|| {
                        format!(
                            "leave-one-cluster-out estimability for column {column_index} has conflicting full-sample vs unit-column rank-drop evidence (null distances {dist_lo:.3e}, {dist_hi:.3e})"
                        )
                    });
                }
                Err(msg) => {
                    first_uncertainty.get_or_insert(msg);
                }
            }
            continue;
        }

        first_uncertainty.get_or_insert_with(|| {
            format!(
                "leave-one-cluster-out estimability for column {column_index} is numerically ambiguous near the rank tolerance (null distances {dist_lo:.3e}, {dist_hi:.3e})"
            )
        });
    }

    if let Some(reason) = first_uncertainty {
        Ok(Cr0Estimability::NumericalUncertainty(reason))
    } else {
        Ok(Cr0Estimability::Estimable)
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
