//! Multi-stage full-column-rank OLS first-stage provider ([`OlsStage`]) and
//! generated-regressor OLS consumer ([`DesignColumn`], [`OlsModel::estimate_columns`]).
//!
//! Reuses the exact single-fit factorization branches (`InterceptOnly`, `BinaryTreatment`,
//! condition-guarded equilibrated `Cholesky`, and `ColPivQrSolver` fallback) and
//! leave-one-cluster-out CR0 estimability logic from [`crate::linear`] with zero refitting
//! on downstream predictions, pullbacks, inference, or explanations.

use std::fmt;
use std::sync::Arc;

use so_core::{ColumnView, MissingPolicy, SoError, SoResult, TableView};
use so_formula::Formula;
use so_infer::{Estimate, GeneratedColumn, Rows, StageIdentity, UpstreamPullback};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, SvdSolver, accurate_mean_and_residuals, col_ref_from_slice,
    col_to_vec, dd_add_with_err, l2_norm, neumaier_sum, validate_finite_mat,
};

#[cfg(test)]
use crate::linear::bump_solver_count;
use crate::linear::{
    Cr0Estimability, OlsModel, detect_binary_treatment_design, exact_unit_intercept_column,
    prescreen_cr0_clusters, select_exact_response_shift, solve_ols_local_parts,
    target_null_distance_dir, try_equilibrated_cholesky_ls, validate_raw_numeric_ols_formula,
};
use crate::utils::{mat_vec_mul, validate_xy};

/// One design column for a multi-stage OLS regression: either fixed observed numeric data
/// or a [`GeneratedColumn`] carrying its values and upstream first-order pullback.
#[derive(Clone, Copy)]
pub enum DesignColumn<'a> {
    /// Fixed observed numeric predictor column (no upstream parameter uncertainty).
    Fixed(&'a [f64]),
    /// Generated predictor column produced by an upstream stage with first-order pullback.
    Generated(&'a GeneratedColumn),
}

impl fmt::Debug for DesignColumn<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fixed(slice) => f
                .debug_struct("DesignColumn::Fixed")
                .field("len", &slice.len())
                .finish(),
            Self::Generated(col) => f
                .debug_struct("DesignColumn::Generated")
                .field("label", &col.label())
                .field("len", &col.len())
                .finish(),
        }
    }
}

/// Column specification retained when an [`OlsStage`] is fitted via [`OlsModel::fit_stage_formula`].
enum StageColumnSpec {
    Intercept,
    Column(String),
}

/// Retained single-fit OLS factorization for $O(|F| p)$ contrast projections without refitting.
enum OlsStageFactor {
    InterceptOnly {
        n: usize,
    },
    BinaryTreatment {
        intercept_col: usize,
        treat_col: usize,
        treat_flags: Box<[bool]>,
        n0: usize,
        n1: usize,
    },
    Cholesky {
        x: Mat<f64>,
        xtx_inv: Mat<f64>,
    },
    Qr {
        qr: ColPivQrSolver,
    },
}

impl OlsStageFactor {
    /// Compute $z = X_F (X_F^\top X_F)^{-1} g \in \mathbb{R}^{|F|}$ along contrast `g`.
    fn project_contrast(&self, g: &[f64]) -> SoResult<Vec<f64>> {
        match self {
            Self::InterceptOnly { n } => {
                let z0 = g[0] / (*n as f64);
                if !z0.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "OlsStage::pullback: intercept contrast projection overflowed".to_owned(),
                    ));
                }
                Ok(vec![z0; *n])
            }
            Self::BinaryTreatment {
                intercept_col,
                treat_col,
                treat_flags,
                n0,
                n1,
            } => {
                let g0 = g[*intercept_col];
                let g1 = g[*treat_col];
                let z0 = (g0 - g1) / (*n0 as f64);
                let z1 = g1 / (*n1 as f64);
                if !z0.is_finite() || !z1.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "OlsStage::pullback: binary-treatment contrast projection overflowed"
                            .to_owned(),
                    ));
                }
                Ok(treat_flags
                    .iter()
                    .map(|&is_t1| if is_t1 { z1 } else { z0 })
                    .collect())
            }
            Self::Cholesky { x, xtx_inv } => {
                let dir = mat_vec_mul(xtx_inv.as_ref(), g);
                if !dir.iter().all(|v| v.is_finite()) {
                    return Err(SoError::NumericalInstability(
                        "OlsStage::pullback: non-finite (X^T X)^{-1} g solve".to_owned(),
                    ));
                }
                let z = mat_vec_mul(x.as_ref(), &dir);
                if !z.iter().all(|v| v.is_finite()) {
                    return Err(SoError::NumericalInstability(
                        "OlsStage::pullback: non-finite X (X^T X)^{-1} g projection".to_owned(),
                    ));
                }
                Ok(z)
            }
            Self::Qr { qr } => qr.solve_x_xtx_inv_contrast(g),
        }
    }
}

/// Pre-screened candidate-cluster state retained ONLY when cluster labels exist AND at least
/// one active cluster on $F$ exceeds the certified leverage threshold (or the QR fallback
/// design lies inside the CR0 rank-ambiguity band).
struct StageCr0State {
    x_fit: Mat<f64>,
    codes: Box<[usize]>,
    cluster_counts: Box<[usize]>,
    candidates: Box<[usize]>,
    col_max_abs: Box<[f64]>,
    col_rms_scale: Box<[f64]>,
    base_uncertainty: Option<String>,
}

impl StageCr0State {
    /// Pre-screen cluster leverages once at Stage-1 fit time. Returns `Ok(None)` whenever
    /// every active cluster lies below the certified leverage threshold (so every direction is
    /// leave-one-cluster-out estimable with zero per-pullback SVD overhead) or fewer than 2
    /// active clusters exist (which `so-infer` rejects directly on CR0 requests).
    fn build(
        x: MatRef<'_, f64>,
        hat_diag: &[f64],
        root_n_clusters: usize,
        cluster_codes: impl ExactSizeIterator<Item = usize>,
        used_qr_fallback: bool,
    ) -> SoResult<Option<Self>> {
        let codes: Vec<usize> = cluster_codes.collect();
        let Some(prescreen) = prescreen_cr0_clusters(
            "OlsStage",
            x,
            hat_diag,
            root_n_clusters,
            &codes,
            used_qr_fallback,
        )?
        else {
            return Ok(None);
        };

        Ok(Some(Self {
            x_fit: x.to_owned(),
            codes: codes.into_boxed_slice(),
            cluster_counts: prescreen.cluster_counts.into_boxed_slice(),
            candidates: prescreen.candidates.into_boxed_slice(),
            col_max_abs: prescreen.col_max_abs.into_boxed_slice(),
            col_rms_scale: prescreen.col_rms_scale.into_boxed_slice(),
            base_uncertainty: prescreen.base_uncertainty,
        }))
    }

    /// Check leave-one-cluster-out CR0 estimability of an arbitrary linear contrast `g^T beta`.
    fn check_contrast(&self, contrast: &[f64]) -> SoResult<Cr0Estimability> {
        const DIST_IN_ROW_MAX: f64 = 1e-10;
        const DIST_OUT_ROW_MIN: f64 = 1e-6;

        let p = self.x_fit.ncols();
        let m = self.x_fit.nrows();
        let nonzero_indices: Vec<usize> = contrast
            .iter()
            .enumerate()
            .filter_map(|(j, &v)| (v != 0.0).then_some(j))
            .collect();
        if nonzero_indices.is_empty() {
            return Ok(Cr0Estimability::Estimable);
        }

        // Pre-normalize `contrast` by its max magnitude so uniform extreme scales (e.g. 1e±200)
        // cannot overflow or underflow during column scaling `g_tilde = D g`.
        let contrast_max = contrast.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if !contrast_max.is_finite() || contrast_max == 0.0 {
            return Ok(Cr0Estimability::NumericalUncertainty(
                "upstream contrast direction magnitude could not be normalized during CR0 check"
                    .to_owned(),
            ));
        }

        // Transform contrast into column-scaled coordinates `X_tilde = X D` -> `g_tilde = D g`.
        let mut g_scaled = Vec::with_capacity(p);
        for j in 0..p {
            let cj = contrast[j] / contrast_max;
            let v = (cj / self.col_max_abs[j]) * self.col_rms_scale[j];
            if !v.is_finite() || (cj != 0.0 && v == 0.0) {
                return Ok(Cr0Estimability::NumericalUncertainty(
                    "upstream contrast direction overflowed or underflowed column scaling during CR0 check"
                        .to_owned(),
                ));
            }
            g_scaled.push(v);
        }
        let g_norm = l2_norm(&g_scaled);
        if !g_norm.is_finite() || g_norm == 0.0 {
            return Ok(Cr0Estimability::NumericalUncertainty(
                "upstream contrast direction norm could not be normalized during CR0 check"
                    .to_owned(),
            ));
        }
        let g_unit: Vec<f64> = g_scaled.iter().map(|&v| v / g_norm).collect();

        let base_rel = (m.max(p) as f64) * f64::EPSILON;
        let mut first_uncertainty = self.base_uncertainty.clone();

        for &cand in &self.candidates {
            let remaining = m.saturating_sub(self.cluster_counts[cand]);
            if remaining == 0 {
                return Ok(Cr0Estimability::StructuralDependence(
                    "upstream OLS contrast depends on a single cluster (no observations remain without that cluster)"
                        .to_owned(),
                ));
            }

            // O(m) exact-zero short-circuit: if any column touched by `contrast` vanishes
            // identically on X_{-cand}, then every vector in row(X_{-cand}) has exact 0 at that
            // coordinate, so `contrast` is structurally non-estimable without `cand`.
            for &nz_j in &nonzero_indices {
                let col_nonzero = self
                    .codes
                    .iter()
                    .enumerate()
                    .any(|(i, &code)| code != cand && self.x_fit[(i, nz_j)] != 0.0);
                if !col_nonzero {
                    return Ok(Cr0Estimability::StructuralDependence(format!(
                        "upstream OLS contrast direction touches column {nz_j}, which vanishes outside a single cluster"
                    )));
                }
            }

            let inv_sqrt_rem = 1.0 / (remaining as f64).sqrt();
            let mut x_minus_g = Mat::<f64>::zeros(remaining, p);
            let mut dst = 0usize;
            for (i, &code) in self.codes.iter().enumerate() {
                if code == cand {
                    continue;
                }
                for j in 0..p {
                    x_minus_g[(dst, j)] = (self.x_fit[(i, j)] / self.col_max_abs[j])
                        * self.col_rms_scale[j]
                        * inv_sqrt_rem;
                }
                dst += 1;
            }

            let svd = match SvdSolver::factor_thin(x_minus_g.as_ref()) {
                Ok(s) => s,
                Err(err) => {
                    first_uncertainty.get_or_insert_with(|| {
                        format!("upstream leave-one-cluster-out SVD failed: {err}")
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

            let dist_lo = target_null_distance_dir(svd.v(), rank_lo, &g_unit);
            let dist_hi = target_null_distance_dir(svd.v(), rank_hi, &g_unit);

            if dist_lo >= DIST_OUT_ROW_MIN && dist_hi >= DIST_OUT_ROW_MIN {
                return Ok(Cr0Estimability::StructuralDependence(
                    "upstream OLS contrast direction is not estimable when one cluster is removed (single-cluster structural dependence)"
                        .to_owned(),
                ));
            }

            if dist_lo <= DIST_IN_ROW_MAX && dist_hi <= DIST_IN_ROW_MAX {
                if rank_lo == p && rank_hi == p {
                    continue;
                }
                // Cross-check on unit-normalized nonzero columns of X_{-g}: unit normalization
                // elevates any tiny hidden link (e.g. 2^-36) to O(1) while permitting collinear
                // nonzero columns (such as `1` and `1 - d0`) whenever `g` lies unambiguously in
                // row(A_unit).
                match self.confirm_contrast_nonzero_subblock(
                    cand,
                    remaining,
                    contrast,
                    DIST_IN_ROW_MAX,
                ) {
                    Ok(true) => continue,
                    Ok(false) => {
                        first_uncertainty.get_or_insert_with(|| {
                            format!(
                                "upstream leave-one-cluster-out contrast estimability has conflicting rank evidence (null distances {dist_lo:.3e}, {dist_hi:.3e})"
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
                    "upstream leave-one-cluster-out contrast estimability is numerically ambiguous near rank tolerance (null distances {dist_lo:.3e}, {dist_hi:.3e})"
                )
            });
        }

        if let Some(reason) = first_uncertainty {
            Ok(Cr0Estimability::NumericalUncertainty(reason))
        } else {
            Ok(Cr0Estimability::Estimable)
        }
    }

    fn confirm_contrast_nonzero_subblock(
        &self,
        dropped_cluster: usize,
        remaining: usize,
        contrast: &[f64],
        dist_in_row_max: f64,
    ) -> Result<bool, String> {
        let m = self.x_fit.nrows();
        let p = self.x_fit.ncols();
        let mut nz_cols = Vec::with_capacity(p);
        let mut nz_max = Vec::with_capacity(p);
        let mut nz_snorm = Vec::with_capacity(p);
        let mut col_buf = vec![0.0_f64; remaining];

        for j in 0..p {
            let mut max_abs = 0.0_f64;
            for (i, &code) in self.codes.iter().enumerate() {
                if code != dropped_cluster {
                    max_abs = max_abs.max(self.x_fit[(i, j)].abs());
                }
            }
            if max_abs == 0.0 {
                if contrast[j] != 0.0 {
                    return Ok(false);
                }
                continue;
            }
            let mut dst = 0usize;
            for (i, &code) in self.codes.iter().enumerate() {
                if code != dropped_cluster {
                    col_buf[dst] = self.x_fit[(i, j)] / max_abs;
                    dst += 1;
                }
            }
            let snorm = l2_norm(&col_buf);
            if !snorm.is_finite() || snorm == 0.0 {
                return Err("degenerate nonzero column norm in upstream CR0 check".to_owned());
            }
            nz_cols.push(j);
            nz_max.push(max_abs);
            nz_snorm.push(snorm);
        }

        let k_nz = nz_cols.len();
        if k_nz == 0 {
            return Ok(false);
        }
        let mut a_unit = Mat::<f64>::zeros(remaining, k_nz);
        let mut dst = 0usize;
        for (i, &code) in self.codes.iter().enumerate() {
            if code == dropped_cluster {
                continue;
            }
            for (pos, &orig_j) in nz_cols.iter().enumerate() {
                a_unit[(dst, pos)] = (self.x_fit[(i, orig_j)] / nz_max[pos]) / nz_snorm[pos];
            }
            dst += 1;
        }

        let contrast_max = nz_cols
            .iter()
            .fold(0.0_f64, |acc, &orig_j| acc.max(contrast[orig_j].abs()));
        if !contrast_max.is_finite() || contrast_max == 0.0 {
            return Ok(false);
        }
        let mut g_sub = Vec::with_capacity(k_nz);
        for (pos, &orig_j) in nz_cols.iter().enumerate() {
            let cj = contrast[orig_j] / contrast_max;
            let v = (cj / nz_max[pos]) / nz_snorm[pos];
            if !v.is_finite() || (cj != 0.0 && v == 0.0) {
                return Ok(false);
            }
            g_sub.push(v);
        }
        let g_norm = l2_norm(&g_sub);
        if !g_norm.is_finite() || g_norm == 0.0 {
            return Ok(false);
        }
        let g_unit: Vec<f64> = g_sub.iter().map(|&v| v / g_norm).collect();

        let svd = SvdSolver::factor_thin(a_unit.as_ref()).map_err(|err| {
            format!("upstream unit-scaled leave-one-cluster-out SVD failed: {err}")
        })?;
        let s = svd.singular_values();
        let s_max = s.first().copied().unwrap_or(0.0);
        if s_max <= 0.0 || !s_max.is_finite() {
            return Ok(false);
        }
        let base_rel = (m.max(k_nz) as f64) * f64::EPSILON;
        let s_ref = s_max.max(1.0);
        let r_lo = s.iter().filter(|&&sv| sv > base_rel * s_ref).count();
        let r_hi = s
            .iter()
            .filter(|&&sv| sv > (1e3 * base_rel) * s_ref)
            .count();
        let d_lo = target_null_distance_dir(svd.v(), r_lo, &g_unit);
        let d_hi = target_null_distance_dir(svd.v(), r_hi, &g_unit);
        Ok(r_lo == r_hi && r_lo > 0 && d_lo <= dist_in_row_max && d_hi <= dist_in_row_max)
    }
}

struct OlsStageInner {
    stage_id: StageIdentity,
    fit_rows: Rows,
    label: String,
    n_features: usize,
    coefficients: Box<[f64]>,
    coefficients_work: Box<[f64]>,
    coefficients_work_lo: Box<[f64]>,
    coefficients_err: Box<[f64]>,
    exact_shift: Option<(usize, f64)>,
    residuals: Box<[f64]>,
    factor: OlsStageFactor,
    cr0_state: Option<StageCr0State>,
    formula_spec: Option<Vec<StageColumnSpec>>,
}

impl OlsStageInner {
    /// Project an upstream parameter sensitivity direction `g` ($p_1$-vector) onto root-aligned
    /// Stage-1 signed unit contributions $g^\top u_i = \mathbf{1}\{i\in F\}(X_F (X_F^\top X_F)^{-1} g)_i r_i$.
    fn pullback_contrast(&self, g: &[f64]) -> SoResult<Estimate> {
        let proj = self.factor.project_contrast(g)?;
        let m = self.residuals.len();
        let mut signed = Vec::with_capacity(m);
        for (i, (&zi, &ri)) in proj.iter().zip(self.residuals.iter()).enumerate() {
            let ci = zi * ri;
            if !ci.is_finite() || (zi != 0.0 && ri != 0.0 && ci == 0.0) {
                return Err(SoError::NumericalInstability(format!(
                    "OlsStage::pullback: nonzero upstream contribution not representable at local index {i}"
                )));
            }
            signed.push(ci);
        }
        let mut est =
            Estimate::from_upstream_pullback(&self.fit_rows, &self.stage_id, &signed, &self.label)?;
        if let Some(ref cr0) = self.cr0_state {
            match cr0.check_contrast(g)? {
                Cr0Estimability::Estimable => {}
                Cr0Estimability::StructuralDependence(reason) => {
                    est = est.with_cr0_restriction(reason, 1)?;
                }
                Cr0Estimability::NumericalUncertainty(reason) => {
                    est = est.with_cr0_numerical_uncertainty(reason)?;
                }
            }
        }
        Ok(est)
    }
}

struct OlsLinearPullback {
    stage: Arc<OlsStageInner>,
    x_eval: Mat<f64>,
}

impl UpstreamPullback for OlsLinearPullback {
    fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate> {
        let m_eval = self.x_eval.nrows();
        let p = self.x_eval.ncols();
        if adjoint.len() != m_eval {
            return Err(SoError::DimensionMismatch {
                context: "OlsLinearPullback::pullback adjoint".to_owned(),
                expected: m_eval,
                actual: adjoint.len(),
            });
        }
        let mut g = Vec::with_capacity(p);
        let mut terms = vec![0.0_f64; m_eval];
        for j in 0..p {
            for (i, (&ai, slot)) in adjoint.iter().zip(terms.iter_mut()).enumerate() {
                let xij = self.x_eval[(i, j)];
                let prod = ai * xij;
                if !prod.is_finite() || (ai != 0.0 && xij != 0.0 && prod == 0.0) {
                    return Err(SoError::NumericalInstability(format!(
                        "OlsStage::pullback: nonzero adjoint product not representable at eval index {i}, col {j}"
                    )));
                }
                *slot = prod;
            }
            let sum = neumaier_sum(&terms)?;
            if !sum.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "OlsStage::pullback: non-finite upstream direction at col {j}"
                )));
            }
            g.push(sum);
        }
        self.stage.pullback_contrast(&g)
    }
}

/// Fitted full-column-rank OLS first-stage model retaining its validated factorization,
/// residuals, and shared [`StageIdentity`] for multi-stage first-order inference.
///
/// Cloning is $O(1)$ (`Arc` handle) and preserves the same stage identity across downstream
/// branches so shared upstream provenance is deduplicated in [`so_infer::Explanation`] while
/// all numerical upstream contribution paths are accumulated.
#[derive(Clone)]
pub struct OlsStage {
    inner: Arc<OlsStageInner>,
}

impl fmt::Debug for OlsStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OlsStage")
            .field("label", &self.label())
            .field("n_fit", &self.inner.fit_rows.len())
            .field("n_features", &self.inner.n_features)
            .finish()
    }
}

impl OlsStage {
    /// Return the validated fitting row selection $F$ attached to this stage.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> &Rows {
        &self.inner.fit_rows
    }

    /// Return the fitted OLS coefficient vector $\hat{\beta} \in \mathbb{R}^p$.
    #[inline]
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.inner.coefficients
    }

    /// Return the number of predictor columns $p$ in the Stage-1 design matrix.
    #[inline]
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.inner.n_features
    }

    /// Return the descriptive label of this upstream stage.
    #[inline]
    #[must_use]
    pub fn label(&self) -> &str {
        &self.inner.label
    }

    /// Generate linear predictions $p_i = x_i^\top \hat{\beta}$ on `eval_rows` (allowing
    /// out-of-sample rows on the same root [`so_infer::Sample`]) bound to this stage's
    /// first-order pullback handler.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `eval_rows` belongs to a different root sample,
    /// [`SoError::DimensionMismatch`] if `x_eval.nrows() != eval_rows.len()` or
    /// `x_eval.ncols() != self.n_features()`, [`SoError::NonFiniteInput`] if `x_eval` has
    /// non-finite entries, or [`SoError::NumericalInstability`] if any prediction overflows.
    pub fn predict(&self, eval_rows: &Rows, x_eval: MatRef<'_, f64>) -> SoResult<GeneratedColumn> {
        if !self.inner.fit_rows.same_root(eval_rows) {
            return Err(SoError::InvalidInput(
                "OlsStage::predict: eval_rows do not belong to the same root Sample as the fitted stage"
                    .to_owned(),
            ));
        }
        let m_eval = eval_rows.len();
        let p = self.inner.n_features;
        if x_eval.nrows() != m_eval {
            return Err(SoError::DimensionMismatch {
                context: "OlsStage::predict x_eval rows".to_owned(),
                expected: m_eval,
                actual: x_eval.nrows(),
            });
        }
        if x_eval.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "OlsStage::predict x_eval cols".to_owned(),
                expected: p,
                actual: x_eval.ncols(),
            });
        }
        validate_finite_mat("x_eval", x_eval)?;

        let pullback = Arc::new(OlsLinearPullback {
            stage: Arc::clone(&self.inner),
            x_eval: x_eval.to_owned(),
        });
        let pred_label = format!("pred({})", self.inner.label);
        let mut preds = Vec::with_capacity(m_eval);
        let mut preds_lo: Option<Vec<f64>> = None;
        let mut max_row_err = 0.0_f64;
        for i in 0..m_eval {
            let mut acc_hi = 0.0_f64;
            let mut acc_lo = 0.0_f64;
            let mut row_err = 0.0_f64;
            for j in 0..p {
                let xij = x_eval[(i, j)];
                if xij == 0.0 {
                    continue;
                }
                let c_hi = self.inner.coefficients_work[j];
                let c_lo = self.inner.coefficients_work_lo[j];
                let c_err = self.inner.coefficients_err[j];
                if c_hi != 0.0 || c_lo != 0.0 {
                    let p_hi = xij * c_hi;
                    let p_lo1 = xij.mul_add(c_hi, -p_hi);
                    if !p_hi.is_finite() || !p_lo1.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsStage::predict: non-finite two-part product at local index {i}, col {j}"
                        )));
                    }
                    let ((t_hi, t_lo), e_t) = if c_lo != 0.0 {
                        let p_lo2 = xij * c_lo;
                        if !p_lo2.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "OlsStage::predict: non-finite two-part low product at local index {i}, col {j}"
                            )));
                        }
                        dd_add_with_err(p_hi, p_lo1, p_lo2, 0.0)?
                    } else {
                        ((p_hi, p_lo1), 0.0)
                    };
                    let ((n_hi, n_lo), e_a) = dd_add_with_err(acc_hi, acc_lo, t_hi, t_lo)?;
                    acc_hi = n_hi;
                    acc_lo = n_lo;
                    row_err += e_t + e_a;
                }
                if c_err > 0.0 {
                    row_err += xij.abs() * c_err;
                }
            }
            if let Some((j0, shift)) = self.inner.exact_shift {
                let x0 = x_eval[(i, j0)];
                if x0 != 0.0 {
                    let s_hi = x0 * shift;
                    let s_lo = x0.mul_add(shift, -s_hi);
                    if !s_hi.is_finite() || !s_lo.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsStage::predict: non-finite shifted prediction at local index {i}"
                        )));
                    }
                    let ((n_hi, n_lo), e_s) = dd_add_with_err(acc_hi, acc_lo, s_hi, s_lo)?;
                    acc_hi = n_hi;
                    acc_lo = n_lo;
                    row_err += e_s;
                }
            }
            if !acc_hi.is_finite() || !acc_lo.is_finite() || !row_err.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "OlsStage::predict: non-finite two-part prediction at local index {i}"
                )));
            }
            preds.push(acc_hi);
            if acc_lo != 0.0 {
                let lo_vec = preds_lo.get_or_insert_with(|| vec![0.0_f64; m_eval]);
                lo_vec[i] = acc_lo;
            }
            max_row_err = max_row_err.max(row_err);
        }

        if preds_lo.is_none() && max_row_err == 0.0 {
            GeneratedColumn::new(eval_rows.clone(), preds, pred_label, pullback)
        } else {
            GeneratedColumn::new_two_part(
                eval_rows.clone(),
                preds,
                preds_lo,
                max_row_err,
                pred_label,
                pullback,
            )
        }
    }

    /// Generate predictions from a [`TableView`] aligned to `eval_rows` for a stage fitted via
    /// [`OlsModel::fit_stage_formula`], checking only the required predictor columns at
    /// prediction time (without requiring the response column to exist in `table`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if this stage was not fitted from a formula, if
    /// `eval_rows` belongs to another root, or if a required predictor column is missing;
    /// [`SoError::DimensionMismatch`] if `table.nrows() != eval_rows.len()`;
    /// [`SoError::UnsupportedOperation`] if a predictor column is categorical; or
    /// [`SoError::NonFiniteInput`] / [`SoError::NumericalInstability`] on invalid values.
    pub fn predict_table(
        &self,
        eval_rows: &Rows,
        table: &TableView<'_>,
    ) -> SoResult<GeneratedColumn> {
        let Some(ref specs) = self.inner.formula_spec else {
            return Err(SoError::InvalidInput(
                "OlsStage::predict_table requires an OlsStage fitted via OlsModel::fit_stage_formula"
                    .to_owned(),
            ));
        };
        if !self.inner.fit_rows.same_root(eval_rows) {
            return Err(SoError::InvalidInput(
                "OlsStage::predict_table: eval_rows do not belong to the same root Sample as the fitted stage"
                    .to_owned(),
            ));
        }
        let m_eval = eval_rows.len();
        if table.nrows() != m_eval {
            return Err(SoError::DimensionMismatch {
                context: "OlsStage::predict_table table rows".to_owned(),
                expected: m_eval,
                actual: table.nrows(),
            });
        }

        let p = specs.len();
        let mut x_eval = Mat::<f64>::zeros(m_eval, p);
        for (j, spec) in specs.iter().enumerate() {
            match spec {
                StageColumnSpec::Intercept => {
                    for i in 0..m_eval {
                        x_eval[(i, j)] = 1.0;
                    }
                }
                StageColumnSpec::Column(name) => match table.column(name)? {
                    ColumnView::F64(slice) => {
                        for (i, &v) in slice.iter().enumerate() {
                            if !v.is_finite() {
                                return Err(SoError::NonFiniteInput {
                                    name: name.clone(),
                                    index: i,
                                });
                            }
                            x_eval[(i, j)] = v;
                        }
                    }
                    ColumnView::I64(slice) => {
                        for (i, &v) in slice.iter().enumerate() {
                            x_eval[(i, j)] = v as f64;
                        }
                    }
                    ColumnView::Bool(slice) => {
                        for (i, &b) in slice.iter().enumerate() {
                            x_eval[(i, j)] = if b { 1.0 } else { 0.0 };
                        }
                    }
                    ColumnView::Categorical { .. } => {
                        return Err(SoError::UnsupportedOperation(format!(
                            "OlsStage::predict_table does not support categorical predictor `{name}`"
                        )));
                    }
                },
            }
        }

        self.predict(eval_rows, x_eval.as_ref())
    }
}

fn fit_ols_stage_core(
    rows: &Rows,
    x: MatRef<'_, f64>,
    y: &[f64],
    label: String,
    formula_spec: Option<Vec<StageColumnSpec>>,
) -> SoResult<OlsStage> {
    #[cfg(test)]
    bump_solver_count(|c| c.stage_fits += 1);

    let (m, p) = validate_xy("OlsModel::fit_stage", x, y)?;
    if m != rows.len() {
        return Err(SoError::DimensionMismatch {
            context: "OlsModel::fit_stage rows".to_owned(),
            expected: rows.len(),
            actual: m,
        });
    }
    if m <= p {
        return Err(SoError::InsufficientObservations {
            context: "OlsModel::fit_stage residual degrees of freedom".to_owned(),
            required: p + 1,
            actual: m,
        });
    }

    let intercept_col = exact_unit_intercept_column(x);
    let has_clusters = rows.root_n_clusters().is_some();

    // Branch 1: intercept-only (`p == 1`, `X = [1, ..., 1]^T`).
    if p == 1 && intercept_col == Some(0) {
        let parts = accurate_mean_and_residuals(y)?;
        let inv_m = 1.0 / (m as f64);
        let hat_diag = has_clusters.then(|| vec![inv_m; m]);
        let cr0_state = match (
            hat_diag.as_deref(),
            rows.root_n_clusters(),
            rows.cluster_codes(),
        ) {
            (Some(hat), Some(root_g), Some(codes)) => {
                StageCr0State::build(x, hat, root_g, codes, false)?
            }
            _ => None,
        };
        return Ok(OlsStage {
            inner: Arc::new(OlsStageInner {
                stage_id: StageIdentity::new(),
                fit_rows: rows.clone(),
                label,
                n_features: 1,
                coefficients: vec![parts.mean].into_boxed_slice(),
                coefficients_work: vec![parts.mean].into_boxed_slice(),
                coefficients_work_lo: vec![parts.mean_lo].into_boxed_slice(),
                coefficients_err: vec![parts.err_bound].into_boxed_slice(),
                exact_shift: None,
                residuals: parts.residuals.into_boxed_slice(),
                factor: OlsStageFactor::InterceptOnly { n: m },
                cr0_state,
                formula_spec,
            }),
        });
    }

    // Branch 2: exact binary-treatment design (`[1, t]` or `[t, 1]` with `t in {0, 1}`).
    if let Some(j1) = detect_binary_treatment_design(x, intercept_col) {
        let j0 = 1 - j1;
        let exact_shift = select_exact_response_shift(y);
        let y_work = exact_shift.as_ref().map_or(y, |(_, ys)| ys.as_slice());

        let mut y0 = Vec::new();
        let mut y1 = Vec::new();
        let mut treat_flags = Vec::with_capacity(m);
        for (i, &yi) in y_work.iter().enumerate() {
            let is_t1 = x[(i, j1)] != 0.0;
            treat_flags.push(is_t1);
            if is_t1 {
                y1.push(yi);
            } else {
                y0.push(yi);
            }
        }
        if y0.is_empty() || y1.is_empty() {
            return Err(SoError::SingularMatrix(
                "OlsModel::fit_stage requires a full-column-rank design matrix (rank 1 < 2 columns)"
                    .to_owned(),
            ));
        }
        let m0 = accurate_mean_and_residuals(&y0)?;
        let m1 = accurate_mean_and_residuals(&y1)?;
        let n0 = y0.len();
        let n1 = y1.len();

        let mut residuals = Vec::with_capacity(m);
        let mut k0 = 0usize;
        let mut k1 = 0usize;
        for &is_t1 in &treat_flags {
            if is_t1 {
                residuals.push(m1.residuals[k1]);
                k1 += 1;
            } else {
                residuals.push(m0.residuals[k0]);
                k0 += 1;
            }
        }

        let ((slope_hi, slope_lo), slope_step_err) =
            dd_add_with_err(m1.mean, m1.mean_lo, -m0.mean, -m0.mean_lo)?;
        let slope_err = m0.err_bound + m1.err_bound + slope_step_err;
        if !slope_err.is_finite() {
            return Err(SoError::NumericalInstability(
                "OlsModel::fit_stage: binary-treatment slope error bound overflowed".to_owned(),
            ));
        }
        let mut coeffs_work = vec![0.0_f64; 2];
        let mut coeffs_work_lo = vec![0.0_f64; 2];
        let mut coeffs_err = vec![0.0_f64; 2];
        coeffs_work[j0] = m0.mean;
        coeffs_work_lo[j0] = m0.mean_lo;
        coeffs_err[j0] = m0.err_bound;
        coeffs_work[j1] = slope_hi;
        coeffs_work_lo[j1] = slope_lo;
        coeffs_err[j1] = slope_err;

        let mut coeffs = coeffs_work.clone();
        let shift_pair = match exact_shift {
            Some((shift, _)) => {
                let ((j0_hi, _), _) = dd_add_with_err(shift, 0.0, m0.mean, m0.mean_lo)?;
                coeffs[j0] = j0_hi;
                Some((j0, shift))
            }
            None => None,
        };

        let inv_n0 = 1.0 / (n0 as f64);
        let inv_n1 = 1.0 / (n1 as f64);
        let hat_diag = has_clusters.then(|| {
            treat_flags
                .iter()
                .map(|&is_t1| if is_t1 { inv_n1 } else { inv_n0 })
                .collect::<Vec<f64>>()
        });
        let cr0_state = match (
            hat_diag.as_deref(),
            rows.root_n_clusters(),
            rows.cluster_codes(),
        ) {
            (Some(hat), Some(root_g), Some(codes)) => {
                StageCr0State::build(x, hat, root_g, codes, false)?
            }
            _ => None,
        };

        return Ok(OlsStage {
            inner: Arc::new(OlsStageInner {
                stage_id: StageIdentity::new(),
                fit_rows: rows.clone(),
                label,
                n_features: 2,
                coefficients: coeffs.into_boxed_slice(),
                coefficients_work: coeffs_work.into_boxed_slice(),
                coefficients_work_lo: coeffs_work_lo.into_boxed_slice(),
                coefficients_err: coeffs_err.into_boxed_slice(),
                exact_shift: shift_pair,
                residuals: residuals.into_boxed_slice(),
                factor: OlsStageFactor::BinaryTreatment {
                    intercept_col: j0,
                    treat_col: j1,
                    treat_flags: treat_flags.into_boxed_slice(),
                    n0,
                    n1,
                },
                cr0_state,
                formula_spec,
            }),
        });
    }

    // Branch 3 & 4: equilibrated Cholesky fast path with automatic ColPivQR fallback.
    let exact_shift =
        intercept_col.and_then(|j0| select_exact_response_shift(y).map(|(s, ys)| (j0, s, ys)));
    let y_work = exact_shift.as_ref().map_or(y, |(_, _, ys)| ys.as_slice());

    let mut chol_result = None;
    if let Some((coeffs_work, xtx_inv, hat_opt)) =
        try_equilibrated_cholesky_ls(x, y_work, has_clusters)
        && coeffs_work.iter().all(|v| v.is_finite())
        && hat_opt
            .as_ref()
            .is_none_or(|hat| hat.iter().all(|v| v.is_finite()))
    {
        chol_result = Some((coeffs_work, xtx_inv, hat_opt));
    }

    let (coefficients_work, factor, hat_diag, used_qr_fallback) = if let Some((
        coeffs_w,
        xtx_inv,
        hat_opt,
    )) = chol_result
    {
        (
            coeffs_w,
            OlsStageFactor::Cholesky {
                x: x.to_owned(),
                xtx_inv,
            },
            hat_opt,
            false,
        )
    } else {
        #[cfg(test)]
        bump_solver_count(|c| c.qr_fallbacks += 1);
        let qr = ColPivQrSolver::factor(x, None)?;
        if qr.rank() < p {
            return Err(SoError::SingularMatrix(format!(
                "OlsModel::fit_stage requires a full-column-rank design matrix (rank {} < {p} columns)",
                qr.rank()
            )));
        }
        let coeffs_w = col_to_vec(qr.solve_ls(col_ref_from_slice(y_work))?.as_ref());
        let hat_opt = has_clusters.then(|| qr.hat_diag());
        (coeffs_w, OlsStageFactor::Qr { qr }, hat_opt, true)
    };

    let fitted_work = mat_vec_mul(x, &coefficients_work);
    let mut residuals = Vec::with_capacity(m);
    for (i, (&yi, &fi)) in y_work.iter().zip(fitted_work.iter()).enumerate() {
        let ri = yi - fi;
        if !ri.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "OlsModel::fit_stage: non-finite residual at local index {i}"
            )));
        }
        residuals.push(ri);
    }

    let mut coefficients = coefficients_work.clone();
    let shift_pair = match exact_shift {
        Some((j0, shift, _)) => {
            let ((j0_hi, _), _) = dd_add_with_err(shift, 0.0, coefficients_work[j0], 0.0)?;
            coefficients[j0] = j0_hi;
            Some((j0, shift))
        }
        None => None,
    };
    if !coefficients.iter().all(|v| v.is_finite()) {
        return Err(SoError::NumericalInstability(
            "OlsModel::fit_stage: non-finite coefficient".to_owned(),
        ));
    }

    let cr0_state = match (
        hat_diag.as_deref(),
        rows.root_n_clusters(),
        rows.cluster_codes(),
    ) {
        (Some(hat), Some(root_g), Some(codes)) => {
            StageCr0State::build(x, hat, root_g, codes, used_qr_fallback)?
        }
        _ => None,
    };

    Ok(OlsStage {
        inner: Arc::new(OlsStageInner {
            stage_id: StageIdentity::new(),
            fit_rows: rows.clone(),
            label,
            n_features: p,
            coefficients: coefficients.into_boxed_slice(),
            coefficients_work: coefficients_work.into_boxed_slice(),
            coefficients_work_lo: vec![0.0_f64; p].into_boxed_slice(),
            coefficients_err: vec![0.0_f64; p].into_boxed_slice(),
            exact_shift: shift_pair,
            residuals: residuals.into_boxed_slice(),
            factor,
            cr0_state,
            formula_spec,
        }),
    })
}

impl OlsModel {
    /// Fit a reusable full-column-rank OLS first-stage model on `(rows, x, y)` retaining its
    /// validated factorization for multi-stage predictions and first-order uncertainty pullbacks.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::SingularMatrix`], [`SoError::NonFiniteInput`], or
    /// [`SoError::NumericalInstability`] under the same full-rank rules as [`OlsModel::estimate`].
    pub fn fit_stage(
        rows: &Rows,
        x: MatRef<'_, f64>,
        y: &[f64],
        label: impl Into<String>,
    ) -> SoResult<OlsStage> {
        fit_ols_stage_core(rows, x, y, label.into(), None)
    }

    /// Fit a reusable full-column-rank OLS first-stage model from a raw-numeric two-sided
    /// Wilkinson–Rogers `formula` against `table` under [`MissingPolicy::Raise`].
    ///
    /// Retains the predictor column specification so [`OlsStage::predict_table`] checks only
    /// predictor columns at prediction time while response columns are checked separately at
    /// residual evaluation time.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::FormulaError`],
    /// [`SoError::UnsupportedOperation`], or propagates fitting errors from [`OlsModel::fit_stage`].
    pub fn fit_stage_formula(
        rows: &Rows,
        table: &TableView<'_>,
        formula: &str,
    ) -> SoResult<OlsStage> {
        if table.nrows() != rows.len() {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::fit_stage_formula table rows".to_owned(),
                expected: rows.len(),
                actual: table.nrows(),
            });
        }
        let parsed = Formula::parse(formula)?;
        validate_raw_numeric_ols_formula("OlsModel::fit_stage_formula", &parsed, table)?;

        let dm = parsed.materialize(table, MissingPolicy::Raise)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError(
                "OlsModel::fit_stage_formula requires a two-sided formula with a response variable"
                    .to_owned(),
            )
        })?;
        let kept_rows = rows.select_local_indices(&dm.kept_rows)?;
        let specs: Vec<StageColumnSpec> = dm
            .col_names
            .iter()
            .map(|name| {
                if name == "(Intercept)" {
                    StageColumnSpec::Intercept
                } else {
                    StageColumnSpec::Column(name.clone())
                }
            })
            .collect();
        let y = col_to_vec(y_col.as_ref());
        let label = format!("ols_stage({formula})");
        fit_ols_stage_core(&kept_rows, dm.x.as_ref(), &y, label, Some(specs))
    }

    /// Estimate a single full-column-rank OLS coefficient over design `columns` that may mix
    /// fixed observed predictors ([`DesignColumn::Fixed`]) and upstream generated columns
    /// ([`DesignColumn::Generated`]), propagating first-order upstream parameter uncertainty
    /// via the exact implicit-normal-equation row adjoint
    /// $\alpha_i^{(k)} = h_k e_i - \hat{\gamma}_k z_{W,i}$.
    ///
    /// Every generated column must match `rows` in both root sample identity and exact local
    /// row selection/order ([`Rows::same_selection`]).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `columns` is empty, `column_index >= columns.len()`,
    /// or any generated column has a mismatched root sample or local row selection/order;
    /// [`SoError::DimensionMismatch`] if any fixed column or `y` has length `!= rows.len()`;
    /// [`SoError::InsufficientObservations`] if `rows.len() <= columns.len()`;
    /// [`SoError::SingularMatrix`] if the materialized design $W$ is rank-deficient; or
    /// [`SoError::NonFiniteInput`] / [`SoError::NumericalInstability`] on numerical failures.
    pub fn estimate_columns(
        rows: &Rows,
        columns: &[DesignColumn<'_>],
        y: &[f64],
        column_index: usize,
        label: impl Into<String>,
    ) -> SoResult<Estimate> {
        let p = columns.len();
        if p == 0 {
            return Err(SoError::InvalidInput(
                "OlsModel::estimate_columns requires at least one design column".to_owned(),
            ));
        }
        let m = rows.len();
        if column_index >= p {
            return Err(SoError::InvalidInput(format!(
                "OlsModel::estimate_columns: column_index {column_index} out of bounds for {p} column(s)"
            )));
        }
        if y.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::estimate_columns y".to_owned(),
                expected: m,
                actual: y.len(),
            });
        }

        let mut gen_cols: Vec<(usize, &GeneratedColumn)> = Vec::new();
        let mut gen_indices: Vec<usize> = Vec::new();
        for (j, col) in columns.iter().enumerate() {
            match col {
                DesignColumn::Fixed(slice) => {
                    if slice.len() != m {
                        return Err(SoError::DimensionMismatch {
                            context: format!("OlsModel::estimate_columns fixed column {j}"),
                            expected: m,
                            actual: slice.len(),
                        });
                    }
                }
                DesignColumn::Generated(gen_col) => {
                    if !gen_col.rows().same_root(rows) {
                        return Err(SoError::InvalidInput(format!(
                            "OlsModel::estimate_columns: generated column {j} does not belong to the same root Sample"
                        )));
                    }
                    if !gen_col.rows().same_selection(rows) {
                        return Err(SoError::InvalidInput(format!(
                            "OlsModel::estimate_columns: generated column {j} row selection or order does not match regression rows"
                        )));
                    }
                    gen_cols.push((j, gen_col));
                    gen_indices.push(j);
                }
            }
        }

        let mut w = Mat::<f64>::zeros(m, p);
        for (j, col) in columns.iter().enumerate() {
            let slice = match col {
                DesignColumn::Fixed(s) => *s,
                DesignColumn::Generated(g) => g.values(),
            };
            for (i, &val) in slice.iter().enumerate() {
                w[(i, j)] = val;
            }
        }

        let need_h_diag = gen_cols
            .iter()
            .any(|(_, g)| g.values_lo().is_some() || g.err_bound() > 0.0);

        let label_str = label.into();
        let parts =
            solve_ols_local_parts(rows, w.as_ref(), y, column_index, &gen_indices, need_h_diag)?;

        let mut extra_err_bound = 0.0_f64;
        let mut upstreams = Vec::with_capacity(gen_cols.len());
        if let Some(ctx) = parts.ctx {
            const MAX_ORTHO_PERTURB: f64 = 1e-3;
            let mut eta_total = 0.0_f64;
            let mut adjoint = vec![0.0_f64; m];
            for (pos, (&(k, gen_col), &(h_col, h_k))) in
                gen_cols.iter().zip(ctx.h_entries.iter()).enumerate()
            {
                debug_assert_eq!(k, h_col);
                let gamma_k = ctx.coefficients[k];
                if !h_k.is_finite() || !gamma_k.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "OlsModel::estimate_columns: non-finite Stage-2 sensitivity factor for generated column {k}"
                    )));
                }
                for (i, ((&ei, &zi), slot)) in ctx
                    .residuals
                    .iter()
                    .zip(ctx.proj_target.iter())
                    .zip(adjoint.iter_mut())
                    .enumerate()
                {
                    let term_e = h_k * ei;
                    if !term_e.is_finite() || (h_k != 0.0 && ei != 0.0 && term_e == 0.0) {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsModel::estimate_columns: nonzero adjoint residual term not representable at index {i}, generated column {k}"
                        )));
                    }
                    let term_z = gamma_k * zi;
                    if !term_z.is_finite() || (gamma_k != 0.0 && zi != 0.0 && term_z == 0.0) {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsModel::estimate_columns: nonzero adjoint projection term not representable at index {i}, generated column {k}"
                        )));
                    }
                    let ai = term_e - term_z;
                    if !ai.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsModel::estimate_columns: non-finite row adjoint at index {i}, generated column {k}"
                        )));
                    }
                    *slot = ai;
                }

                // When a generated predictor carries low-order limbs or a scalar error bound,
                // accumulate the total whitened spectral perturbation
                //   eta_total = sum_k ||Delta w_k||_2 * sqrt(((W^T W)^{-1})_{kk}) <= 1e-3
                // (aligned with so-infer's 1e-3 relative SE contract) and propagate the
                // nonlinear-inflated scalar bound into Estimate.
                let col_lo = gen_col.values_lo();
                let col_err = gen_col.err_bound();
                if col_lo.is_some() || col_err > 0.0 {
                    let h_kk = ctx.h_diag_entries.get(pos).map_or(f64::NAN, |&(_, v)| v);
                    let mut scale = 0.0_f64;
                    let mut ssq = 1.0_f64;
                    let mut delta_k = 0.0_f64;
                    for (i, &ai) in adjoint.iter().enumerate() {
                        let lo_abs = col_lo.map_or(0.0, |s| s[i].abs());
                        let dp = lo_abs + col_err;
                        if !dp.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "OlsModel::estimate_columns: predictor precision bound overflowed at index {i}, generated column {k}"
                            )));
                        }
                        if dp > 0.0 {
                            if scale < dp {
                                let r = scale / dp;
                                ssq = 1.0 + ssq * r * r;
                                scale = dp;
                            } else {
                                let r = dp / scale;
                                ssq += r * r;
                            }
                        }
                        delta_k += ai.abs() * dp;
                    }
                    let pert_norm = scale * ssq.sqrt();
                    let eta_k = pert_norm * h_kk.max(0.0).sqrt();
                    eta_total += eta_k;
                    if !h_kk.is_finite()
                        || h_kk < 0.0
                        || !eta_k.is_finite()
                        || !eta_total.is_finite()
                        || eta_total > MAX_ORTHO_PERTURB
                    {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsModel::estimate_columns: generated column {k} carries low-order precision loss (total whitened perturbation {eta_total:.3e} > {MAX_ORTHO_PERTURB:.0e}) that cannot be represented in f64 Stage-2 OLS; center large-offset predictors before Stage 2"
                        )));
                    }
                    extra_err_bound += delta_k;
                    if !extra_err_bound.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsModel::estimate_columns: Stage-2 scalar error bound overflowed for generated column {k}"
                        )));
                    }
                }

                upstreams.push(gen_col.pullback(&adjoint)?);
            }
            if eta_total > 0.0 {
                let denom = (1.0 - eta_total) * (1.0 - eta_total);
                extra_err_bound /= denom;
                if !extra_err_bound.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "OlsModel::estimate_columns: nonlinear-adjusted Stage-2 scalar error bound overflowed"
                            .to_owned(),
                    ));
                }
            }
        }

        let total_err = parts.beta_err + extra_err_bound;
        if !total_err.is_finite() {
            return Err(SoError::NumericalInstability(
                "OlsModel::estimate_columns: scalar error bound overflowed".to_owned(),
            ));
        }
        let mut total_est = Estimate::from_contributions_two_part(
            rows,
            parts.beta_hi,
            parts.beta_lo,
            total_err,
            &parts.signed,
            &label_str,
        )?;
        match parts.cr0 {
            Cr0Estimability::Estimable => {}
            Cr0Estimability::StructuralDependence(reason) => {
                total_est = total_est.with_cr0_restriction(reason, 1)?;
            }
            Cr0Estimability::NumericalUncertainty(reason) => {
                total_est = total_est.with_cr0_numerical_uncertainty(reason)?;
            }
        }
        for upstream in &upstreams {
            total_est = total_est.try_add_upstream(upstream)?;
        }

        Ok(total_est)
    }
}
