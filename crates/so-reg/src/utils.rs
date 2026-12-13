//! Internal numerical, linear-algebra, serialization, and inference helpers shared
//! across `so-reg` modules.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{
    Alternative, CoefficientRow, ConfInt, HypothesisTest, SoError, SoResult, SummaryTable,
    validate_finite_slice, validate_non_empty,
};
use so_dist::{ChiSquared, ContinuousDist, FisherF, Normal, StudentT};
use so_linalg::{
    CholeskySolver, LuSolver, Mat, MatRef, SvdSolver, col_ref_from_slice, mat_from_row_major,
    mat_to_row_major, validate_finite_mat,
};
use so_special::{log_ndtr, log_norm_sf, norm_ppf, norm_sf};

/// Exact $\frac{1}{2} \ln(2 \pi)$.
pub(crate) const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// Exact $1 / \sqrt{2 \pi}$.
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Exact $\Phi^{-1}(0.75)$ used for Gaussian-consistent MAD scaling.
const NORM_Q75: f64 = 0.674_489_750_196_081_7;

/// Serde helper for owned [`Mat<f64>`] fields.
pub(crate) mod serde_mat {
    use super::*;

    pub(crate) fn serialize<S>(mat: &Mat<f64>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let payload = (mat.nrows(), mat.ncols(), mat_to_row_major(mat.as_ref()));
        payload.serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D>(deserializer: D) -> Result<Mat<f64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let (nrows, ncols, data) = <(usize, usize, Vec<f64>)>::deserialize(deserializer)?;
        mat_from_row_major(&data, nrows, ncols).map_err(serde::de::Error::custom)
    }
}

/// Serde helper for optional owned [`Mat<f64>`] fields.
pub(crate) mod serde_opt_mat {
    use super::*;

    pub(crate) fn serialize<S>(mat: &Option<Mat<f64>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let payload = mat
            .as_ref()
            .map(|m| (m.nrows(), m.ncols(), mat_to_row_major(m.as_ref())));
        payload.serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D>(deserializer: D) -> Result<Option<Mat<f64>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let payload = Option::<(usize, usize, Vec<f64>)>::deserialize(deserializer)?;
        payload
            .map(|(nrows, ncols, data)| {
                mat_from_row_major(&data, nrows, ncols).map_err(serde::de::Error::custom)
            })
            .transpose()
    }
}

/// Standard normal density $\phi(z)$.
#[inline]
pub(crate) fn norm_pdf(z: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Tail-accurate inverse Mills ratio $\lambda(z) = \phi(z) / \Phi(z)$ without `0/0` underflow.
#[inline]
pub(crate) fn inverse_mills_ratio(z: f64) -> f64 {
    if z > 30.0 {
        return 0.0;
    }
    let log_phi = -0.5 * z * z - HALF_LN_2PI;
    let log_cdf = log_ndtr(z);
    let diff = log_phi - log_cdf;
    if diff.is_finite() {
        diff.exp()
    } else if z < 0.0 {
        -z - 1.0 / z
    } else {
        0.0
    }
}

/// Tail-accurate upper-tail hazard ratio $\phi(z) / (1 - \Phi(z))$.
#[inline]
pub(crate) fn upper_mills_ratio(z: f64) -> f64 {
    if z < -30.0 {
        return 0.0;
    }
    let log_phi = -0.5 * z * z - HALF_LN_2PI;
    let log_sf = log_norm_sf(z);
    let diff = log_phi - log_sf;
    if diff.is_finite() {
        diff.exp()
    } else if z > 0.0 {
        z + 1.0 / z
    } else {
        0.0
    }
}

/// Dense matrix product $A B$.
pub(crate) fn mat_mul(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    let mut out = Mat::<f64>::zeros(m, n);
    for j in 0..n {
        for l in 0..k {
            let blj = b[(l, j)];
            if blj != 0.0 {
                for i in 0..m {
                    out[(i, j)] += a[(i, l)] * blj;
                }
            }
        }
    }
    out
}

/// Dense matrix product $A B^\top$.
pub(crate) fn mat_mul_t(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.nrows();
    let mut out = Mat::<f64>::zeros(m, n);
    for j in 0..n {
        for l in 0..k {
            let bjl = b[(j, l)];
            if bjl != 0.0 {
                for i in 0..m {
                    out[(i, j)] += a[(i, l)] * bjl;
                }
            }
        }
    }
    out
}

/// Dense matrix product $A^\top B$.
pub(crate) fn mat_t_mul(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let k = a.nrows();
    let m = a.ncols();
    let n = b.ncols();
    let mut out = Mat::<f64>::zeros(m, n);
    for j in 0..n {
        for i in 0..m {
            let mut acc = 0.0_f64;
            for l in 0..k {
                acc += a[(l, i)] * b[(l, j)];
            }
            out[(i, j)] = acc;
        }
    }
    out
}

/// Dense matrix-vector product $A v$.
pub(crate) fn mat_vec_mul(a: MatRef<'_, f64>, v: &[f64]) -> Vec<f64> {
    let m = a.nrows();
    let n = a.ncols();
    let mut out = vec![0.0_f64; m];
    for (j, &vj) in v.iter().enumerate().take(n) {
        if vj != 0.0 {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot += a[(i, j)] * vj;
            }
        }
    }
    out
}

/// Dense transposed matrix-vector product $A^\top v$.
pub(crate) fn mat_t_vec_mul(a: MatRef<'_, f64>, v: &[f64]) -> Vec<f64> {
    let m = a.nrows();
    let n = a.ncols();
    let mut out = vec![0.0_f64; n];
    for (j, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for (i, &vi) in v.iter().enumerate().take(m) {
            acc += a[(i, j)] * vi;
        }
        *slot = acc;
    }
    out
}

/// Symmetrize a square matrix in place.
pub(crate) fn symmetrize(m: &mut Mat<f64>) {
    let d = m.nrows();
    for j in 0..d {
        for i in (j + 1)..d {
            let avg = 0.5 * (m[(i, j)] + m[(j, i)]);
            m[(i, j)] = avg;
            m[(j, i)] = avg;
        }
    }
}

/// Quadratic form $v^\top M v$.
pub(crate) fn quad_form(v: &[f64], m: MatRef<'_, f64>) -> f64 {
    let d = v.len();
    let mut acc = 0.0_f64;
    for (j, &vj) in v.iter().enumerate().take(d) {
        if vj != 0.0 {
            let mut col_dot = 0.0_f64;
            for (i, &vi) in v.iter().enumerate().take(d) {
                col_dot += vi * m[(i, j)];
            }
            acc += col_dot * vj;
        }
    }
    acc
}

/// Invert a symmetric information / Hessian matrix with SPD Cholesky -> LU -> SVD pseudoinverse fallback.
pub(crate) fn invert_symmetric_matrix(a: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    if a.nrows() != a.ncols() || a.nrows() == 0 {
        return Err(SoError::InvalidInput(
            "invert_symmetric_matrix requires a non-empty square matrix".to_owned(),
        ));
    }
    validate_finite_mat("information", a)?;
    let d = a.nrows();
    let sym = Mat::from_fn(d, d, |i, j| 0.5 * (a[(i, j)] + a[(j, i)]));
    if let Ok(chol) = CholeskySolver::factor(sym.as_ref()) {
        let mut inv = chol.inverse();
        symmetrize(&mut inv);
        return Ok(inv);
    }
    if let Ok(lu) = LuSolver::factor(sym.as_ref()) {
        let mut inv = lu.inverse();
        symmetrize(&mut inv);
        return Ok(inv);
    }
    let svd = SvdSolver::factor_thin(sym.as_ref())?;
    let mut inv = svd.pinv(None);
    symmetrize(&mut inv);
    Ok(inv)
}

/// Validate design matrix `x` and response vector `y`, returning `(n_obs, n_features)`.
pub(crate) fn validate_xy(
    context: &str,
    x: MatRef<'_, f64>,
    y: &[f64],
) -> SoResult<(usize, usize)> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: design matrix must be non-empty, got {n}x{p}"
        )));
    }
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} response y"),
            expected: n,
            actual: y.len(),
        });
    }
    validate_finite_mat("x", x)?;
    validate_finite_slice("y", y)?;
    Ok((n, p))
}

/// Resolve optional column names or generate `["x0", "x1", ...]`.
pub(crate) fn resolve_col_names(p: usize, col_names: Option<&[String]>) -> SoResult<Vec<String>> {
    match col_names {
        Some(names) => {
            if names.len() != p {
                return Err(SoError::DimensionMismatch {
                    context: "col_names".to_owned(),
                    expected: p,
                    actual: names.len(),
                });
            }
            Ok(names.to_vec())
        }
        None => Ok((0..p).map(|j| format!("x{j}")).collect()),
    }
}

/// Return `true` if any column of `x` is a non-zero constant vector (intercept column).
pub(crate) fn has_constant_column(x: MatRef<'_, f64>) -> bool {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 {
        return false;
    }
    for j in 0..p {
        let first = x[(0, j)];
        if first.abs() <= 1e-12 {
            continue;
        }
        let tol = 1e-12 * first.abs().max(1.0);
        let mut is_const = true;
        for i in 1..n {
            if (x[(i, j)] - first).abs() > tol {
                is_const = false;
                break;
            }
        }
        if is_const {
            return true;
        }
    }
    false
}

/// Extract standard errors $\sqrt{\max(V_{jj}, 0)}$ from covariance matrix diagonal.
pub(crate) fn std_errors_from_vcov(vcov: MatRef<'_, f64>) -> Vec<f64> {
    let p = vcov.nrows().min(vcov.ncols());
    (0..p).map(|j| vcov[(j, j)].max(0.0).sqrt()).collect()
}

/// Compute asymptotic normal z-statistics, two-sided p-values, and `(1 - alpha)` CIs.
pub(crate) fn normal_inference(
    params: &[f64],
    std_errors: &[f64],
    alpha: f64,
) -> SoResult<(Vec<f64>, Vec<f64>, Vec<ConfInt>)> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "significance level alpha must lie in (0, 1), got {alpha}"
        )));
    }
    let level = 1.0 - alpha;
    let z_crit = norm_ppf(1.0 - 0.5 * alpha);
    let mut z_vals = Vec::with_capacity(params.len());
    let mut p_vals = Vec::with_capacity(params.len());
    let mut cis = Vec::with_capacity(params.len());

    for (&est, &se) in params.iter().zip(std_errors.iter()) {
        if se > 0.0 && se.is_finite() && est.is_finite() {
            let z = est / se;
            let p = (2.0 * norm_sf(z.abs())).clamp(0.0, 1.0);
            let half = z_crit * se;
            z_vals.push(z);
            p_vals.push(p);
            cis.push(ConfInt::new(est - half, est + half, level)?);
        } else {
            let safe_est = if est.is_finite() { est } else { 0.0 };
            z_vals.push(0.0);
            p_vals.push(1.0);
            cis.push(ConfInt::new(safe_est, safe_est, level)?);
        }
    }
    Ok((z_vals, p_vals, cis))
}

/// Compute finite-sample Student-t statistics, two-sided p-values, and `(1 - alpha)` CIs.
pub(crate) fn t_inference(
    params: &[f64],
    std_errors: &[f64],
    df: f64,
    alpha: f64,
) -> SoResult<(Vec<f64>, Vec<f64>, Vec<ConfInt>)> {
    if !df.is_finite() || df <= 0.0 {
        return normal_inference(params, std_errors, alpha);
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "significance level alpha must lie in (0, 1), got {alpha}"
        )));
    }
    let level = 1.0 - alpha;
    let t_dist = StudentT::new(df)?;
    let t_crit = t_dist.ppf(1.0 - 0.5 * alpha);
    let mut t_vals = Vec::with_capacity(params.len());
    let mut p_vals = Vec::with_capacity(params.len());
    let mut cis = Vec::with_capacity(params.len());

    for (&est, &se) in params.iter().zip(std_errors.iter()) {
        if se > 0.0 && se.is_finite() && est.is_finite() {
            let t = est / se;
            let p = (2.0 * t_dist.sf(t.abs())).clamp(0.0, 1.0);
            let half = t_crit * se;
            t_vals.push(t);
            p_vals.push(p);
            cis.push(ConfInt::new(est - half, est + half, level)?);
        } else {
            let safe_est = if est.is_finite() { est } else { 0.0 };
            t_vals.push(0.0);
            p_vals.push(1.0);
            cis.push(ConfInt::new(safe_est, safe_est, level)?);
        }
    }
    Ok((t_vals, p_vals, cis))
}

/// Borrowed parameter arrays for assembling a [`SummaryTable`].
pub(crate) struct CoefTableInput<'a> {
    pub(crate) names: &'a [String],
    pub(crate) estimates: &'a [f64],
    pub(crate) std_errors: &'a [f64],
    pub(crate) statistics: &'a [f64],
    pub(crate) p_values: &'a [f64],
    pub(crate) conf_int: &'a [ConfInt],
}

/// Build a standardized [`SummaryTable`].
pub(crate) fn build_summary_table(
    title: &str,
    metadata: Vec<(String, String)>,
    coefs: &CoefTableInput<'_>,
    notes: Vec<String>,
) -> SummaryTable {
    let mut table = SummaryTable::new(title);
    table.metadata = metadata;
    let m = coefs.names.len();
    table.rows.reserve(m);
    for i in 0..m {
        table.rows.push(CoefficientRow {
            name: coefs.names[i].clone(),
            estimate: coefs.estimates[i],
            std_error: coefs.std_errors[i],
            statistic: coefs.statistics[i],
            p_value: coefs.p_values[i],
            conf_int: coefs.conf_int[i],
        });
    }
    table.notes = notes;
    table
}

/// Exact linear Wald test of $H_0: R \beta = q$ (F-test when `df_resid` is `Some`, $\chi^2$ otherwise).
pub(crate) fn wald_linear_test(
    params: &[f64],
    vcov: MatRef<'_, f64>,
    r_mat: MatRef<'_, f64>,
    q_vec: &[f64],
    df_resid: Option<f64>,
) -> SoResult<HypothesisTest> {
    let p = params.len();
    let m = r_mat.nrows();
    if m == 0 {
        return Err(SoError::InvalidInput(
            "Wald test requires at least one restriction row in R".to_owned(),
        ));
    }
    if r_mat.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "Wald test R columns".to_owned(),
            expected: p,
            actual: r_mat.ncols(),
        });
    }
    if q_vec.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "Wald test q length".to_owned(),
            expected: m,
            actual: q_vec.len(),
        });
    }
    validate_finite_mat("R", r_mat)?;
    validate_finite_slice("q", q_vec)?;

    let rb = mat_vec_mul(r_mat, params);
    let diff: Vec<f64> = rb.iter().zip(q_vec.iter()).map(|(&a, &b)| a - b).collect();

    let rv = mat_mul(r_mat, vcov);
    let mut rvr = mat_mul_t(rv.as_ref(), r_mat);
    symmetrize(&mut rvr);

    let chol = CholeskySolver::factor(rvr.as_ref())?;
    let sol = chol.solve(col_ref_from_slice(&diff))?;
    let mut w_stat = 0.0_f64;
    for (i, &di) in diff.iter().enumerate() {
        w_stat += di * sol[i];
    }
    w_stat = w_stat.max(0.0);

    let mf = m as f64;
    if let Some(dfr) = df_resid
        && dfr.is_finite()
        && dfr > 0.0
    {
        let f_stat = w_stat / mf;
        let f_dist = FisherF::new(mf, dfr)?;
        let p_val = f_dist.sf(f_stat).clamp(0.0, 1.0);
        Ok(HypothesisTest {
            test_name: "Wald F-test".to_owned(),
            statistic: f_stat,
            p_value: p_val,
            df: Some(mf),
            alternative: Alternative::Greater,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        })
    } else {
        let chi2 = ChiSquared::new(mf)?;
        let p_val = chi2.sf(w_stat).clamp(0.0, 1.0);
        Ok(HypothesisTest {
            test_name: "Wald chi-squared test".to_owned(),
            statistic: w_stat,
            p_value: p_val,
            df: Some(mf),
            alternative: Alternative::Greater,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        })
    }
}

/// Exact sample median of a non-empty finite slice.
pub(crate) fn median(values: &[f64]) -> SoResult<f64> {
    validate_non_empty("median", values)?;
    validate_finite_slice("median", values)?;
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n.is_multiple_of(2) {
        Ok(0.5 * (sorted[n / 2 - 1] + sorted[n / 2]))
    } else {
        Ok(sorted[n / 2])
    }
}

/// Gaussian-consistent median absolute deviation $\operatorname{median}(|r_i|) / \Phi^{-1}(0.75)$
/// (centered around zero for regression residuals).
pub(crate) fn mad_zero_centered(values: &[f64]) -> SoResult<f64> {
    validate_non_empty("mad", values)?;
    let abs_vals: Vec<f64> = values.iter().map(|&v| v.abs()).collect();
    Ok(median(&abs_vals)? / NORM_Q75)
}

/// R Type-7 linear-interpolated quantile on a non-empty finite slice.
pub(crate) fn quantile_type7(values: &[f64], prob: f64) -> SoResult<f64> {
    validate_non_empty("quantile", values)?;
    validate_finite_slice("quantile", values)?;
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 1 {
        return Ok(sorted[0]);
    }
    let p = prob.clamp(0.0, 1.0);
    let h = p * ((n - 1) as f64);
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let frac = h - (lo as f64);
    Ok(sorted[lo] + frac * (sorted[hi] - sorted[lo]))
}

/// Convenience helper for standard normal two-sided p-value from a z-statistic.
pub(crate) fn two_sided_normal_p(z: f64) -> f64 {
    let dist = Normal::standard();
    (2.0 * dist.sf(z.abs())).clamp(0.0, 1.0)
}
