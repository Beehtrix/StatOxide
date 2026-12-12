//! Internal numerical, linear-algebra, covariance, inference, and serialization helpers
//! shared across `so-panel` modules.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{
    Alternative, CoefficientRow, ConfInt, HypothesisTest, SoError, SoResult, SummaryTable,
    validate_finite_slice, validate_non_empty,
};
use so_dist::{ChiSquared, ContinuousDist, FisherF, Normal, StudentT};
use so_linalg::{
    CholeskySolver, LuSolver, Mat, MatRef, SvdSolver, SymEigSolver, mat_from_row_major,
    mat_to_row_major, validate_finite_mat,
};
use so_reg::{ClusterSpec, VcovRequest, compute_sandwich_vcov};

use crate::panel::PanelVcovSpec;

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

/// Invert a symmetric matrix with Cholesky -> LU -> SVD pseudoinverse fallback.
pub(crate) fn invert_symmetric(a: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    if a.nrows() != a.ncols() || a.nrows() == 0 {
        return Err(SoError::InvalidInput(
            "invert_symmetric requires a non-empty square matrix".to_owned(),
        ));
    }
    validate_finite_mat("matrix", a)?;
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

/// Symmetric positive-eigenvalue Moore–Penrose pseudoinverse and its numerical rank.
pub(crate) fn psd_pinv_with_rank(a: MatRef<'_, f64>, rel_tol: f64) -> SoResult<(Mat<f64>, usize)> {
    let d = a.nrows();
    if d == 0 || a.ncols() != d {
        return Err(SoError::InvalidInput(
            "psd_pinv_with_rank requires a non-empty square matrix".to_owned(),
        ));
    }
    let eig = SymEigSolver::factor(a)?;
    let evals = eig.eigenvalues();
    let evecs = eig.eigenvectors();
    let max_ev = evals.iter().copied().fold(0.0_f64, f64::max);
    if max_ev <= 0.0 || !max_ev.is_finite() {
        return Ok((Mat::<f64>::zeros(d, d), 0));
    }
    let thresh = rel_tol * max_ev;
    let mut rank = 0usize;
    let mut pinv = Mat::<f64>::zeros(d, d);
    for (k, &ev) in evals.iter().enumerate() {
        if ev > thresh {
            rank += 1;
            let inv_ev = 1.0 / ev;
            for j in 0..d {
                let ujk = evecs[(j, k)] * inv_ev;
                for i in j..d {
                    let prod = evecs[(i, k)] * ujk;
                    pinv[(i, j)] += prod;
                    if i != j {
                        pinv[(j, i)] += prod;
                    }
                }
            }
        }
    }
    Ok((pinv, rank))
}

/// Extract column vectors from a matrix for [`so_linalg::HdfeSpec::demean_columns`].
pub(crate) fn mat_to_col_vecs(x: MatRef<'_, f64>) -> Vec<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let mut cols = Vec::with_capacity(p);
    for j in 0..p {
        let mut col = Vec::with_capacity(n);
        for i in 0..n {
            col.push(x[(i, j)]);
        }
        cols.push(col);
    }
    cols
}

/// Assemble a [`Mat<f64>`] from equal-length column vectors.
pub(crate) fn mat_from_col_vecs(cols: &[Vec<f64>], n_rows: usize) -> Mat<f64> {
    let p = cols.len();
    Mat::from_fn(n_rows, p, |i, j| cols[j][i])
}

/// Count distinct `usize` identifiers deterministically.
pub(crate) fn count_distinct(ids: &[usize]) -> usize {
    let set: BTreeSet<usize> = ids.iter().copied().collect();
    set.len()
}

/// Check whether fixed-effect dimension `fe` is strictly nested within cluster dimension `cluster`
/// (every unique FE level maps to exactly one cluster label).
pub(crate) fn is_fe_nested_in_cluster(fe: &[usize], cluster: &[usize]) -> bool {
    if fe.len() != cluster.len() || fe.is_empty() {
        return false;
    }
    let mut map: BTreeMap<usize, usize> = BTreeMap::new();
    for (&f, &c) in fe.iter().zip(cluster.iter()) {
        if let Some(&prev) = map.get(&f) {
            if prev != c {
                return false;
            }
        } else {
            map.insert(f, c);
        }
    }
    true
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

/// Validate significance level `alpha` lies strictly in `(0, 1)`.
pub(crate) fn validate_alpha(alpha: f64) -> SoResult<()> {
    if !alpha.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "alpha".to_owned(),
            index: 0,
        });
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "significance level alpha must lie strictly in (0, 1), got {alpha}"
        )));
    }
    Ok(())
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

/// Extract standard errors $\sqrt{\max(V_{jj}, 0)}$ from covariance diagonal.
pub(crate) fn std_errors_from_vcov(vcov: MatRef<'_, f64>) -> Vec<f64> {
    let p = vcov.nrows().min(vcov.ncols());
    (0..p).map(|j| vcov[(j, j)].max(0.0).sqrt()).collect()
}

/// Two-sided standard normal p-value from a z-statistic.
pub(crate) fn normal_two_sided_p(z: f64) -> f64 {
    if !z.is_finite() {
        return 1.0;
    }
    let dist = Normal::standard();
    (2.0 * dist.sf(z.abs())).clamp(0.0, 1.0)
}

/// Upper-tail $\chi^2$ p-value.
pub(crate) fn chi2_sf(stat: f64, df: f64) -> SoResult<f64> {
    let dist = ChiSquared::new(df)?;
    Ok(dist.sf(stat.max(0.0)).clamp(0.0, 1.0))
}

/// Upper-tail $F$ p-value.
pub(crate) fn f_sf(stat: f64, df1: f64, df2: f64) -> SoResult<f64> {
    let dist = FisherF::new(df1, df2)?;
    Ok(dist.sf(stat.max(0.0)).clamp(0.0, 1.0))
}

/// Compute asymptotic normal z-statistics, two-sided p-values, and `(1 - alpha)` CIs.
pub(crate) fn normal_inference(
    params: &[f64],
    std_errors: &[f64],
    alpha: f64,
) -> SoResult<(Vec<f64>, Vec<f64>, Vec<ConfInt>)> {
    validate_alpha(alpha)?;
    let level = 1.0 - alpha;
    let dist = Normal::standard();
    let z_crit = dist.ppf(1.0 - 0.5 * alpha);
    let mut z_vals = Vec::with_capacity(params.len());
    let mut p_vals = Vec::with_capacity(params.len());
    let mut cis = Vec::with_capacity(params.len());

    for (&est, &se) in params.iter().zip(std_errors.iter()) {
        if se > 0.0 && se.is_finite() && est.is_finite() {
            let z = est / se;
            let p = (2.0 * dist.sf(z.abs())).clamp(0.0, 1.0);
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
    validate_alpha(alpha)?;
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

/// Compute covariance via `so_reg::compute_sandwich_vcov` from a [`PanelVcovSpec`].
pub(crate) struct SandwichInputs<'a> {
    pub(crate) bread: MatRef<'a, f64>,
    pub(crate) scores: MatRef<'a, f64>,
    pub(crate) spec: &'a PanelVcovSpec,
    pub(crate) df_resid: f64,
    pub(crate) sigma2: Option<f64>,
    pub(crate) hat_diag: Option<&'a [f64]>,
}

/// Dispatch [`PanelVcovSpec`] to [`so_reg::compute_sandwich_vcov`] and return `(vcov, t_df)`.
pub(crate) fn compute_panel_vcov(inp: &SandwichInputs<'_>) -> SoResult<(Mat<f64>, Option<f64>)> {
    let kind = inp.spec.to_vcov_kind();
    let mut req = VcovRequest::new(kind, inp.df_resid);
    if let Some(s2) = inp.sigma2 {
        req = req.with_sigma2(s2);
    }
    if let Some(h) = inp.hat_diag {
        req = req.with_hat_diag(h);
    }

    match inp.spec {
        PanelVcovSpec::OneWayCluster { clusters, .. } => {
            let g = count_distinct(clusters);
            req = req.with_cluster(ClusterSpec::OneWay(clusters));
            let vcov = compute_sandwich_vcov(inp.bread, inp.scores, &req)?;
            Ok((vcov, Some((g.saturating_sub(1)).max(1) as f64)))
        }
        PanelVcovSpec::MultiWayCluster {
            clusters, clip_psd, ..
        } => {
            let slices: Vec<&[usize]> = clusters.iter().map(Vec::as_slice).collect();
            let min_g = clusters
                .iter()
                .map(|c| count_distinct(c))
                .min()
                .unwrap_or(2);
            req = req
                .with_cluster(ClusterSpec::MultiWay(slices))
                .with_clip_psd(*clip_psd);
            let vcov = compute_sandwich_vcov(inp.bread, inp.scores, &req)?;
            Ok((vcov, Some((min_g.saturating_sub(1)).max(1) as f64)))
        }
        PanelVcovSpec::DriscollKraay { time_ids, lags } => {
            let t_cnt = count_distinct(time_ids);
            req = req.with_cluster(ClusterSpec::DriscollKraay {
                time_ids,
                lags: *lags,
            });
            let vcov = compute_sandwich_vcov(inp.bread, inp.scores, &req)?;
            Ok((vcov, Some((t_cnt.saturating_sub(1)).max(1) as f64)))
        }
        _ => {
            let vcov = compute_sandwich_vcov(inp.bread, inp.scores, &req)?;
            let df_t = if inp.df_resid.is_finite() && inp.df_resid > 0.0 {
                Some(inp.df_resid)
            } else {
                None
            };
            Ok((vcov, df_t))
        }
    }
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

/// Linear Wald test $H_0: R \beta = q$ (F-test if `df_resid` is `Some`, else $\chi^2$).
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
            "Wald test requires at least one restriction row".to_owned(),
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

    let (pinv, rank) = psd_pinv_with_rank(rvr.as_ref(), 1e-10)?;
    if rank == 0 {
        return Err(SoError::SingularMatrix(
            "Wald test covariance block R V R' has numerical rank 0".to_owned(),
        ));
    }
    let w_stat = quad_form(&diff, pinv.as_ref()).max(0.0);
    let rf = rank as f64;

    if let Some(dfr) = df_resid
        && dfr.is_finite()
        && dfr > 0.0
    {
        let f_stat = w_stat / rf;
        let p_val = f_sf(f_stat, rf, dfr)?;
        Ok(HypothesisTest {
            test_name: "Wald F-test".to_owned(),
            statistic: f_stat,
            p_value: p_val,
            df: Some(rf),
            alternative: Alternative::Greater,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        })
    } else {
        let p_val = chi2_sf(w_stat, rf)?;
        Ok(HypothesisTest {
            test_name: "Wald chi-squared test".to_owned(),
            statistic: w_stat,
            p_value: p_val,
            df: Some(rf),
            alternative: Alternative::Greater,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        })
    }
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
