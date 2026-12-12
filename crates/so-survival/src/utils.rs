//! Internal validation, linear algebra, statistical inference, and serialization
//! utilities shared across `so-survival` modules.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{
    CoefficientRow, ColumnView, ConfInt, SoError, SoResult, SummaryTable, TableView,
    validate_finite_slice, validate_non_empty,
};
use so_dist::{ChiSquared, ContinuousDist};
use so_linalg::{
    CholeskySolver, Mat, MatRef, SymEigSolver, col_ref_from_slice, mat_from_row_major,
    mat_to_row_major, validate_finite_mat,
};
use so_special::{log_norm_sf, norm_ppf, norm_sf};

/// Exact value of $\frac{1}{2} \ln(2\pi)$.
pub(crate) const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// Serde adapter serializing a [`Mat<f64>`] as `(nrows, ncols, row_major_data)`.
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

/// Validate a non-empty, finite survival duration slice.
///
/// Rejects negative durations always, and rejects zero durations when `strictly_positive` is `true`.
pub(crate) fn validate_durations(
    name: &str,
    durations: &[f64],
    strictly_positive: bool,
) -> SoResult<()> {
    validate_non_empty(name, durations)?;
    validate_finite_slice(name, durations)?;
    for (idx, &t) in durations.iter().enumerate() {
        if strictly_positive {
            if t <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{name}[{idx}] must be strictly positive, got {t}"
                )));
            }
        } else if t < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "{name}[{idx}] must be non-negative, got {t}"
            )));
        }
    }
    Ok(())
}

/// Validate optional non-negative case weights with positive total weight.
///
/// Returns an owned `Vec<f64>` of length `n` (filled with `1.0` when `weights` is `None`).
pub(crate) fn validate_weights_opt(n: usize, weights: Option<&[f64]>) -> SoResult<Vec<f64>> {
    match weights {
        None => Ok(vec![1.0_f64; n]),
        Some(w) => {
            if w.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "survival case weights".to_owned(),
                    expected: n,
                    actual: w.len(),
                });
            }
            validate_finite_slice("weights", w)?;
            let mut sum = 0.0_f64;
            for (idx, &wi) in w.iter().enumerate() {
                if wi < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "weights[{idx}] must be non-negative, got {wi}"
                    )));
                }
                sum += wi;
            }
            if !sum.is_finite() || sum <= 0.0 {
                return Err(SoError::InvalidInput(
                    "sum of case weights must be strictly positive".to_owned(),
                ));
            }
            Ok(w.to_vec())
        }
    }
}

/// Validate significance level `alpha` strictly inside `(0, 1)`.
pub(crate) fn validate_alpha(alpha: f64) -> SoResult<()> {
    if !alpha.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "alpha".to_owned(),
            index: 0,
        });
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "alpha must lie strictly in (0, 1), got {alpha}"
        )));
    }
    Ok(())
}

/// Validate `(x, durations, events)` dimensions, finiteness, and duration positivity.
pub(crate) fn validate_design_survival(
    x: MatRef<'_, f64>,
    durations: &[f64],
    events: &[bool],
    strictly_positive: bool,
    allow_zero_cols: bool,
) -> SoResult<()> {
    validate_durations("durations", durations, strictly_positive)?;
    let n = durations.len();
    if events.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "events".to_owned(),
            expected: n,
            actual: events.len(),
        });
    }
    if x.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: "design matrix rows".to_owned(),
            expected: n,
            actual: x.nrows(),
        });
    }
    if !allow_zero_cols && x.ncols() == 0 {
        return Err(SoError::InvalidInput(
            "design matrix must have at least one covariate column".to_owned(),
        ));
    }
    validate_finite_mat("x", x)?;
    Ok(())
}

/// Resolve explicit column names or generate default `x0, x1, ...` labels.
pub(crate) fn resolve_col_names(p: usize, provided: Option<&[String]>) -> SoResult<Vec<String>> {
    match provided {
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

/// Two-sided standard normal critical value $z_{1 - \alpha/2}$.
#[inline]
pub(crate) fn z_critical(alpha: f64) -> f64 {
    norm_ppf(1.0 - 0.5 * alpha)
}

/// Upper-tail $\chi^2$ survival probability $P(\chi^2_{\text{df}} \ge \text{stat})$.
pub(crate) fn chisq_sf(stat: f64, df: f64) -> SoResult<f64> {
    if !stat.is_finite() {
        return Ok(if stat.is_sign_positive() && stat.is_infinite() {
            0.0
        } else {
            f64::NAN
        });
    }
    if stat <= 0.0 {
        return Ok(1.0);
    }
    let dist = ChiSquared::new(df)?;
    Ok(dist.sf(stat).clamp(0.0, 1.0))
}

/// Extract parameter standard errors $\sqrt{\max(V_{jj}, 0)}$ from a covariance matrix.
pub(crate) fn std_errors_from_vcov(vcov: MatRef<'_, f64>) -> Vec<f64> {
    let p = vcov.nrows().min(vcov.ncols());
    (0..p).map(|j| vcov[(j, j)].max(0.0).sqrt()).collect()
}

/// Build Wald $z$-statistics, two-sided normal $p$-values, and $(1 - \alpha)$ CIs.
pub(crate) fn build_wald_inference(
    estimates: &[f64],
    std_errors: &[f64],
    alpha: f64,
) -> SoResult<(Vec<f64>, Vec<f64>, Vec<ConfInt>)> {
    validate_alpha(alpha)?;
    let p = estimates.len();
    let z_crit = z_critical(alpha);
    let level = 1.0 - alpha;

    let mut z_values = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);
    let mut conf_int = Vec::with_capacity(p);

    for (&est, &se) in estimates.iter().zip(std_errors.iter()) {
        let (z, pv) = if se > 0.0 && se.is_finite() {
            let zv = est / se;
            let pval = (2.0 * norm_sf(zv.abs())).clamp(0.0, 1.0);
            (zv, pval)
        } else {
            (0.0, 1.0)
        };
        let half_w = if se.is_finite() && se >= 0.0 {
            z_crit * se
        } else {
            0.0
        };
        z_values.push(z);
        p_values.push(pv);
        conf_int.push(ConfInt::new(est - half_w, est + half_w, level)?);
    }

    Ok((z_values, p_values, conf_int))
}

/// Symmetrize a square matrix in place by averaging off-diagonal pairs.
pub(crate) fn symmetrize(m: &mut Mat<f64>) {
    let p = m.nrows();
    for j in 0..p {
        for i in (j + 1)..p {
            let avg = 0.5 * (m[(i, j)] + m[(j, i)]);
            m[(i, j)] = avg;
            m[(j, i)] = avg;
        }
    }
}

/// Dense matrix-matrix product $A B$.
pub(crate) fn mat_mul(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    let mut out = Mat::<f64>::zeros(m, n);
    for j in 0..n {
        for l in 0..k {
            let b_lj = b[(l, j)];
            if b_lj != 0.0 {
                for i in 0..m {
                    out[(i, j)] += a[(i, l)] * b_lj;
                }
            }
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
            for (i, slot) in out.iter_mut().enumerate().take(m) {
                *slot += a[(i, j)] * vj;
            }
        }
    }
    out
}

/// Symmetric quadratic form $v^\top M v$.
pub(crate) fn quad_form(v: &[f64], m: MatRef<'_, f64>) -> f64 {
    let p = v.len();
    let mut acc = 0.0_f64;
    for i in 0..p {
        let vi = v[i];
        if vi == 0.0 {
            continue;
        }
        let mut row_dot = 0.0_f64;
        for (j, &vj) in v.iter().enumerate() {
            row_dot += m[(i, j)] * vj;
        }
        acc += vi * row_dot;
    }
    acc
}

/// Invert a symmetric positive-semidefinite information matrix, returning `(inverse, effective_rank)`.
///
/// Uses exact Cholesky inversion when strictly positive definite, falling back to symmetric
/// eigendecomposition Moore–Penrose pseudoinverse on positive eigenvalues exceeding
/// `1e-12 * max_eig`.
pub(crate) fn invert_info_matrix(info: MatRef<'_, f64>) -> SoResult<(Mat<f64>, usize)> {
    let p = info.nrows();
    if p == 0 {
        return Ok((Mat::<f64>::zeros(0, 0), 0));
    }
    let sym = Mat::from_fn(p, p, |i, j| 0.5 * (info[(i, j)] + info[(j, i)]));
    if let Ok(chol) = CholeskySolver::factor(sym.as_ref()) {
        let mut inv = chol.inverse();
        symmetrize(&mut inv);
        if inv.as_ref().is_all_finite() {
            return Ok((inv, p));
        }
    }

    let eig = SymEigSolver::factor(sym.as_ref())?;
    let evals = eig.eigenvalues();
    let evecs = eig.eigenvectors();
    let max_ev = evals.iter().copied().fold(0.0_f64, f64::max);
    if max_ev <= 0.0 || !max_ev.is_finite() {
        return Err(SoError::SingularMatrix(
            "information matrix has no positive eigenvalues".to_owned(),
        ));
    }
    let tol = (p as f64) * 1e-12 * max_ev;
    let mut rank = 0usize;
    let mut inv = Mat::<f64>::zeros(p, p);
    for (k, &ev) in evals.iter().enumerate() {
        if ev > tol {
            rank += 1;
            let inv_ev = 1.0 / ev;
            for j in 0..p {
                let u_jk = evecs[(j, k)] * inv_ev;
                for i in 0..p {
                    inv[(i, j)] += evecs[(i, k)] * u_jk;
                }
            }
        }
    }
    symmetrize(&mut inv);
    Ok((inv, rank))
}

/// Solve $(I + \delta I_p) \Delta = g$ for Newton–Raphson ascent on a concave log-likelihood.
///
/// Uses Cholesky directly when $I$ is strictly SPD, otherwise applies escalating Levenberg–Marquardt
/// diagonal damping so the returned step is always a strict ascent direction ($g^\top \Delta > 0$).
pub(crate) fn solve_damped_spd(info: MatRef<'_, f64>, rhs: &[f64]) -> SoResult<Vec<f64>> {
    let p = info.nrows();
    if p == 0 {
        return Ok(Vec::new());
    }
    let sym = Mat::from_fn(p, p, |i, j| 0.5 * (info[(i, j)] + info[(j, i)]));
    let rhs_col = col_ref_from_slice(rhs);

    if let Ok(chol) = CholeskySolver::factor(sym.as_ref()) {
        let sol = chol.solve(rhs_col)?;
        let out: Vec<f64> = sol.iter().copied().collect();
        if out.iter().all(|v| v.is_finite()) {
            return Ok(out);
        }
    }

    let max_diag = (0..p).map(|i| sym[(i, i)].abs()).fold(1.0_f64, f64::max);
    let mut damp = 1e-8 * max_diag;
    let mut damped = sym;
    for _ in 0..16 {
        for i in 0..p {
            damped[(i, i)] += damp;
        }
        if let Ok(chol) = CholeskySolver::factor(damped.as_ref()) {
            let sol = chol.solve(rhs_col)?;
            let out: Vec<f64> = sol.iter().copied().collect();
            if out.iter().all(|v| v.is_finite()) {
                return Ok(out);
            }
        }
        damp *= 10.0;
    }

    // Spectral fallback ensuring strict ascent along positive-curvature directions.
    let (inv, _) = invert_info_matrix(info)?;
    Ok(mat_vec_mul(inv.as_ref(), rhs))
}

/// Inputs bundled for constructing a formatted [`SummaryTable`].
pub(crate) struct SummarySpec<'a> {
    pub(crate) title: &'a str,
    pub(crate) metadata: Vec<(String, String)>,
    pub(crate) col_names: &'a [String],
    pub(crate) estimates: &'a [f64],
    pub(crate) std_errors: &'a [f64],
    pub(crate) z_values: &'a [f64],
    pub(crate) p_values: &'a [f64],
    pub(crate) conf_int: &'a [ConfInt],
    pub(crate) notes: Vec<String>,
}

/// Assemble a standardized [`SummaryTable`] from coefficient vectors and metadata.
pub(crate) fn build_summary_table(spec: &SummarySpec<'_>) -> SummaryTable {
    let mut table = SummaryTable::new(spec.title);
    table.metadata = spec.metadata.clone();
    table.notes = spec.notes.clone();
    for i in 0..spec.estimates.len() {
        let name = spec
            .col_names
            .get(i)
            .cloned()
            .unwrap_or_else(|| format!("x{i}"));
        table.rows.push(CoefficientRow {
            name,
            estimate: spec.estimates[i],
            std_error: spec.std_errors[i],
            statistic: spec.z_values[i],
            p_value: spec.p_values[i],
            conf_int: spec.conf_int[i],
        });
    }
    table
}

/// Extract a boolean event indicator column from a [`TableView`].
///
/// Accepts `Bool`, `I64` (`0`/`1`), or `F64` (`0.0`/`1.0`) columns.
pub(crate) fn extract_event_column(table: &TableView<'_>, event_col: &str) -> SoResult<Vec<bool>> {
    match table.column(event_col)? {
        ColumnView::Bool(vals) => Ok(vals.to_vec()),
        ColumnView::I64(vals) => {
            let mut out = Vec::with_capacity(vals.len());
            for (idx, &v) in vals.iter().enumerate() {
                match v {
                    0 => out.push(false),
                    1 => out.push(true),
                    _ => {
                        return Err(SoError::InvalidInput(format!(
                            "event column `{event_col}`[{idx}] must be 0 or 1, got {v}"
                        )));
                    }
                }
            }
            Ok(out)
        }
        ColumnView::F64(vals) => {
            let mut out = Vec::with_capacity(vals.len());
            for (idx, &v) in vals.iter().enumerate() {
                if !v.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: event_col.to_owned(),
                        index: idx,
                    });
                }
                if v == 0.0 {
                    out.push(false);
                } else if v == 1.0 {
                    out.push(true);
                } else {
                    return Err(SoError::InvalidInput(format!(
                        "event column `{event_col}`[{idx}] must be 0.0 or 1.0, got {v}"
                    )));
                }
            }
            Ok(out)
        }
        other => Err(SoError::InvalidInput(format!(
            "event column `{event_col}` has unsupported type `{}`; expected bool, i64, or f64",
            other.dtype_name()
        ))),
    }
}

/// Overflow- and underflow-safe derivative $\frac{d}{dz} \ln \Phi(-z) = -\frac{\phi(z)}{\Phi(-z)}$.
///
/// Uses `log_norm_sf` for $z \le 25$ and Laplace's exact continued fraction for $z > 25$.
#[inline]
pub(crate) fn log_norm_sf_deriv(z: f64) -> f64 {
    if z > 25.0 {
        // Laplace continued fraction: phi(z) / Phi(-z) = z + 1/(z + 2/(z + 3/(z + ...)))
        let mut cf = z;
        for k in (1..=8).rev() {
            cf = z + (k as f64) / cf;
        }
        -cf
    } else {
        let log_phi = -HALF_LN_2PI - 0.5 * z * z;
        let log_sf = log_norm_sf(z);
        -(log_phi - log_sf).exp()
    }
}

/// Overflow- and underflow-safe derivative $\frac{d}{dz} \ln \Phi(z) = +\frac{\phi(z)}{\Phi(z)}$.
#[inline]
pub(crate) fn log_norm_cdf_deriv(z: f64) -> f64 {
    -log_norm_sf_deriv(-z)
}
