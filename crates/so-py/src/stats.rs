//! Python bindings (`statoxide.stats`) for `so-stats`.
//!
//! Exposes zero-copy NumPy wrappers with GIL release (`py.detach`) for descriptive &
//! robust statistics, linear/rank/nonlinear correlations, parametric & nonparametric
//! hypothesis tests, multiple-testing corrections, exact & FFT-binned KDE, deterministic
//! resampling, online experimentation (CUPED/CUPAC/mSPRT/group sequential), and
//! distribution-free conformal prediction.

use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use so_core::Alternative;
use so_dist::{ContinuousDist, Normal};
use so_stats::{
    AlphaSpending, BandwidthRule, BootstrapMethod, ConformalIntervals, CupedResult, Kde1d,
    KendallVariant, KernelKind, LeveneCenter, MultipleTestingMethod, PermutationKind,
    PostHocComparison, QuantileMethod, WilcoxonZeroMethod,
};

use crate::numpy_bridge::{
    Array1F64, Array2F64, ScalarOrArray1, extract_bool_vec, vec_bool_to_pyarray1,
    vec_f64_to_pyarray1,
};
use crate::{conf_int_to_dict, hypothesis_test_to_dict, so_err_to_py};

// ============================================================================
// Parsing & marshaling helpers
// ============================================================================

fn parse_alternative(name: &str) -> PyResult<Alternative> {
    match name.to_ascii_lowercase().as_str() {
        "two-sided" | "two_sided" | "two.sided" => Ok(Alternative::TwoSided),
        "less" => Ok(Alternative::Less),
        "greater" => Ok(Alternative::Greater),
        other => Err(PyValueError::new_err(format!(
            "invalid alternative `{other}` (expected 'two-sided', 'less', or 'greater')"
        ))),
    }
}

fn parse_quantile_method(name: &str) -> PyResult<QuantileMethod> {
    match name.to_ascii_lowercase().as_str() {
        "r1" | "1" | "inverted_cdf" => Ok(QuantileMethod::R1),
        "r2" | "2" | "averaged_inverted_cdf" => Ok(QuantileMethod::R2),
        "r3" | "3" | "closest_observation" => Ok(QuantileMethod::R3),
        "r4" | "4" | "interpolated_inverted_cdf" => Ok(QuantileMethod::R4),
        "r5" | "5" | "hazen" => Ok(QuantileMethod::R5),
        "r6" | "6" | "weibull" => Ok(QuantileMethod::R6),
        "r7" | "7" | "linear" => Ok(QuantileMethod::R7),
        "r8" | "8" | "median_unbiased" => Ok(QuantileMethod::R8),
        "r9" | "9" | "normal_unbiased" => Ok(QuantileMethod::R9),
        other => Err(PyValueError::new_err(format!(
            "invalid quantile method `{other}` (expected 'r1'..'r9')"
        ))),
    }
}

fn parse_kendall_variant(name: &str) -> PyResult<KendallVariant> {
    match name.to_ascii_lowercase().as_str() {
        "a" | "tau_a" | "tau-a" => Ok(KendallVariant::TauA),
        "b" | "tau_b" | "tau-b" => Ok(KendallVariant::TauB),
        "c" | "tau_c" | "tau-c" => Ok(KendallVariant::TauC),
        other => Err(PyValueError::new_err(format!(
            "invalid kendall variant `{other}` (expected 'a', 'b', or 'c')"
        ))),
    }
}

fn parse_levene_center(name: &str, proportiontocut: f64) -> PyResult<LeveneCenter> {
    match name.to_ascii_lowercase().as_str() {
        "mean" => Ok(LeveneCenter::Mean),
        "median" => Ok(LeveneCenter::Median),
        "trimmed" => Ok(LeveneCenter::Trimmed(proportiontocut)),
        other => Err(PyValueError::new_err(format!(
            "invalid levene center `{other}` (expected 'mean', 'median', or 'trimmed')"
        ))),
    }
}

fn parse_wilcoxon_zero_method(name: &str) -> PyResult<WilcoxonZeroMethod> {
    match name.to_ascii_lowercase().as_str() {
        "wilcox" => Ok(WilcoxonZeroMethod::Wilcox),
        "pratt" => Ok(WilcoxonZeroMethod::Pratt),
        other => Err(PyValueError::new_err(format!(
            "invalid wilcoxon zero_method `{other}` (expected 'wilcox' or 'pratt')"
        ))),
    }
}

fn parse_mt_method(name: &str, lam: f64) -> PyResult<MultipleTestingMethod> {
    match name.to_ascii_lowercase().as_str() {
        "bonferroni" => Ok(MultipleTestingMethod::Bonferroni),
        "sidak" => Ok(MultipleTestingMethod::Sidak),
        "holm" => Ok(MultipleTestingMethod::Holm),
        "holm_sidak" | "holm-sidak" => Ok(MultipleTestingMethod::HolmSidak),
        "hochberg" => Ok(MultipleTestingMethod::Hochberg),
        "hommel" => Ok(MultipleTestingMethod::Hommel),
        "bh" | "benjamini_hochberg" | "fdr_bh" => Ok(MultipleTestingMethod::BenjaminiHochberg),
        "by" | "benjamini_yekutieli" | "fdr_by" => Ok(MultipleTestingMethod::BenjaminiYekutieli),
        "storey" | "storey_qvalue" | "qvalue" => {
            Ok(MultipleTestingMethod::StoreyQValue { lambda: lam })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid multiple-testing method `{other}`"
        ))),
    }
}

fn parse_kernel_kind(name: &str) -> PyResult<KernelKind> {
    match name.to_ascii_lowercase().as_str() {
        "gaussian" | "normal" => Ok(KernelKind::Gaussian),
        "epanechnikov" => Ok(KernelKind::Epanechnikov),
        "triangular" => Ok(KernelKind::Triangular),
        "biweight" | "quartic" => Ok(KernelKind::Biweight),
        "cosine" => Ok(KernelKind::Cosine),
        "uniform" | "boxcar" => Ok(KernelKind::Uniform),
        other => Err(PyValueError::new_err(format!(
            "invalid KDE kernel `{other}`"
        ))),
    }
}

fn parse_bandwidth_rule(obj: &Bound<'_, PyAny>) -> PyResult<BandwidthRule> {
    if let Ok(val) = obj.extract::<f64>() {
        return Ok(BandwidthRule::Fixed(val));
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.to_ascii_lowercase().as_str() {
            "scott" => Ok(BandwidthRule::Scott),
            "silverman" => Ok(BandwidthRule::Silverman),
            "sheather_jones" | "sheather-jones" | "sj" | "ste" => Ok(BandwidthRule::SheatherJones),
            other => Err(PyValueError::new_err(format!(
                "invalid bandwidth rule `{other}` (expected 'scott', 'silverman', 'sheather_jones', or float)"
            ))),
        };
    }
    Err(PyTypeError::new_err(
        "bandwidth must be a positive float or rule string ('scott', 'silverman', 'sheather_jones')",
    ))
}

fn parse_bootstrap_method(name: &str) -> PyResult<BootstrapMethod> {
    match name.to_ascii_lowercase().as_str() {
        "percentile" => Ok(BootstrapMethod::Percentile),
        "basic" => Ok(BootstrapMethod::Basic),
        "bca" => Ok(BootstrapMethod::Bca),
        "studentized" => Ok(BootstrapMethod::Studentized),
        other => Err(PyValueError::new_err(format!(
            "invalid bootstrap method `{other}` (expected 'percentile', 'basic', 'bca', or 'studentized')"
        ))),
    }
}

fn parse_permutation_kind(name: &str) -> PyResult<PermutationKind> {
    match name.to_ascii_lowercase().as_str() {
        "two_sample" | "two-sample" | "independent" => Ok(PermutationKind::TwoSample),
        "paired" => Ok(PermutationKind::Paired),
        "correlation" => Ok(PermutationKind::Correlation),
        other => Err(PyValueError::new_err(format!(
            "invalid permutation kind `{other}` (expected 'two_sample', 'paired', or 'correlation')"
        ))),
    }
}

fn parse_alpha_spending(name: &str) -> PyResult<AlphaSpending> {
    match name.to_ascii_lowercase().as_str() {
        "obrien_fleming" | "obrien-fleming" | "obf" | "of" => Ok(AlphaSpending::OBrienFleming),
        "pocock" => Ok(AlphaSpending::Pocock),
        other => Err(PyValueError::new_err(format!(
            "invalid alpha spending function `{other}` (expected 'obrien_fleming' or 'pocock')"
        ))),
    }
}

fn extract_groups<'py>(groups: &Bound<'py, PyAny>) -> PyResult<Vec<Array1F64<'py>>> {
    let iter = groups.try_iter()?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        out.push(Array1F64::extract(&elem)?);
    }
    Ok(out)
}

fn extract_2x2_u64(table: &Bound<'_, PyAny>) -> PyResult<[[u64; 2]; 2]> {
    let mat = Array2F64::extract(table)?;
    let m = mat.as_mat_ref()?;
    if m.nrows() != 2 || m.ncols() != 2 {
        return Err(PyValueError::new_err(format!(
            "expected a 2x2 table of non-negative integer counts, got {}x{}",
            m.nrows(),
            m.ncols()
        )));
    }
    let mut out = [[0u64; 2]; 2];
    for r in 0..2 {
        for c in 0..2 {
            let v = m[(r, c)];
            if !v.is_finite() || v < 0.0 || (v - v.round()).abs() > 1e-9 {
                return Err(PyValueError::new_err(format!(
                    "table entry ({r}, {c}) must be a non-negative integer, got {v}"
                )));
            }
            out[r][c] = v.round() as u64;
        }
    }
    Ok(out)
}

fn posthoc_to_pylist<'py>(
    py: Python<'py>,
    rows: Vec<PostHocComparison>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for row in rows {
        let d = PyDict::new(py);
        d.set_item("group_i", row.group_i)?;
        d.set_item("group_j", row.group_j)?;
        d.set_item("mean_diff", row.mean_diff)?;
        d.set_item("std_error", row.std_error)?;
        d.set_item("statistic", row.statistic)?;
        d.set_item("df", row.df)?;
        d.set_item("p_value", row.p_value)?;
        match row.conf_int {
            Some(ci) => d.set_item("conf_int", conf_int_to_dict(py, ci)?)?,
            None => d.set_item("conf_int", py.None())?,
        }
        list.append(d)?;
    }
    Ok(list)
}

fn cuped_to_dict<'py>(py: Python<'py>, res: CupedResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("theta", res.theta)?;
    out.set_item("ate", res.ate)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("raw_ate", res.raw_ate)?;
    out.set_item("raw_std_error", res.raw_std_error)?;
    out.set_item("variance_reduction_pct", res.variance_reduction_pct)?;
    out.set_item("test", hypothesis_test_to_dict(py, res.test)?)?;
    Ok(out)
}

fn conformal_to_dict<'py>(
    py: Python<'py>,
    res: ConformalIntervals,
) -> PyResult<Bound<'py, PyDict>> {
    let mean_width = res.mean_width();
    let out = PyDict::new(py);
    out.set_item("lower", vec_f64_to_pyarray1(py, res.lower))?;
    out.set_item("upper", vec_f64_to_pyarray1(py, res.upper))?;
    out.set_item("quantile", res.quantile)?;
    out.set_item("alpha", res.alpha)?;
    out.set_item("mean_width", mean_width)?;
    Ok(out)
}

// ============================================================================
// 1. Descriptive & robust statistics
// ============================================================================

/// Compute comprehensive univariate descriptive summary statistics.
#[pyfunction]
fn describe<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    let res = py
        .detach(|| so_stats::describe(x_slice))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("count", res.count)?;
    out.set_item("mean", res.mean)?;
    out.set_item("std", res.std)?;
    out.set_item("variance", res.variance)?;
    out.set_item("min", res.min)?;
    out.set_item("q25", res.q25)?;
    out.set_item("median", res.median)?;
    out.set_item("q75", res.q75)?;
    out.set_item("max", res.max)?;
    out.set_item("iqr", res.iqr)?;
    out.set_item("mad", res.mad)?;
    out.set_item("skewness", res.skewness)?;
    out.set_item("kurtosis", res.kurtosis)?;
    Ok(out)
}

/// Compute Hyndman-Fan sample quantile(s) (`r1`..`r9`) for scalar or 1D array `q`.
#[pyfunction]
#[pyo3(signature = (x, q, method = "r7"))]
fn quantile<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    method: &str,
) -> PyResult<Py<PyAny>> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    let q_in = ScalarOrArray1::extract(q)?;
    let qm = parse_quantile_method(method)?;
    match q_in {
        ScalarOrArray1::Scalar(qv) => {
            let val = py
                .detach(|| so_stats::quantile(x_slice, qv, qm))
                .map_err(so_err_to_py)?;
            Ok(val.into_pyobject(py)?.into_any().unbind())
        }
        ScalarOrArray1::Array(q_arr) => {
            let qs = q_arr.as_slice()?;
            let vals = py
                .detach(|| so_stats::quantiles(x_slice, qs, qm))
                .map_err(so_err_to_py)?;
            Ok(vec_f64_to_pyarray1(py, vals).into_any().unbind())
        }
    }
}

/// Sample skewness matching `scipy.stats.skew(x, bias=bias)`.
#[pyfunction]
#[pyo3(signature = (x, bias = true))]
fn skewness(py: Python<'_>, x: &Bound<'_, PyAny>, bias: bool) -> PyResult<f64> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    py.detach(|| so_stats::skewness(x_slice, bias))
        .map_err(so_err_to_py)
}

/// Sample kurtosis matching `scipy.stats.kurtosis(x, fisher=fisher, bias=bias)`.
#[pyfunction]
#[pyo3(signature = (x, fisher = true, bias = true))]
fn kurtosis(py: Python<'_>, x: &Bound<'_, PyAny>, fisher: bool, bias: bool) -> PyResult<f64> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    py.detach(|| so_stats::kurtosis(x_slice, fisher, bias))
        .map_err(so_err_to_py)
}

/// Rousseeuw-Croux Qn robust scale estimator.
#[pyfunction]
fn qn_scale(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<f64> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    py.detach(|| so_stats::qn_scale(x_slice))
        .map_err(so_err_to_py)
}

/// Rousseeuw-Croux Sn robust scale estimator.
#[pyfunction]
fn sn_scale(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<f64> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    py.detach(|| so_stats::sn_scale(x_slice))
        .map_err(so_err_to_py)
}

/// Huber M-estimator of location with fixed MAD scale.
#[pyfunction]
#[pyo3(signature = (x, c = 1.345, tol = 1e-10, max_iter = 100))]
fn huber_location(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    c: f64,
    tol: f64,
    max_iter: usize,
) -> PyResult<f64> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    py.detach(|| so_stats::huber_location(x_slice, c, tol, max_iter))
        .map_err(so_err_to_py)
}

// ============================================================================
// 2. Correlations
// ============================================================================

/// Pearson product-moment correlation test with exact Student-t p-value and Fisher-z 95% CI.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn pearson_r<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::pearson_r(xs, ys, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Spearman rank correlation test with average-tie ranking.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn spearman_r<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::spearman_r(xs, ys, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Knight's O(n log n) Kendall tau correlation test (`a`, `b`, or `c`).
#[pyfunction]
#[pyo3(signature = (x, y, variant = "b", alternative = "two-sided"))]
fn kendall_tau<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    variant: &str,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let kv = parse_kendall_variant(variant)?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::kendall_tau(xs, ys, kv, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Szekely-Rizzo biased sample distance correlation.
#[pyfunction]
fn distance_correlation(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    py.detach(|| so_stats::distance_correlation(xs, ys))
        .map_err(so_err_to_py)
}

/// Szekely-Rizzo unbiased U-centered distance correlation.
#[pyfunction]
fn distance_correlation_u(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    py.detach(|| so_stats::distance_correlation_u(xs, ys))
        .map_err(so_err_to_py)
}

/// Hilbert-Schmidt Independence Criterion (HSIC) with RBF kernels.
#[pyfunction]
#[pyo3(signature = (x, y, sigma_x = None, sigma_y = None))]
fn hsic(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    sigma_x: Option<f64>,
    sigma_y: Option<f64>,
) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    py.detach(|| so_stats::hsic(xs, ys, sigma_x, sigma_y))
        .map_err(so_err_to_py)
}

// ============================================================================
// 3. Parametric hypothesis tests, normality, GOF & ANOVA
// ============================================================================

/// One-sample Student's t-test.
#[pyfunction]
#[pyo3(signature = (x, popmean = 0.0, alternative = "two-sided"))]
fn t_test_1samp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    popmean: f64,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::t_test_1samp(xs, popmean, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Two-sample independent t-test (Student if `equal_var=True`, Welch if `False`).
#[pyfunction]
#[pyo3(signature = (x, y, equal_var = true, alternative = "two-sided"))]
fn t_test_ind<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    equal_var: bool,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::t_test_ind(xs, ys, equal_var, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Paired-sample Student's t-test.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn t_test_rel<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::t_test_rel(xs, ys, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Levene / Brown-Forsythe test for homogeneity of variances.
#[pyfunction]
#[pyo3(signature = (groups, center = "median", proportiontocut = 0.05))]
fn levene_test<'py>(
    py: Python<'py>,
    groups: &Bound<'py, PyAny>,
    center: &str,
    proportiontocut: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let lc = parse_levene_center(center, proportiontocut)?;
    let res = py
        .detach(|| so_stats::levene_test(&slices, lc))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Bartlett's test for homogeneity of variances across groups.
#[pyfunction]
fn bartlett_test<'py>(py: Python<'py>, groups: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let res = py
        .detach(|| so_stats::bartlett_test(&slices))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Royston AS R94 Shapiro-Wilk normality test (`3 <= n <= 5000`).
#[pyfunction]
fn shapiro_wilk<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::shapiro_wilk(xs))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Jarque-Bera goodness-of-fit test for normality.
#[pyfunction]
fn jarque_bera<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::jarque_bera(xs))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// D'Agostino-Pearson omnibus K^2 normality test.
#[pyfunction]
fn dagostino_pearson<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::dagostino_pearson(xs))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Stephens Anderson-Darling test for composite normality.
#[pyfunction]
fn anderson_darling_normal<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::anderson_darling_normal(xs))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// One-sample Kolmogorov-Smirnov test against Normal(mu, sigma).
#[pyfunction]
#[pyo3(signature = (x, mu = 0.0, sigma = 1.0, alternative = "two-sided"))]
fn ks_1samp_normal<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    mu: f64,
    sigma: f64,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let norm = Normal::new(mu, sigma).map_err(so_err_to_py)?;
    let res = py
        .detach(|| so_stats::ks_1samp(xs, |v| norm.cdf(v), alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Two-sample Kolmogorov-Smirnov test.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn ks_2samp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::ks_2samp(xs, ys, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Two-sample Cramer-von Mises goodness-of-fit test.
#[pyfunction]
fn cramer_von_mises_2samp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_stats::cramer_von_mises_2samp(xs, ys))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// One-way classical ANOVA F-test.
#[pyfunction]
fn anova_oneway<'py>(py: Python<'py>, groups: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let res = py
        .detach(|| so_stats::anova_oneway(&slices))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Welch's unequal-variance one-way ANOVA test.
#[pyfunction]
fn welch_anova<'py>(py: Python<'py>, groups: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let res = py
        .detach(|| so_stats::welch_anova(&slices))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Tukey-Kramer Honestly Significant Difference (HSD) pairwise post-hoc comparisons.
#[pyfunction]
#[pyo3(signature = (groups, alpha = 0.05))]
fn tukey_hsd<'py>(
    py: Python<'py>,
    groups: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyList>> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let rows = py
        .detach(|| so_stats::tukey_hsd(&slices, alpha))
        .map_err(so_err_to_py)?;
    posthoc_to_pylist(py, rows)
}

/// Games-Howell unequal-variance pairwise post-hoc comparisons.
#[pyfunction]
#[pyo3(signature = (groups, alpha = 0.05))]
fn games_howell<'py>(
    py: Python<'py>,
    groups: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyList>> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let rows = py
        .detach(|| so_stats::games_howell(&slices, alpha))
        .map_err(so_err_to_py)?;
    posthoc_to_pylist(py, rows)
}

// ============================================================================
// 4. Nonparametric & contingency tests
// ============================================================================

/// Mann-Whitney U (Wilcoxon rank-sum) two-sample test.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided", continuity = true))]
fn mann_whitney_u<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
    continuity: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::mann_whitney_u(xs, ys, alt, continuity))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Wilcoxon signed-rank test (`wilcox` or `pratt` zero handling).
#[pyfunction]
#[pyo3(signature = (x, y = None, alternative = "two-sided", zero_method = "wilcox", continuity = false))]
fn wilcoxon_signed_rank<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: Option<&Bound<'py, PyAny>>,
    alternative: &str,
    zero_method: &str,
    continuity: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = match y {
        Some(yv) => Some(Array1F64::extract(yv)?),
        None => None,
    };
    let xs = xh.as_slice()?;
    let ys = match &yh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let alt = parse_alternative(alternative)?;
    let zm = parse_wilcoxon_zero_method(zero_method)?;
    let res = py
        .detach(|| so_stats::wilcoxon_signed_rank(xs, ys, alt, zm, continuity))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Kruskal-Wallis H-test across two or more independent groups.
#[pyfunction]
fn kruskal_wallis<'py>(
    py: Python<'py>,
    groups: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let res = py
        .detach(|| so_stats::kruskal_wallis(&slices))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Friedman chi-squared test for repeated measures (`blocks` has shape `(n_blocks, n_treatments)`).
#[pyfunction]
fn friedman_test<'py>(py: Python<'py>, blocks: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let bh = Array2F64::extract(blocks)?;
    let bref = bh.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::friedman_test(bref))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Brunner-Munzel nonparametric stochastic-equality test.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn brunner_munzel<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::brunner_munzel(xs, ys, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Pearson chi-squared goodness-of-fit test.
#[pyfunction]
#[pyo3(signature = (observed, expected = None, ddof = 0))]
fn chi2_gof<'py>(
    py: Python<'py>,
    observed: &Bound<'py, PyAny>,
    expected: Option<&Bound<'py, PyAny>>,
    ddof: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let oh = Array1F64::extract(observed)?;
    let eh = match expected {
        Some(ev) => Some(Array1F64::extract(ev)?),
        None => None,
    };
    let os = oh.as_slice()?;
    let es = match &eh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let res = py
        .detach(|| so_stats::chi2_gof(os, es, ddof))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Contingency-table chi-squared test (Pearson + optional Yates + G-test + Cramer's V).
#[pyfunction]
#[pyo3(signature = (table, correction = true))]
fn chi2_contingency<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    correction: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let th = Array2F64::extract(table)?;
    let tref = th.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::chi2_contingency(tref, correction))
        .map_err(so_err_to_py)?;
    let exp_arr = PyArray1::from_vec(py, res.expected).reshape([res.nrows, res.ncols])?;
    let out = PyDict::new(py);
    out.set_item("pearson", hypothesis_test_to_dict(py, res.pearson)?)?;
    out.set_item("g_test", hypothesis_test_to_dict(py, res.g_test)?)?;
    out.set_item("expected", exp_arr)?;
    out.set_item("cramers_v", res.cramers_v)?;
    Ok(out)
}

/// Fisher's exact test for a 2x2 contingency table.
#[pyfunction]
#[pyo3(signature = (table, alternative = "two-sided"))]
fn fisher_exact_2x2<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let tab = extract_2x2_u64(table)?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::fisher_exact_2x2(tab, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// McNemar's test for paired nominal 2x2 data.
#[pyfunction]
#[pyo3(signature = (table, exact = true, continuity = true))]
fn mcnemar_test<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    exact: bool,
    continuity: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let tab = extract_2x2_u64(table)?;
    let res = py
        .detach(|| so_stats::mcnemar_test(tab, exact, continuity))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Exact two-sided or one-sided binomial test with Clopper-Pearson confidence interval.
#[pyfunction]
#[pyo3(signature = (k, n, p0 = 0.5, alternative = "two-sided"))]
fn binomial_test<'py>(
    py: Python<'py>,
    k: u64,
    n: u64,
    p0: f64,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::binomial_test(k, n, p0, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

// ============================================================================
// 5. Multiple testing
// ============================================================================

/// Adjust p-values for multiple comparisons (Bonferroni, Sidak, Holm, Holm-Sidak,
/// Hochberg, Hommel, BH, BY, Storey q-values).
#[pyfunction]
#[pyo3(signature = (pvalues, alpha = 0.05, method = "bh", lam = 0.5))]
fn adjust_pvalues<'py>(
    py: Python<'py>,
    pvalues: &Bound<'py, PyAny>,
    alpha: f64,
    method: &str,
    lam: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let ph = Array1F64::extract(pvalues)?;
    let ps = ph.as_slice()?;
    let mt = parse_mt_method(method, lam)?;
    let res = py
        .detach(|| so_stats::adjust_pvalues(ps, alpha, mt))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("alpha", res.alpha)?;
    out.set_item(
        "adjusted_pvalues",
        vec_f64_to_pyarray1(py, res.adjusted_pvalues),
    )?;
    out.set_item("rejected", vec_bool_to_pyarray1(py, res.rejected))?;
    out.set_item("pi0_hat", res.pi0_hat)?;
    Ok(out)
}

/// Romano-Wolf stepdown FWER-adjusted p-values from bootstrap/permutation statistics.
#[pyfunction]
fn romano_wolf_stepdown<'py>(
    py: Python<'py>,
    t_obs: &Bound<'py, PyAny>,
    t_boot: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let oh = Array1F64::extract(t_obs)?;
    let bh = Array2F64::extract(t_boot)?;
    let os = oh.as_slice()?;
    let bref = bh.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::romano_wolf_stepdown(os, bref))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, res))
}

// ============================================================================
// 6. Kernel density estimation (KDE)
// ============================================================================

/// Fit and evaluate a 1D kernel density estimator (exact or FFT-binned convolution).
#[pyfunction]
#[pyo3(signature = (data, grid = None, kernel = "gaussian", bw = None, method = "exact", grid_min = None, grid_max = None, n_grid = 512))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches unified 1D KDE exact/FFT evaluation surface"
)]
fn kde1d_eval<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    grid: Option<&Bound<'py, PyAny>>,
    kernel: &str,
    bw: Option<&Bound<'py, PyAny>>,
    method: &str,
    grid_min: Option<f64>,
    grid_max: Option<f64>,
    n_grid: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let dh = Array1F64::extract(data)?;
    let ds = dh.as_slice()?;
    let gh = match grid {
        Some(g) => Some(Array1F64::extract(g)?),
        None => None,
    };
    let gs = match &gh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let kk = parse_kernel_kind(kernel)?;
    let rule = match bw {
        Some(obj) => parse_bandwidth_rule(obj)?,
        None => BandwidthRule::Silverman,
    };
    let use_fft = match method.to_ascii_lowercase().as_str() {
        "exact" => false,
        "fft" => true,
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid KDE evaluation method `{other}` (expected 'exact' or 'fft')"
            )));
        }
    };

    let (bandwidth, out_grid, density) = py
        .detach(|| -> so_core::SoResult<(f64, Vec<f64>, Vec<f64>)> {
            let kde = Kde1d::fit(ds, kk, rule)?;
            let h = kde.bandwidth();
            if use_fft {
                let (lo, hi, m) = if let (Some(a), Some(b)) = (grid_min, grid_max) {
                    (a, b, n_grid)
                } else if let Some(g) = gs
                    && g.len() >= 2
                {
                    (g[0], g[g.len() - 1], g.len())
                } else {
                    let mut mn = f64::INFINITY;
                    let mut mx = f64::NEG_INFINITY;
                    for &v in ds {
                        if v < mn {
                            mn = v;
                        }
                        if v > mx {
                            mx = v;
                        }
                    }
                    (
                        grid_min.unwrap_or(mn - 3.0 * h),
                        grid_max.unwrap_or(mx + 3.0 * h),
                        n_grid,
                    )
                };
                let (xg, dens) = kde.evaluate_grid_fft(lo, hi, m)?;
                Ok((h, xg, dens))
            } else {
                let eval_grid = match gs {
                    Some(g) => g.to_vec(),
                    None => {
                        let mut mn = f64::INFINITY;
                        let mut mx = f64::NEG_INFINITY;
                        for &v in ds {
                            if v < mn {
                                mn = v;
                            }
                            if v > mx {
                                mx = v;
                            }
                        }
                        let lo = grid_min.unwrap_or(mn - 3.0 * h);
                        let hi = grid_max.unwrap_or(mx + 3.0 * h);
                        let m = n_grid.max(2);
                        let step = (hi - lo) / ((m - 1) as f64);
                        (0..m).map(|i| lo + (i as f64) * step).collect()
                    }
                };
                let dens = kde.evaluate_slice(&eval_grid);
                Ok((h, eval_grid, dens))
            }
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("bandwidth", bandwidth)?;
    out.set_item("grid", vec_f64_to_pyarray1(py, out_grid))?;
    out.set_item("density", vec_f64_to_pyarray1(py, density))?;
    Ok(out)
}

// ============================================================================
// 7. Resampling
// ============================================================================

/// Deterministic Rayon-parallel bootstrap confidence interval for the sample mean.
#[pyfunction]
#[pyo3(signature = (data, n_boot = 2000, confidence_level = 0.95, method = "bca", seed = 42))]
fn bootstrap_mean_ci<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    n_boot: usize,
    confidence_level: f64,
    method: &str,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let dh = Array1F64::extract(data)?;
    let ds = dh.as_slice()?;
    let bm = parse_bootstrap_method(method)?;
    let res = py
        .detach(|| {
            so_stats::bootstrap_ci(
                ds,
                |s| s.iter().sum::<f64>() / (s.len() as f64),
                n_boot,
                confidence_level,
                bm,
                seed,
            )
        })
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("estimate", res.estimate)?;
    out.set_item("bias", res.bias)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("conf_int", conf_int_to_dict(py, res.conf_int)?)?;
    out.set_item("n_boot", res.n_boot)?;
    out.set_item("replicates", vec_f64_to_pyarray1(py, res.replicates))?;
    Ok(out)
}

/// Deterministic Rayon-parallel two-sample (or paired / correlation) permutation test.
#[pyfunction]
#[pyo3(signature = (x, y, kind = "two_sample", alternative = "two-sided", n_perm = 1000, seed = 42))]
fn permutation_test_two_sample<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    kind: &str,
    alternative: &str,
    n_perm: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let pk = parse_permutation_kind(kind)?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::permutation_test(xs, ys, pk, alt, n_perm, seed))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

// ============================================================================
// 8. Online experimentation & conformal prediction
// ============================================================================

/// Exact noncentral-t power for a balanced two-sample t-test.
#[pyfunction]
#[pyo3(signature = (n_per_group, delta, sigma, alpha = 0.05, alternative = "two-sided"))]
fn power_two_sample_mean(
    py: Python<'_>,
    n_per_group: usize,
    delta: f64,
    sigma: f64,
    alpha: f64,
    alternative: &str,
) -> PyResult<f64> {
    let alt = parse_alternative(alternative)?;
    py.detach(|| so_stats::power_two_sample_mean(n_per_group, delta, sigma, alpha, alt))
        .map_err(so_err_to_py)
}

/// Exact minimum per-group sample size for a balanced two-sample t-test.
#[pyfunction]
#[pyo3(signature = (delta, sigma, alpha = 0.05, power = 0.8, alternative = "two-sided"))]
fn sample_size_two_sample_mean(
    py: Python<'_>,
    delta: f64,
    sigma: f64,
    alpha: f64,
    power: f64,
    alternative: &str,
) -> PyResult<usize> {
    let alt = parse_alternative(alternative)?;
    py.detach(|| so_stats::sample_size_two_sample_mean(delta, sigma, alpha, power, alt))
        .map_err(so_err_to_py)
}

/// CUPED (Controlled-experiment Using Pre-Experiment Data) variance-reduced A/B test.
#[pyfunction]
#[pyo3(signature = (y_ctrl, x_ctrl, y_trt, x_trt, alpha = 0.05))]
fn cuped_ab_test<'py>(
    py: Python<'py>,
    y_ctrl: &Bound<'py, PyAny>,
    x_ctrl: &Bound<'py, PyAny>,
    y_trt: &Bound<'py, PyAny>,
    x_trt: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let yc = Array1F64::extract(y_ctrl)?;
    let xc = Array1F64::extract(x_ctrl)?;
    let yt = Array1F64::extract(y_trt)?;
    let xt = Array1F64::extract(x_trt)?;
    let ycs = yc.as_slice()?;
    let xcs = xc.as_slice()?;
    let yts = yt.as_slice()?;
    let xts = xt.as_slice()?;
    let res = py
        .detach(|| so_stats::cuped_ab_test(ycs, xcs, yts, xts, alpha))
        .map_err(so_err_to_py)?;
    cuped_to_dict(py, res)
}

/// Lin (2013) interacted multivariate CUPAC regression-adjusted A/B test with HC2 SEs.
#[pyfunction]
#[pyo3(signature = (y, treat, covariates, alpha = 0.05))]
fn cupac_lin_ab_test<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    treat: &Bound<'py, PyAny>,
    covariates: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let yh = Array1F64::extract(y)?;
    let tr = extract_bool_vec(treat)?;
    let ch = Array2F64::extract(covariates)?;
    let ys = yh.as_slice()?;
    let cref = ch.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::cupac_lin_ab_test(ys, &tr, cref, alpha))
        .map_err(so_err_to_py)?;
    cuped_to_dict(py, res)
}

/// Johari et al. (2017) always-valid mixture Sequential Probability Ratio Test (mSPRT).
#[pyfunction]
#[pyo3(signature = (diff_mean, diff_var, n, tau_sq, alpha = 0.05))]
fn msprt_normal<'py>(
    py: Python<'py>,
    diff_mean: f64,
    diff_var: f64,
    n: usize,
    tau_sq: f64,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let res = py
        .detach(|| so_stats::msprt_normal(diff_mean, diff_var, n, tau_sq, alpha))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("n", res.n)?;
    out.set_item("diff_mean", res.diff_mean)?;
    out.set_item("likelihood_ratio", res.likelihood_ratio)?;
    out.set_item("always_valid_p", res.always_valid_p)?;
    out.set_item("rejected", res.rejected)?;
    out.set_item("conf_seq", conf_int_to_dict(py, res.conf_seq)?)?;
    Ok(out)
}

/// Lan-DeMets group-sequential stopping boundaries (O'Brien-Fleming or Pocock).
#[pyfunction]
#[pyo3(signature = (info_fracs, alpha = 0.05, spending = "obrien_fleming"))]
fn group_sequential_bounds<'py>(
    py: Python<'py>,
    info_fracs: &Bound<'py, PyAny>,
    alpha: f64,
    spending: &str,
) -> PyResult<Bound<'py, PyList>> {
    let fh = Array1F64::extract(info_fracs)?;
    let fs = fh.as_slice()?;
    let sp = parse_alpha_spending(spending)?;
    let bounds = py
        .detach(|| so_stats::group_sequential_bounds(fs, alpha, sp))
        .map_err(so_err_to_py)?;
    let list = PyList::empty(py);
    for b in bounds {
        let d = PyDict::new(py);
        d.set_item("stage", b.stage)?;
        d.set_item("info_frac", b.info_frac)?;
        d.set_item("alpha_spent", b.alpha_spent)?;
        d.set_item("incremental_alpha", b.incremental_alpha)?;
        d.set_item("z_bound", b.z_bound)?;
        d.set_item("nominal_p", b.nominal_p)?;
        list.append(d)?;
    }
    Ok(list)
}

/// Split conformal regression intervals with exact finite-sample marginal coverage.
#[pyfunction]
#[pyo3(signature = (cal_y, cal_pred, test_pred, alpha = 0.1))]
fn split_conformal_regression<'py>(
    py: Python<'py>,
    cal_y: &Bound<'py, PyAny>,
    cal_pred: &Bound<'py, PyAny>,
    test_pred: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let cy = Array1F64::extract(cal_y)?;
    let cp = Array1F64::extract(cal_pred)?;
    let tp = Array1F64::extract(test_pred)?;
    let cys = cy.as_slice()?;
    let cps = cp.as_slice()?;
    let tps = tp.as_slice()?;
    let res = py
        .detach(|| so_stats::split_conformal_regression(cys, cps, tps, alpha))
        .map_err(so_err_to_py)?;
    conformal_to_dict(py, res)
}

/// Conformalized Quantile Regression (CQR) heteroskedastic prediction intervals.
#[pyfunction]
#[pyo3(signature = (cal_y, cal_q_lo, cal_q_hi, test_q_lo, test_q_hi, alpha = 0.1))]
fn cqr_intervals<'py>(
    py: Python<'py>,
    cal_y: &Bound<'py, PyAny>,
    cal_q_lo: &Bound<'py, PyAny>,
    cal_q_hi: &Bound<'py, PyAny>,
    test_q_lo: &Bound<'py, PyAny>,
    test_q_hi: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let cy = Array1F64::extract(cal_y)?;
    let clo = Array1F64::extract(cal_q_lo)?;
    let chi = Array1F64::extract(cal_q_hi)?;
    let tlo = Array1F64::extract(test_q_lo)?;
    let thi = Array1F64::extract(test_q_hi)?;
    let cys = cy.as_slice()?;
    let clos = clo.as_slice()?;
    let chis = chi.as_slice()?;
    let tlos = tlo.as_slice()?;
    let this = thi.as_slice()?;
    let res = py
        .detach(|| so_stats::cqr_intervals(cys, clos, chis, tlos, this, alpha))
        .map_err(so_err_to_py)?;
    conformal_to_dict(py, res)
}

// ============================================================================
// Submodule registration
// ============================================================================

/// Register the `stats` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "stats")?;
    // Descriptive & robust
    sub.add_function(wrap_pyfunction!(describe, &sub)?)?;
    sub.add_function(wrap_pyfunction!(quantile, &sub)?)?;
    sub.add_function(wrap_pyfunction!(skewness, &sub)?)?;
    sub.add_function(wrap_pyfunction!(kurtosis, &sub)?)?;
    sub.add_function(wrap_pyfunction!(qn_scale, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sn_scale, &sub)?)?;
    sub.add_function(wrap_pyfunction!(huber_location, &sub)?)?;
    // Correlations
    sub.add_function(wrap_pyfunction!(pearson_r, &sub)?)?;
    sub.add_function(wrap_pyfunction!(spearman_r, &sub)?)?;
    sub.add_function(wrap_pyfunction!(kendall_tau, &sub)?)?;
    sub.add_function(wrap_pyfunction!(distance_correlation, &sub)?)?;
    sub.add_function(wrap_pyfunction!(distance_correlation_u, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hsic, &sub)?)?;
    // Parametric & ANOVA
    sub.add_function(wrap_pyfunction!(t_test_1samp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(t_test_ind, &sub)?)?;
    sub.add_function(wrap_pyfunction!(t_test_rel, &sub)?)?;
    sub.add_function(wrap_pyfunction!(levene_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bartlett_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(shapiro_wilk, &sub)?)?;
    sub.add_function(wrap_pyfunction!(jarque_bera, &sub)?)?;
    sub.add_function(wrap_pyfunction!(dagostino_pearson, &sub)?)?;
    sub.add_function(wrap_pyfunction!(anderson_darling_normal, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ks_1samp_normal, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ks_2samp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cramer_von_mises_2samp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(anova_oneway, &sub)?)?;
    sub.add_function(wrap_pyfunction!(welch_anova, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tukey_hsd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(games_howell, &sub)?)?;
    // Nonparametric & contingency
    sub.add_function(wrap_pyfunction!(mann_whitney_u, &sub)?)?;
    sub.add_function(wrap_pyfunction!(wilcoxon_signed_rank, &sub)?)?;
    sub.add_function(wrap_pyfunction!(kruskal_wallis, &sub)?)?;
    sub.add_function(wrap_pyfunction!(friedman_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(brunner_munzel, &sub)?)?;
    sub.add_function(wrap_pyfunction!(chi2_gof, &sub)?)?;
    sub.add_function(wrap_pyfunction!(chi2_contingency, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fisher_exact_2x2, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mcnemar_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(binomial_test, &sub)?)?;
    // Multiple testing
    sub.add_function(wrap_pyfunction!(adjust_pvalues, &sub)?)?;
    sub.add_function(wrap_pyfunction!(romano_wolf_stepdown, &sub)?)?;
    // KDE
    sub.add_function(wrap_pyfunction!(kde1d_eval, &sub)?)?;
    // Resampling
    sub.add_function(wrap_pyfunction!(bootstrap_mean_ci, &sub)?)?;
    sub.add_function(wrap_pyfunction!(permutation_test_two_sample, &sub)?)?;
    // Experiments & conformal
    sub.add_function(wrap_pyfunction!(power_two_sample_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_size_two_sample_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cuped_ab_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cupac_lin_ab_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(msprt_normal, &sub)?)?;
    sub.add_function(wrap_pyfunction!(group_sequential_bounds, &sub)?)?;
    sub.add_function(wrap_pyfunction!(split_conformal_regression, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cqr_intervals, &sub)?)?;

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.stats", &sub)?;
    Ok(())
}
