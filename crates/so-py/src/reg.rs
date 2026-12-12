//! Python bindings (`statoxide.reg`) for `so-reg`.
//!
//! Exposes zero-copy NumPy and Arrow PyCapsule tabular wrappers with GIL release
//! (`py.detach`) for OLS/WLS/GLS/GLSAR, unified sandwich/HC/HAC/Cluster/CR2/Wild
//! Bootstrap covariance, regression diagnostics, GLM (+ AME), GEE, discrete choice
//! (Logit, Probit, MNLogit, Ordered, NegBin, ZIP, ZINB, Tobit, Heckman), robust &
//! quantile regression, mixed-effects (LMM REML/ML, GLMM Laplace/AGQ), penalized
//! (Ridge CV, ElasticNet CV, Debiased Lasso), and nonparametric/GAM smoothers.

use std::collections::BTreeSet;

use numpy::{PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use so_core::{ConfInt, HacKernel, MissingPolicy, VcovKind};
use so_formula::Formula;
use so_linalg::Mat;
use so_optim::{CoordinateDescentConfig, IpmConfig, OptimConfig};
use so_reg::{
    BinaryChoiceFit, ClusterSpec, DebiasedLasso, DebiasedLassoConfig, DiscreteConfig,
    ElasticNetModel, GamConfig, GamModel, GeeConfig, GeeModel, GlmConfig, GlmFamily, GlmFit,
    GlmLink, GlmModel, GlmmConfig, GlmmFamily, GlmmModel, GlsModel, GlsarModel, HeckmanTwoStep,
    LinearFit, LmFTestResult, LmmConfig, LmmModel, LogitModel, MarginalEffectsResult, MmEstimator,
    MultinomialLogit, NegBinModel, OlsModel, OrderedLink, OrderedModel, ProbitModel,
    QuantRegConfig, QuantRegModel, QuantRegSeMethod, RidgeCvCriterion, RidgeModel, RlmConfig,
    RlmCovType, RlmFit, RlmModel, RobustNorm, ScaleEstimator, ScaleMethod, SmoothingSpline,
    TobitModel, VcovRequest, WildBootstrapConfig, WildBootstrapWeight, WlsModel,
    WorkingCorrelation, ZeroInflatedFit, ZeroInflatedKind, ZeroInflatedModel,
};

use crate::arrow_bridge::extract_table;
use crate::numpy_bridge::{
    Array1F64, Array2F64, extract_bool_vec, extract_usize_vec, mat_to_pyarray2,
    vec_f64_to_pyarray1, vec_usize_to_pyarray1,
};
use crate::{conf_int_to_dict, hypothesis_test_to_dict, so_err_to_py};

// ============================================================================
// Parsing & marshaling helpers
// ============================================================================

fn parse_missing_policy(name: &str) -> PyResult<MissingPolicy> {
    match name.to_ascii_lowercase().as_str() {
        "omit" | "drop" => Ok(MissingPolicy::Omit),
        "raise" => Ok(MissingPolicy::Raise),
        "propagate" => Ok(MissingPolicy::Propagate),
        other => Err(PyValueError::new_err(format!(
            "invalid missing policy `{other}` (expected 'omit', 'raise', or 'propagate')"
        ))),
    }
}

fn parse_hac_kernel(name: &str) -> PyResult<HacKernel> {
    match name.to_ascii_lowercase().as_str() {
        "bartlett" | "newey_west" | "newey-west" => Ok(HacKernel::Bartlett),
        "parzen" => Ok(HacKernel::Parzen),
        "quadratic_spectral" | "quadratic-spectral" | "qs" => Ok(HacKernel::QuadraticSpectral),
        other => Err(PyValueError::new_err(format!(
            "invalid HAC kernel `{other}` (expected 'bartlett', 'parzen', or 'quadratic_spectral')"
        ))),
    }
}

fn parse_vcov_kind(
    name: &str,
    hac_kernel: HacKernel,
    hac_lags: Option<usize>,
    n_groups: usize,
    small_sample_correction: bool,
    n_boot: usize,
    seed: u64,
) -> PyResult<VcovKind> {
    match name.to_ascii_lowercase().as_str() {
        "homoskedastic" | "nonrobust" | "classical" | "iid" => Ok(VcovKind::Homoskedastic),
        "hc0" => Ok(VcovKind::HC0),
        "hc1" => Ok(VcovKind::HC1),
        "hc2" => Ok(VcovKind::HC2),
        "hc3" => Ok(VcovKind::HC3),
        "hc4" => Ok(VcovKind::HC4),
        "hac" | "newey_west" | "newey-west" | "nw" => Ok(VcovKind::HAC {
            kernel: hac_kernel,
            lags: hac_lags,
        }),
        "clustered" | "cluster" | "cl" => Ok(VcovKind::Clustered {
            groups: n_groups,
            small_sample_correction,
        }),
        "driscoll_kraay" | "driscoll-kraay" | "dk" => {
            Ok(VcovKind::DriscollKraay { lags: hac_lags })
        }
        "bootstrap" | "boot" => Ok(VcovKind::Bootstrap { n_boot, seed }),
        other => Err(PyValueError::new_err(format!(
            "invalid vcov_kind `{other}` (expected 'homoskedastic', 'hc0'..'hc4', 'hac', 'clustered', 'driscoll_kraay', or 'bootstrap')"
        ))),
    }
}

fn parse_glm_family(name: &str, nb_alpha: f64, tweedie_power: f64) -> PyResult<GlmFamily> {
    match name.to_ascii_lowercase().as_str() {
        "gaussian" | "normal" => Ok(GlmFamily::Gaussian),
        "binomial" | "bernoulli" => Ok(GlmFamily::Binomial),
        "poisson" => Ok(GlmFamily::Poisson),
        "gamma" => Ok(GlmFamily::Gamma),
        "inverse_gaussian" | "inverse-gaussian" | "inversegaussian" | "invgauss" => {
            Ok(GlmFamily::InverseGaussian)
        }
        "negative_binomial" | "negative-binomial" | "negbin" | "nb" | "nb2" => {
            Ok(GlmFamily::NegativeBinomial { alpha: nb_alpha })
        }
        "tweedie" => Ok(GlmFamily::Tweedie {
            var_power: tweedie_power,
        }),
        "quasi_poisson" | "quasipoisson" => Ok(GlmFamily::QuasiPoisson),
        "quasi_binomial" | "quasibinomial" => Ok(GlmFamily::QuasiBinomial),
        other => Err(PyValueError::new_err(format!(
            "invalid GLM family `{other}`"
        ))),
    }
}

fn parse_glm_link(name: &str) -> PyResult<GlmLink> {
    match name.to_ascii_lowercase().as_str() {
        "identity" => Ok(GlmLink::Identity),
        "log" => Ok(GlmLink::Log),
        "logit" => Ok(GlmLink::Logit),
        "probit" => Ok(GlmLink::Probit),
        "cloglog" => Ok(GlmLink::CLogLog),
        "inverse" | "reciprocal" => Ok(GlmLink::Inverse),
        "inverse_squared" | "inverse-squared" | "inv_sq" | "inverse_power" => {
            Ok(GlmLink::InverseSquared)
        }
        "sqrt" => Ok(GlmLink::Sqrt),
        other => Err(PyValueError::new_err(format!("invalid GLM link `{other}`"))),
    }
}

fn parse_scale_method(name: &str) -> PyResult<ScaleMethod> {
    match name.to_ascii_lowercase().as_str() {
        "auto" => Ok(ScaleMethod::Auto),
        "pearson" | "x2" => Ok(ScaleMethod::Pearson),
        "deviance" | "dev" => Ok(ScaleMethod::Deviance),
        other => {
            if let Ok(val) = other.parse::<f64>() {
                return Ok(ScaleMethod::Fixed(val));
            }
            Err(PyValueError::new_err(format!(
                "invalid scale_method `{other}` (expected 'auto', 'pearson', 'deviance', or float)"
            )))
        }
    }
}

fn parse_working_corr(name: &str) -> PyResult<WorkingCorrelation> {
    match name.to_ascii_lowercase().as_str() {
        "independence" | "ind" => Ok(WorkingCorrelation::Independence),
        "exchangeable" | "exch" => Ok(WorkingCorrelation::Exchangeable),
        "ar1" | "ar(1)" => Ok(WorkingCorrelation::Ar1),
        "unstructured" | "unstr" => Ok(WorkingCorrelation::Unstructured),
        other => Err(PyValueError::new_err(format!(
            "invalid working correlation `{other}` (expected 'independence', 'exchangeable', 'ar1', or 'unstructured')"
        ))),
    }
}

fn parse_ordered_link(name: &str) -> PyResult<OrderedLink> {
    match name.to_ascii_lowercase().as_str() {
        "logit" | "logistic" => Ok(OrderedLink::Logit),
        "probit" | "normal" => Ok(OrderedLink::Probit),
        other => Err(PyValueError::new_err(format!(
            "invalid ordered link `{other}` (expected 'logit' or 'probit')"
        ))),
    }
}

fn parse_robust_norm(name: &str, tuning: Option<f64>) -> PyResult<RobustNorm> {
    match name.to_ascii_lowercase().as_str() {
        "huber" | "hubert" | "huber_t" => Ok(RobustNorm::HuberT(tuning.unwrap_or(1.345))),
        "tukey" | "tukey_biweight" | "biweight" | "bisquare" => {
            Ok(RobustNorm::TukeyBiweight(tuning.unwrap_or(4.685)))
        }
        "andrews" | "andrews_wave" => Ok(RobustNorm::AndrewsWave(tuning.unwrap_or(1.339))),
        "hampel" => Ok(RobustNorm::Hampel(2.0, 4.0, 8.0)),
        "ramsay" | "ramsay_e" => Ok(RobustNorm::RamsayE(tuning.unwrap_or(0.3))),
        other => Err(PyValueError::new_err(format!(
            "invalid robust norm `{other}` (expected 'huber', 'tukey', 'andrews', 'hampel', or 'ramsay')"
        ))),
    }
}

fn parse_rlm_cov_type(name: &str) -> PyResult<RlmCovType> {
    match name.to_ascii_lowercase().as_str() {
        "h1" => Ok(RlmCovType::H1),
        "h2" => Ok(RlmCovType::H2),
        "h3" => Ok(RlmCovType::H3),
        other => Err(PyValueError::new_err(format!(
            "invalid RLM cov_type `{other}` (expected 'h1', 'h2', or 'h3')"
        ))),
    }
}

fn parse_scale_estimator(name: &str) -> PyResult<ScaleEstimator> {
    match name.to_ascii_lowercase().as_str() {
        "mad" => Ok(ScaleEstimator::Mad),
        "huber_proposal2" | "proposal2" | "huberscale" => Ok(ScaleEstimator::HuberProposal2),
        other => Err(PyValueError::new_err(format!(
            "invalid scale_estimator `{other}` (expected 'mad' or 'huber_proposal2')"
        ))),
    }
}

fn parse_glmm_family(name: &str) -> PyResult<GlmmFamily> {
    match name.to_ascii_lowercase().as_str() {
        "binomial" | "bernoulli" => Ok(GlmmFamily::Binomial),
        "poisson" => Ok(GlmmFamily::Poisson),
        other => Err(PyValueError::new_err(format!(
            "invalid GLMM family `{other}` (expected 'binomial' or 'poisson')"
        ))),
    }
}

fn parse_ridge_criterion(name: &str) -> PyResult<RidgeCvCriterion> {
    match name.to_ascii_lowercase().as_str() {
        "gcv" => Ok(RidgeCvCriterion::Gcv),
        "loocv" | "loo" => Ok(RidgeCvCriterion::Loocv),
        other => Err(PyValueError::new_err(format!(
            "invalid ridge CV criterion `{other}` (expected 'gcv' or 'loocv')"
        ))),
    }
}

fn parse_wild_weight(name: &str) -> PyResult<WildBootstrapWeight> {
    match name.to_ascii_lowercase().as_str() {
        "rademacher" => Ok(WildBootstrapWeight::Rademacher),
        "webb" | "webb6" => Ok(WildBootstrapWeight::Webb6),
        other => Err(PyValueError::new_err(format!(
            "invalid wild bootstrap weight `{other}` (expected 'rademacher' or 'webb6')"
        ))),
    }
}

/// Extract 1-way or multi-way cluster identifiers from a 1D array, 2D array (columns = ways),
/// or sequence of 1D arrays.
fn extract_cluster_ways(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<usize>>> {
    if let Ok(arr2) = obj.extract::<PyReadonlyArray2<'_, i64>>() {
        let view = arr2.as_array();
        let shape = arr2.shape();
        let (n, d) = (shape[0], shape[1]);
        let mut ways = Vec::with_capacity(d);
        for j in 0..d {
            let mut col = Vec::with_capacity(n);
            for i in 0..n {
                let v = view[(i, j)];
                col.push(usize::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("cluster id must be non-negative, got {v}"))
                })?);
            }
            ways.push(col);
        }
        return Ok(ways);
    }
    if let Ok(arr2) = obj.extract::<PyReadonlyArray2<'_, i32>>() {
        let view = arr2.as_array();
        let shape = arr2.shape();
        let (n, d) = (shape[0], shape[1]);
        let mut ways = Vec::with_capacity(d);
        for j in 0..d {
            let mut col = Vec::with_capacity(n);
            for i in 0..n {
                let v = view[(i, j)];
                col.push(usize::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("cluster id must be non-negative, got {v}"))
                })?);
            }
            ways.push(col);
        }
        return Ok(ways);
    }
    if let Ok(single) = extract_usize_vec(obj) {
        return Ok(vec![single]);
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "clusters must be a 1D integer array, 2D integer array, or sequence of 1D integer arrays",
        )
    })?;
    let mut ways = Vec::new();
    for item in iter {
        let elem = item?;
        ways.push(extract_usize_vec(&elem)?);
    }
    if ways.is_empty() {
        return Err(PyValueError::new_err(
            "clusters sequence must contain at least one clustering dimension",
        ));
    }
    Ok(ways)
}

/// Extract a 2D design matrix, also accepting a 1D array as an `(n, 1)` column matrix.
fn extract_design_2d<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Array2F64<'py>> {
    if let Ok(m) = Array2F64::extract(obj) {
        return Ok(m);
    }
    let v = Array1F64::extract(obj)?;
    let s = v.as_slice()?;
    let mat = Mat::from_fn(s.len(), 1, |i, _| s[i]);
    Ok(Array2F64::Owned(mat))
}

fn conf_ints_to_pylist<'py>(py: Python<'py>, cis: &[ConfInt]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for &ci in cis {
        list.append(conf_int_to_dict(py, ci)?)?;
    }
    Ok(list)
}

fn lm_f_test_to_dict<'py>(py: Python<'py>, res: LmFTestResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("lm", hypothesis_test_to_dict(py, res.lm)?)?;
    out.set_item("f_test", hypothesis_test_to_dict(py, res.f_test)?)?;
    Ok(out)
}

fn marginal_effects_to_dict<'py>(
    py: Python<'py>,
    me: MarginalEffectsResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("col_names", me.col_names)?;
    out.set_item("effects", vec_f64_to_pyarray1(py, me.effects))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, me.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, me.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, me.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &me.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, me.vcov.as_ref())?)?;
    Ok(out)
}

fn linear_fit_to_dict<'py>(py: Python<'py>, fit: LinearFit) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let vcov_label = fit.vcov_kind.to_string();
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("t_values", vec_f64_to_pyarray1(py, fit.t_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("vcov_kind", vcov_label)?;
    out.set_item("r_squared", fit.r_squared)?;
    out.set_item("adj_r_squared", fit.adj_r_squared)?;
    out.set_item("f_statistic", fit.f_statistic)?;
    out.set_item("f_p_value", fit.f_p_value)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("sigma", fit.sigma)?;
    out.set_item("rss", fit.rss)?;
    out.set_item("tss", fit.tss)?;
    out.set_item("ess", fit.ess)?;
    out.set_item("df_model", fit.df_model)?;
    out.set_item("df_resid", fit.df_resid)?;
    out.set_item("rank", fit.rank)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("hat_diag", vec_f64_to_pyarray1(py, fit.hat_diag))?;
    out.set_item(
        "cooks_distance",
        vec_f64_to_pyarray1(py, fit.cooks_distance),
    )?;
    out.set_item("dffits", vec_f64_to_pyarray1(py, fit.dffits))?;
    out.set_item(
        "studentized_residuals",
        vec_f64_to_pyarray1(py, fit.studentized_residuals),
    )?;
    out.set_item("vif", vec_f64_to_pyarray1(py, fit.vif))?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.residuals))?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.fitted))?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

fn glm_fit_to_dict<'py>(
    py: Python<'py>,
    fit: GlmFit,
    ame: Option<MarginalEffectsResult>,
) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let vcov_label = fit.vcov_kind.to_string();
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("vcov_kind", vcov_label)?;
    out.set_item("mu", vec_f64_to_pyarray1(py, fit.mu))?;
    out.set_item("eta", vec_f64_to_pyarray1(py, fit.eta))?;
    out.set_item("deviance", fit.deviance)?;
    out.set_item("null_deviance", fit.null_deviance)?;
    out.set_item("pearson_chi2", fit.pearson_chi2)?;
    out.set_item("scale", fit.scale)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item(
        "deviance_residuals",
        vec_f64_to_pyarray1(py, fit.deviance_residuals),
    )?;
    out.set_item(
        "pearson_residuals",
        vec_f64_to_pyarray1(py, fit.pearson_residuals),
    )?;
    out.set_item(
        "working_residuals",
        vec_f64_to_pyarray1(py, fit.working_residuals),
    )?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("rank", fit.rank)?;
    out.set_item("df_resid", fit.df_resid)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    match ame {
        Some(m) => out.set_item("ame", marginal_effects_to_dict(py, m)?)?,
        None => out.set_item("ame", py.None())?,
    }
    Ok(out)
}

fn binary_choice_to_dict<'py>(
    py: Python<'py>,
    fit: BinaryChoiceFit,
    ame: Option<MarginalEffectsResult>,
) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item(
        "coefficients",
        vec_f64_to_pyarray1(py, fit.glm.coefficients),
    )?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.glm.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.glm.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.glm.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.glm.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.glm.vcov.as_ref())?)?;
    out.set_item("mu", vec_f64_to_pyarray1(py, fit.glm.mu))?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("ll_null", fit.ll_null)?;
    out.set_item("mcfadden_r2", fit.mcfadden_r2)?;
    out.set_item("llr_test", hypothesis_test_to_dict(py, fit.llr_test)?)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.glm.converged)?;
    out.set_item("iterations", fit.glm.iterations)?;
    out.set_item("col_names", fit.glm.col_names)?;
    out.set_item("summary", summary_md)?;
    match ame {
        Some(m) => out.set_item("ame", marginal_effects_to_dict(py, m)?)?,
        None => out.set_item("ame", py.None())?,
    }
    Ok(out)
}

fn zero_inflated_to_dict<'py>(
    py: Python<'py>,
    fit: ZeroInflatedFit,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("count_coefs", vec_f64_to_pyarray1(py, fit.count_coefs))?;
    out.set_item("inflate_coefs", vec_f64_to_pyarray1(py, fit.inflate_coefs))?;
    out.set_item("alpha", fit.alpha)?;
    out.set_item(
        "count_std_errors",
        vec_f64_to_pyarray1(py, fit.count_std_errors),
    )?;
    out.set_item(
        "inflate_std_errors",
        vec_f64_to_pyarray1(py, fit.inflate_std_errors),
    )?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("vuong_stat", fit.vuong_stat)?;
    out.set_item("vuong_p_value", fit.vuong_p_value)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    Ok(out)
}

fn rlm_fit_to_dict<'py>(py: Python<'py>, fit: RlmFit) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("scale", fit.scale)?;
    out.set_item("weights", vec_f64_to_pyarray1(py, fit.weights))?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.fitted))?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.residuals))?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

/// Apply a requested covariance estimator (`HC0`–`HC4`, `HAC`, `Clustered`, `DriscollKraay`,
/// `Bootstrap`) to a fitted [`LinearFit`].
fn apply_linear_vcov(
    fit: LinearFit,
    x: so_linalg::MatRef<'_, f64>,
    vcov_kind: VcovKind,
    cluster_ways: Option<&[Vec<usize>]>,
    time_ids: Option<&[usize]>,
    hac_lags: Option<usize>,
    clip_psd: bool,
) -> so_core::SoResult<LinearFit> {
    if matches!(vcov_kind, VcovKind::Homoskedastic) {
        return Ok(fit);
    }
    let mut req = VcovRequest::new(vcov_kind, fit.df_resid).with_clip_psd(clip_psd);
    let ways_refs: Vec<&[usize]>;
    if matches!(vcov_kind, VcovKind::Clustered { .. }) {
        let ways = cluster_ways.ok_or_else(|| {
            so_core::SoError::InvalidInput(
                "vcov_kind='clustered' requires `clusters` array(s)".to_owned(),
            )
        })?;
        if ways.len() == 1 {
            req = req.with_cluster(ClusterSpec::OneWay(&ways[0]));
        } else {
            ways_refs = ways.iter().map(Vec::as_slice).collect();
            req = req.with_cluster(ClusterSpec::MultiWay(ways_refs));
        }
    } else if matches!(vcov_kind, VcovKind::DriscollKraay { .. }) {
        let tids = time_ids.ok_or_else(|| {
            so_core::SoError::InvalidInput(
                "vcov_kind='driscoll_kraay' requires `time_ids` array".to_owned(),
            )
        })?;
        req = req.with_cluster(ClusterSpec::DriscollKraay {
            time_ids: tids,
            lags: hac_lags,
        });
    }
    fit.with_vcov(x, &req)
}

// ============================================================================
// 1. Linear models & unified covariance / wild cluster bootstrap
// ============================================================================

/// Fit Ordinary Least Squares (OLS) via column-pivoted QR with optional robust/HAC/cluster SEs.
#[pyfunction]
#[pyo3(signature = (x, y, vcov_kind = "homoskedastic", clusters = None, time_ids = None, hac_lags = None, hac_kernel = "bartlett", small_sample_correction = true, clip_psd = true, n_boot = 500, seed = 42, col_names = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches unified OLS + sandwich/HAC/cluster/Driscoll-Kraay covariance surface"
)]
fn fit_ols<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    vcov_kind: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
    n_boot: usize,
    seed: u64,
    col_names: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let cluster_ways = match clusters {
        Some(c) => Some(extract_cluster_ways(c)?),
        None => None,
    };
    let tids = match time_ids {
        Some(t) => Some(extract_usize_vec(t)?),
        None => None,
    };
    let n_groups = cluster_ways
        .as_ref()
        .and_then(|w| w.first())
        .map_or(0, |c| c.iter().copied().collect::<BTreeSet<_>>().len());
    let kernel = parse_hac_kernel(hac_kernel)?;
    let kind = parse_vcov_kind(
        vcov_kind,
        kernel,
        hac_lags,
        n_groups,
        small_sample_correction,
        n_boot,
        seed,
    )?;

    let fit = py
        .detach(|| -> so_core::SoResult<LinearFit> {
            let base = OlsModel::fit(xref, ys, col_names.as_deref())?;
            apply_linear_vcov(
                base,
                xref,
                kind,
                cluster_ways.as_deref(),
                tids.as_deref(),
                hac_lags,
                clip_psd,
            )
        })
        .map_err(so_err_to_py)?;
    linear_fit_to_dict(py, fit)
}

/// Fit OLS directly from a Wilkinson-Rogers formula and Polars/PyArrow/Pandas table or dict.
#[pyfunction]
#[pyo3(signature = (formula, data, vcov_kind = "homoskedastic", missing = "omit", clusters = None, time_ids = None, hac_lags = None, hac_kernel = "bartlett", small_sample_correction = true, clip_psd = true))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches formula OLS + covariance configuration surface"
)]
fn fit_ols_formula<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    vcov_kind: &str,
    missing: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let policy = parse_missing_policy(missing)?;
    let table = extract_table(py, data)?;
    let cluster_ways = match clusters {
        Some(c) => Some(extract_cluster_ways(c)?),
        None => None,
    };
    let tids = match time_ids {
        Some(t) => Some(extract_usize_vec(t)?),
        None => None,
    };
    let n_groups = cluster_ways
        .as_ref()
        .and_then(|w| w.first())
        .map_or(0, |c| c.iter().copied().collect::<BTreeSet<_>>().len());
    let kernel = parse_hac_kernel(hac_kernel)?;
    let kind = parse_vcov_kind(
        vcov_kind,
        kernel,
        hac_lags,
        n_groups,
        small_sample_correction,
        500,
        42,
    )?;

    let fit = py
        .detach(|| -> so_core::SoResult<LinearFit> {
            let view = table.as_view();
            let base = OlsModel::fit_formula(formula, &view, policy)?;
            if matches!(kind, VcovKind::Homoskedastic) {
                return Ok(base);
            }
            let dm = Formula::parse(formula)?.materialize(&view, policy)?;
            apply_linear_vcov(
                base,
                dm.x.as_ref(),
                kind,
                cluster_ways.as_deref(),
                tids.as_deref(),
                hac_lags,
                clip_psd,
            )
        })
        .map_err(so_err_to_py)?;
    linear_fit_to_dict(py, fit)
}

/// Fit Weighted Least Squares (WLS) with precision weights.
#[pyfunction]
#[pyo3(signature = (x, y, weights, col_names = None))]
fn fit_wls<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    col_names: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = Array1F64::extract(weights)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ws = wh.as_slice()?;
    let fit = py
        .detach(|| WlsModel::fit(xref, ys, ws, col_names.as_deref()))
        .map_err(so_err_to_py)?;
    linear_fit_to_dict(py, fit)
}

/// Fit Generalized Least Squares (GLS) with known symmetric positive-definite covariance `sigma`.
#[pyfunction]
#[pyo3(signature = (x, y, sigma, col_names = None))]
fn fit_gls<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    sigma: &Bound<'py, PyAny>,
    col_names: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let sh = Array2F64::extract(sigma)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let sref = sh.as_mat_ref()?;
    let fit = py
        .detach(|| GlsModel::fit(xref, ys, sref, col_names.as_deref()))
        .map_err(so_err_to_py)?;
    linear_fit_to_dict(py, fit)
}

/// Fit Feasible GLS with AR(p) errors (GLSAR).
#[pyfunction]
#[pyo3(signature = (x, y, rho_order = 1, max_iter = 50, tol = 1e-8))]
fn fit_glsar<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    rho_order: usize,
    max_iter: usize,
    tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| GlsarModel::fit(xref, ys, rho_order, max_iter, tol))
        .map_err(so_err_to_py)?;
    let out = linear_fit_to_dict(py, res.fit)?;
    out.set_item("rho", vec_f64_to_pyarray1(py, res.rho))?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    Ok(out)
}

/// Compute Bell-McCaffrey CR2 cluster-robust covariance with exact Satterthwaite degrees of freedom.
#[pyfunction]
#[pyo3(signature = (x, resid, clusters, weights = None))]
fn compute_cr2_vcov<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    resid: &Bound<'py, PyAny>,
    clusters: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let rh = Array1F64::extract(resid)?;
    let cl = extract_usize_vec(clusters)?;
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let rs = rh.as_slice()?;
    let ws = match &wh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let res = py
        .detach(|| so_reg::compute_cr2_vcov(xref, rs, &cl, ws))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("vcov", mat_to_pyarray2(py, res.vcov.as_ref())?)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, res.std_errors))?;
    out.set_item(
        "satterthwaite_df",
        vec_f64_to_pyarray1(py, res.satterthwaite_df),
    )?;
    out.set_item("n_clusters", res.n_clusters)?;
    Ok(out)
}

/// Fast Cameron-Gelbach-Miller wild cluster bootstrap test for a single regression coefficient.
#[pyfunction]
#[pyo3(signature = (x, y, clusters, coef_idx, null_val = 0.0, n_boot = 999, seed = 42, weight = "rademacher", small_sample_correction = true))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches wild cluster bootstrap inference surface"
)]
fn wild_cluster_bootstrap<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    clusters: &Bound<'py, PyAny>,
    coef_idx: usize,
    null_val: f64,
    n_boot: usize,
    seed: u64,
    weight: &str,
    small_sample_correction: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let cl = extract_usize_vec(clusters)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let p = xref.ncols();
    if coef_idx >= p {
        return Err(PyValueError::new_err(format!(
            "coef_idx ({coef_idx}) out of bounds for design matrix with {p} columns"
        )));
    }
    let mut contrast = vec![0.0_f64; p];
    contrast[coef_idx] = 1.0;
    let cfg = WildBootstrapConfig {
        n_boot,
        weight: parse_wild_weight(weight)?,
        seed,
        small_sample_correction,
    };
    let res = py
        .detach(|| so_reg::wild_cluster_bootstrap(xref, ys, &cl, &contrast, null_val, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("estimate", res.estimate)?;
    out.set_item("null_value", res.null_value)?;
    out.set_item("t_observed", res.t_observed)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("boot_t_stats", vec_f64_to_pyarray1(py, res.boot_t_stats))?;
    out.set_item("n_boot", res.n_boot)?;
    out.set_item("n_clusters", res.n_clusters)?;
    Ok(out)
}

// ============================================================================
// 2. Regression diagnostics
// ============================================================================

/// Breusch-Pagan / Koenker LM and F heteroskedasticity test.
#[pyfunction]
fn breusch_pagan_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    resid: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let rh = Array1F64::extract(resid)?;
    let xref = xh.as_mat_ref()?;
    let rs = rh.as_slice()?;
    let res = py
        .detach(|| so_reg::breusch_pagan_test(xref, rs))
        .map_err(so_err_to_py)?;
    lm_f_test_to_dict(py, res)
}

/// White's general heteroskedasticity test (squares and cross-products).
#[pyfunction]
fn white_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    resid: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let rh = Array1F64::extract(resid)?;
    let xref = xh.as_mat_ref()?;
    let rs = rh.as_slice()?;
    let res = py
        .detach(|| so_reg::white_test(xref, rs))
        .map_err(so_err_to_py)?;
    lm_f_test_to_dict(py, res)
}

/// Durbin-Watson first-order autocorrelation statistic.
#[pyfunction]
fn durbin_watson(py: Python<'_>, resid: &Bound<'_, PyAny>) -> PyResult<f64> {
    let rh = Array1F64::extract(resid)?;
    let rs = rh.as_slice()?;
    py.detach(|| so_reg::durbin_watson(rs))
        .map_err(so_err_to_py)
}

/// Breusch-Godfrey Lagrange Multiplier test for serial correlation up to `nlags`.
#[pyfunction]
#[pyo3(signature = (x, resid, nlags = 1))]
fn breusch_godfrey_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    resid: &Bound<'py, PyAny>,
    nlags: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let rh = Array1F64::extract(resid)?;
    let xref = xh.as_mat_ref()?;
    let rs = rh.as_slice()?;
    let res = py
        .detach(|| so_reg::breusch_godfrey_test(xref, rs, nlags))
        .map_err(so_err_to_py)?;
    lm_f_test_to_dict(py, res)
}

/// Ramsey RESET functional-form specification test up to fitted-value power `max_power`.
#[pyfunction]
#[pyo3(signature = (x, y, max_power = 3))]
fn ramsey_reset_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    max_power: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_reg::ramsey_reset_test(xref, ys, max_power))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

// ============================================================================
// 3. GLM & GEE
// ============================================================================

/// Fit a Generalized Linear Model via QR step-halving IRLS with optional AME calculation.
#[pyfunction]
#[pyo3(signature = (x, y, family = "gaussian", link = None, vcov_kind = "homoskedastic", scale_method = "auto", offset = None, prior_weights = None, nb_alpha = 1.0, tweedie_power = 1.5, col_names = None, compute_ame = true))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GLM family/link/vcov/scale/offset/weights configuration surface"
)]
fn fit_glm<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    family: &str,
    link: Option<&str>,
    vcov_kind: &str,
    scale_method: &str,
    offset: Option<&Bound<'py, PyAny>>,
    prior_weights: Option<&Bound<'py, PyAny>>,
    nb_alpha: f64,
    tweedie_power: f64,
    col_names: Option<Vec<String>>,
    compute_ame: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;

    let fam = parse_glm_family(family, nb_alpha, tweedie_power)?;
    let mut cfg = GlmConfig::new(fam);
    if let Some(l) = link {
        cfg = cfg.with_link(parse_glm_link(l)?);
    }
    cfg.vcov_kind = parse_vcov_kind(vcov_kind, HacKernel::Bartlett, None, 0, true, 500, 42)?;
    cfg.scale_method = parse_scale_method(scale_method)?;
    if let Some(off) = offset {
        let oh = Array1F64::extract(off)?;
        cfg = cfg.with_offset(oh.as_slice()?.to_vec());
    }
    if let Some(pw) = prior_weights {
        let ph = Array1F64::extract(pw)?;
        cfg = cfg.with_prior_weights(ph.as_slice()?.to_vec());
    }

    let (fit, ame) = py
        .detach(
            || -> so_core::SoResult<(GlmFit, Option<MarginalEffectsResult>)> {
                let f = GlmModel::fit(xref, ys, &cfg, col_names.as_deref())?;
                let m = if compute_ame {
                    Some(f.average_marginal_effects(xref)?)
                } else {
                    None
                };
                Ok((f, m))
            },
        )
        .map_err(so_err_to_py)?;
    glm_fit_to_dict(py, fit, ame)
}

/// Fit a GLM directly from a Wilkinson-Rogers formula and Polars/PyArrow/Pandas table or dict.
#[pyfunction]
#[pyo3(signature = (formula, data, family = "gaussian", link = None, vcov_kind = "homoskedastic", scale_method = "auto", missing = "omit", nb_alpha = 1.0, tweedie_power = 1.5, compute_ame = true))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches formula GLM configuration surface"
)]
fn fit_glm_formula<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    family: &str,
    link: Option<&str>,
    vcov_kind: &str,
    scale_method: &str,
    missing: &str,
    nb_alpha: f64,
    tweedie_power: f64,
    compute_ame: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let policy = parse_missing_policy(missing)?;
    let table = extract_table(py, data)?;
    let fam = parse_glm_family(family, nb_alpha, tweedie_power)?;
    let mut cfg = GlmConfig::new(fam);
    if let Some(l) = link {
        cfg = cfg.with_link(parse_glm_link(l)?);
    }
    cfg.vcov_kind = parse_vcov_kind(vcov_kind, HacKernel::Bartlett, None, 0, true, 500, 42)?;
    cfg.scale_method = parse_scale_method(scale_method)?;

    let (fit, ame) = py
        .detach(
            || -> so_core::SoResult<(GlmFit, Option<MarginalEffectsResult>)> {
                let view = table.as_view();
                let f = GlmModel::fit_formula(formula, &view, policy, &cfg)?;
                let m = if compute_ame {
                    let dm = Formula::parse(formula)?.materialize(&view, policy)?;
                    Some(f.average_marginal_effects(dm.x.as_ref())?)
                } else {
                    None
                };
                Ok((f, m))
            },
        )
        .map_err(so_err_to_py)?;
    glm_fit_to_dict(py, fit, ame)
}

/// Fit Generalized Estimating Equations (GEE) with Liang-Zeger robust cluster SEs and QIC.
#[pyfunction]
#[pyo3(signature = (x, y, groups, family = "gaussian", link = None, corr_kind = "exchangeable", max_iter = 100, tol = 1e-8, col_names = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GEE family/link/working-correlation configuration surface"
)]
fn fit_gee<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
    family: &str,
    link: Option<&str>,
    corr_kind: &str,
    max_iter: usize,
    tol: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let gr = extract_usize_vec(groups)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let fam = parse_glm_family(family, 1.0, 1.5)?;
    let corr = parse_working_corr(corr_kind)?;
    let mut cfg = GeeConfig::new(fam, corr);
    if let Some(l) = link {
        cfg = cfg.with_link(parse_glm_link(l)?);
    }
    cfg.max_iter = max_iter;
    cfg.tol = tol;

    let fit = py
        .detach(|| GeeModel::fit(xref, ys, &gr, &cfg, col_names.as_deref()))
        .map_err(so_err_to_py)?;
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item(
        "naive_std_errors",
        vec_f64_to_pyarray1(py, fit.naive_std_errors),
    )?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("vcov_naive", mat_to_pyarray2(py, fit.vcov_naive.as_ref())?)?;
    out.set_item("mu", vec_f64_to_pyarray1(py, fit.mu))?;
    out.set_item("scale", fit.scale)?;
    out.set_item("corr_param", fit.corr_param)?;
    out.set_item(
        "working_corr",
        mat_to_pyarray2(py, fit.working_corr.as_ref())?,
    )?;
    out.set_item("qic", fit.qic)?;
    out.set_item("qic_u", fit.qic_u)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_clusters", fit.n_clusters)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

// ============================================================================
// 4. Discrete choice, count & selection models
// ============================================================================

/// Fit binary Logit MLE with McFadden pseudo-R^2, LLR test, and average marginal effects.
#[pyfunction]
#[pyo3(signature = (x, y, ridge = 0.0, col_names = None, compute_ame = true))]
fn fit_logit<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    ridge: f64,
    col_names: Option<Vec<String>>,
    compute_ame: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let (fit, ame) = py
        .detach(
            || -> so_core::SoResult<(BinaryChoiceFit, Option<MarginalEffectsResult>)> {
                let f = LogitModel::fit(xref, ys, &cfg, col_names.as_deref())?;
                let m = if compute_ame {
                    Some(f.average_marginal_effects(xref)?)
                } else {
                    None
                };
                Ok((f, m))
            },
        )
        .map_err(so_err_to_py)?;
    binary_choice_to_dict(py, fit, ame)
}

/// Fit binary Probit MLE with McFadden pseudo-R^2, LLR test, and average marginal effects.
#[pyfunction]
#[pyo3(signature = (x, y, ridge = 0.0, col_names = None, compute_ame = true))]
fn fit_probit<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    ridge: f64,
    col_names: Option<Vec<String>>,
    compute_ame: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let (fit, ame) = py
        .detach(
            || -> so_core::SoResult<(BinaryChoiceFit, Option<MarginalEffectsResult>)> {
                let f = ProbitModel::fit(xref, ys, &cfg, col_names.as_deref())?;
                let m = if compute_ame {
                    Some(f.average_marginal_effects(xref)?)
                } else {
                    None
                };
                Ok((f, m))
            },
        )
        .map_err(so_err_to_py)?;
    binary_choice_to_dict(py, fit, ame)
}

/// Fit Multinomial Logit MLE (`y_classes` in `0..n_classes`, class 0 as baseline).
#[pyfunction]
#[pyo3(signature = (x, y_classes, n_classes = None, ridge = 0.0))]
fn fit_mnlogit<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y_classes: &Bound<'py, PyAny>,
    n_classes: Option<usize>,
    ridge: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yc = extract_usize_vec(y_classes)?;
    let xref = xh.as_mat_ref()?;
    let k = match n_classes {
        Some(v) => v,
        None => yc.iter().copied().max().map_or(0, |m| m + 1),
    };
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let fit = py
        .detach(|| MultinomialLogit::fit(xref, &yc, k, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item(
        "coefficients",
        mat_to_pyarray2(py, fit.coefficients.as_ref())?,
    )?;
    out.set_item("std_errors", mat_to_pyarray2(py, fit.std_errors.as_ref())?)?;
    out.set_item("z_values", mat_to_pyarray2(py, fit.z_values.as_ref())?)?;
    out.set_item("p_values", mat_to_pyarray2(py, fit.p_values.as_ref())?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("n_classes", fit.n_classes)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("ll_null", fit.ll_null)?;
    out.set_item("mcfadden_r2", fit.mcfadden_r2)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    Ok(out)
}

/// Fit cumulative Ordered Logit or Ordered Probit model (`y_levels` in `0..K`, no intercept column in `x`).
#[pyfunction]
#[pyo3(signature = (x, y_levels, link = "logit", ridge = 0.0))]
fn fit_ordered<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y_levels: &Bound<'py, PyAny>,
    link: &str,
    ridge: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yl = extract_usize_vec(y_levels)?;
    let xref = xh.as_mat_ref()?;
    let olink = parse_ordered_link(link)?;
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let fit = py
        .detach(|| OrderedModel::fit(xref, &yl, olink, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("cutpoints", vec_f64_to_pyarray1(py, fit.cutpoints))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item(
        "cutpoint_std_errors",
        vec_f64_to_pyarray1(py, fit.cutpoint_std_errors),
    )?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("n_levels", fit.n_levels)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    Ok(out)
}

/// Fit NB2 Negative Binomial MLE estimating regression coefficients and overdispersion alpha.
#[pyfunction]
#[pyo3(signature = (x, y, ridge = 0.0))]
fn fit_negbin<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    ridge: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let fit = py
        .detach(|| NegBinModel::fit(xref, ys, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("alpha", fit.alpha)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("alpha_std_error", fit.alpha_std_error)?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    Ok(out)
}

/// Fit Zero-Inflated Poisson (ZIP) count model (`x_inflate` defaults to `x_count`).
#[pyfunction]
#[pyo3(signature = (x_count, y, x_inflate = None, ridge = 0.0))]
fn fit_zip<'py>(
    py: Python<'py>,
    x_count: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    x_inflate: Option<&Bound<'py, PyAny>>,
    ridge: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let xch = Array2F64::extract(x_count)?;
    let xih = match x_inflate {
        Some(xi) => Some(Array2F64::extract(xi)?),
        None => None,
    };
    let yh = Array1F64::extract(y)?;
    let xcref = xch.as_mat_ref()?;
    let xiref = match &xih {
        Some(h) => h.as_mat_ref()?,
        None => xcref,
    };
    let ys = yh.as_slice()?;
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let fit = py
        .detach(|| ZeroInflatedModel::fit(xcref, xiref, ys, ZeroInflatedKind::Zip, &cfg))
        .map_err(so_err_to_py)?;
    zero_inflated_to_dict(py, fit)
}

/// Fit Zero-Inflated Negative Binomial (ZINB, NB2) count model (`x_inflate` defaults to `x_count`).
#[pyfunction]
#[pyo3(signature = (x_count, y, x_inflate = None, ridge = 0.0))]
fn fit_zinb<'py>(
    py: Python<'py>,
    x_count: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    x_inflate: Option<&Bound<'py, PyAny>>,
    ridge: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let xch = Array2F64::extract(x_count)?;
    let xih = match x_inflate {
        Some(xi) => Some(Array2F64::extract(xi)?),
        None => None,
    };
    let yh = Array1F64::extract(y)?;
    let xcref = xch.as_mat_ref()?;
    let xiref = match &xih {
        Some(h) => h.as_mat_ref()?,
        None => xcref,
    };
    let ys = yh.as_slice()?;
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let fit = py
        .detach(|| ZeroInflatedModel::fit(xcref, xiref, ys, ZeroInflatedKind::Zinb, &cfg))
        .map_err(so_err_to_py)?;
    zero_inflated_to_dict(py, fit)
}

/// Fit Tobit censored regression MLE via Olsen's globally concave reparameterization.
#[pyfunction]
#[pyo3(signature = (x, y, lower_bound = None, upper_bound = None, ridge = 0.0))]
fn fit_tobit<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lower_bound: Option<f64>,
    upper_bound: Option<f64>,
    ridge: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let fit = py
        .detach(|| TobitModel::fit(xref, ys, lower_bound, upper_bound, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("sigma", fit.sigma)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("sigma_std_error", fit.sigma_std_error)?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("n_left_censored", fit.n_left_censored)?;
    out.set_item("n_uncensored", fit.n_uncensored)?;
    out.set_item("n_right_censored", fit.n_right_censored)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    Ok(out)
}

/// Fit Heckman two-step sample-selection model with Greene (1981) corrected SEs.
#[pyfunction]
#[pyo3(signature = (x_outcome, z_select, y_outcome, selected, col_names = None))]
fn fit_heckman<'py>(
    py: Python<'py>,
    x_outcome: &Bound<'py, PyAny>,
    z_select: &Bound<'py, PyAny>,
    y_outcome: &Bound<'py, PyAny>,
    selected: &Bound<'py, PyAny>,
    col_names: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x_outcome)?;
    let zh = Array2F64::extract(z_select)?;
    let yh = Array1F64::extract(y_outcome)?;
    let sel = extract_bool_vec(selected)?;
    let xref = xh.as_mat_ref()?;
    let zref = zh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let fit = py
        .detach(|| HeckmanTwoStep::fit(xref, zref, ys, &sel, col_names.as_deref()))
        .map_err(so_err_to_py)?;
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("beta", vec_f64_to_pyarray1(py, fit.beta))?;
    out.set_item("lambda_coef", fit.lambda_coef)?;
    out.set_item("sigma", fit.sigma)?;
    out.set_item("rho", fit.rho)?;
    out.set_item("gamma", vec_f64_to_pyarray1(py, fit.gamma))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item(
        "inverse_mills_ratio",
        vec_f64_to_pyarray1(py, fit.inverse_mills_ratio),
    )?;
    out.set_item("n_total", fit.n_total)?;
    out.set_item("n_selected", fit.n_selected)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

// ============================================================================
// 5. Robust & quantile regression
// ============================================================================

/// Fit Robust Linear Model (RLM) M-estimator with Huber/Tukey/Andrews/Hampel/Ramsay norms and H1/H2/H3 SEs.
#[pyfunction]
#[pyo3(signature = (x, y, norm = "huber", cov_type = "h1", scale_estimator = "mad", update_scale = true, tuning = None, max_iter = 100, tol = 1e-8, col_names = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches robust M-estimation norm/scale/covariance configuration surface"
)]
fn fit_rlm<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    norm: &str,
    cov_type: &str,
    scale_estimator: &str,
    update_scale: bool,
    tuning: Option<f64>,
    max_iter: usize,
    tol: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let cfg = RlmConfig {
        norm: parse_robust_norm(norm, tuning)?,
        scale_estimator: parse_scale_estimator(scale_estimator)?,
        cov_type: parse_rlm_cov_type(cov_type)?,
        max_iter,
        tol,
        update_scale,
        alpha: 0.05,
    };
    let fit = py
        .detach(|| RlmModel::fit(xref, ys, &cfg, col_names.as_deref()))
        .map_err(so_err_to_py)?;
    rlm_fit_to_dict(py, fit)
}

/// Fit high-breakdown Yohai MM-estimator (S-initial + Tukey biweight redescending refinement).
#[pyfunction]
#[pyo3(signature = (x, y, seed = 42, col_names = None))]
fn fit_mm<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    seed: u64,
    col_names: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let fit = py
        .detach(|| MmEstimator::fit(xref, ys, seed, col_names.as_deref()))
        .map_err(so_err_to_py)?;
    rlm_fit_to_dict(py, fit)
}

/// Simple 1D Theil-Sen median-slope regression with Sen (1968) nonparametric CI.
#[pyfunction]
#[pyo3(signature = (x, y, alpha = 0.05))]
fn theil_sen_1d<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_reg::theil_sen_1d(xs, ys, alpha))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("slope", res.slope)?;
    out.set_item("intercept", res.intercept)?;
    out.set_item("slope_conf_int", conf_int_to_dict(py, res.slope_conf_int)?)?;
    out.set_item("n_pairs", res.n_pairs)?;
    Ok(out)
}

/// Fit Linear Quantile Regression via Portnoy-Koenker interior-point LP with Powell kernel or bootstrap SEs.
#[pyfunction]
#[pyo3(signature = (x, y, tau = 0.5, se_method = "powell", n_boot = 200, seed = 42, tol = 1e-10, max_iter = 200, col_names = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Quantile Regression LP + SE estimation surface"
)]
fn fit_quantreg<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    tau: f64,
    se_method: &str,
    n_boot: usize,
    seed: u64,
    tol: f64,
    max_iter: usize,
    col_names: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let se_m = match se_method.to_ascii_lowercase().as_str() {
        "powell" | "powell_kernel" | "ker" => QuantRegSeMethod::PowellKernel,
        "bootstrap" | "boot" => QuantRegSeMethod::Bootstrap { n_boot, seed },
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid quantreg se_method `{other}` (expected 'powell' or 'bootstrap')"
            )));
        }
    };
    let cfg = QuantRegConfig {
        se_method: se_m,
        ipm: IpmConfig {
            max_iter,
            tol,
            ..IpmConfig::default()
        },
        alpha: 0.05,
    };
    let fit = py
        .detach(|| QuantRegModel::fit(xref, ys, tau, &cfg, col_names.as_deref()))
        .map_err(so_err_to_py)?;
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("tau", fit.tau)?;
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.fitted))?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.residuals))?;
    out.set_item("check_loss", fit.check_loss)?;
    out.set_item("pseudo_r2", fit.pseudo_r2)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

// ============================================================================
// 6. Mixed-effects models (LMM & GLMM)
// ============================================================================

/// Fit Linear Mixed-Effects Model (LMM) via Bates-Machler-Bolker-Walker profiled REML or ML.
#[pyfunction]
#[pyo3(signature = (x, y, z, groups, reml = true, col_names = None))]
fn fit_lmm<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
    reml: bool,
    col_names: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let zh = extract_design_2d(z)?;
    let gr = extract_usize_vec(groups)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let zref = zh.as_mat_ref()?;
    let cfg = LmmConfig {
        reml,
        optim: OptimConfig::default(),
        alpha: 0.05,
    };
    let fit = py
        .detach(|| LmmModel::fit(xref, ys, zref, &gr, &cfg, col_names.as_deref()))
        .map_err(so_err_to_py)?;
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("beta", vec_f64_to_pyarray1(py, fit.beta))?;
    out.set_item("vcov_beta", mat_to_pyarray2(py, fit.vcov_beta.as_ref())?)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("t_values", vec_f64_to_pyarray1(py, fit.t_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("random_cov", mat_to_pyarray2(py, fit.random_cov.as_ref())?)?;
    out.set_item("sigma2", fit.sigma2)?;
    out.set_item("theta", vec_f64_to_pyarray1(py, fit.theta))?;
    out.set_item("blups", mat_to_pyarray2(py, fit.blups.as_ref())?)?;
    out.set_item("group_ids", vec_usize_to_pyarray1(py, fit.group_ids)?)?;
    out.set_item("fitted_fixed", vec_f64_to_pyarray1(py, fit.fitted_fixed))?;
    out.set_item(
        "fitted_conditional",
        vec_f64_to_pyarray1(py, fit.fitted_conditional),
    )?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("deviance", fit.deviance)?;
    out.set_item("reml", fit.reml)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("icc", fit.icc)?;
    out.set_item("r2_marginal", fit.r2_marginal)?;
    out.set_item("r2_conditional", fit.r2_conditional)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_groups", fit.n_groups)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

/// Fit random-intercept Generalized Linear Mixed Model (GLMM) via Laplace or adaptive Gauss-Hermite quadrature.
#[pyfunction]
#[pyo3(signature = (x, y, groups, family = "binomial", n_agq = 1, col_names = None))]
fn fit_glmm<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
    family: &str,
    n_agq: usize,
    col_names: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let gr = extract_usize_vec(groups)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let fam = parse_glmm_family(family)?;
    let cfg = GlmmConfig::default();
    let fit = py
        .detach(|| GlmmModel::fit(xref, ys, &gr, fam, n_agq, &cfg, col_names.as_deref()))
        .map_err(so_err_to_py)?;
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("n_agq", fit.n_agq)?;
    out.set_item("beta", vec_f64_to_pyarray1(py, fit.beta))?;
    out.set_item("tau", fit.tau)?;
    out.set_item("tau2", fit.tau2)?;
    out.set_item("blups", vec_f64_to_pyarray1(py, fit.blups))?;
    out.set_item("group_ids", vec_usize_to_pyarray1(py, fit.group_ids)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_groups", fit.n_groups)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

// ============================================================================
// 7. Penalized & nonparametric regression
// ============================================================================

/// Fit SVD-cached Ridge regression with exact closed-form GCV or LOOCV lambda selection.
#[pyfunction]
#[pyo3(signature = (x, y, lambdas = None, criterion = "gcv", fit_intercept = true))]
fn fit_ridge_cv<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lambdas: Option<&Bound<'py, PyAny>>,
    criterion: &str,
    fit_intercept: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let lh = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ls = match &lh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let crit = parse_ridge_criterion(criterion)?;
    let fit = py
        .detach(|| RidgeModel::fit_cv(xref, ys, ls, crit, fit_intercept))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("intercept", fit.best_fit.intercept)?;
    out.set_item(
        "coefficients",
        vec_f64_to_pyarray1(py, fit.best_fit.coefficients),
    )?;
    out.set_item("best_lambda", fit.best_lambda)?;
    out.set_item("effective_df", fit.best_fit.effective_df)?;
    out.set_item("gcv", fit.best_fit.gcv)?;
    out.set_item("loocv", fit.best_fit.loocv)?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.best_fit.fitted))?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.best_fit.residuals))?;
    out.set_item("lambdas", vec_f64_to_pyarray1(py, fit.lambdas))?;
    out.set_item("scores", vec_f64_to_pyarray1(py, fit.scores))?;
    out.set_item("effective_dfs", vec_f64_to_pyarray1(py, fit.effective_dfs))?;
    Ok(out)
}

/// Fit warm-started K-fold cross-validated ElasticNet (L1 + L2) with `lambda_min` and `lambda_1se`.
#[pyfunction]
#[pyo3(signature = (x, y, lambdas = None, alpha = 1.0, n_folds = 5, seed = 42, fit_intercept = true, non_negative = false, tol = 1e-10, max_iter = 10_000))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches ElasticNet CV coordinate-descent configuration surface"
)]
fn fit_elastic_net_cv<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lambdas: Option<&Bound<'py, PyAny>>,
    alpha: f64,
    n_folds: usize,
    seed: u64,
    fit_intercept: bool,
    non_negative: bool,
    tol: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let lh = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ls = match &lh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let cfg = CoordinateDescentConfig {
        alpha,
        fit_intercept,
        non_negative,
        max_iter,
        tol,
        penalty_factors: None,
    };
    let fit = py
        .detach(|| ElasticNetModel::fit_cv(xref, ys, ls, n_folds, seed, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("lambda_min", fit.lambda_min)?;
    out.set_item("lambda_1se", fit.lambda_1se)?;
    out.set_item("lambdas", vec_f64_to_pyarray1(py, fit.lambdas))?;
    out.set_item("cv_mse", vec_f64_to_pyarray1(py, fit.cv_mse))?;
    out.set_item("cv_se", vec_f64_to_pyarray1(py, fit.cv_se))?;
    out.set_item("intercept_min", fit.fit_min.intercept)?;
    out.set_item("coef_min", vec_f64_to_pyarray1(py, fit.fit_min.coef))?;
    out.set_item("intercept_1se", fit.fit_1se.intercept)?;
    out.set_item("coef_1se", vec_f64_to_pyarray1(py, fit.fit_1se.coef))?;
    Ok(out)
}

/// Fit Javanmard-Montanari / van de Geer Debiased (Desparsified) Lasso with valid post-selection SEs.
#[pyfunction]
#[pyo3(signature = (x, y, fit_intercept = true, lambda_init = None, lambda_nodewise = None, n_folds = 5, seed = 42, alpha = 0.05, col_names = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Debiased Lasso nodewise tuning and inference surface"
)]
fn fit_debiased_lasso<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    fit_intercept: bool,
    lambda_init: Option<f64>,
    lambda_nodewise: Option<f64>,
    n_folds: usize,
    seed: u64,
    alpha: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let cfg = DebiasedLassoConfig {
        fit_intercept,
        lambda_init,
        lambda_nodewise,
        n_folds,
        seed,
        alpha,
    };
    let fit = py
        .detach(|| DebiasedLasso::fit(xref, ys, &cfg, col_names.as_deref()))
        .map_err(so_err_to_py)?;
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("intercept", fit.intercept)?;
    out.set_item(
        "lasso_coefficients",
        vec_f64_to_pyarray1(py, fit.lasso_coefficients),
    )?;
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item(
        "theta_precision",
        mat_to_pyarray2(py, fit.theta_precision.as_ref())?,
    )?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("sigma", fit.sigma)?;
    out.set_item("lambda_init", fit.lambda_init)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

/// Cleveland (1979) LOWESS locally weighted scatterplot smoother (degree 1 or 2).
#[pyfunction]
#[pyo3(signature = (x, y, frac = 0.6666666666666666, iters = 3, degree = 1))]
fn lowess<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    frac: f64,
    iters: usize,
    degree: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_reg::lowess(xs, ys, frac, iters, degree))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("fitted", vec_f64_to_pyarray1(py, res.fitted))?;
    out.set_item(
        "robustness_weights",
        vec_f64_to_pyarray1(py, res.robustness_weights),
    )?;
    out.set_item("frac", res.frac)?;
    out.set_item("iters", res.iters)?;
    out.set_item("degree", res.degree)?;
    Ok(out)
}

/// Reinsch O(n) cubic smoothing spline with exact Takahashi GCV effective-df trace.
#[pyfunction]
#[pyo3(signature = (x, y, lam = None, x_new = None))]
fn fit_smoothing_spline<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lam: Option<f64>,
    x_new: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array1F64::extract(xn)?),
        None => None,
    };
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let xns = match &xnh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let (fit, pred) = py
        .detach(
            || -> so_core::SoResult<(so_reg::SmoothingSplineFit, Option<Vec<f64>>)> {
                let f = SmoothingSpline::fit(xs, ys, lam)?;
                let p = match xns {
                    Some(g) => Some(f.predict(g)?),
                    None => None,
                };
                Ok((f, p))
            },
        )
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("knots", vec_f64_to_pyarray1(py, fit.knots))?;
    out.set_item("knot_values", vec_f64_to_pyarray1(py, fit.knot_values))?;
    out.set_item("second_derivs", vec_f64_to_pyarray1(py, fit.second_derivs))?;
    out.set_item("lam", fit.lambda)?;
    out.set_item("effective_df", fit.effective_df)?;
    out.set_item("gcv", fit.gcv)?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.fitted))?;
    match pred {
        Some(p) => out.set_item("predicted", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted", py.None())?,
    }
    Ok(out)
}

/// Fit an Eilers-Marx P-spline Generalized Additive Model (GAM) via PIRLS with GCV smoothing selection.
#[pyfunction]
#[pyo3(signature = (x_smooths, y, family = "gaussian", link = None, n_basis = 10, degree = 3, lambdas = None, max_iter = 100, tol = 1e-8))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GAM P-spline basis/family/smoothing configuration surface"
)]
fn fit_gam<'py>(
    py: Python<'py>,
    x_smooths: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    family: &str,
    link: Option<&str>,
    n_basis: usize,
    degree: usize,
    lambdas: Option<&Bound<'py, PyAny>>,
    max_iter: usize,
    tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let n_obs = ys.len();
    // Accept either a 2D NumPy array of shape (n_obs, n_smooths) or a sequence of 1D arrays.
    let smooth_vecs: Vec<Vec<f64>> =
        if let Ok(arr2) = x_smooths.extract::<PyReadonlyArray2<'_, f64>>() {
            let view = arr2.as_array();
            let shape = arr2.shape();
            let (n, s) = (shape[0], shape[1]);
            (0..s)
                .map(|j| (0..n).map(|i| view[(i, j)]).collect())
                .collect()
        } else {
            let iter = x_smooths.try_iter()?;
            let mut out = Vec::new();
            for item in iter {
                let elem = item?;
                let h = Array1F64::extract(&elem)?;
                out.push(h.as_slice()?.to_vec());
            }
            if out.len() == n_obs && out.first().is_some_and(|r| r.len() != n_obs) {
                // Row-oriented nested Python list of shape (n_obs, n_smooths)
                let s = out.first().map_or(0, Vec::len);
                (0..s)
                    .map(|j| out.iter().map(|row| row[j]).collect())
                    .collect()
            } else {
                out
            }
        };
    let fam = parse_glm_family(family, 1.0, 1.5)?;
    let parsed_link = match link {
        Some(l) => Some(parse_glm_link(l)?),
        None => None,
    };
    let lams = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = GamConfig {
        n_basis,
        degree,
        link: parsed_link,
        lambdas: lams,
        max_iter,
        tol,
    };

    let fit = py
        .detach(|| {
            let refs: Vec<&[f64]> = smooth_vecs.iter().map(Vec::as_slice).collect();
            GamModel::fit(&refs, ys, fam, &cfg)
        })
        .map_err(so_err_to_py)?;

    let coefs_list = PyList::empty(py);
    for c in fit.smooth_coefs {
        coefs_list.append(PyArray1::from_vec(py, c))?;
    }
    let out = PyDict::new(py);
    out.set_item("intercept", fit.intercept)?;
    out.set_item("smooth_coefs", coefs_list)?;
    out.set_item("lambdas", vec_f64_to_pyarray1(py, fit.lambdas))?;
    out.set_item("edf_total", fit.edf_total)?;
    out.set_item(
        "edf_per_smooth",
        vec_f64_to_pyarray1(py, fit.edf_per_smooth),
    )?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.fitted))?;
    out.set_item("eta", vec_f64_to_pyarray1(py, fit.eta))?;
    out.set_item("deviance", fit.deviance)?;
    out.set_item("gcv", fit.gcv)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    Ok(out)
}

// ============================================================================
// Submodule registration
// ============================================================================

/// Register the `reg` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "reg")?;
    // Linear models & covariance
    sub.add_function(wrap_pyfunction!(fit_ols, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_ols_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_wls, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_gls, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_glsar, &sub)?)?;
    sub.add_function(wrap_pyfunction!(compute_cr2_vcov, &sub)?)?;
    sub.add_function(wrap_pyfunction!(wild_cluster_bootstrap, &sub)?)?;
    // Diagnostics
    sub.add_function(wrap_pyfunction!(breusch_pagan_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(white_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(durbin_watson, &sub)?)?;
    sub.add_function(wrap_pyfunction!(breusch_godfrey_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ramsey_reset_test, &sub)?)?;
    // GLM & GEE
    sub.add_function(wrap_pyfunction!(fit_glm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_glm_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_gee, &sub)?)?;
    // Discrete choice, count & selection
    sub.add_function(wrap_pyfunction!(fit_logit, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_probit, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_mnlogit, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_ordered, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_negbin, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_zip, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_zinb, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_tobit, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_heckman, &sub)?)?;
    // Robust & quantile
    sub.add_function(wrap_pyfunction!(fit_rlm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_mm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(theil_sen_1d, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_quantreg, &sub)?)?;
    // Mixed effects
    sub.add_function(wrap_pyfunction!(fit_lmm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_glmm, &sub)?)?;
    // Penalized & nonparametric
    sub.add_function(wrap_pyfunction!(fit_ridge_cv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_elastic_net_cv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_debiased_lasso, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lowess, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_smoothing_spline, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_gam, &sub)?)?;

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.reg", &sub)?;
    Ok(())
}
