//! Python bindings (`statoxide.dist`) for `so-dist`.
//!
//! Exposes unified parameterized evaluators `eval_continuous`, `eval_discrete`, and
//! `eval_multivariate` covering every Wave 1 probability distribution family with
//! GIL release on evaluation loops.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use so_dist::{
    Bernoulli, Beta, BetaBinomial, BetaPrime, Binomial, Categorical, Cauchy, ChiSquared,
    ContinuousDist, ConwayMaxwellPoisson, Dirichlet, DiscreteDist, DiscreteUniform, Exponential,
    FisherF, Gamma, GeneralizedError, GeneralizedExtremeValue, GeneralizedGamma, GeneralizedPareto,
    Geometric, Gompertz, Gumbel, HalfNormal, HansenSkewT, Hypergeometric, InverseGamma,
    InverseGaussian, InverseWishart, Laplace, LkjCorr, LogLogistic, LogNormal, Logistic,
    MatrixNormal, Multinomial, MultivariateDist, MultivariateNormal, MultivariateStudentT,
    NegativeBinomial, NoncentralChiSquared, NoncentralF, NoncentralT, Normal, Pareto, Poisson,
    Rayleigh, Skellam, SkewNormal, StudentT, TruncatedNormal, Uniform, VonMises, Weibull, Wishart,
    ZeroInflatedNegBin, ZeroInflatedPoisson, Zipf,
};
use so_linalg::mat_ref_row_major;

use crate::numpy_bridge::{
    Array1F64, Array2F64, extract_i64_vec, mat_to_pyarray2, vec_f64_to_pyarray1,
    vec_i64_to_pyarray1,
};
use crate::so_err_to_py;

fn req_f64(params: &Bound<'_, PyDict>, keys: &[&str], dist_name: &str) -> PyResult<f64> {
    for &k in keys {
        if let Some(v) = params.get_item(k)? {
            return v.extract::<f64>();
        }
    }
    Err(PyValueError::new_err(format!(
        "distribution `{dist_name}` requires parameter {}",
        keys.join(" or ")
    )))
}

fn opt_f64(params: &Bound<'_, PyDict>, keys: &[&str], default: f64) -> PyResult<f64> {
    for &k in keys {
        if let Some(v) = params.get_item(k)? {
            return v.extract::<f64>();
        }
    }
    Ok(default)
}

fn has_key(params: &Bound<'_, PyDict>, key: &str) -> PyResult<bool> {
    Ok(params.get_item(key)?.is_some())
}

fn req_u64(params: &Bound<'_, PyDict>, keys: &[&str], dist_name: &str) -> PyResult<u64> {
    for &k in keys {
        if let Some(v) = params.get_item(k)? {
            return v.extract::<u64>();
        }
    }
    Err(PyValueError::new_err(format!(
        "distribution `{dist_name}` requires integer parameter {}",
        keys.join(" or ")
    )))
}

fn req_i64(params: &Bound<'_, PyDict>, keys: &[&str], dist_name: &str) -> PyResult<i64> {
    for &k in keys {
        if let Some(v) = params.get_item(k)? {
            return v.extract::<i64>();
        }
    }
    Err(PyValueError::new_err(format!(
        "distribution `{dist_name}` requires integer parameter {}",
        keys.join(" or ")
    )))
}

fn req_vec_f64(params: &Bound<'_, PyDict>, keys: &[&str], dist_name: &str) -> PyResult<Vec<f64>> {
    for &k in keys {
        if let Some(v) = params.get_item(k)? {
            let h = Array1F64::extract(&v)?;
            return Ok(h.as_slice()?.to_vec());
        }
    }
    Err(PyValueError::new_err(format!(
        "distribution `{dist_name}` requires 1D array parameter {}",
        keys.join(" or ")
    )))
}

fn req_mat_f64<'py>(
    params: &Bound<'py, PyDict>,
    keys: &[&str],
    dist_name: &str,
) -> PyResult<Array2F64<'py>> {
    for &k in keys {
        if let Some(v) = params.get_item(k)? {
            return Array2F64::extract(&v);
        }
    }
    Err(PyValueError::new_err(format!(
        "distribution `{dist_name}` requires 2D matrix parameter {}",
        keys.join(" or ")
    )))
}

fn extract_f64_1d_or_scalar(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(scalar) = obj.extract::<f64>() {
        return Ok(vec![scalar]);
    }
    let holder = Array1F64::extract(obj)?;
    Ok(holder.as_slice()?.to_vec())
}

fn build_continuous(
    name: &str,
    params: &Bound<'_, PyDict>,
) -> PyResult<Box<dyn ContinuousDist + Send + Sync>> {
    let dist: Box<dyn ContinuousDist + Send + Sync> = match name {
        "normal" => Box::new(
            Normal::new(
                opt_f64(params, &["mu", "loc"], 0.0)?,
                opt_f64(params, &["sigma", "scale"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "lognormal" => Box::new(
            LogNormal::new(
                opt_f64(params, &["mu", "loc"], 0.0)?,
                opt_f64(params, &["sigma", "scale"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "half_normal" => Box::new(
            HalfNormal::new(opt_f64(params, &["sigma", "scale"], 1.0)?).map_err(so_err_to_py)?,
        ),
        "truncated_normal" => Box::new(
            TruncatedNormal::new(
                opt_f64(params, &["mu", "loc"], 0.0)?,
                opt_f64(params, &["sigma", "scale"], 1.0)?,
                req_f64(params, &["low", "a"], name)?,
                req_f64(params, &["high", "b"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "student_t" => {
            Box::new(StudentT::new(req_f64(params, &["df", "nu"], name)?).map_err(so_err_to_py)?)
        }
        "noncentral_t" => Box::new(
            NoncentralT::new(
                req_f64(params, &["df", "nu"], name)?,
                req_f64(params, &["nc", "ncp"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "cauchy" => Box::new(
            Cauchy::new(
                opt_f64(params, &["loc", "x0"], 0.0)?,
                opt_f64(params, &["scale", "gamma"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "laplace" => Box::new(
            Laplace::new(
                opt_f64(params, &["loc", "mu"], 0.0)?,
                opt_f64(params, &["scale", "b"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "logistic" => Box::new(
            Logistic::new(
                opt_f64(params, &["loc", "mu"], 0.0)?,
                opt_f64(params, &["scale", "s"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "uniform" => Box::new(
            Uniform::new(
                opt_f64(params, &["low", "a"], 0.0)?,
                opt_f64(params, &["high", "b"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "exponential" => {
            if has_key(params, "scale")? {
                Box::new(
                    Exponential::from_scale(req_f64(params, &["scale"], name)?)
                        .map_err(so_err_to_py)?,
                )
            } else {
                Box::new(
                    Exponential::new(opt_f64(params, &["rate", "lam", "lambda"], 1.0)?)
                        .map_err(so_err_to_py)?,
                )
            }
        }
        "gamma" => {
            let shape = req_f64(params, &["shape", "a", "alpha"], name)?;
            if has_key(params, "scale")? && !has_key(params, "rate")? {
                Box::new(
                    Gamma::from_shape_scale(shape, req_f64(params, &["scale"], name)?)
                        .map_err(so_err_to_py)?,
                )
            } else {
                Box::new(
                    Gamma::new(shape, opt_f64(params, &["rate", "beta"], 1.0)?)
                        .map_err(so_err_to_py)?,
                )
            }
        }
        "invgamma" => Box::new(
            InverseGamma::new(
                req_f64(params, &["shape", "a", "alpha"], name)?,
                opt_f64(params, &["scale", "beta"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "chi2" => Box::new(ChiSquared::new(req_f64(params, &["df"], name)?).map_err(so_err_to_py)?),
        "noncentral_chi2" => Box::new(
            NoncentralChiSquared::new(
                req_f64(params, &["df"], name)?,
                req_f64(params, &["nc", "ncp"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "f" => Box::new(
            FisherF::new(
                req_f64(params, &["df1", "dfn"], name)?,
                req_f64(params, &["df2", "dfd"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "noncentral_f" => Box::new(
            NoncentralF::new(
                req_f64(params, &["df1", "dfn"], name)?,
                req_f64(params, &["df2", "dfd"], name)?,
                req_f64(params, &["nc", "ncp"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "beta" => Box::new(
            Beta::new(
                req_f64(params, &["alpha", "a"], name)?,
                req_f64(params, &["beta", "b"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "beta_prime" => Box::new(
            BetaPrime::new(
                req_f64(params, &["alpha", "a"], name)?,
                req_f64(params, &["beta", "b"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "skewnorm" => Box::new(
            SkewNormal::new(
                opt_f64(params, &["loc", "xi"], 0.0)?,
                opt_f64(params, &["scale", "omega"], 1.0)?,
                req_f64(params, &["alpha", "a"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "hansen_skew_t" => Box::new(
            HansenSkewT::new(
                req_f64(params, &["nu", "df"], name)?,
                req_f64(params, &["lambda", "lam"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "ged" => {
            let beta = req_f64(params, &["beta", "shape"], name)?;
            let unit_var = params
                .get_item("unit_variance")?
                .map_or(Ok(false), |v| v.extract::<bool>())?;
            if unit_var {
                Box::new(GeneralizedError::unit_variance(beta).map_err(so_err_to_py)?)
            } else {
                Box::new(
                    GeneralizedError::new(
                        opt_f64(params, &["loc", "mu"], 0.0)?,
                        opt_f64(params, &["scale", "sigma"], 1.0)?,
                        beta,
                    )
                    .map_err(so_err_to_py)?,
                )
            }
        }
        "weibull" => Box::new(
            Weibull::new(
                req_f64(params, &["shape", "c", "k"], name)?,
                opt_f64(params, &["scale", "lam", "lambda"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "loglogistic" => Box::new(
            LogLogistic::new(
                req_f64(params, &["shape", "c", "beta"], name)?,
                opt_f64(params, &["scale", "alpha"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "invgauss" => Box::new(
            InverseGaussian::new(
                req_f64(params, &["mu"], name)?,
                req_f64(params, &["lambda", "lam", "shape"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "gompertz" => Box::new(
            Gompertz::new(
                req_f64(params, &["shape", "c", "eta"], name)?,
                opt_f64(params, &["scale", "b"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "generalized_gamma" => {
            if has_key(params, "a")? && has_key(params, "c")? {
                Box::new(
                    GeneralizedGamma::from_scipy(
                        req_f64(params, &["a"], name)?,
                        req_f64(params, &["c"], name)?,
                        opt_f64(params, &["scale"], 1.0)?,
                    )
                    .map_err(so_err_to_py)?,
                )
            } else {
                Box::new(
                    GeneralizedGamma::new(
                        opt_f64(params, &["scale"], 1.0)?,
                        req_f64(params, &["d"], name)?,
                        req_f64(params, &["p"], name)?,
                    )
                    .map_err(so_err_to_py)?,
                )
            }
        }
        "rayleigh" => Box::new(
            Rayleigh::new(opt_f64(params, &["scale", "sigma"], 1.0)?).map_err(so_err_to_py)?,
        ),
        "gumbel" => Box::new(
            Gumbel::new(
                opt_f64(params, &["loc", "mu"], 0.0)?,
                opt_f64(params, &["scale", "beta"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "gev" => Box::new(
            GeneralizedExtremeValue::new(
                opt_f64(params, &["loc", "mu"], 0.0)?,
                opt_f64(params, &["scale", "sigma"], 1.0)?,
                req_f64(params, &["shape", "xi", "c"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "gpd" => Box::new(
            GeneralizedPareto::new(
                opt_f64(params, &["loc", "mu"], 0.0)?,
                opt_f64(params, &["scale", "sigma"], 1.0)?,
                req_f64(params, &["shape", "xi", "c"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "pareto" => Box::new(
            Pareto::new(
                opt_f64(params, &["scale", "xm"], 1.0)?,
                req_f64(params, &["shape", "alpha", "b"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "vonmises" => Box::new(
            VonMises::new(
                opt_f64(params, &["mu", "loc"], 0.0)?,
                req_f64(params, &["kappa"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown continuous distribution `{other}`"
            )));
        }
    };
    Ok(dist)
}

fn build_discrete(
    name: &str,
    params: &Bound<'_, PyDict>,
) -> PyResult<Box<dyn DiscreteDist + Send + Sync>> {
    let dist: Box<dyn DiscreteDist + Send + Sync> = match name {
        "bernoulli" => {
            Box::new(Bernoulli::new(req_f64(params, &["p"], name)?).map_err(so_err_to_py)?)
        }
        "binomial" => Box::new(
            Binomial::new(
                req_u64(params, &["n"], name)?,
                req_f64(params, &["p"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "betabinom" => Box::new(
            BetaBinomial::new(
                req_u64(params, &["n"], name)?,
                req_f64(params, &["alpha", "a"], name)?,
                req_f64(params, &["beta", "b"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "poisson" => Box::new(
            Poisson::new(req_f64(params, &["lambda", "lam", "mu"], name)?).map_err(so_err_to_py)?,
        ),
        "negbin" => {
            if has_key(params, "mu")? && has_key(params, "alpha")? {
                Box::new(
                    NegativeBinomial::from_mean_dispersion(
                        req_f64(params, &["mu"], name)?,
                        req_f64(params, &["alpha"], name)?,
                    )
                    .map_err(so_err_to_py)?,
                )
            } else {
                Box::new(
                    NegativeBinomial::new(
                        req_f64(params, &["r", "n"], name)?,
                        req_f64(params, &["p"], name)?,
                    )
                    .map_err(so_err_to_py)?,
                )
            }
        }
        "zip" => Box::new(
            ZeroInflatedPoisson::new(
                req_f64(params, &["pi", "p_zero"], name)?,
                req_f64(params, &["lambda", "lam", "mu"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "zinb" => {
            let pi = req_f64(params, &["pi", "p_zero"], name)?;
            if has_key(params, "mu")? && has_key(params, "alpha")? {
                Box::new(
                    ZeroInflatedNegBin::from_mean_dispersion(
                        pi,
                        req_f64(params, &["mu"], name)?,
                        req_f64(params, &["alpha"], name)?,
                    )
                    .map_err(so_err_to_py)?,
                )
            } else {
                Box::new(
                    ZeroInflatedNegBin::new(
                        pi,
                        req_f64(params, &["r", "n"], name)?,
                        req_f64(params, &["p"], name)?,
                    )
                    .map_err(so_err_to_py)?,
                )
            }
        }
        "geometric" => {
            Box::new(Geometric::new(req_f64(params, &["p"], name)?).map_err(so_err_to_py)?)
        }
        "hypergeom" => Box::new(
            Hypergeometric::new(
                req_u64(params, &["population", "M", "total"], name)?,
                req_u64(params, &["successes", "K", "n"], name)?,
                req_u64(params, &["draws", "N"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "discrete_uniform" => Box::new(
            DiscreteUniform::new(
                req_i64(params, &["low"], name)?,
                req_i64(params, &["high"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "categorical" => Box::new(
            Categorical::new(req_vec_f64(params, &["probs", "p"], name)?).map_err(so_err_to_py)?,
        ),
        "skellam" => Box::new(
            Skellam::new(
                req_f64(params, &["mu1"], name)?,
                req_f64(params, &["mu2"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "zipf" => Box::new(Zipf::new(req_f64(params, &["a", "s"], name)?).map_err(so_err_to_py)?),
        "cmp" => Box::new(
            ConwayMaxwellPoisson::new(
                req_f64(params, &["lambda", "lam"], name)?,
                req_f64(params, &["nu"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown discrete distribution `{other}`"
            )));
        }
    };
    Ok(dist)
}

/// Evaluate a continuous distribution family across evaluation points `x` and optional
/// quantile probabilities `probs`.
///
/// Returns a dict with keys `pdf`, `log_pdf`, `cdf`, `sf`, `log_cdf`, `log_sf`, `ppf`,
/// `isf`, `mean`, `variance`, `skewness`, `excess_kurtosis`, `entropy`, `support`.
#[pyfunction]
#[pyo3(signature = (name, params, x, probs = None))]
fn eval_continuous<'py>(
    py: Python<'py>,
    name: &str,
    params: &Bound<'py, PyDict>,
    x: &Bound<'py, PyAny>,
    probs: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let dist = build_continuous(name, params)?;
    let xs = extract_f64_1d_or_scalar(x)?;
    let ps = match probs {
        Some(p) => extract_f64_1d_or_scalar(p)?,
        None => Vec::new(),
    };

    let (pdf, log_pdf, cdf, sf, log_cdf, log_sf, ppf, isf, mean, var, skew, kurt, entropy, support) =
        py.detach(|| {
            let pdf: Vec<f64> = xs.iter().map(|&v| dist.pdf(v)).collect();
            let log_pdf: Vec<f64> = xs.iter().map(|&v| dist.log_pdf(v)).collect();
            let cdf: Vec<f64> = xs.iter().map(|&v| dist.cdf(v)).collect();
            let sf: Vec<f64> = xs.iter().map(|&v| dist.sf(v)).collect();
            let log_cdf: Vec<f64> = xs.iter().map(|&v| dist.log_cdf(v)).collect();
            let log_sf: Vec<f64> = xs.iter().map(|&v| dist.log_sf(v)).collect();
            let ppf: Vec<f64> = ps.iter().map(|&p| dist.ppf(p)).collect();
            let isf: Vec<f64> = ps.iter().map(|&q| dist.isf(q)).collect();
            (
                pdf,
                log_pdf,
                cdf,
                sf,
                log_cdf,
                log_sf,
                ppf,
                isf,
                dist.mean(),
                dist.variance(),
                dist.skewness(),
                dist.excess_kurtosis(),
                dist.entropy(),
                dist.support(),
            )
        });

    let out = PyDict::new(py);
    out.set_item("pdf", vec_f64_to_pyarray1(py, pdf))?;
    out.set_item("log_pdf", vec_f64_to_pyarray1(py, log_pdf))?;
    out.set_item("cdf", vec_f64_to_pyarray1(py, cdf))?;
    out.set_item("sf", vec_f64_to_pyarray1(py, sf))?;
    out.set_item("log_cdf", vec_f64_to_pyarray1(py, log_cdf))?;
    out.set_item("log_sf", vec_f64_to_pyarray1(py, log_sf))?;
    out.set_item("ppf", vec_f64_to_pyarray1(py, ppf))?;
    out.set_item("isf", vec_f64_to_pyarray1(py, isf))?;
    out.set_item("mean", mean)?;
    out.set_item("variance", var)?;
    out.set_item("skewness", skew)?;
    out.set_item("excess_kurtosis", kurt)?;
    out.set_item("entropy", entropy)?;
    out.set_item("support", support)?;
    Ok(out)
}

/// Evaluate a discrete distribution family across integer points `k` and optional
/// quantile probabilities `probs`.
///
/// Returns a dict with keys `pmf`, `log_pmf`, `cdf`, `sf`, `ppf`, `isf`, `mean`,
/// `variance`, `entropy`, `support`.
#[pyfunction]
#[pyo3(signature = (name, params, k, probs = None))]
fn eval_discrete<'py>(
    py: Python<'py>,
    name: &str,
    params: &Bound<'py, PyDict>,
    k: &Bound<'py, PyAny>,
    probs: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let dist = build_discrete(name, params)?;
    let ks = extract_i64_vec(k)?;
    let ps = match probs {
        Some(p) => extract_f64_1d_or_scalar(p)?,
        None => Vec::new(),
    };

    let (pmf, log_pmf, cdf, sf, ppf, isf, mean, var, entropy, support) = py.detach(|| {
        let pmf: Vec<f64> = ks.iter().map(|&ki| dist.pmf(ki)).collect();
        let log_pmf: Vec<f64> = ks.iter().map(|&ki| dist.log_pmf(ki)).collect();
        let cdf: Vec<f64> = ks.iter().map(|&ki| dist.cdf(ki)).collect();
        let sf: Vec<f64> = ks.iter().map(|&ki| dist.sf(ki)).collect();
        let ppf: Vec<i64> = ps.iter().map(|&p| dist.ppf(p)).collect();
        let isf: Vec<i64> = ps.iter().map(|&q| dist.ppf(1.0 - q)).collect();
        (
            pmf,
            log_pmf,
            cdf,
            sf,
            ppf,
            isf,
            dist.mean(),
            dist.variance(),
            dist.entropy(),
            dist.support(),
        )
    });

    let out = PyDict::new(py);
    out.set_item("pmf", vec_f64_to_pyarray1(py, pmf))?;
    out.set_item("log_pmf", vec_f64_to_pyarray1(py, log_pmf))?;
    out.set_item("cdf", vec_f64_to_pyarray1(py, cdf))?;
    out.set_item("sf", vec_f64_to_pyarray1(py, sf))?;
    out.set_item("ppf", vec_i64_to_pyarray1(py, ppf))?;
    out.set_item("isf", vec_i64_to_pyarray1(py, isf))?;
    out.set_item("mean", mean)?;
    out.set_item("variance", var)?;
    out.set_item("entropy", entropy)?;
    out.set_item("support", support)?;
    Ok(out)
}

fn eval_vector_mv<'py, D: MultivariateDist + Send + Sync>(
    py: Python<'py>,
    dist: &D,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    if let Ok(mat_holder) = Array2F64::extract(x) {
        let m = mat_holder.as_mat_ref()?;
        let n = m.nrows();
        let d = m.ncols();
        let (log_pdfs, pdfs, mean, cov, entropy) = py
            .detach(|| {
                let mut lps = Vec::with_capacity(n);
                let mut ps = Vec::with_capacity(n);
                let mut row = vec![0.0_f64; d];
                for i in 0..n {
                    for (j, slot) in row.iter_mut().enumerate() {
                        *slot = m[(i, j)];
                    }
                    let lp = dist.log_pdf(&row)?;
                    lps.push(lp);
                    ps.push(if lp == f64::NEG_INFINITY {
                        0.0
                    } else {
                        lp.exp()
                    });
                }
                Ok((lps, ps, dist.mean(), dist.cov(), dist.entropy()))
            })
            .map_err(so_err_to_py)?;
        out.set_item("log_pdf", vec_f64_to_pyarray1(py, log_pdfs))?;
        out.set_item("pdf", vec_f64_to_pyarray1(py, pdfs))?;
        out.set_item("mean", vec_f64_to_pyarray1(py, mean))?;
        match cov {
            Some(c) => out.set_item("cov", mat_to_pyarray2(py, c.as_ref())?)?,
            None => out.set_item("cov", py.None())?,
        }
        out.set_item("entropy", entropy)?;
    } else {
        let x_holder = Array1F64::extract(x)?;
        let x_slice = x_holder.as_slice()?;
        let (lp, p, mean, cov, entropy) = py
            .detach(|| {
                let lp = dist.log_pdf(x_slice)?;
                let p = if lp == f64::NEG_INFINITY {
                    0.0
                } else {
                    lp.exp()
                };
                Ok((lp, p, dist.mean(), dist.cov(), dist.entropy()))
            })
            .map_err(so_err_to_py)?;
        out.set_item("log_pdf", lp)?;
        out.set_item("pdf", p)?;
        out.set_item("mean", vec_f64_to_pyarray1(py, mean))?;
        match cov {
            Some(c) => out.set_item("cov", mat_to_pyarray2(py, c.as_ref())?)?,
            None => out.set_item("cov", py.None())?,
        }
        out.set_item("entropy", entropy)?;
    }
    Ok(out)
}

/// Evaluate a multivariate or matrix-variate distribution (`mvn`, `mvt`, `dirichlet`,
/// `multinomial`, `wishart`, `invwishart`, `lkj_cholesky`, `lkj_corr`, `matrix_normal`).
///
/// Returns a dict with keys `log_pdf`, `pdf`, `mean`, `cov`, `entropy`.
#[pyfunction]
fn eval_multivariate<'py>(
    py: Python<'py>,
    name: &str,
    params: &Bound<'py, PyDict>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    match name {
        "mvn" => {
            let mean = req_vec_f64(params, &["mean", "mu", "loc"], name)?;
            let dist = if has_key(params, "precision")? {
                let prec = req_mat_f64(params, &["precision"], name)?;
                MultivariateNormal::from_precision(mean, prec.as_mat_ref()?)
                    .map_err(so_err_to_py)?
            } else {
                let cov = req_mat_f64(params, &["cov", "sigma"], name)?;
                MultivariateNormal::new(mean, cov.as_mat_ref()?).map_err(so_err_to_py)?
            };
            eval_vector_mv(py, &dist, x)
        }
        "mvt" => {
            let loc = req_vec_f64(params, &["loc", "mean", "mu"], name)?;
            let scale = req_mat_f64(params, &["scale", "cov", "sigma"], name)?;
            let df = req_f64(params, &["df", "nu"], name)?;
            let dist =
                MultivariateStudentT::new(loc, scale.as_mat_ref()?, df).map_err(so_err_to_py)?;
            eval_vector_mv(py, &dist, x)
        }
        "dirichlet" => {
            let alpha = req_vec_f64(params, &["alpha"], name)?;
            let dist = Dirichlet::new(alpha).map_err(so_err_to_py)?;
            eval_vector_mv(py, &dist, x)
        }
        "multinomial" => {
            let n = req_u64(params, &["n"], name)?;
            let probs = req_vec_f64(params, &["probs", "p"], name)?;
            let dist = Multinomial::new(n, probs).map_err(so_err_to_py)?;
            eval_vector_mv(py, &dist, x)
        }
        "wishart" => {
            let df = req_f64(params, &["df", "nu"], name)?;
            let scale = req_mat_f64(params, &["scale", "V"], name)?;
            let dist = Wishart::new(df, scale.as_mat_ref()?).map_err(so_err_to_py)?;
            let d = dist.matrix_dim();
            let lp = if let Ok(mat_holder) = Array2F64::extract(x) {
                let x_ref = mat_holder.as_mat_ref()?;
                py.detach(|| dist.log_pdf_mat(x_ref))
                    .map_err(so_err_to_py)?
            } else {
                let vec_holder = Array1F64::extract(x)?;
                let slice = vec_holder.as_slice()?;
                py.detach(|| {
                    let m = mat_ref_row_major(slice, d, d)?;
                    dist.log_pdf_mat(m)
                })
                .map_err(so_err_to_py)?
            };
            let pdf = if lp == f64::NEG_INFINITY {
                0.0
            } else {
                lp.exp()
            };
            let out = PyDict::new(py);
            out.set_item("log_pdf", lp)?;
            out.set_item("pdf", pdf)?;
            out.set_item("mean", mat_to_pyarray2(py, dist.mean_mat().as_ref())?)?;
            match dist.cov() {
                Some(c) => out.set_item("cov", mat_to_pyarray2(py, c.as_ref())?)?,
                None => out.set_item("cov", py.None())?,
            }
            out.set_item("entropy", dist.entropy())?;
            Ok(out)
        }
        "invwishart" => {
            let df = req_f64(params, &["df", "nu"], name)?;
            let scale = req_mat_f64(params, &["scale", "psi"], name)?;
            let dist = InverseWishart::new(df, scale.as_mat_ref()?).map_err(so_err_to_py)?;
            let d = dist.matrix_dim();
            let lp = if let Ok(mat_holder) = Array2F64::extract(x) {
                let x_ref = mat_holder.as_mat_ref()?;
                py.detach(|| dist.log_pdf_mat(x_ref))
                    .map_err(so_err_to_py)?
            } else {
                let vec_holder = Array1F64::extract(x)?;
                let slice = vec_holder.as_slice()?;
                py.detach(|| {
                    let m = mat_ref_row_major(slice, d, d)?;
                    dist.log_pdf_mat(m)
                })
                .map_err(so_err_to_py)?
            };
            let pdf = if lp == f64::NEG_INFINITY {
                0.0
            } else {
                lp.exp()
            };
            let out = PyDict::new(py);
            out.set_item("log_pdf", lp)?;
            out.set_item("pdf", pdf)?;
            match dist.mean_mat() {
                Some(m) => out.set_item("mean", mat_to_pyarray2(py, m.as_ref())?)?,
                None => out.set_item("mean", py.None())?,
            }
            match dist.cov() {
                Some(c) => out.set_item("cov", mat_to_pyarray2(py, c.as_ref())?)?,
                None => out.set_item("cov", py.None())?,
            }
            out.set_item("entropy", dist.entropy())?;
            Ok(out)
        }
        "lkj_cholesky" | "lkj_corr" => {
            let dim_u64 = req_u64(params, &["dim", "n", "d"], name)?;
            let dim = usize::try_from(dim_u64)
                .map_err(|_| PyValueError::new_err("LKJ dim exceeds usize"))?;
            let eta = req_f64(params, &["eta"], name)?;
            let dist = LkjCorr::new(dim, eta).map_err(so_err_to_py)?;
            let is_chol = name == "lkj_cholesky";

            let lp = if let Ok(mat_holder) = Array2F64::extract(x) {
                let x_ref = mat_holder.as_mat_ref()?;
                py.detach(|| {
                    if is_chol {
                        dist.log_pdf_cholesky(x_ref)
                    } else {
                        dist.log_pdf_mat(x_ref)
                    }
                })
                .map_err(so_err_to_py)?
            } else {
                let vec_holder = Array1F64::extract(x)?;
                let slice = vec_holder.as_slice()?;
                py.detach(|| {
                    if is_chol && slice.len() == dim * (dim + 1) / 2 {
                        dist.log_pdf_cholesky_packed(slice)
                    } else {
                        let m = mat_ref_row_major(slice, dim, dim)?;
                        if is_chol {
                            dist.log_pdf_cholesky(m)
                        } else {
                            dist.log_pdf_mat(m)
                        }
                    }
                })
                .map_err(so_err_to_py)?
            };
            let pdf = if lp == f64::NEG_INFINITY {
                0.0
            } else {
                lp.exp()
            };
            let out = PyDict::new(py);
            out.set_item("log_pdf", lp)?;
            out.set_item("pdf", pdf)?;
            out.set_item("mean", vec_f64_to_pyarray1(py, dist.mean()))?;
            match dist.cov() {
                Some(c) => out.set_item("cov", mat_to_pyarray2(py, c.as_ref())?)?,
                None => out.set_item("cov", py.None())?,
            }
            out.set_item("entropy", dist.entropy())?;
            Ok(out)
        }
        "matrix_normal" => {
            let mean_m = req_mat_f64(params, &["mean", "M"], name)?;
            let row_cov = req_mat_f64(params, &["row_cov", "U"], name)?;
            let col_cov = req_mat_f64(params, &["col_cov", "V"], name)?;
            let dist = MatrixNormal::new(
                mean_m.as_mat_ref()?,
                row_cov.as_mat_ref()?,
                col_cov.as_mat_ref()?,
            )
            .map_err(so_err_to_py)?;
            let x_holder = Array2F64::extract(x)?;
            let x_ref = x_holder.as_mat_ref()?;
            let lp = py
                .detach(|| dist.log_pdf_mat(x_ref))
                .map_err(so_err_to_py)?;
            let pdf = if lp == f64::NEG_INFINITY {
                0.0
            } else {
                lp.exp()
            };
            let out = PyDict::new(py);
            out.set_item("log_pdf", lp)?;
            out.set_item("pdf", pdf)?;
            out.set_item("mean", mat_to_pyarray2(py, dist.mean_mat())?)?;
            match dist.cov() {
                Some(c) => out.set_item("cov", mat_to_pyarray2(py, c.as_ref())?)?,
                None => out.set_item("cov", py.None())?,
            }
            out.set_item("entropy", dist.entropy())?;
            Ok(out)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown multivariate distribution `{other}`"
        ))),
    }
}

/// Register the `dist` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "dist")?;
    sub.add_function(wrap_pyfunction!(eval_continuous, &sub)?)?;
    sub.add_function(wrap_pyfunction!(eval_discrete, &sub)?)?;
    sub.add_function(wrap_pyfunction!(eval_multivariate, &sub)?)?;
    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.dist", &sub)?;
    Ok(())
}
