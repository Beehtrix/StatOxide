//! Python bindings (`statoxide.special`) for `so-special`.
//!
//! Every scalar special function accepts either Python floats (returning a `float`)
//! or 1D NumPy arrays / sequences with NumPy-style scalar broadcasting (releasing the
//! GIL and returning a 1D `numpy.ndarray` of `float64`).

use numpy::PyArray1;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::numpy_bridge::{
    Array1F64, ScalarOrArray1, ScalarOrSlice, resolve_broadcast_len, vec_f64_to_pyarray1,
};

/// Element-count threshold above which 1D array kernels switch to Rayon parallelism.
const PAR_THRESHOLD: usize = 16_384;
/// Minimum Rayon chunk size to amortize thread-pool scheduling overhead on fast scalar kernels.
const PAR_MIN_CHUNK: usize = 4_096;

#[inline]
fn eval_unary<'py, F>(py: Python<'py>, x: &Bound<'py, PyAny>, f: F) -> PyResult<Bound<'py, PyAny>>
where
    F: Fn(f64) -> f64 + Copy + Send + Sync,
{
    match ScalarOrArray1::extract(x)? {
        ScalarOrArray1::Scalar(v) => Ok(f(v).into_pyobject(py)?.into_any()),
        ScalarOrArray1::Array(arr) => {
            let slice = arr.as_slice()?;
            let out = py.detach(|| {
                if slice.len() >= PAR_THRESHOLD {
                    slice
                        .par_iter()
                        .with_min_len(PAR_MIN_CHUNK)
                        .map(|&v| f(v))
                        .collect::<Vec<f64>>()
                } else {
                    slice.iter().map(|&v| f(v)).collect::<Vec<f64>>()
                }
            });
            Ok(vec_f64_to_pyarray1(py, out).into_any())
        }
    }
}

#[inline]
fn eval_binary<'py, F>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    f: F,
) -> PyResult<Bound<'py, PyAny>>
where
    F: Fn(f64, f64) -> f64 + Copy + Send + Sync,
{
    let va = ScalarOrArray1::extract(a)?;
    let vb = ScalarOrArray1::extract(b)?;
    let n_opt = resolve_broadcast_len(&[va.array_len()?, vb.array_len()?])?;
    let a_view = va.as_view()?;
    let b_view = vb.as_view()?;
    match n_opt {
        None => Ok(f(a_view.get(0), b_view.get(0))
            .into_pyobject(py)?
            .into_any()),
        Some(n) => {
            let out = py.detach(|| match (a_view, b_view) {
                (ScalarOrSlice::Scalar(av), ScalarOrSlice::Slice(bs)) => {
                    if n >= PAR_THRESHOLD {
                        bs.par_iter()
                            .with_min_len(PAR_MIN_CHUNK)
                            .map(|&bv| f(av, bv))
                            .collect::<Vec<f64>>()
                    } else {
                        bs.iter().map(|&bv| f(av, bv)).collect::<Vec<f64>>()
                    }
                }
                (ScalarOrSlice::Slice(as_), ScalarOrSlice::Scalar(bv)) => {
                    if n >= PAR_THRESHOLD {
                        as_.par_iter()
                            .with_min_len(PAR_MIN_CHUNK)
                            .map(|&av| f(av, bv))
                            .collect::<Vec<f64>>()
                    } else {
                        as_.iter().map(|&av| f(av, bv)).collect::<Vec<f64>>()
                    }
                }
                (ScalarOrSlice::Slice(as_), ScalarOrSlice::Slice(bs)) => {
                    if n >= PAR_THRESHOLD {
                        as_.par_iter()
                            .zip(bs.par_iter())
                            .with_min_len(PAR_MIN_CHUNK)
                            .map(|(&av, &bv)| f(av, bv))
                            .collect::<Vec<f64>>()
                    } else {
                        as_.iter()
                            .zip(bs.iter())
                            .map(|(&av, &bv)| f(av, bv))
                            .collect::<Vec<f64>>()
                    }
                }
                (ScalarOrSlice::Scalar(av), ScalarOrSlice::Scalar(bv)) => vec![f(av, bv); n],
            });
            Ok(vec_f64_to_pyarray1(py, out).into_any())
        }
    }
}

#[inline]
fn eval_ternary<'py, F>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
    f: F,
) -> PyResult<Bound<'py, PyAny>>
where
    F: Fn(f64, f64, f64) -> f64 + Copy + Send + Sync,
{
    let va = ScalarOrArray1::extract(a)?;
    let vb = ScalarOrArray1::extract(b)?;
    let vc = ScalarOrArray1::extract(c)?;
    let n_opt = resolve_broadcast_len(&[va.array_len()?, vb.array_len()?, vc.array_len()?])?;
    let a_view = va.as_view()?;
    let b_view = vb.as_view()?;
    let c_view = vc.as_view()?;
    match n_opt {
        None => Ok(f(a_view.get(0), b_view.get(0), c_view.get(0))
            .into_pyobject(py)?
            .into_any()),
        Some(n) => {
            let out = py.detach(|| match (a_view, b_view, c_view) {
                (
                    ScalarOrSlice::Scalar(av),
                    ScalarOrSlice::Scalar(bv),
                    ScalarOrSlice::Slice(cs),
                ) => {
                    if n >= PAR_THRESHOLD {
                        cs.par_iter()
                            .with_min_len(PAR_MIN_CHUNK)
                            .map(|&cv| f(av, bv, cv))
                            .collect::<Vec<f64>>()
                    } else {
                        cs.iter().map(|&cv| f(av, bv, cv)).collect::<Vec<f64>>()
                    }
                }
                (
                    ScalarOrSlice::Slice(as_),
                    ScalarOrSlice::Scalar(bv),
                    ScalarOrSlice::Scalar(cv),
                ) => {
                    if n >= PAR_THRESHOLD {
                        as_.par_iter()
                            .with_min_len(PAR_MIN_CHUNK)
                            .map(|&av| f(av, bv, cv))
                            .collect::<Vec<f64>>()
                    } else {
                        as_.iter().map(|&av| f(av, bv, cv)).collect::<Vec<f64>>()
                    }
                }
                _ => {
                    if n >= PAR_THRESHOLD {
                        (0..n)
                            .into_par_iter()
                            .with_min_len(PAR_MIN_CHUNK)
                            .map(|i| f(a_view.get(i), b_view.get(i), c_view.get(i)))
                            .collect::<Vec<f64>>()
                    } else {
                        (0..n)
                            .map(|i| f(a_view.get(i), b_view.get(i), c_view.get(i)))
                            .collect::<Vec<f64>>()
                    }
                }
            });
            Ok(vec_f64_to_pyarray1(py, out).into_any())
        }
    }
}

#[inline]
fn eval_quaternary<'py, F>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    f: F,
) -> PyResult<Bound<'py, PyAny>>
where
    F: Fn(f64, f64, f64, f64) -> f64 + Copy + Send + Sync,
{
    let va = ScalarOrArray1::extract(a)?;
    let vb = ScalarOrArray1::extract(b)?;
    let vc = ScalarOrArray1::extract(c)?;
    let vd = ScalarOrArray1::extract(d)?;
    let n_opt = resolve_broadcast_len(&[
        va.array_len()?,
        vb.array_len()?,
        vc.array_len()?,
        vd.array_len()?,
    ])?;
    let a_view = va.as_view()?;
    let b_view = vb.as_view()?;
    let c_view = vc.as_view()?;
    let d_view = vd.as_view()?;
    match n_opt {
        None => Ok(
            f(a_view.get(0), b_view.get(0), c_view.get(0), d_view.get(0))
                .into_pyobject(py)?
                .into_any(),
        ),
        Some(n) => {
            let out = py.detach(|| {
                if n >= PAR_THRESHOLD {
                    (0..n)
                        .into_par_iter()
                        .with_min_len(PAR_MIN_CHUNK)
                        .map(|i| f(a_view.get(i), b_view.get(i), c_view.get(i), d_view.get(i)))
                        .collect::<Vec<f64>>()
                } else {
                    (0..n)
                        .map(|i| f(a_view.get(i), b_view.get(i), c_view.get(i), d_view.get(i)))
                        .collect::<Vec<f64>>()
                }
            });
            Ok(vec_f64_to_pyarray1(py, out).into_any())
        }
    }
}

#[pyfunction]
fn lgamma<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::lgamma)
}

#[pyfunction]
fn digamma<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::digamma)
}

#[pyfunction]
fn trigamma<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::trigamma)
}

#[pyfunction]
fn polygamma<'py>(py: Python<'py>, n: u32, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, |v| so_special::polygamma(n, v))
}

#[pyfunction]
fn lbeta<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, a, b, so_special::lbeta)
}

#[pyfunction]
fn gammainc<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, a, x, so_special::gammainc)
}

#[pyfunction]
fn gammaincc<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, a, x, so_special::gammaincc)
}

#[pyfunction]
fn gammaincinv<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, a, p, so_special::gammaincinv)
}

#[pyfunction]
fn gammainccinv<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, a, q, so_special::gammainccinv)
}

#[pyfunction]
fn betainc<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_ternary(py, a, b, x, so_special::betainc)
}

#[pyfunction]
fn betaincc<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_ternary(py, a, b, x, so_special::betaincc)
}

#[pyfunction]
fn betaincinv<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    p: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_ternary(py, a, b, p, so_special::betaincinv)
}

#[pyfunction]
fn betainccinv<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_ternary(py, a, b, q, so_special::betainccinv)
}

#[pyfunction]
fn erf<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::erf)
}

#[pyfunction]
fn erfc<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::erfc)
}

#[pyfunction]
fn erfcx<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::erfcx)
}

#[pyfunction]
fn erfinv<'py>(py: Python<'py>, y: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, y, so_special::erfinv)
}

#[pyfunction]
fn erfcinv<'py>(py: Python<'py>, y: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, y, so_special::erfcinv)
}

#[pyfunction]
fn norm_cdf<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::norm_cdf)
}

#[pyfunction]
fn norm_sf<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::norm_sf)
}

#[pyfunction]
fn log_ndtr<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::log_ndtr)
}

#[pyfunction]
fn norm_ppf<'py>(py: Python<'py>, p: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, p, so_special::norm_ppf)
}

#[pyfunction]
fn norm_isf<'py>(py: Python<'py>, q: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, q, so_special::norm_isf)
}

#[pyfunction]
fn owens_t<'py>(
    py: Python<'py>,
    h: &Bound<'py, PyAny>,
    a: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, h, a, so_special::owens_t)
}

#[pyfunction]
fn bessel_i0<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::bessel_i0)
}

#[pyfunction]
fn bessel_i1<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::bessel_i1)
}

#[pyfunction]
fn bessel_i0e<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::bessel_i0e)
}

#[pyfunction]
fn bessel_i1e<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::bessel_i1e)
}

#[pyfunction]
fn bessel_k0<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::bessel_k0)
}

#[pyfunction]
fn bessel_k1<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::bessel_k1)
}

#[pyfunction]
fn bessel_k0e<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::bessel_k0e)
}

#[pyfunction]
fn bessel_k1e<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::bessel_k1e)
}

#[pyfunction]
fn bessel_iv<'py>(
    py: Python<'py>,
    nu: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, nu, x, so_special::bessel_iv)
}

#[pyfunction]
fn bessel_kv<'py>(
    py: Python<'py>,
    nu: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, nu, x, so_special::bessel_kv)
}

#[pyfunction]
fn lambert_w0<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::lambert_w0)
}

#[pyfunction]
fn lambert_wm1<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::lambert_wm1)
}

#[pyfunction]
fn nchisq_cdf<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    df: &Bound<'py, PyAny>,
    nc: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_ternary(py, x, df, nc, so_special::nchisq_cdf)
}

#[pyfunction]
fn nchisq_sf<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    df: &Bound<'py, PyAny>,
    nc: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_ternary(py, x, df, nc, so_special::nchisq_sf)
}

#[pyfunction]
fn nct_cdf<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    df: &Bound<'py, PyAny>,
    nc: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_ternary(py, x, df, nc, so_special::nct_cdf)
}

#[pyfunction]
fn ncf_cdf<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    df1: &Bound<'py, PyAny>,
    df2: &Bound<'py, PyAny>,
    nc: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_quaternary(py, x, df1, df2, nc, so_special::ncf_cdf)
}

#[pyfunction]
fn hyp1f1<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_ternary(py, a, b, z, so_special::hyp1f1)
}

#[pyfunction]
fn hyp2f1<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_quaternary(py, a, b, c, z, so_special::hyp2f1)
}

#[pyfunction]
fn autocovariance_fft<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let arr = Array1F64::extract(x)?;
    let slice = arr.as_slice()?;
    let out = py.detach(|| so_special::autocovariance_fft(slice));
    Ok(vec_f64_to_pyarray1(py, out))
}

/// Register the `special` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "special")?;
    sub.add_function(wrap_pyfunction!(lgamma, &sub)?)?;
    sub.add_function(wrap_pyfunction!(digamma, &sub)?)?;
    sub.add_function(wrap_pyfunction!(trigamma, &sub)?)?;
    sub.add_function(wrap_pyfunction!(polygamma, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lbeta, &sub)?)?;
    sub.add_function(wrap_pyfunction!(gammainc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(gammaincc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(gammaincinv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(gammainccinv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(betainc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(betaincc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(betaincinv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(betainccinv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(erf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(erfc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(erfcx, &sub)?)?;
    sub.add_function(wrap_pyfunction!(erfinv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(erfcinv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(norm_cdf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(norm_sf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(log_ndtr, &sub)?)?;
    sub.add_function(wrap_pyfunction!(norm_ppf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(norm_isf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(owens_t, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_i0, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_i1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_i0e, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_i1e, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_k0, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_k1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_k0e, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_k1e, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_iv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_kv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lambert_w0, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lambert_wm1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(nchisq_cdf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(nchisq_sf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(nct_cdf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ncf_cdf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hyp1f1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hyp2f1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(autocovariance_fft, &sub)?)?;
    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.special", &sub)?;
    Ok(())
}
