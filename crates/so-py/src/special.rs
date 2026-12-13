//! Python bindings (`statoxide.special`) for `so-special`.
//!
//! Every scalar special function accepts either Python floats (returning a `float`)
//! or 1D NumPy arrays / sequences with NumPy-style scalar broadcasting (releasing the
//! GIL and returning a 1D `numpy.ndarray` of `float64`).

use std::cell::RefCell;

use numpy::{Complex32, Complex64 as NpComplex64, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyInt;
use rayon::prelude::*;

use crate::numpy_bridge::{
    Array1F64, ScalarOrArray1, ScalarOrSlice, extract_i64_vec, resolve_broadcast_len,
    vec_f64_to_pyarray1, vec_i64_to_pyarray1,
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

enum ScalarOrU64 {
    Scalar(u64),
    Array(Vec<u64>),
}

impl ScalarOrU64 {
    fn extract(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        if obj.is_instance_of::<PyInt>() {
            let v = obj.extract::<u64>().map_err(|_| {
                PyValueError::new_err("expected non-negative integer for combinatorial function")
            })?;
            return Ok(Self::Scalar(v));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u64>>() {
            let v = match arr.as_slice() {
                Ok(s) => s.to_vec(),
                Err(_) => arr.as_array().iter().copied().collect(),
            };
            return Ok(Self::Array(v));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
            let v = arr
                .as_array()
                .iter()
                .map(|&x| {
                    u64::try_from(x).map_err(|_| {
                        PyValueError::new_err(format!("expected non-negative integer, got {x}"))
                    })
                })
                .collect::<PyResult<Vec<u64>>>()?;
            return Ok(Self::Array(v));
        }
        if let Ok(v) = obj.extract::<u64>() {
            return Ok(Self::Scalar(v));
        }
        let vals = extract_i64_vec(obj)?;
        let uvals = vals
            .into_iter()
            .map(|x| {
                u64::try_from(x).map_err(|_| {
                    PyValueError::new_err(format!("expected non-negative integer, got {x}"))
                })
            })
            .collect::<PyResult<Vec<u64>>>()?;
        Ok(Self::Array(uvals))
    }

    fn array_len(&self) -> Option<usize> {
        match self {
            Self::Scalar(_) => None,
            Self::Array(v) => Some(v.len()),
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> u64 {
        match self {
            Self::Scalar(v) => *v,
            Self::Array(s) => s[idx],
        }
    }
}

#[inline]
fn eval_unary_u64<'py, F>(
    py: Python<'py>,
    n: &Bound<'py, PyAny>,
    f: F,
) -> PyResult<Bound<'py, PyAny>>
where
    F: Fn(u64) -> f64 + Copy + Send + Sync,
{
    match ScalarOrU64::extract(n)? {
        ScalarOrU64::Scalar(v) => Ok(f(v).into_pyobject(py)?.into_any()),
        ScalarOrU64::Array(arr) => {
            let out = py.detach(|| {
                if arr.len() >= PAR_THRESHOLD {
                    arr.par_iter()
                        .with_min_len(PAR_MIN_CHUNK)
                        .map(|&v| f(v))
                        .collect::<Vec<f64>>()
                } else {
                    arr.iter().map(|&v| f(v)).collect::<Vec<f64>>()
                }
            });
            Ok(vec_f64_to_pyarray1(py, out).into_any())
        }
    }
}

#[inline]
fn eval_binary_u64<'py, F>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    f: F,
) -> PyResult<Bound<'py, PyAny>>
where
    F: Fn(u64, u64) -> f64 + Copy + Send + Sync,
{
    let va = ScalarOrU64::extract(a)?;
    let vb = ScalarOrU64::extract(b)?;
    let n_opt = resolve_broadcast_len(&[va.array_len(), vb.array_len()])?;
    match n_opt {
        None => Ok(f(va.get(0), vb.get(0)).into_pyobject(py)?.into_any()),
        Some(n) => {
            let out = py.detach(|| {
                if n >= PAR_THRESHOLD {
                    (0..n)
                        .into_par_iter()
                        .with_min_len(PAR_MIN_CHUNK)
                        .map(|i| f(va.get(i), vb.get(i)))
                        .collect::<Vec<f64>>()
                } else {
                    (0..n)
                        .map(|i| f(va.get(i), vb.get(i)))
                        .collect::<Vec<f64>>()
                }
            });
            Ok(vec_f64_to_pyarray1(py, out).into_any())
        }
    }
}

fn extract_complex_vec(
    x: &Bound<'_, PyAny>,
    x_im: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<so_special::Complex64>> {
    if let Some(im_obj) = x_im {
        let re_arr = Array1F64::extract(x)?;
        let im_arr = Array1F64::extract(im_obj)?;
        let re_slice = re_arr.as_slice()?;
        let im_slice = im_arr.as_slice()?;
        if re_slice.len() != im_slice.len() {
            return Err(PyValueError::new_err(format!(
                "real and imaginary parts must have equal length, got {} and {}",
                re_slice.len(),
                im_slice.len()
            )));
        }
        return Ok(re_slice
            .iter()
            .zip(im_slice.iter())
            .map(|(&re, &im)| so_special::Complex64::new(re, im))
            .collect());
    }
    if let Ok(arr) = x.extract::<PyReadonlyArray1<'_, NpComplex64>>() {
        if let Ok(s) = arr.as_slice() {
            return Ok(s
                .iter()
                .map(|c| so_special::Complex64::new(c.re, c.im))
                .collect());
        }
        return Ok(arr
            .as_array()
            .iter()
            .map(|c| so_special::Complex64::new(c.re, c.im))
            .collect());
    }
    if let Ok(arr) = x.extract::<PyReadonlyArray1<'_, Complex32>>() {
        return Ok(arr
            .as_array()
            .iter()
            .map(|c| so_special::Complex64::new(f64::from(c.re), f64::from(c.im)))
            .collect());
    }
    if let Ok(real_arr) = Array1F64::extract(x) {
        return Ok(real_arr
            .as_slice()?
            .iter()
            .map(|&v| so_special::Complex64::from_real(v))
            .collect());
    }
    let iter = x.try_iter().map_err(|_| {
        PyTypeError::new_err("expected a 1D complex/float NumPy array or numeric sequence")
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        if let Ok(r) = elem.extract::<f64>() {
            out.push(so_special::Complex64::from_real(r));
        } else if elem.hasattr("real")? && elem.hasattr("imag")? {
            let re = elem.getattr("real")?.extract::<f64>()?;
            let im = elem.getattr("imag")?.extract::<f64>()?;
            out.push(so_special::Complex64::new(re, im));
        } else {
            return Err(PyTypeError::new_err(
                "expected complex or real numeric elements in FFT input",
            ));
        }
    }
    Ok(out)
}

fn complex_vec_to_pyarray1<'py>(
    py: Python<'py>,
    data: Vec<so_special::Complex64>,
) -> Bound<'py, PyArray1<NpComplex64>> {
    let out: Vec<NpComplex64> = data
        .into_iter()
        .map(|z| NpComplex64::new(z.re, z.im))
        .collect();
    PyArray1::from_vec(py, out)
}

type NodesWeights<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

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

#[pyfunction]
fn tgamma<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::tgamma)
}

#[pyfunction]
fn beta<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, a, b, so_special::beta)
}

#[pyfunction]
fn lgamma_sign<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    match ScalarOrArray1::extract(x)? {
        ScalarOrArray1::Scalar(v) => {
            let (lg, sgn) = so_special::lgamma_sign(v);
            Ok((lg, sgn).into_pyobject(py)?.into_any())
        }
        ScalarOrArray1::Array(arr) => {
            let slice = arr.as_slice()?;
            let (lgs, sgns): (Vec<f64>, Vec<i64>) = py.detach(|| {
                if slice.len() >= PAR_THRESHOLD {
                    slice
                        .par_iter()
                        .with_min_len(PAR_MIN_CHUNK)
                        .map(|&v| {
                            let (lg, sgn) = so_special::lgamma_sign(v);
                            (lg, i64::from(sgn))
                        })
                        .unzip()
                } else {
                    slice
                        .iter()
                        .map(|&v| {
                            let (lg, sgn) = so_special::lgamma_sign(v);
                            (lg, i64::from(sgn))
                        })
                        .unzip()
                }
            });
            Ok(
                (vec_f64_to_pyarray1(py, lgs), vec_i64_to_pyarray1(py, sgns))
                    .into_pyobject(py)?
                    .into_any(),
            )
        }
    }
}

#[pyfunction]
fn ln_factorial<'py>(py: Python<'py>, n: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary_u64(py, n, so_special::ln_factorial)
}

#[pyfunction]
fn ln_binomial<'py>(
    py: Python<'py>,
    n: &Bound<'py, PyAny>,
    k: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary_u64(py, n, k, so_special::ln_binomial)
}

#[pyfunction]
fn log_norm_sf<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::log_norm_sf)
}

#[pyfunction]
fn ndtri_exp<'py>(py: Python<'py>, y: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, y, so_special::ndtri_exp)
}

#[pyfunction]
fn bessel_ive<'py>(
    py: Python<'py>,
    nu: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, nu, x, so_special::bessel_ive)
}

#[pyfunction]
fn bessel_kve<'py>(
    py: Python<'py>,
    nu: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, nu, x, so_special::bessel_kve)
}

#[pyfunction]
fn bessel_j0<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::bessel_j0)
}

#[pyfunction]
fn bessel_j1<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::bessel_j1)
}

#[pyfunction]
fn bessel_jn<'py>(py: Python<'py>, n: i32, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, |v| so_special::bessel_jn(n, v))
}

#[pyfunction]
fn bessel_y0<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::bessel_y0)
}

#[pyfunction]
fn bessel_y1<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::bessel_y1)
}

#[pyfunction]
fn bessel_yn<'py>(py: Python<'py>, n: i32, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, |v| so_special::bessel_yn(n, v))
}

#[pyfunction]
fn wright_omega<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::wright_omega)
}

#[pyfunction]
fn exp1<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::exp1)
}

#[pyfunction]
fn expi<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::expi)
}

#[pyfunction]
fn zeta<'py>(py: Python<'py>, s: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, s, so_special::zeta)
}

#[pyfunction]
fn hurwitz_zeta<'py>(
    py: Python<'py>,
    s: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, s, q, so_special::hurwitz_zeta)
}

#[pyfunction]
fn spence<'py>(py: Python<'py>, z: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, z, so_special::spence)
}

#[pyfunction]
fn expit<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::expit)
}

#[pyfunction]
fn logit<'py>(py: Python<'py>, p: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, p, so_special::logit)
}

#[pyfunction]
fn softplus<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::softplus)
}

#[pyfunction]
fn log1mexp<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    eval_unary(py, x, so_special::log1mexp)
}

#[pyfunction]
fn logaddexp<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, a, b, so_special::logaddexp)
}

#[pyfunction]
fn logsubexp<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, a, b, so_special::logsubexp)
}

#[pyfunction]
fn logsumexp(py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<f64> {
    let arr = Array1F64::extract(values)?;
    let slice = arr.as_slice()?;
    Ok(py.detach(|| so_special::logsumexp(slice)))
}

#[pyfunction]
fn xlogy<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, x, y, so_special::xlogy)
}

#[pyfunction]
fn xlog1py<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, x, y, so_special::xlog1py)
}

#[pyfunction]
fn boxcox<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    lmbda: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, x, lmbda, so_special::boxcox)
}

#[pyfunction]
fn boxcox1p<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    lmbda: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    eval_binary(py, x, lmbda, so_special::boxcox1p)
}

#[pyfunction]
fn gauss_hermite_nodes_weights<'py>(py: Python<'py>, n: usize) -> NodesWeights<'py> {
    let (nodes, weights) = py.detach(|| so_special::gauss_hermite_nodes_weights(n));
    (
        vec_f64_to_pyarray1(py, nodes),
        vec_f64_to_pyarray1(py, weights),
    )
}

#[pyfunction]
fn gauss_legendre_nodes_weights<'py>(py: Python<'py>, n: usize) -> NodesWeights<'py> {
    let (nodes, weights) = py.detach(|| so_special::gauss_legendre_nodes_weights(n));
    (
        vec_f64_to_pyarray1(py, nodes),
        vec_f64_to_pyarray1(py, weights),
    )
}

#[pyfunction]
#[pyo3(signature = (func, a, b, tol = 1e-10, max_depth = 50))]
fn quad_adaptive(
    func: &Bound<'_, PyAny>,
    a: f64,
    b: f64,
    tol: f64,
    max_depth: usize,
) -> PyResult<(f64, f64)> {
    if !func.is_callable() {
        return Err(PyTypeError::new_err(
            "quad_adaptive: `func` must be callable",
        ));
    }
    let py_err: RefCell<Option<PyErr>> = RefCell::new(None);
    let result = so_special::quad_adaptive(
        |x| {
            if py_err.borrow().is_some() {
                return f64::NAN;
            }
            match func.call1((x,)).and_then(|res| res.extract::<f64>()) {
                Ok(v) => v,
                Err(e) => {
                    *py_err.borrow_mut() = Some(e);
                    f64::NAN
                }
            }
        },
        a,
        b,
        tol,
        tol,
        max_depth,
    );
    if let Some(e) = py_err.into_inner() {
        return Err(e);
    }
    Ok(result)
}

#[pyfunction]
#[pyo3(signature = (x, x_im = None))]
fn fft<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    x_im: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<NpComplex64>>> {
    let input = extract_complex_vec(x, x_im)?;
    let out = py.detach(|| so_special::fft(&input));
    Ok(complex_vec_to_pyarray1(py, out))
}

#[pyfunction]
#[pyo3(signature = (x, x_im = None))]
fn ifft<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    x_im: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<NpComplex64>>> {
    let input = extract_complex_vec(x, x_im)?;
    let out = py.detach(|| so_special::ifft(&input));
    Ok(complex_vec_to_pyarray1(py, out))
}

#[pyfunction]
fn rfft<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<NpComplex64>>> {
    let arr = Array1F64::extract(x)?;
    let slice = arr.as_slice()?;
    let out = py.detach(|| so_special::rfft(slice));
    Ok(complex_vec_to_pyarray1(py, out))
}

/// Register the `special` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "special")?;
    sub.add_function(wrap_pyfunction!(lgamma, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lgamma_sign, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tgamma, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ln_factorial, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ln_binomial, &sub)?)?;
    sub.add_function(wrap_pyfunction!(digamma, &sub)?)?;
    sub.add_function(wrap_pyfunction!(trigamma, &sub)?)?;
    sub.add_function(wrap_pyfunction!(polygamma, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lbeta, &sub)?)?;
    sub.add_function(wrap_pyfunction!(beta, &sub)?)?;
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
    sub.add_function(wrap_pyfunction!(log_norm_sf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(norm_ppf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(norm_isf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ndtri_exp, &sub)?)?;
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
    sub.add_function(wrap_pyfunction!(bessel_ive, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_kv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_kve, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_j0, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_j1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_jn, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_y0, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_y1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bessel_yn, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lambert_w0, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lambert_wm1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(wright_omega, &sub)?)?;
    sub.add_function(wrap_pyfunction!(exp1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(expi, &sub)?)?;
    sub.add_function(wrap_pyfunction!(zeta, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hurwitz_zeta, &sub)?)?;
    sub.add_function(wrap_pyfunction!(spence, &sub)?)?;
    sub.add_function(wrap_pyfunction!(nchisq_cdf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(nchisq_sf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(nct_cdf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ncf_cdf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hyp1f1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hyp2f1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(expit, &sub)?)?;
    sub.add_function(wrap_pyfunction!(logit, &sub)?)?;
    sub.add_function(wrap_pyfunction!(softplus, &sub)?)?;
    sub.add_function(wrap_pyfunction!(log1mexp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(logaddexp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(logsubexp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(logsumexp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(xlogy, &sub)?)?;
    sub.add_function(wrap_pyfunction!(xlog1py, &sub)?)?;
    sub.add_function(wrap_pyfunction!(boxcox, &sub)?)?;
    sub.add_function(wrap_pyfunction!(boxcox1p, &sub)?)?;
    sub.add_function(wrap_pyfunction!(gauss_hermite_nodes_weights, &sub)?)?;
    sub.add_function(wrap_pyfunction!(gauss_legendre_nodes_weights, &sub)?)?;
    sub.add_function(wrap_pyfunction!(quad_adaptive, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fft, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ifft, &sub)?)?;
    sub.add_function(wrap_pyfunction!(rfft, &sub)?)?;
    sub.add_function(wrap_pyfunction!(autocovariance_fft, &sub)?)?;
    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.special", &sub)?;
    Ok(())
}
