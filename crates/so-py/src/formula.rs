//! Python bindings (`statoxide.formula`) for `so-formula`.
//!
//! Materializes Wilkinson-Rogers / econometric FE / IV / mixed-effects formulas directly
//! from Arrow PyCapsule tables (Polars, PyArrow, Pandas) or NumPy dicts, plus exposes
//! standalone B-spline, natural cubic spline, and orthogonal polynomial basis constructors.

use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use so_core::MissingPolicy;
use so_formula::{BSplineBasis, Formula, NaturalSplineBasis, PolyState};
use so_linalg::col_to_vec;

use crate::arrow_bridge::extract_table;
use crate::numpy_bridge::{Array1F64, mat_to_pyarray2, vec_f64_to_pyarray1, vec_i64_to_pyarray1};
use crate::so_err_to_py;

fn parse_missing_policy(name: &str) -> PyResult<MissingPolicy> {
    match name {
        "omit" | "drop" => Ok(MissingPolicy::Omit),
        "raise" => Ok(MissingPolicy::Raise),
        "propagate" => Ok(MissingPolicy::Propagate),
        other => Err(PyValueError::new_err(format!(
            "invalid missing policy `{other}` (expected 'omit', 'raise', or 'propagate')"
        ))),
    }
}

type MaterializeOutput<'py> = (
    Option<Bound<'py, PyArray1<f64>>>,
    Bound<'py, PyArray2<f64>>,
    Vec<String>,
    Bound<'py, PyDict>,
    Vec<usize>,
);

/// Parse and materialize a statistical formula against a Polars/Pandas/PyArrow table or dict.
///
/// Returns `(y, x, col_names, fe_groups, kept_rows)` where:
/// - `y`: 1D float64 NumPy array (or `None` for one-sided formulas)
/// - `x`: 2D C-contiguous float64 NumPy array of shape `(len(kept_rows), len(col_names))`
/// - `col_names`: ordered list of design matrix column names
/// - `fe_groups`: dict mapping fixed-effect dimension name to 1D int64 group codes
/// - `kept_rows`: list of original zero-based row indices retained after missing handling
#[pyfunction]
#[pyo3(signature = (formula, data, missing = "omit"))]
fn materialize_formula<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    missing: &str,
) -> PyResult<MaterializeOutput<'py>> {
    let policy = parse_missing_policy(missing)?;
    let table = extract_table(py, data)?;
    let dm = py
        .detach(|| {
            let parsed = Formula::parse(formula)?;
            parsed.materialize(&table.as_view(), policy)
        })
        .map_err(so_err_to_py)?;

    let y_out =
        dm.y.map(|col| vec_f64_to_pyarray1(py, col_to_vec(col.as_ref())));
    let x_out = mat_to_pyarray2(py, dm.x.as_ref())?;
    let fe_dict = PyDict::new(py);
    for (name, codes) in dm.fe_groups {
        let codes_i64: Vec<i64> = codes
            .into_iter()
            .map(|c| {
                i64::try_from(c)
                    .map_err(|_| PyValueError::new_err("fixed-effect group code exceeded i64::MAX"))
            })
            .collect::<PyResult<Vec<i64>>>()?;
        fe_dict.set_item(name, vec_i64_to_pyarray1(py, codes_i64))?;
    }
    Ok((y_out, x_out, dm.col_names, fe_dict, dm.kept_rows))
}

/// Evaluate a B-spline regression basis matching R `splines::bs`.
#[pyfunction]
#[pyo3(signature = (x, df, degree = 3, include_intercept = false))]
fn bspline_basis<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    df: usize,
    degree: usize,
    include_intercept: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    let mat = py
        .detach(|| {
            let basis = BSplineBasis::fit(x_slice, df, degree, include_intercept)?;
            basis.eval(x_slice)
        })
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, mat.as_ref())
}

/// Evaluate a natural cubic spline basis matching R `splines::ns`.
#[pyfunction]
#[pyo3(signature = (x, df, include_intercept = false))]
fn natural_spline_basis<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    df: usize,
    include_intercept: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    let mat = py
        .detach(|| {
            let basis = NaturalSplineBasis::fit(x_slice, df, include_intercept)?;
            basis.eval(x_slice)
        })
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, mat.as_ref())
}

/// Evaluate an orthogonal (or raw) polynomial basis matching R `stats::poly`.
#[pyfunction]
#[pyo3(signature = (x, degree, raw = false))]
fn poly_basis<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    degree: usize,
    raw: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    let mat = py
        .detach(|| {
            let state = PolyState::fit(x_slice, degree, raw)?;
            state.eval(x_slice)
        })
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, mat.as_ref())
}

/// Register the `formula` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "formula")?;
    sub.add_function(wrap_pyfunction!(materialize_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bspline_basis, &sub)?)?;
    sub.add_function(wrap_pyfunction!(natural_spline_basis, &sub)?)?;
    sub.add_function(wrap_pyfunction!(poly_basis, &sub)?)?;
    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.formula", &sub)?;
    Ok(())
}
