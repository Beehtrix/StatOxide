//! Thin PyO3 Python extension surface (`statoxide._core`) for StatOxide.
//!
//! Contains zero statistical algorithms: only audited Arrow C Data/Stream PyCapsule
//! ingestion (`arrow_bridge`), zero-copy NumPy <-> `faer` marshaling (`numpy_bridge`),
//! GIL release around native Rust compute, and submodule registrations for
//! `special`, `dist`, `linalg`, `formula`, and `optim`.

#![deny(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

mod arrow_bridge;
mod dist;
mod formula;
mod linalg;
mod numpy_bridge;
mod optim;
mod special;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use so_core::{ColumnView, SoError};

pyo3::create_exception!(
    statoxide,
    StatOxideError,
    PyRuntimeError,
    "Base exception raised by StatOxide native kernels."
);

/// Convert a native [`SoError`] into a Python [`StatOxideError`].
pub(crate) fn so_err_to_py(err: SoError) -> PyErr {
    StatOxideError::new_err(err.to_string())
}

/// Return the StatOxide native core version string.
#[pyfunction]
fn version() -> &'static str {
    so_core::VERSION
}

/// Ingest any supported tabular object (Polars/PyArrow/Pandas DataFrame via Arrow PyCapsule
/// or Python dict of NumPy arrays/sequences) and return a diagnostic summary dict.
///
/// Keys: `nrows`, `ncols`, `columns`, `dtypes`, `null_counts`, `categories`.
#[pyfunction]
fn ingest_table_summary<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let table = arrow_bridge::extract_table(py, data)?;
    let view = table.as_view();

    let columns: Vec<&str> = view.column_names();
    let dtypes = PyDict::new(py);
    let null_counts = PyDict::new(py);
    let categories = PyDict::new(py);

    for (name, col) in view.iter() {
        dtypes.set_item(name, col.dtype_name())?;
        let nulls = match col {
            ColumnView::F64(s) => s.iter().filter(|v| v.is_nan()).count(),
            ColumnView::I64(_) | ColumnView::Bool(_) => 0,
            ColumnView::Categorical { codes, levels } => {
                categories.set_item(name, levels.to_vec())?;
                codes.iter().filter(|&&c| c < 0).count()
            }
        };
        null_counts.set_item(name, nulls)?;
    }

    let out = PyDict::new(py);
    out.set_item("nrows", view.nrows())?;
    out.set_item("ncols", view.ncols())?;
    out.set_item("columns", columns)?;
    out.set_item("dtypes", dtypes)?;
    out.set_item("null_counts", null_counts)?;
    out.set_item("categories", categories)?;
    Ok(out)
}

/// Python extension module: `statoxide._core`.
#[pymodule]
fn _core(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", so_core::VERSION)?;
    m.add("StatOxideError", py.get_type::<StatOxideError>())?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(ingest_table_summary, m)?)?;
    special::register(py, m)?;
    dist::register(py, m)?;
    linalg::register(py, m)?;
    formula::register(py, m)?;
    optim::register(py, m)?;
    Ok(())
}
