//! Thin PyO3 Python extension surface (`statoxide._core`) for StatOxide.

#![forbid(unsafe_code)]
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

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

pyo3::create_exception!(
    statoxide,
    StatOxideError,
    PyRuntimeError,
    "Base exception raised by StatOxide native kernels."
);

/// Return the StatOxide native core version string.
#[pyfunction]
fn version() -> &'static str {
    so_core::VERSION
}

/// Python extension module: `statoxide._core`.
#[pymodule]
fn _core(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", so_core::VERSION)?;
    m.add("StatOxideError", py.get_type::<StatOxideError>())?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
