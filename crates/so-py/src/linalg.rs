//! Python bindings (`statoxide.linalg`) for `so-linalg`.
//!
//! Exposes zero-copy NumPy wrappers over `ColPivQrSolver`, `SvdSolver`, `CholeskySolver`,
//! `SymEigSolver`, `solve_discrete_lyapunov`, `solve_banded_spd`, and `HdfeSpec`.

use std::collections::HashMap;

use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, HdfeSpec, Mat, SvdSolver, SymEigSolver, col_ref_from_slice,
    col_to_vec,
};

use crate::numpy_bridge::{
    Array1F64, Array2F64, extract_i64_vec, mat_to_pyarray2, vec_bool_to_pyarray1,
    vec_f64_to_pyarray1,
};
use crate::so_err_to_py;

/// Column-pivoted QR least-squares solve returning `beta`, `rank`, `hat_diag`,
/// `xtx_pinv`, and `pivot_order`.
#[pyfunction]
#[pyo3(signature = (x, y, tol = None))]
fn col_piv_qr_ls<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    tol: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let x_holder = Array2F64::extract(x)?;
    let y_holder = Array1F64::extract(y)?;
    let x_ref = x_holder.as_mat_ref()?;
    let y_slice = y_holder.as_slice()?;

    let (beta, rank, hat_diag, xtx_pinv, pivot_order) = py
        .detach(|| {
            let qr = ColPivQrSolver::factor(x_ref, tol)?;
            let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(y_slice))?.as_ref());
            let rank = qr.rank();
            let hat_diag = qr.hat_diag();
            let xtx_pinv = qr.xtx_pinv()?;
            let pivot_order = qr.pivot_order();
            Ok((beta, rank, hat_diag, xtx_pinv, pivot_order))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("beta", vec_f64_to_pyarray1(py, beta))?;
    out.set_item("rank", rank)?;
    out.set_item("hat_diag", vec_f64_to_pyarray1(py, hat_diag))?;
    out.set_item("xtx_pinv", mat_to_pyarray2(py, xtx_pinv.as_ref())?)?;
    out.set_item("pivot_order", pivot_order)?;
    Ok(out)
}

/// Moore-Penrose pseudoinverse via thin SVD.
#[pyfunction]
#[pyo3(signature = (x, tol = None))]
fn svd_pinv<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    tol: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x_holder = Array2F64::extract(x)?;
    let x_ref = x_holder.as_mat_ref()?;
    let pinv = py
        .detach(|| {
            let svd = SvdSolver::factor_thin(x_ref)?;
            Ok(svd.pinv(tol))
        })
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, pinv.as_ref())
}

/// Overflow-free log-determinant of a symmetric positive definite matrix via Cholesky.
#[pyfunction]
fn cholesky_logdet(py: Python<'_>, a: &Bound<'_, PyAny>) -> PyResult<f64> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    py.detach(|| {
        let chol = CholeskySolver::factor(a_ref)?;
        Ok(chol.log_det())
    })
    .map_err(so_err_to_py)
}

type SymEigOutput<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

/// Symmetric eigendecomposition returning `(eigenvalues, eigenvectors)` in ascending order.
#[pyfunction]
fn sym_eig<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<SymEigOutput<'py>> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    let (evals, evecs) = py
        .detach(|| {
            let evd = SymEigSolver::factor(a_ref)?;
            Ok((evd.eigenvalues().to_vec(), evd.eigenvectors().to_owned()))
        })
        .map_err(so_err_to_py)?;
    Ok((
        vec_f64_to_pyarray1(py, evals),
        mat_to_pyarray2(py, evecs.as_ref())?,
    ))
}

/// Solve the discrete-time Lyapunov equation $X = A X A^\top + Q$.
#[pyfunction]
fn solve_discrete_lyapunov<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_holder = Array2F64::extract(a)?;
    let q_holder = Array2F64::extract(q)?;
    let a_ref = a_holder.as_mat_ref()?;
    let q_ref = q_holder.as_mat_ref()?;
    let x = py
        .detach(|| so_linalg::solve_discrete_lyapunov(a_ref, q_ref))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, x.as_ref())
}

/// Solve a banded symmetric positive definite system $A x = b$ via $O(n b^2)$ banded Cholesky.
///
/// Accepts `lower_bands` either as a 2D array `(bw + 1, n)` (SciPy `cholesky_banded` layout)
/// or a sequence of 1D arrays `[main_diag, subdiag_1, ...]`.
#[pyfunction]
fn solve_banded_spd<'py>(
    py: Python<'py>,
    lower_bands: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let bands: Vec<Vec<f64>> = if let Ok(mat_holder) = Array2F64::extract(lower_bands) {
        let m = mat_holder.as_mat_ref()?;
        (0..m.nrows())
            .map(|r| (0..m.ncols()).map(|c| m[(r, c)]).collect())
            .collect()
    } else {
        let mut out = Vec::new();
        for item in lower_bands.try_iter()? {
            let item = item?;
            let arr = Array1F64::extract(&item)?;
            out.push(arr.as_slice()?.to_vec());
        }
        out
    };
    let b_holder = Array1F64::extract(b)?;
    let b_slice = b_holder.as_slice()?;
    let sol = py
        .detach(|| so_linalg::solve_banded_spd(&bands, b_slice))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, sol))
}

/// Multi-way High-Dimensional Fixed-Effects (HDFE) demeaning with optional weights
/// and iterative Correia (2015) singleton pruning.
///
/// `cols` may be either a 2D array `(n, k)` or a list of 1D arrays each of length `n`.
/// `fe_groups` is a list of 1D integer group-code arrays each of length `n`.
#[pyfunction]
#[pyo3(signature = (cols, fe_groups, weights = None, drop_singletons = true, tol = 1e-10, max_iter = 10_000))]
fn hdfe_demean<'py>(
    py: Python<'py>,
    cols: &Bound<'py, PyAny>,
    fe_groups: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    drop_singletons: bool,
    tol: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let col_vecs: Vec<Vec<f64>> =
        if cols.is_instance_of::<PyList>() || cols.is_instance_of::<PyTuple>() {
            let mut list = Vec::new();
            for item in cols.try_iter()? {
                let item = item?;
                let arr = Array1F64::extract(&item)?;
                list.push(arr.as_slice()?.to_vec());
            }
            list
        } else if let Ok(mat_holder) = Array2F64::extract(cols) {
            let m = mat_holder.as_mat_ref()?;
            (0..m.ncols())
                .map(|j| (0..m.nrows()).map(|i| m[(i, j)]).collect())
                .collect()
        } else {
            let mut list = Vec::new();
            for item in cols.try_iter()? {
                let item = item?;
                let arr = Array1F64::extract(&item)?;
                list.push(arr.as_slice()?.to_vec());
            }
            list
        };
    if col_vecs.is_empty() {
        return Err(PyValueError::new_err(
            "hdfe_demean requires at least one column to demean",
        ));
    }

    let mut fe_vecs: Vec<Vec<usize>> = Vec::new();
    for grp_any in fe_groups.try_iter()? {
        let grp_any = grp_any?;
        let raw = extract_i64_vec(&grp_any)?;
        let mut map: HashMap<i64, usize> = HashMap::new();
        let mut mapped = Vec::with_capacity(raw.len());
        for label in raw {
            let next_id = map.len();
            let id = *map.entry(label).or_insert(next_id);
            mapped.push(id);
        }
        fe_vecs.push(mapped);
    }

    let weight_holder = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let weight_slice = match &weight_holder {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let result = py
        .detach(|| {
            let fe_refs: Vec<&[usize]> = fe_vecs.iter().map(Vec::as_slice).collect();
            let mut spec = HdfeSpec::new(&fe_refs)?
                .with_tol(tol)?
                .with_max_iter(max_iter)?
                .with_drop_singletons(drop_singletons);
            if let Some(w) = weight_slice {
                spec = spec.with_weights(w)?;
            }
            let col_refs: Vec<&[f64]> = col_vecs.iter().map(Vec::as_slice).collect();
            spec.demean_columns(&col_refs)
        })
        .map_err(so_err_to_py)?;

    let n_active = result.info.n_active;
    let ncols = result.demeaned.len();
    let demeaned_mat = Mat::from_fn(n_active, ncols, |i, j| result.demeaned[j][i]);

    let out = PyDict::new(py);
    out.set_item("demeaned", mat_to_pyarray2(py, demeaned_mat.as_ref())?)?;
    out.set_item(
        "active_mask",
        vec_bool_to_pyarray1(py, result.info.active_mask),
    )?;
    out.set_item("n_obs", result.info.n_obs)?;
    out.set_item("n_active", result.info.n_active)?;
    out.set_item("n_singletons_dropped", result.info.n_singletons_dropped)?;
    out.set_item("absorbed_dof", result.info.absorbed_dof)?;
    out.set_item("connected_components", result.info.connected_components)?;
    out.set_item("redundant_fe", result.info.redundant_fe)?;
    out.set_item("group_counts", result.info.group_counts)?;
    out.set_item("iterations", result.iterations)?;
    out.set_item("max_residual", result.max_residual)?;
    Ok(out)
}

/// Register the `linalg` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "linalg")?;
    sub.add_function(wrap_pyfunction!(col_piv_qr_ls, &sub)?)?;
    sub.add_function(wrap_pyfunction!(svd_pinv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cholesky_logdet, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sym_eig, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_discrete_lyapunov, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_banded_spd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hdfe_demean, &sub)?)?;
    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.linalg", &sub)?;
    Ok(())
}
