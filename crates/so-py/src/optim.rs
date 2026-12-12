//! Python bindings (`statoxide.optim`) for `so-optim`.
//!
//! Exposes zero-copy NumPy wrappers over Mehrotra IPM LP, Portnoy-Koenker Quantile LP,
//! Convex QP, and active-set ElasticNet Coordinate Descent.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use so_linalg::Mat;
use so_optim::{CoordinateDescentConfig, IpmConfig};

use crate::numpy_bridge::{Array1F64, Array2F64, vec_f64_to_pyarray1};
use crate::so_err_to_py;

/// Solve a standard-form linear program: $\min c^\top x$ s.t. $A x = b, x \ge 0$.
#[pyfunction]
#[pyo3(signature = (c, a, b, tol = 1e-10, max_iter = 200))]
fn solve_lp<'py>(
    py: Python<'py>,
    c: &Bound<'py, PyAny>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    tol: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let c_holder = Array1F64::extract(c)?;
    let a_holder = Array2F64::extract(a)?;
    let b_holder = Array1F64::extract(b)?;
    let c_slice = c_holder.as_slice()?;
    let a_ref = a_holder.as_mat_ref()?;
    let b_slice = b_holder.as_slice()?;
    let cfg = IpmConfig {
        max_iter,
        tol,
        ..IpmConfig::default()
    };

    let res = py
        .detach(|| so_optim::solve_lp(c_slice, a_ref, b_slice, &cfg))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("x", vec_f64_to_pyarray1(py, res.x))?;
    out.set_item("y", vec_f64_to_pyarray1(py, res.y))?;
    out.set_item("s", vec_f64_to_pyarray1(py, res.s))?;
    out.set_item("objective", res.objective)?;
    out.set_item("primal_residual", res.primal_residual)?;
    out.set_item("dual_residual", res.dual_residual)?;
    out.set_item("duality_gap", res.duality_gap)?;
    out.set_item("complementarity", res.complementarity)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    Ok(out)
}

/// Solve linear quantile regression $\min_\beta \sum_i \rho_\tau(y_i - x_i^\top \beta)$.
#[pyfunction]
#[pyo3(signature = (x, y, tau, tol = 1e-10, max_iter = 200))]
fn solve_quantile_lp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    tau: f64,
    tol: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let x_holder = Array2F64::extract(x)?;
    let y_holder = Array1F64::extract(y)?;
    let x_ref = x_holder.as_mat_ref()?;
    let y_slice = y_holder.as_slice()?;
    let cfg = IpmConfig {
        max_iter,
        tol,
        ..IpmConfig::default()
    };

    let res = py
        .detach(|| so_optim::solve_quantile_lp(x_ref, y_slice, tau, &cfg))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("coef", vec_f64_to_pyarray1(py, res.coef))?;
    out.set_item("check_loss", res.check_loss)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    out.set_item("primal_residual", res.lp_result.primal_residual)?;
    out.set_item("dual_residual", res.lp_result.dual_residual)?;
    out.set_item("duality_gap", res.lp_result.duality_gap)?;
    Ok(out)
}

/// Solve a convex quadratic program:
/// $\min \frac{1}{2} x^\top H x + c^\top x$ s.t. $A_{\text{eq}} x = b_{\text{eq}}, G_{\text{ineq}} x \le h_{\text{ineq}}$.
#[pyfunction]
#[pyo3(signature = (h, c, a_eq = None, b_eq = None, g_ineq = None, h_ineq = None, tol = 1e-10, max_iter = 200))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches standard convex QP signature (H, c, A_eq, b_eq, G_ineq, h_ineq, tol, max_iter)"
)]
fn solve_qp<'py>(
    py: Python<'py>,
    h: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
    a_eq: Option<&Bound<'py, PyAny>>,
    b_eq: Option<&Bound<'py, PyAny>>,
    g_ineq: Option<&Bound<'py, PyAny>>,
    h_ineq: Option<&Bound<'py, PyAny>>,
    tol: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let h_holder = Array2F64::extract(h)?;
    let c_holder = Array1F64::extract(c)?;
    let eq_holders = match (a_eq, b_eq) {
        (Some(a), Some(b)) => Some((Array2F64::extract(a)?, Array1F64::extract(b)?)),
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "solve_qp requires both `a_eq` and `b_eq` when specifying equality constraints",
            ));
        }
    };
    let ineq_holders = match (g_ineq, h_ineq) {
        (Some(g), Some(hv)) => Some((Array2F64::extract(g)?, Array1F64::extract(hv)?)),
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "solve_qp requires both `g_ineq` and `h_ineq` when specifying inequality constraints",
            ));
        }
    };

    let h_ref = h_holder.as_mat_ref()?;
    let c_slice = c_holder.as_slice()?;
    let eq_pair = match &eq_holders {
        Some((a, b)) => Some((a.as_mat_ref()?, b.as_slice()?)),
        None => None,
    };
    let ineq_pair = match &ineq_holders {
        Some((g, hv)) => Some((g.as_mat_ref()?, hv.as_slice()?)),
        None => None,
    };
    let cfg = IpmConfig {
        max_iter,
        tol,
        ..IpmConfig::default()
    };

    let res = py
        .detach(|| so_optim::solve_qp(h_ref, c_slice, eq_pair, ineq_pair, &cfg))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("x", vec_f64_to_pyarray1(py, res.x))?;
    out.set_item("y", vec_f64_to_pyarray1(py, res.y))?;
    out.set_item("z", vec_f64_to_pyarray1(py, res.z))?;
    out.set_item("s", vec_f64_to_pyarray1(py, res.s))?;
    out.set_item("objective", res.objective)?;
    out.set_item("primal_residual", res.primal_residual)?;
    out.set_item("dual_residual", res.dual_residual)?;
    out.set_item("duality_gap", res.duality_gap)?;
    out.set_item("complementarity", res.complementarity)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    Ok(out)
}

/// Solve weighted ElasticNet ($L_1 + L_2$) penalized least squares via active-set coordinate descent.
///
/// Note: Python reserves `lambda`, so the regularization strength parameter is named `lam`.
/// When `standardize=True`, columns are scaled to unit population standard deviation before
/// solving and mapped back to the original feature scale (matching `glmnet`).
#[pyfunction]
#[pyo3(signature = (x, y, lam, alpha = 1.0, standardize = false, fit_intercept = true, non_negative = false, weights = None, tol = 1e-10, max_iter = 10_000))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches ElasticNet coordinate descent configuration surface"
)]
fn solve_elastic_net_cd<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lam: f64,
    alpha: f64,
    standardize: bool,
    fit_intercept: bool,
    non_negative: bool,
    weights: Option<&Bound<'py, PyAny>>,
    tol: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let x_holder = Array2F64::extract(x)?;
    let y_holder = Array1F64::extract(y)?;
    let w_holder = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };

    let x_ref = x_holder.as_mat_ref()?;
    let y_slice = y_holder.as_slice()?;
    let w_slice = match &w_holder {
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

    let res = py
        .detach(|| {
            if !standardize {
                return so_optim::solve_elastic_net_cd(x_ref, y_slice, w_slice, lam, &cfg);
            }
            let n = x_ref.nrows();
            let p = x_ref.ncols();
            if n == 0 || p == 0 {
                return so_optim::solve_elastic_net_cd(x_ref, y_slice, w_slice, lam, &cfg);
            }
            let w_norm: Vec<f64> = match w_slice {
                Some(w) => {
                    let sum: f64 = w.iter().sum();
                    if sum > 0.0 && sum.is_finite() {
                        w.iter().map(|&wi| wi / sum).collect()
                    } else {
                        vec![1.0 / (n as f64); n]
                    }
                }
                None => vec![1.0 / (n as f64); n],
            };
            let mut means = vec![0.0_f64; p];
            let mut stds = vec![0.0_f64; p];
            for j in 0..p {
                let mu: f64 = if fit_intercept {
                    (0..n).map(|i| w_norm[i] * x_ref[(i, j)]).sum()
                } else {
                    0.0
                };
                let var: f64 = (0..n)
                    .map(|i| {
                        let d = x_ref[(i, j)] - mu;
                        w_norm[i] * d * d
                    })
                    .sum();
                means[j] = mu;
                stds[j] = var.sqrt();
            }
            let x_std = Mat::from_fn(n, p, |i, j| {
                if stds[j] > 0.0 {
                    (x_ref[(i, j)] - means[j]) / stds[j]
                } else {
                    0.0
                }
            });
            let mut solved =
                so_optim::solve_elastic_net_cd(x_std.as_ref(), y_slice, w_slice, lam, &cfg)?;
            let mut shift = 0.0_f64;
            for j in 0..p {
                if stds[j] > 0.0 {
                    solved.coef[j] /= stds[j];
                    shift += means[j] * solved.coef[j];
                } else {
                    solved.coef[j] = 0.0;
                }
            }
            if fit_intercept {
                solved.intercept -= shift;
            }
            Ok(solved)
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("intercept", res.intercept)?;
    out.set_item("coef", vec_f64_to_pyarray1(py, res.coef))?;
    out.set_item("lam", res.lambda)?;
    out.set_item("objective", res.objective)?;
    out.set_item("max_kkt_violation", res.max_kkt_violation)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    Ok(out)
}

/// Register the `optim` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "optim")?;
    sub.add_function(wrap_pyfunction!(solve_lp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_quantile_lp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_qp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_elastic_net_cd, &sub)?)?;
    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.optim", &sub)?;
    Ok(())
}
