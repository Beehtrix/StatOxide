//! Non-smooth convex optimization: Coordinate Descent for weighted ElasticNet with
//! Tibshirani sequential strong rules and warm-start regularization paths, plus
//! Beck–Teboulle FISTA with O'Donoghue–Candès adaptive restart and exact Duchi
//! $O(p \log p)$ simplex projection.

use serde::{Deserialize, Serialize};
use so_core::{
    SoError, SoResult, validate_finite_slice, validate_non_negative, validate_positive,
    validate_probability,
};
use so_linalg::{MatRef, validate_finite_mat};

use crate::traits::{
    DiffObjective, OptimConfig, OptimResult, OptimStatus, inf_norm, validate_x0, vec_dot,
};

/// Configuration for weighted ElasticNet coordinate descent (`solve_elastic_net_cd` and
/// `solve_elastic_net_path`).
///
/// Minimizes
///
/// $$\frac{1}{2 W} \sum_{i=1}^n w_i (y_i - \beta_0 - x_i^\top \beta)^2 + \lambda \alpha \sum_{j=1}^p \gamma_j |\beta_j| + \frac{1}{2} \lambda (1 - \alpha) \sum_{j=1}^p \gamma_j \beta_j^2$$
///
/// where $W = \sum_i w_i$ (uniform weights give $W = n$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoordinateDescentConfig {
    /// L1/L2 mixing ratio $\alpha \in [0, 1]$ (`1.0` = Lasso, `0.0` = Ridge; default `1.0`).
    pub alpha: f64,
    /// Fit an unpenalized intercept $\beta_0$ (default `true`).
    pub fit_intercept: bool,
    /// Enforce non-negativity constraints $\beta_j \ge 0$ (default `false`).
    pub non_negative: bool,
    /// Maximum coordinate-descent passes per $\lambda$ (default `10_000`).
    pub max_iter: usize,
    /// Exact subgradient KKT optimality tolerance (default `1e-10`).
    pub tol: f64,
    /// Optional non-negative per-feature penalty factors $\gamma_j$ (default `None` $\implies$ all `1.0`).
    pub penalty_factors: Option<Vec<f64>>,
}

impl Default for CoordinateDescentConfig {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            fit_intercept: true,
            non_negative: false,
            max_iter: 10_000,
            tol: 1e-10,
            penalty_factors: None,
        }
    }
}

impl CoordinateDescentConfig {
    /// Validate coordinate-descent configuration against feature count `p`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
    /// [`SoError::NonFiniteInput`].
    pub fn validate(&self, p: usize) -> SoResult<()> {
        validate_probability("CoordinateDescentConfig::alpha", self.alpha)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "CoordinateDescentConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_non_negative("CoordinateDescentConfig::tol", self.tol)?;
        if let Some(pf) = &self.penalty_factors {
            if pf.len() != p {
                return Err(SoError::DimensionMismatch {
                    context: "CoordinateDescentConfig::penalty_factors".to_owned(),
                    expected: p,
                    actual: pf.len(),
                });
            }
            validate_finite_slice("penalty_factors", pf)?;
            for (idx, &v) in pf.iter().enumerate() {
                if v < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "penalty_factors[{idx}] must be non-negative, got {v}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Solution for a single ElasticNet penalty value $\lambda$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElasticNetResult {
    /// Estimated intercept $\hat{\beta}_0$ (`0.0` when `fit_intercept == false`).
    pub intercept: f64,
    /// Estimated coefficient vector $\hat{\beta} \in \mathbb{R}^p$.
    pub coef: Vec<f64>,
    /// Regularization strength $\lambda$.
    pub lambda: f64,
    /// Terminal penalized objective value.
    pub objective: f64,
    /// Maximum subgradient KKT violation across all coefficients (and intercept).
    pub max_kkt_violation: f64,
    /// Number of coordinate-descent sweeps executed.
    pub iterations: usize,
    /// `true` if `max_kkt_violation <= config.tol`.
    pub converged: bool,
}

/// Solution along a warm-started ElasticNet regularization path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElasticNetPathResult {
    /// Penalty values $\lambda_0, \dots, \lambda_{K-1}$ in evaluation order.
    pub lambdas: Vec<f64>,
    /// Intercepts $\hat{\beta}_0(\lambda_k)$ along the path.
    pub intercepts: Vec<f64>,
    /// Coefficient vectors $\hat{\beta}(\lambda_k)$ along the path.
    pub coefs: Vec<Vec<f64>>,
    /// Terminal objective values along the path.
    pub objectives: Vec<f64>,
    /// Maximum KKT violations along the path.
    pub max_kkt_violations: Vec<f64>,
    /// Iteration counts per $\lambda_k$.
    pub iterations: Vec<usize>,
    /// Convergence flags per $\lambda_k$.
    pub converged: Vec<bool>,
}

#[inline]
fn soft_threshold(z: f64, thresh: f64, non_negative: bool) -> f64 {
    if non_negative {
        (z - thresh).max(0.0)
    } else if z > thresh {
        z - thresh
    } else if z < -thresh {
        z + thresh
    } else {
        0.0
    }
}

struct ElasticNetProblem<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    w_tilde: Vec<f64>,
    a_diag: Vec<f64>,
    gamma: Vec<f64>,
    config: &'a CoordinateDescentConfig,
}

struct ElasticNetState {
    intercept: f64,
    coef: Vec<f64>,
    resid: Vec<f64>,
}

fn prepare_elastic_net<'a>(
    x: MatRef<'a, f64>,
    y: &'a [f64],
    weights: Option<&[f64]>,
    config: &'a CoordinateDescentConfig,
) -> SoResult<ElasticNetProblem<'a>> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "ElasticNet: design matrix must be non-empty, got {n}x{p}"
        )));
    }
    validate_finite_mat("x", x)?;
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "ElasticNet response y".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    validate_finite_slice("y", y)?;
    config.validate(p)?;

    let w_tilde = match weights {
        Some(w) => {
            if w.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "ElasticNet weights".to_owned(),
                    expected: n,
                    actual: w.len(),
                });
            }
            validate_finite_slice("weights", w)?;
            let mut total = 0.0_f64;
            for (idx, &wi) in w.iter().enumerate() {
                if wi < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "ElasticNet: weight at index {idx} is negative ({wi})"
                    )));
                }
                total += wi;
            }
            if total <= 0.0 || !total.is_finite() {
                return Err(SoError::InvalidInput(
                    "ElasticNet: sum of weights must be strictly positive".to_owned(),
                ));
            }
            w.iter().map(|&wi| wi / total).collect()
        }
        None => vec![1.0 / (n as f64); n],
    };

    let mut a_diag = vec![0.0_f64; p];
    for (j, slot) in a_diag.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        for (i, &wi) in w_tilde.iter().enumerate() {
            let xij = x[(i, j)];
            sum += wi * xij * xij;
        }
        *slot = sum;
    }

    let gamma = config
        .penalty_factors
        .clone()
        .unwrap_or_else(|| vec![1.0_f64; p]);

    Ok(ElasticNetProblem {
        x,
        y,
        w_tilde,
        a_diag,
        gamma,
        config,
    })
}

fn recompute_residual(prob: &ElasticNetProblem<'_>, state: &mut ElasticNetState) {
    let p = prob.x.ncols();
    for (i, (r, &yi)) in state.resid.iter_mut().zip(prob.y.iter()).enumerate() {
        let mut pred = state.intercept;
        for (j, &bj) in state.coef.iter().enumerate().take(p) {
            if bj != 0.0 {
                pred += prob.x[(i, j)] * bj;
            }
        }
        *r = yi - pred;
    }
}

fn compute_objective(prob: &ElasticNetProblem<'_>, state: &ElasticNetState, lambda: f64) -> f64 {
    let mse: f64 = prob
        .w_tilde
        .iter()
        .zip(state.resid.iter())
        .map(|(&w, &r)| 0.5 * w * r * r)
        .sum();
    let alpha = prob.config.alpha;
    let mut pen = 0.0_f64;
    for (&bj, &gj) in state.coef.iter().zip(prob.gamma.iter()) {
        pen += lambda * gj * (alpha * bj.abs() + 0.5 * (1.0 - alpha) * bj * bj);
    }
    mse + pen
}

fn coordinate_step(
    prob: &ElasticNetProblem<'_>,
    state: &mut ElasticNetState,
    j: usize,
    lambda: f64,
) -> f64 {
    let n = prob.x.nrows();
    let mut corr = 0.0_f64;
    for i in 0..n {
        corr += prob.w_tilde[i] * prob.x[(i, j)] * state.resid[i];
    }
    let old = state.coef[j];
    let z = corr + prob.a_diag[j] * old;

    let l1 = lambda * prob.config.alpha * prob.gamma[j];
    let l2 = lambda * (1.0 - prob.config.alpha) * prob.gamma[j];
    let denom = prob.a_diag[j] + l2;
    let new_val = if denom > 0.0 {
        soft_threshold(z, l1, prob.config.non_negative) / denom
    } else {
        0.0
    };

    let delta = new_val - old;
    if delta != 0.0 {
        state.coef[j] = new_val;
        for i in 0..n {
            state.resid[i] -= delta * prob.x[(i, j)];
        }
    }
    delta
}

fn intercept_step(prob: &ElasticNetProblem<'_>, state: &mut ElasticNetState) -> f64 {
    if !prob.config.fit_intercept {
        return 0.0;
    }
    let delta: f64 = prob
        .w_tilde
        .iter()
        .zip(state.resid.iter())
        .map(|(&w, &r)| w * r)
        .sum();
    if delta != 0.0 {
        state.intercept += delta;
        for r in &mut state.resid {
            *r -= delta;
        }
    }
    delta
}

/// Evaluate exact subgradient KKT violation across all $p$ coordinates (and intercept),
/// collecting any features violating `tol`.
fn check_kkt_all(
    prob: &ElasticNetProblem<'_>,
    state: &ElasticNetState,
    lambda: f64,
    violators: &mut Vec<usize>,
) -> f64 {
    let n = prob.x.nrows();
    let p = prob.x.ncols();
    let alpha = prob.config.alpha;
    let tol = prob.config.tol;

    violators.clear();
    let mut max_viol = 0.0_f64;

    if prob.config.fit_intercept {
        let g0: f64 = prob
            .w_tilde
            .iter()
            .zip(state.resid.iter())
            .map(|(&w, &r)| w * r)
            .sum();
        max_viol = max_viol.max(g0.abs());
    }

    for j in 0..p {
        let mut grad_loss = 0.0_f64;
        for i in 0..n {
            grad_loss -= prob.w_tilde[i] * prob.x[(i, j)] * state.resid[i];
        }
        let bj = state.coef[j];
        let l1 = lambda * alpha * prob.gamma[j];
        let l2 = lambda * (1.0 - alpha) * prob.gamma[j];
        let g_smooth = grad_loss + l2 * bj;

        let viol = if prob.config.non_negative {
            if bj > 0.0 {
                (g_smooth + l1).abs()
            } else {
                (-(g_smooth + l1)).max(0.0)
            }
        } else if bj > 0.0 {
            (g_smooth + l1).abs()
        } else if bj < 0.0 {
            (g_smooth - l1).abs()
        } else {
            (g_smooth.abs() - l1).max(0.0)
        };

        if viol > max_viol {
            max_viol = viol;
        }
        if viol > tol {
            violators.push(j);
        }
    }
    max_viol
}

/// Solve ElasticNet at a single `lambda` with Tibshirani sequential strong rules,
/// active-set cycling, and full-coordinate KKT verification.
fn solve_single_lambda(
    prob: &ElasticNetProblem<'_>,
    state: &mut ElasticNetState,
    lambda: f64,
    lambda_prev: Option<f64>,
) -> (f64, usize, bool) {
    let n = prob.x.nrows();
    let p = prob.x.ncols();
    let alpha = prob.config.alpha;
    let tol = prob.config.tol;
    let max_iter = prob.config.max_iter;

    // Initialize Tibshirani (2012) sequential strong set S
    let mut in_strong = vec![false; p];
    let mut in_active = vec![false; p];
    let mut strong_set: Vec<usize> = Vec::with_capacity(p);
    let mut active_set: Vec<usize> = Vec::with_capacity(p);

    if let Some(lam_prev) = lambda_prev
        && alpha > 0.0
        && lam_prev >= lambda
    {
        let thresh_base = alpha * (2.0 * lambda - lam_prev);
        for j in 0..p {
            let active_now = state.coef[j] != 0.0;
            let mut corr = 0.0_f64;
            for i in 0..n {
                corr += prob.w_tilde[i] * prob.x[(i, j)] * state.resid[i];
            }
            let score = if prob.config.non_negative {
                corr
            } else {
                corr.abs()
            };
            if active_now || score >= prob.gamma[j] * thresh_base {
                in_strong[j] = true;
                strong_set.push(j);
                if active_now {
                    in_active[j] = true;
                    active_set.push(j);
                }
            }
        }
    } else {
        for j in 0..p {
            in_strong[j] = true;
            strong_set.push(j);
            if state.coef[j] != 0.0 {
                in_active[j] = true;
                active_set.push(j);
            }
        }
    }

    let mut iterations = 0usize;
    let mut violators = Vec::new();
    let inner_tol = (tol * 0.1).max(1e-15);

    while iterations < max_iter {
        // 1. Cycle over active set until stabilized
        while iterations < max_iter && !active_set.is_empty() {
            iterations += 1;
            let mut max_change = intercept_step(prob, state).abs();
            for &j in &active_set {
                let d = coordinate_step(prob, state, j, lambda);
                let l2 = lambda * (1.0 - alpha) * prob.gamma[j];
                let scaled = d.abs() * (prob.a_diag[j] + l2).max(1.0);
                if scaled > max_change {
                    max_change = scaled;
                }
            }
            if max_change <= inner_tol {
                break;
            }
        }

        // 2. Sweep remaining features in strong set S
        if iterations < max_iter {
            iterations += 1;
            let mut any_new_active = intercept_step(prob, state).abs() > inner_tol;
            for &j in &strong_set {
                let d = coordinate_step(prob, state, j, lambda);
                if d != 0.0 {
                    if !in_active[j] && state.coef[j] != 0.0 {
                        in_active[j] = true;
                        active_set.push(j);
                    }
                    let l2 = lambda * (1.0 - alpha) * prob.gamma[j];
                    if d.abs() * (prob.a_diag[j] + l2).max(1.0) > inner_tol {
                        any_new_active = true;
                    }
                }
            }
            if any_new_active {
                continue;
            }
        }

        // 3. Recompute exact residual (eliminating rank-1 drift) and verify global KKT
        recompute_residual(prob, state);
        let max_viol = check_kkt_all(prob, state, lambda, &mut violators);
        if max_viol <= tol {
            return (max_viol, iterations, true);
        }

        // Add any KKT violators (including those outside strong set) into S and A
        let mut added = false;
        for &j in &violators {
            if !in_strong[j] {
                in_strong[j] = true;
                strong_set.push(j);
                added = true;
            }
            if !in_active[j] {
                in_active[j] = true;
                active_set.push(j);
                added = true;
            }
        }
        // If intercept alone violated or active_set empty, perform one more pass
        if !added && active_set.is_empty() {
            for (j, slot) in in_active.iter_mut().enumerate().take(p) {
                if !*slot {
                    *slot = true;
                    active_set.push(j);
                }
            }
        }
    }

    recompute_residual(prob, state);
    let max_viol = check_kkt_all(prob, state, lambda, &mut violators);
    (max_viol, iterations, max_viol <= tol)
}

/// Compute the smallest penalty $\lambda_{\max}$ at which the exact Lasso/ElasticNet
/// solution satisfies $\hat{\beta} = 0$.
///
/// # Errors
///
/// Returns validation errors if `x`, `y`, `weights`, or `config` are invalid.
pub fn compute_lambda_max(
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: Option<&[f64]>,
    config: &CoordinateDescentConfig,
) -> SoResult<f64> {
    let prob = prepare_elastic_net(x, y, weights, config)?;
    let y_bar = if config.fit_intercept {
        prob.w_tilde
            .iter()
            .zip(y.iter())
            .map(|(&w, &yi)| w * yi)
            .sum()
    } else {
        0.0
    };
    let n = x.nrows();
    let p = x.ncols();
    let alpha_eff = if config.alpha > 0.0 {
        config.alpha
    } else {
        1e-3
    };

    let mut lam_max = 0.0_f64;
    for j in 0..p {
        let gj = prob.gamma[j];
        if gj <= 0.0 {
            continue;
        }
        let mut corr = 0.0_f64;
        for i in 0..n {
            corr += prob.w_tilde[i] * x[(i, j)] * (y[i] - y_bar);
        }
        let num = if config.non_negative {
            corr.max(0.0)
        } else {
            corr.abs()
        };
        lam_max = lam_max.max(num / (alpha_eff * gj));
    }
    Ok(lam_max)
}

/// Solve weighted ElasticNet ($L_1 + L_2$) penalized least squares at a single penalty
/// `lambda` using active-set coordinate descent with exact KKT verification.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`] if any input or configuration value is invalid.
pub fn solve_elastic_net_cd(
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: Option<&[f64]>,
    lambda: f64,
    config: &CoordinateDescentConfig,
) -> SoResult<ElasticNetResult> {
    validate_non_negative("lambda", lambda)?;
    let prob = prepare_elastic_net(x, y, weights, config)?;

    let intercept0 = if config.fit_intercept {
        prob.w_tilde
            .iter()
            .zip(y.iter())
            .map(|(&w, &yi)| w * yi)
            .sum()
    } else {
        0.0
    };
    let resid0: Vec<f64> = y.iter().map(|&yi| yi - intercept0).collect();
    let mut state = ElasticNetState {
        intercept: intercept0,
        coef: vec![0.0_f64; x.ncols()],
        resid: resid0,
    };

    let (max_kkt_violation, iterations, converged) =
        solve_single_lambda(&prob, &mut state, lambda, None);
    let objective = compute_objective(&prob, &state, lambda);

    Ok(ElasticNetResult {
        intercept: state.intercept,
        coef: state.coef,
        lambda,
        objective,
        max_kkt_violation,
        iterations,
        converged,
    })
}

/// Solve a warm-started ElasticNet regularization path across `lambdas` using
/// Tibshirani sequential strong rules and exact KKT checks at every path point.
///
/// For maximum warm-start efficiency, pass `lambdas` in decreasing order
/// ($\lambda_0 \ge \lambda_1 \ge \dots \ge \lambda_{K-1} \ge 0$).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `lambdas` is empty or contains negative entries,
/// or validation errors from inputs/config.
pub fn solve_elastic_net_path(
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: Option<&[f64]>,
    lambdas: &[f64],
    config: &CoordinateDescentConfig,
) -> SoResult<ElasticNetPathResult> {
    if lambdas.is_empty() {
        return Err(SoError::InvalidInput(
            "solve_elastic_net_path: `lambdas` must be non-empty".to_owned(),
        ));
    }
    validate_finite_slice("lambdas", lambdas)?;
    for (idx, &lam) in lambdas.iter().enumerate() {
        if lam < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "solve_elastic_net_path: lambda[{idx}] must be non-negative, got {lam}"
            )));
        }
    }

    let prob = prepare_elastic_net(x, y, weights, config)?;
    let intercept0 = if config.fit_intercept {
        prob.w_tilde
            .iter()
            .zip(y.iter())
            .map(|(&w, &yi)| w * yi)
            .sum()
    } else {
        0.0
    };
    let resid0: Vec<f64> = y.iter().map(|&yi| yi - intercept0).collect();
    let mut state = ElasticNetState {
        intercept: intercept0,
        coef: vec![0.0_f64; x.ncols()],
        resid: resid0,
    };

    let k = lambdas.len();
    let mut intercepts = Vec::with_capacity(k);
    let mut coefs = Vec::with_capacity(k);
    let mut objectives = Vec::with_capacity(k);
    let mut max_kkt_violations = Vec::with_capacity(k);
    let mut iterations = Vec::with_capacity(k);
    let mut converged = Vec::with_capacity(k);

    let mut lam_prev: Option<f64> = None;
    for &lam in lambdas {
        let (kkt, iters, conv) = solve_single_lambda(&prob, &mut state, lam, lam_prev);
        let obj = compute_objective(&prob, &state, lam);

        intercepts.push(state.intercept);
        coefs.push(state.coef.clone());
        objectives.push(obj);
        max_kkt_violations.push(kkt);
        iterations.push(iters);
        converged.push(conv);
        lam_prev = Some(lam);
    }

    Ok(ElasticNetPathResult {
        lambdas: lambdas.to_vec(),
        intercepts,
        coefs,
        objectives,
        max_kkt_violations,
        iterations,
        converged,
    })
}

// ============================================================================
// Exact Duchi O(p log p) Simplex Projection & FISTA
// ============================================================================

/// Exact Euclidean projection of `v` onto the scaled probability simplex
/// $\Delta_r = \{ x \in \mathbb{R}^p : x_i \ge 0,\; \sum_{i=1}^p x_i = r \}$
/// using Duchi, Shalev-Shwartz, Singer & Chandra (2008) in $O(p \log p)$ time.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if `v` is empty/non-finite
/// or `radius <= 0` / non-finite.
pub fn project_simplex(v: &[f64], radius: f64) -> SoResult<Vec<f64>> {
    let mut out = v.to_vec();
    project_simplex_in_place(&mut out, radius)?;
    Ok(out)
}

/// In-place variant of [`project_simplex`].
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid inputs.
pub fn project_simplex_in_place(v: &mut [f64], radius: f64) -> SoResult<()> {
    if v.is_empty() {
        return Err(SoError::InvalidInput(
            "project_simplex: input vector must be non-empty".to_owned(),
        ));
    }
    validate_finite_slice("v", v)?;
    validate_positive("radius", radius)?;

    let mut u = v.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));

    let mut cumsum = 0.0_f64;
    let mut rho = 0usize;
    let mut cumsum_rho = 0.0_f64;
    for (j, &uj) in u.iter().enumerate() {
        cumsum += uj;
        let test = uj - (cumsum - radius) / ((j + 1) as f64);
        if test > 0.0 {
            rho = j;
            cumsum_rho = cumsum;
        }
    }

    let theta = (cumsum_rho - radius) / ((rho + 1) as f64);
    for vi in v.iter_mut() {
        *vi = (*vi - theta).max(0.0);
    }
    Ok(())
}

/// Configuration for Beck–Teboulle FISTA with adaptive backtracking and restart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FistaConfig {
    /// Stopping tolerances (`grad_tol` tests the proximal gradient mapping norm) and budget.
    pub optim: OptimConfig,
    /// Initial Lipschitz smoothness estimate $L_0 > 0$ (default `1.0`).
    pub initial_lipschitz: f64,
    /// Backtracking multiplier $\eta > 1$ when the quadratic upper bound fails (default `2.0`).
    pub backtrack_factor: f64,
    /// Enable O'Donoghue–Candès (2015) adaptive gradient restart (default `true`).
    pub adaptive_restart: bool,
}

impl Default for FistaConfig {
    fn default() -> Self {
        Self {
            optim: OptimConfig::default(),
            initial_lipschitz: 1.0,
            backtrack_factor: 2.0,
            adaptive_restart: true,
        }
    }
}

impl FistaConfig {
    /// Validate FISTA configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`].
    pub fn validate(&self) -> SoResult<()> {
        self.optim.validate()?;
        validate_positive("FistaConfig::initial_lipschitz", self.initial_lipschitz)?;
        validate_positive("FistaConfig::backtrack_factor", self.backtrack_factor)?;
        if self.backtrack_factor <= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "FistaConfig::backtrack_factor must exceed 1.0, got {}",
                self.backtrack_factor
            )));
        }
        Ok(())
    }
}

/// Minimize a composite convex objective $f(x) + g(x)$ via Beck–Teboulle (2009) FISTA
/// with adaptive Lipschitz backtracking and O'Donoghue–Candès (2015) gradient restart.
///
/// The closure `prox(v, step, out)` must write $\operatorname{prox}_{\text{step} \cdot g}(v)$
/// into `out` (e.g., simplex projection, soft-thresholding, or box projection).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid inputs or config,
/// or propagates errors from `smooth` or `prox`.
pub fn minimize_fista<F, P>(
    smooth: &F,
    mut prox: P,
    x0: &[f64],
    config: &FistaConfig,
) -> SoResult<OptimResult>
where
    F: DiffObjective + ?Sized,
    P: FnMut(&[f64], f64, &mut [f64]) -> SoResult<()>,
{
    validate_x0(x0)?;
    config.validate()?;

    let n = x0.len();
    let mut x = x0.to_vec();
    let mut y = x.clone();
    let mut grad_y = vec![0.0_f64; n];
    let mut v_buf = vec![0.0_f64; n];
    let mut x_next = vec![0.0_f64; n];
    let mut dx = vec![0.0_f64; n];
    let mut x_check = vec![0.0_f64; n];

    let mut t = 1.0_f64;
    let mut lip = config.initial_lipschitz;
    let mut n_evals = 0usize;
    let mut iterations = 0usize;
    let mut status = OptimStatus::MaxIterations;
    let mut f_cur = smooth.value(&x)?;
    n_evals += 1;
    let mut last_pg_norm = f64::INFINITY;

    for iter in 0..config.optim.max_iter {
        iterations = iter + 1;

        let f_y = smooth.value_and_grad(&y, &mut grad_y)?;
        n_evals += 1;
        if !f_y.is_finite() || !grad_y.iter().all(|g| g.is_finite()) {
            return Err(SoError::NumericalInstability(
                "minimize_fista: non-finite smooth value or gradient".to_owned(),
            ));
        }

        // Mild adaptive decrease of Lipschitz estimate before backtracking
        lip = (lip * 0.9).max(1e-8);

        let mut accepted_f: Option<f64> = None;
        for _ in 0..60 {
            let step = 1.0 / lip;
            for ((vb, &yi), &gi) in v_buf.iter_mut().zip(y.iter()).zip(grad_y.iter()) {
                *vb = yi - step * gi;
            }
            prox(&v_buf, step, &mut x_next)?;

            for ((d, &xn), &yi) in dx.iter_mut().zip(x_next.iter()).zip(y.iter()) {
                *d = xn - yi;
            }
            let quad_upper = f_y + vec_dot(&grad_y, &dx) + 0.5 * lip * vec_dot(&dx, &dx);

            n_evals += 1;
            if let Ok(f_next) = smooth.value(&x_next)
                && f_next.is_finite()
                && f_next <= quad_upper + 1e-12 * f_y.abs().max(1.0)
            {
                accepted_f = Some(f_next);
                break;
            }
            lip *= config.backtrack_factor;
        }

        let Some(f_next) = accepted_f else {
            status = OptimStatus::LineSearchFailed;
            break;
        };

        let pg_y = lip * inf_norm(&dx);
        let mut step_inf = 0.0_f64;
        let mut restart_dot = 0.0_f64;
        for ((&xn, &xo), &yi) in x_next.iter().zip(x.iter()).zip(y.iter()) {
            let diff = xn - xo;
            step_inf = step_inf.max(diff.abs());
            restart_dot += (yi - xn) * diff;
        }

        // O'Donoghue-Candes (2015) adaptive gradient restart
        let (t_next, restarted) = if config.adaptive_restart && restart_dot > 0.0 {
            (1.0, true)
        } else {
            (0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt()), false)
        };

        if restarted {
            y.copy_from_slice(&x_next);
        } else {
            let beta = (t - 1.0) / t_next;
            for ((yi, &xn), &xo) in y.iter_mut().zip(x_next.iter()).zip(x.iter()) {
                *yi = xn + beta * (xn - xo);
            }
        }

        x.copy_from_slice(&x_next);
        f_cur = f_next;
        t = t_next;
        last_pg_norm = pg_y;

        // Verify exact proximal gradient mapping at x when candidate looks converged
        if pg_y <= config.optim.grad_tol || step_inf <= config.optim.x_tol {
            let f_x = smooth.value_and_grad(&x, &mut grad_y)?;
            n_evals += 1;
            let step = 1.0 / lip;
            for ((vb, &xi), &gi) in v_buf.iter_mut().zip(x.iter()).zip(grad_y.iter()) {
                *vb = xi - step * gi;
            }
            prox(&v_buf, step, &mut x_check)?;
            let mut true_pg = 0.0_f64;
            for (&xi, &xc) in x.iter().zip(x_check.iter()) {
                true_pg = true_pg.max(lip * (xi - xc).abs());
            }
            f_cur = f_x;
            last_pg_norm = true_pg;
            if true_pg <= config.optim.grad_tol {
                status = OptimStatus::Converged;
                break;
            }
        }
    }

    let mut final_grad = vec![0.0_f64; n];
    let _ = smooth.value_and_grad(&x, &mut final_grad);

    Ok(OptimResult {
        x,
        value: f_cur,
        grad: Some(final_grad),
        grad_norm: last_pg_norm,
        iterations,
        n_evals,
        converged: status == OptimStatus::Converged,
        status,
        inv_hessian: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::ScalarObjective;
    use so_linalg::mat_from_row_major;

    #[test]
    fn elastic_net_cd_and_path_satisfy_exact_subgradient_kkt() {
        // Synthetic regression dataset with 12 obs x 5 features (correlated columns)
        let n = 12;
        let p = 5;
        let mut x_data = Vec::with_capacity(n * p);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i as f64) - 5.5;
            let x0 = t * 0.4;
            let x1 = (t * 0.7).sin();
            let x2 = x0 * 0.6 + (t * 0.3).cos();
            let x3 = (t * 1.1).cos();
            let x4 = 0.2 * x1 - 0.3 * x3 + 0.1 * t;
            x_data.extend_from_slice(&[x0, x1, x2, x3, x4]);
            y.push(1.5 + 2.0 * x0 - 1.2 * x1 + 0.5 * x3 + 0.05 * (t * 1.7).sin());
        }
        let x = mat_from_row_major(&x_data, n, p).unwrap();

        // ElasticNet (alpha = 0.7) single lambda
        let cfg = CoordinateDescentConfig {
            alpha: 0.7,
            fit_intercept: true,
            non_negative: false,
            max_iter: 10_000,
            tol: 1e-11,
            penalty_factors: None,
        };
        let lam_max = compute_lambda_max(x.as_ref(), &y, None, &cfg).unwrap();
        assert!(lam_max > 0.0);

        let res = solve_elastic_net_cd(x.as_ref(), &y, None, 0.2 * lam_max, &cfg).unwrap();
        assert!(res.converged, "kkt={:.3e}", res.max_kkt_violation);
        assert!(res.max_kkt_violation < 1e-10);

        // Verify exact KKT manually from first principles
        let mut resid = vec![0.0; n];
        for i in 0..n {
            let mut pred = res.intercept;
            for j in 0..p {
                pred += x[(i, j)] * res.coef[j];
            }
            resid[i] = y[i] - pred;
        }
        let lam = 0.2 * lam_max;
        let l1 = lam * cfg.alpha;
        let l2 = lam * (1.0 - cfg.alpha);
        for j in 0..p {
            let mut g = 0.0;
            for i in 0..n {
                g -= x[(i, j)] * resid[i] / (n as f64);
            }
            g += l2 * res.coef[j];
            if res.coef[j] == 0.0 {
                assert!(g.abs() <= l1 + 1e-10, "zero coef KKT violated at j={j}");
            } else {
                assert!(
                    (g + l1 * res.coef[j].signum()).abs() < 1e-10,
                    "nonzero coef KKT violated at j={j}"
                );
            }
        }

        // Warm-start path from lam_max down to 0.01 * lam_max
        let path_lams: Vec<f64> = (0..10)
            .map(|k| lam_max * (0.01_f64).powf((k as f64) / 9.0))
            .collect();
        let path = solve_elastic_net_path(x.as_ref(), &y, None, &path_lams, &cfg).unwrap();
        assert_eq!(path.coefs.len(), 10);
        // At lambda_max (with 1e-12 guard for floating-point rounding), all coefficients vanish
        assert!(path.coefs[0].iter().all(|&b| b.abs() < 1e-12));
        let zero_res =
            solve_elastic_net_cd(x.as_ref(), &y, None, lam_max * (1.0 + 1e-9), &cfg).unwrap();
        assert!(zero_res.coef.iter().all(|&b| b == 0.0));
        for (k, (&conv, &kkt)) in path
            .converged
            .iter()
            .zip(path.max_kkt_violations.iter())
            .enumerate()
        {
            assert!(conv && kkt < 1e-10, "path step {k} kkt={kkt:.3e}");
        }
    }

    #[test]
    fn fista_with_simplex_projection_solves_simplex_quadratic() {
        // min 0.5 * ||A w - b||_2^2  s.t.  w >= 0, sum(w) = 1
        struct SimplexQuad {
            a: Vec<[f64; 3]>,
            b: Vec<f64>,
        }
        impl ScalarObjective for SimplexQuad {
            fn value(&self, w: &[f64]) -> SoResult<f64> {
                let mut s = 0.0;
                for (row, &bi) in self.a.iter().zip(self.b.iter()) {
                    let r = row[0] * w[0] + row[1] * w[1] + row[2] * w[2] - bi;
                    s += 0.5 * r * r;
                }
                Ok(s)
            }
        }
        impl DiffObjective for SimplexQuad {
            fn value_and_grad(&self, w: &[f64], grad: &mut [f64]) -> SoResult<f64> {
                grad.fill(0.0);
                let mut s = 0.0;
                for (row, &bi) in self.a.iter().zip(self.b.iter()) {
                    let r = row[0] * w[0] + row[1] * w[1] + row[2] * w[2] - bi;
                    s += 0.5 * r * r;
                    grad[0] += row[0] * r;
                    grad[1] += row[1] * r;
                    grad[2] += row[2] * r;
                }
                Ok(s)
            }
        }

        // True simplex point w* = [0.6, 0.0, 0.4] (boundary on coord 1)
        let a = vec![
            [1.0, 0.2, 0.0],
            [0.0, 1.5, 1.0],
            [0.5, -0.5, 2.0],
            [2.0, 0.1, -0.5],
        ];
        let b: Vec<f64> = a.iter().map(|r| 0.6 * r[0] + 0.4 * r[2]).collect();
        let obj = SimplexQuad { a, b };

        let cfg = FistaConfig {
            optim: OptimConfig {
                max_iter: 1000,
                grad_tol: 1e-11,
                f_tol: 1e-15,
                x_tol: 1e-15,
            },
            initial_lipschitz: 1.0,
            backtrack_factor: 2.0,
            adaptive_restart: true,
        };

        let res = minimize_fista(
            &obj,
            |v, _step, out| {
                out.copy_from_slice(v);
                project_simplex_in_place(out, 1.0)
            },
            &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            &cfg,
        )
        .unwrap();

        assert!(
            res.converged,
            "status={:?}, pg={}",
            res.status, res.grad_norm
        );
        assert!((res.x[0] - 0.6).abs() < 1e-9, "w={:?}", res.x);
        assert!(res.x[1].abs() < 1e-9, "w={:?}", res.x);
        assert!((res.x[2] - 0.4).abs() < 1e-9, "w={:?}", res.x);
        assert!((res.x.iter().sum::<f64>() - 1.0).abs() < 1e-13);
    }
}
