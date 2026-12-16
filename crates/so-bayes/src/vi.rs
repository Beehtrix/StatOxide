//! Variational & quasi-Newton approximate Bayesian inference engines:
//!
//! - [`fit_advi`]: Automatic Differentiation Variational Inference (Kucukelbir et al. 2017)
//!   supporting both [`AdviMode::MeanField`] and [`AdviMode::FullRank`] Gaussian variational
//!   families with antithetic pathwise reparameterization gradients and Adam optimization.
//! - [`fit_pathfinder`]: Single- and multi-path Pathfinder (Zhang et al. 2022, JMLR)
//!   constructing L-BFGS quasi-Newton Gaussian approximations along optimization paths,
//!   selecting ELBO-maximizing iterates, and combining multi-path proposals via exact
//!   mixture Pareto-Smoothed Importance Resampling (PSIS).
//! - [`fit_laplace`]: Exact MAP + Laplace approximation powered by `so_optim::minimize_lbfgs`
//!   and exact Forward-over-Reverse Hessian evaluation (`so-autodiff`), yielding posterior
//!   covariance, exact Laplace log marginal likelihood $\ln \hat{Z}$, and constrained draws.

use std::f64::consts::PI;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_autodiff::{lower_tri_index, lower_tri_len};
use so_core::{SoError, SoResult, SoRng, validate_finite_slice, validate_positive};
use so_linalg::{CholeskySolver, Mat, SymEigSolver};
use so_optim::{DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, minimize_lbfgs};
use so_special::logsumexp;

use crate::diagnostics::psis_smooth_log_weights;
use crate::mcmc::{InferenceData, SampleStats};
use crate::model::{LogDensity, LogDensityEval};

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;
const HALF_ONE_PLUS_LN_2PI: f64 = 1.418_938_533_204_672_7; // 0.5 * (1 + ln(2*pi))

// =============================================================================
// Shared Helper: Assemble Single-Chain InferenceData from Approximate Draws
// =============================================================================

fn build_approx_inference_data<D: LogDensity + ?Sized>(
    target: &D,
    unconstrained: Vec<Vec<f64>>,
    lps: Vec<f64>,
    compute_log_lik: bool,
    seed: Option<u64>,
    sampler_name: &str,
) -> SoResult<InferenceData> {
    let n_draws = unconstrained.len();
    let mut constrained = Vec::with_capacity(n_draws);
    for z in &unconstrained {
        constrained.push(target.constrain(z)?);
    }
    let energies: Vec<f64> = lps.iter().map(|&lp| -lp).collect();
    let unc_chains = vec![unconstrained];
    let log_likelihood = if compute_log_lik {
        target.pointwise_log_lik(&unc_chains)?
    } else {
        None
    };

    InferenceData::from_parts(
        target.param_names(),
        target.dim(),
        1,
        n_draws,
        0,
        vec![constrained],
        unc_chains,
        SampleStats {
            lp: vec![lps],
            energy: vec![energies],
            diverging: vec![vec![false; n_draws]],
            tree_depth: vec![vec![0; n_draws]],
            step_size: vec![vec![0.0; n_draws]],
            accept_stat: vec![vec![1.0; n_draws]],
            n_leapfrog: vec![vec![0; n_draws]],
        },
        log_likelihood,
        seed,
        sampler_name,
    )
}

/// Evaluate $\ln \mathcal{N}(z \mid \mu, L L^\top)$ in $O(d^2)$ via forward substitution.
fn mvn_chol_log_pdf(z: &[f64], mean: &[f64], chol_l: &Mat<f64>, log_det_l: f64) -> f64 {
    let d = mean.len();
    let mut sol = vec![0.0_f64; d];
    let mut quad = 0.0_f64;
    for i in 0..d {
        let mut acc = z[i] - mean[i];
        for (j, &sj) in sol.iter().enumerate().take(i) {
            acc -= chol_l[(i, j)] * sj;
        }
        let si = acc / chol_l[(i, i)];
        sol[i] = si;
        quad += si * si;
    }
    -(d as f64) * HALF_LN_2PI - log_det_l - 0.5 * quad
}

// =============================================================================
// 1. Automatic Differentiation Variational Inference (ADVI)
// =============================================================================

/// Variational covariance structure for [`fit_advi`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdviMode {
    /// Diagonal Gaussian $q(z) = \mathcal{N}(\mu, \operatorname{diag}(e^{2\omega}))$.
    MeanField,
    /// Full-rank Gaussian $q(z) = \mathcal{N}(\mu, L L^\top)$ with lower-triangular $L$
    /// and positive diagonal $L_{ii} = e^{\omega_i}$.
    FullRank,
}

/// Configuration for Automatic Differentiation Variational Inference ([`fit_advi`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdviConfig {
    /// Variational family (`MeanField` or `FullRank`, default `MeanField`).
    pub mode: AdviMode,
    /// Maximum number of Adam gradient iterations (default `3000`).
    pub max_iter: usize,
    /// Adam step size / learning rate (default `0.05`).
    pub learning_rate: f64,
    /// Number of Monte Carlo draws per ELBO gradient step (default `8`, antithetic pairs).
    pub mc_samples: usize,
    /// Relative ELBO stabilization tolerance checked over rolling windows (default `1e-4`).
    pub tol: f64,
    /// Global $\ell_2$ gradient clipping norm (default `100.0`).
    pub max_grad_norm: f64,
    /// Number of constrained posterior draws sampled from fitted $q(z)$ (default `1000`).
    pub n_draws: usize,
    /// Optional unconstrained starting mean $\mu_0$.
    pub init: Option<Vec<f64>>,
    /// Automatically compute pointwise log-likelihoods if supported (default `false`).
    pub compute_log_lik: bool,
    /// Explicit deterministic PRNG seed.
    pub seed: u64,
}

impl Default for AdviConfig {
    fn default() -> Self {
        Self {
            mode: AdviMode::MeanField,
            max_iter: 3000,
            learning_rate: 0.05,
            mc_samples: 8,
            tol: 1e-4,
            max_grad_norm: 100.0,
            n_draws: 1000,
            init: None,
            compute_log_lik: false,
            seed: 42,
        }
    }
}

/// Fitted ADVI variational posterior returned by [`fit_advi`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdviResult {
    /// Variational family fitted.
    pub mode: AdviMode,
    /// Fitted unconstrained Gaussian mean $\hat{\mu} \in \mathbb{R}^d$.
    pub mean: Vec<f64>,
    /// Fitted unconstrained marginal standard deviations $\sqrt{\Sigma_{ii}}$.
    pub std: Vec<f64>,
    /// Row-major lower-triangular Cholesky factor $L$ ($\Sigma = L L^\top$) flattened to length $d^2$.
    pub cov_chol_row_major: Vec<f64>,
    /// Per-iteration Monte Carlo ELBO trace.
    pub elbo_history: Vec<f64>,
    /// Final smoothed ELBO estimate.
    pub final_elbo: f64,
    /// Number of optimization steps executed.
    pub iterations: usize,
    /// Whether the rolling ELBO convergence criterion was reached.
    pub converged: bool,
    /// Constrained posterior samples drawn from the fitted Gaussian $q(z)$.
    pub draws: InferenceData,
}

/// Fit Mean-Field or Full-Rank Gaussian ADVI to any differentiable [`LogDensity`].
///
/// # Errors
///
/// Returns validation errors for invalid `config` or numerical instability if
/// variational updates fail to produce finite draws.
pub fn fit_advi<D: LogDensity + ?Sized>(target: &D, config: &AdviConfig) -> SoResult<AdviResult> {
    let d = target.dim();
    if d == 0 || config.max_iter == 0 || config.mc_samples == 0 || config.n_draws == 0 {
        return Err(SoError::InvalidInput(
            "AdviConfig requires dim >= 1, max_iter >= 1, mc_samples >= 1, n_draws >= 1".to_owned(),
        ));
    }
    validate_positive("learning_rate", config.learning_rate)?;
    validate_positive("tol", config.tol)?;
    validate_positive("max_grad_norm", config.max_grad_norm)?;
    if let Some(ref z0) = config.init {
        if z0.len() != d {
            return Err(SoError::DimensionMismatch {
                context: "AdviConfig::init".to_owned(),
                expected: d,
                actual: z0.len(),
            });
        }
        validate_finite_slice("init", z0)?;
    }

    let n_scale_params = match config.mode {
        AdviMode::MeanField => d,
        AdviMode::FullRank => lower_tri_len(d),
    };
    let n_phi = d + n_scale_params;

    // Variational parameter vector phi = [mu (d), scale_params]:
    // - MeanField: scale_params[i] = omega_i (s_i = exp(omega_i))
    // - FullRank:  packed lower triangle; diag = omega_i (L_ii = exp(omega_i)), off-diag = L_ij
    let mut phi = vec![0.0_f64; n_phi];
    if let Some(ref z0) = config.init {
        phi[..d].copy_from_slice(z0);
    }
    // Start with moderate initial std = exp(-0.5) ~ 0.606 for stability.
    match config.mode {
        AdviMode::MeanField => {
            for slot in &mut phi[d..] {
                *slot = -0.5;
            }
        }
        AdviMode::FullRank => {
            for i in 0..d {
                phi[d + lower_tri_index(i, i)] = -0.5;
            }
        }
    }

    let mut m_adam = vec![0.0_f64; n_phi];
    let mut v_adam = vec![0.0_f64; n_phi];
    let mut grad_phi = vec![0.0_f64; n_phi];
    let mut eps_buf = vec![0.0_f64; d];
    let mut z_buf = vec![0.0_f64; d];
    let mut g_buf = vec![0.0_f64; d];

    let mut eval = target.make_evaluator();
    let mut rng = SoRng::seed(config.seed);

    let beta1 = 0.9_f64;
    let beta2 = 0.999_f64;
    let eps_adam = 1e-8_f64;

    let mut elbo_history = Vec::with_capacity(config.max_iter);
    let mut converged = false;
    let mut iterations = 0usize;

    let n_pairs = config.mc_samples / 2;
    let has_odd = !config.mc_samples.is_multiple_of(2);

    for iter in 0..config.max_iter {
        iterations = iter + 1;
        grad_phi.fill(0.0);

        // Compute Gaussian entropy H[q] = sum_i omega_i + (d/2)*(1 + ln(2*pi)).
        let mut entropy = (d as f64) * HALF_ONE_PLUS_LN_2PI;
        match config.mode {
            AdviMode::MeanField => {
                for i in 0..d {
                    entropy += phi[d + i];
                }
            }
            AdviMode::FullRank => {
                for i in 0..d {
                    entropy += phi[d + lower_tri_index(i, i)];
                }
            }
        }

        let mut lp_acc = 0.0_f64;
        let mut valid_mc = 0usize;

        let mut eval_one_eps =
            |eps_vec: &[f64], sign: f64, phi_cur: &[f64], grad_acc: &mut [f64]| -> Option<f64> {
                match config.mode {
                    AdviMode::MeanField => {
                        for i in 0..d {
                            let s = phi_cur[d + i].exp();
                            z_buf[i] = phi_cur[i] + s * sign * eps_vec[i];
                        }
                    }
                    AdviMode::FullRank => {
                        for i in 0..d {
                            let mut delta = 0.0_f64;
                            for (j, &ej) in eps_vec.iter().enumerate().take(i) {
                                delta += phi_cur[d + lower_tri_index(i, j)] * (sign * ej);
                            }
                            let l_ii = phi_cur[d + lower_tri_index(i, i)].exp();
                            delta += l_ii * (sign * eps_vec[i]);
                            z_buf[i] = phi_cur[i] + delta;
                        }
                    }
                }

                let lp = eval.eval_logp_and_grad(&z_buf, &mut g_buf).ok()?;
                if !lp.is_finite() || !g_buf.iter().all(|g| g.is_finite()) {
                    return None;
                }
                for i in 0..d {
                    grad_acc[i] += g_buf[i];
                }
                match config.mode {
                    AdviMode::MeanField => {
                        for i in 0..d {
                            let s = phi_cur[d + i].exp();
                            grad_acc[d + i] += g_buf[i] * (sign * eps_vec[i]) * s;
                        }
                    }
                    AdviMode::FullRank => {
                        for i in 0..d {
                            let gi = g_buf[i];
                            for (j, &ej) in eps_vec.iter().enumerate().take(i) {
                                grad_acc[d + lower_tri_index(i, j)] += gi * (sign * ej);
                            }
                            let l_ii = phi_cur[d + lower_tri_index(i, i)].exp();
                            grad_acc[d + lower_tri_index(i, i)] += gi * (sign * eps_vec[i]) * l_ii;
                        }
                    }
                }
                Some(lp)
            };

        for _ in 0..n_pairs {
            for e in &mut eps_buf {
                *e = rng.standard_normal();
            }
            if let Some(lp) = eval_one_eps(&eps_buf, 1.0, &phi, &mut grad_phi) {
                lp_acc += lp;
                valid_mc += 1;
            }
            if let Some(lp) = eval_one_eps(&eps_buf, -1.0, &phi, &mut grad_phi) {
                lp_acc += lp;
                valid_mc += 1;
            }
        }
        if has_odd {
            for e in &mut eps_buf {
                *e = rng.standard_normal();
            }
            if let Some(lp) = eval_one_eps(&eps_buf, 1.0, &phi, &mut grad_phi) {
                lp_acc += lp;
                valid_mc += 1;
            }
        }

        if valid_mc == 0 {
            // Shrink scale parameters gently if all MC probes hit bad domain.
            match config.mode {
                AdviMode::MeanField => {
                    for slot in &mut phi[d..] {
                        *slot = (*slot - 0.5).max(-12.0);
                    }
                }
                AdviMode::FullRank => {
                    for i in 0..d {
                        let idx = d + lower_tri_index(i, i);
                        phi[idx] = (phi[idx] - 0.5).max(-12.0);
                    }
                }
            }
            elbo_history.push(f64::NEG_INFINITY);
            continue;
        }

        let inv_m = 1.0 / (valid_mc as f64);
        for g in &mut grad_phi {
            *g *= inv_m;
        }
        // Add exact entropy gradient (+1 on each log-diagonal omega_i).
        match config.mode {
            AdviMode::MeanField => {
                for i in 0..d {
                    grad_phi[d + i] += 1.0;
                }
            }
            AdviMode::FullRank => {
                for i in 0..d {
                    grad_phi[d + lower_tri_index(i, i)] += 1.0;
                }
            }
        }

        let elbo = lp_acc * inv_m + entropy;
        elbo_history.push(elbo);

        // Global L2 gradient clipping.
        let g_norm = grad_phi.iter().map(|&g| g * g).sum::<f64>().sqrt();
        if g_norm > config.max_grad_norm {
            let scale = config.max_grad_norm / g_norm;
            for g in &mut grad_phi {
                *g *= scale;
            }
        }

        // Adam ascent step on ELBO.
        let t = (iter + 1) as i32;
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);
        let step_lr = config.learning_rate / (1.0 + 0.0005 * (iter as f64));
        for k in 0..n_phi {
            let gk = grad_phi[k];
            m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * gk;
            v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * gk * gk;
            let m_hat = m_adam[k] / bc1;
            let v_hat = v_adam[k] / bc2;
            phi[k] += step_lr * m_hat / (v_hat.sqrt() + eps_adam);
        }

        // Clamp log-diagonal parameters to prevent numeric overflow/collapse.
        match config.mode {
            AdviMode::MeanField => {
                for slot in &mut phi[d..] {
                    *slot = slot.clamp(-14.0, 8.0);
                }
            }
            AdviMode::FullRank => {
                for i in 0..d {
                    let idx = d + lower_tri_index(i, i);
                    phi[idx] = phi[idx].clamp(-14.0, 8.0);
                }
            }
        }

        // Check rolling-window ELBO convergence every 50 steps after warm-up of 250 steps.
        if iter >= 250 && (iter + 1).is_multiple_of(50) {
            let w = 100usize;
            let recent = &elbo_history[(iter + 1 - w)..=iter];
            let prev = &elbo_history[(iter + 1 - 2 * w)..(iter + 1 - w)];
            if recent.iter().all(|v| v.is_finite()) && prev.iter().all(|v| v.is_finite()) {
                let m_rec = recent.iter().sum::<f64>() / (w as f64);
                let m_prv = prev.iter().sum::<f64>() / (w as f64);
                let rel = (m_rec - m_prv).abs() / m_rec.abs().max(1.0);
                if rel < config.tol {
                    converged = true;
                    break;
                }
            }
        }
    }

    let mean = phi[..d].to_vec();
    let mut chol_row_major = vec![0.0_f64; d * d];
    let mut std = vec![0.0_f64; d];
    match config.mode {
        AdviMode::MeanField => {
            for i in 0..d {
                let s = phi[d + i].exp();
                chol_row_major[i * d + i] = s;
                std[i] = s;
            }
        }
        AdviMode::FullRank => {
            for i in 0..d {
                let mut row_sq = 0.0_f64;
                for j in 0..i {
                    let v = phi[d + lower_tri_index(i, j)];
                    chol_row_major[i * d + j] = v;
                    row_sq += v * v;
                }
                let diag = phi[d + lower_tri_index(i, i)].exp();
                chol_row_major[i * d + i] = diag;
                row_sq += diag * diag;
                std[i] = row_sq.sqrt();
            }
        }
    }

    let tail_len = elbo_history.len().min(50);
    let finite_tail: Vec<f64> = elbo_history[(elbo_history.len() - tail_len)..]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let final_elbo = if finite_tail.is_empty() {
        f64::NEG_INFINITY
    } else {
        finite_tail.iter().sum::<f64>() / (finite_tail.len() as f64)
    };

    // Sample constrained posterior draws from fitted Gaussian q(z) = N(mean, L L^T).
    let mut draw_rng = SoRng::seed(config.seed).split_stream(1);
    let mut unc_draws = Vec::with_capacity(config.n_draws);
    let mut lps = Vec::with_capacity(config.n_draws);
    for _ in 0..config.n_draws {
        for e in &mut eps_buf {
            *e = draw_rng.standard_normal();
        }
        let mut z = vec![0.0_f64; d];
        for i in 0..d {
            let mut delta = 0.0_f64;
            for (j, &ej) in eps_buf.iter().enumerate().take(i + 1) {
                delta += chol_row_major[i * d + j] * ej;
            }
            z[i] = mean[i] + delta;
        }
        let lp = eval.eval_logp(&z).unwrap_or(f64::NEG_INFINITY);
        unc_draws.push(z);
        lps.push(lp);
    }

    let draws = build_approx_inference_data(
        target,
        unc_draws,
        lps,
        config.compute_log_lik,
        Some(config.seed),
        "advi",
    )?;

    Ok(AdviResult {
        mode: config.mode,
        mean,
        std,
        cov_chol_row_major: chol_row_major,
        elbo_history,
        final_elbo,
        iterations,
        converged,
        draws,
    })
}

// =============================================================================
// 2. Single- and Multi-Path Pathfinder (Zhang et al. 2022)
// =============================================================================

/// Configuration for single- and multi-path Pathfinder ([`fit_pathfinder`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PathfinderConfig {
    /// Number of independent parallel L-BFGS paths (`> 1` enables multi-path PSIS, default `4`).
    pub n_paths: usize,
    /// Maximum L-BFGS iterations per path (default `200`).
    pub max_iter: usize,
    /// L-BFGS curvature-pair history window $J$ (default `6`, per Zhang et al. 2022).
    pub history_size: usize,
    /// Number of Monte Carlo draws for ELBO evaluation along each path (default `12`).
    pub elbo_draws: usize,
    /// Candidate draws sampled from each path's winning Gaussian before PSIS (default `400`).
    pub draws_per_path: usize,
    /// Final resampled posterior draws returned after PSIS importance resampling (default `1000`).
    pub n_draws: usize,
    /// Gradient infinity-norm tolerance for L-BFGS path termination (default `1e-7`).
    pub grad_tol: f64,
    /// Half-width of random uniform path initialization `[-init_radius, init_radius]^d` (default `2.0`).
    pub init_radius: f64,
    /// Optional unconstrained anchor point for jittered path starts.
    pub init: Option<Vec<f64>>,
    /// Automatically compute pointwise log-likelihoods if supported (default `false`).
    pub compute_log_lik: bool,
    /// Explicit deterministic PRNG seed.
    pub seed: u64,
}

impl Default for PathfinderConfig {
    fn default() -> Self {
        Self {
            n_paths: 4,
            max_iter: 200,
            history_size: 6,
            elbo_draws: 12,
            draws_per_path: 400,
            n_draws: 1000,
            grad_tol: 1e-7,
            init_radius: 2.0,
            init: None,
            compute_log_lik: false,
            seed: 42,
        }
    }
}

/// Fitted Pathfinder posterior returned by [`fit_pathfinder`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PathfinderResult {
    /// Winning unconstrained posterior mean estimated from PSIS-resampled draws.
    pub mean: Vec<f64>,
    /// Unconstrained marginal standard deviations from PSIS-resampled draws.
    pub std: Vec<f64>,
    /// Best Monte Carlo ELBO attained across all paths.
    pub best_elbo: f64,
    /// Winning ELBO achieved by each individual path.
    pub path_elbos: Vec<f64>,
    /// Pareto tail shape $\hat{k}$ diagnostic of the PSIS importance resampling step.
    pub pareto_k: f64,
    /// Constrained posterior draws after Pareto-Smoothed Importance Resampling.
    pub draws: InferenceData,
}

struct WinningGaussian {
    mean: Vec<f64>,
    chol_l: Mat<f64>,
    log_det_l: f64,
    elbo: f64,
    candidates: Vec<(Vec<f64>, f64)>,
}

/// Form exact symmetric positive-definite L-BFGS inverse-Hessian approximation $H_k$
/// from the retained curvature pairs `(s_j, y_j)` using exact rank-2 BFGS recursion.
fn build_lbfgs_inv_hessian(dim: usize, s_hist: &[Vec<f64>], y_hist: &[Vec<f64>]) -> Mat<f64> {
    let m = s_hist.len();
    if m == 0 {
        return Mat::<f64>::identity(dim, dim);
    }
    let s_last = &s_hist[m - 1];
    let y_last = &y_hist[m - 1];
    let sy_last: f64 = s_last.iter().zip(y_last.iter()).map(|(&a, &b)| a * b).sum();
    let yy_last: f64 = y_last.iter().map(|&b| b * b).sum();
    let gamma = if sy_last > 0.0 && yy_last > 0.0 {
        (sy_last / yy_last).clamp(1e-7, 1e5)
    } else {
        1.0
    };

    let mut h = Mat::<f64>::zeros(dim, dim);
    for i in 0..dim {
        h[(i, i)] = gamma;
    }

    let mut hy = vec![0.0_f64; dim];
    for (s, y) in s_hist.iter().zip(y_hist.iter()) {
        let sy: f64 = s.iter().zip(y.iter()).map(|(&a, &b)| a * b).sum();
        if sy <= 1e-14 {
            continue;
        }
        let rho = 1.0 / sy;
        for (i, hyi) in hy.iter_mut().enumerate().take(dim) {
            let mut acc = 0.0_f64;
            for (j, &yj) in y.iter().enumerate().take(dim) {
                acc += h[(i, j)] * yj;
            }
            *hyi = acc;
        }
        let yhy: f64 = y.iter().zip(hy.iter()).map(|(&a, &b)| a * b).sum();
        let coef = 1.0 + rho * yhy;
        for j in 0..dim {
            let sj = s[j];
            let hyj = hy[j];
            for i in j..dim {
                let updated = h[(i, j)] + rho * (coef * s[i] * sj - (hy[i] * sj + s[i] * hyj));
                h[(i, j)] = updated;
                h[(j, i)] = updated;
            }
        }
    }
    h
}

/// Factor SPD covariance $\Sigma$ into `(L, sum ln L_ii)` with spectral stabilization fallback.
fn factor_spd_cov(cov: &Mat<f64>) -> SoResult<(Mat<f64>, f64)> {
    let d = cov.nrows();
    if let Ok(ch) = CholeskySolver::factor(cov.as_ref()) {
        let l = ch.lower_factor();
        let mut l_mat = Mat::<f64>::zeros(d, d);
        let mut log_det_l = 0.0_f64;
        for i in 0..d {
            for j in 0..=i {
                l_mat[(i, j)] = l[(i, j)];
            }
            log_det_l += l[(i, i)].ln();
        }
        return Ok((l_mat, log_det_l));
    }
    let evd = SymEigSolver::factor(cov.as_ref())?;
    let psd = evd.nearest_psd(1e-7);
    let ch = CholeskySolver::factor(psd.as_ref())?;
    let l = ch.lower_factor();
    let mut l_mat = Mat::<f64>::zeros(d, d);
    let mut log_det_l = 0.0_f64;
    for i in 0..d {
        for j in 0..=i {
            l_mat[(i, j)] = l[(i, j)];
        }
        log_det_l += l[(i, i)].ln();
    }
    Ok((l_mat, log_det_l))
}

fn run_single_pathfinder_path<D: LogDensity + ?Sized>(
    target: &D,
    config: &PathfinderConfig,
    rng: &mut SoRng,
) -> SoResult<WinningGaussian> {
    let d = target.dim();
    let mut eval = target.make_evaluator();

    // Find finite starting point z0.
    let mut z = vec![0.0_f64; d];
    let mut g_neg = vec![0.0_f64; d]; // gradient of f(z) = -logp(z)
    let mut f_val = f64::INFINITY;
    let mut radius = config.init_radius;
    for attempt in 0..32 {
        if let Some(ref z0) = config.init {
            let jitter = if attempt == 0 {
                radius.min(0.25)
            } else {
                radius * 0.5_f64.powi(attempt)
            };
            for (zi, &z0i) in z.iter_mut().zip(z0.iter()) {
                *zi = z0i + jitter * (2.0 * rng.next_f64() - 1.0);
            }
        } else {
            for zi in &mut z {
                *zi = radius * (2.0 * rng.next_f64() - 1.0);
            }
            if attempt > 0 {
                radius *= 0.5;
            }
        }
        if let Ok(lp) = eval.eval_logp_and_grad(&z, &mut g_neg)
            && lp.is_finite()
            && g_neg.iter().all(|g| g.is_finite())
        {
            f_val = -lp;
            for g in &mut g_neg {
                *g = -*g;
            }
            break;
        }
    }
    if !f_val.is_finite() {
        z.fill(0.0);
        let lp = eval.eval_logp_and_grad(&z, &mut g_neg)?;
        f_val = -lp;
        for g in &mut g_neg {
            *g = -*g;
        }
    }

    // Pre-draw common random normal probes for low-variance ELBO comparison along path.
    let mut probes: Vec<Vec<f64>> = Vec::with_capacity(config.elbo_draws);
    for _ in 0..config.elbo_draws {
        probes.push((0..d).map(|_| rng.standard_normal()).collect());
    }

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(config.history_size);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(config.history_size);
    let mut dir = vec![0.0_f64; d];
    let mut z_next = vec![0.0_f64; d];
    let mut g_next = vec![0.0_f64; d];
    let mut z_probe = vec![0.0_f64; d];

    let mut best_elbo = f64::NEG_INFINITY;
    let mut best_mean = z.clone();
    let mut best_chol = Mat::<f64>::identity(d, d);
    let mut best_log_det_l = 0.0_f64;

    let mut evaluate_candidate =
        |z_cur: &[f64], g_cur: &[f64], cov: &Mat<f64>, ev: &mut dyn LogDensityEval| {
            let Ok((l_mat, log_det_l)) = factor_spd_cov(cov) else {
                return;
            };
            // Zhang et al. (2022) Eq. 4 quasi-Newton center: mu = z - Sigma * grad(-logp).
            let mut mu = vec![0.0_f64; d];
            for i in 0..d {
                let mut step = 0.0_f64;
                for (j, &gj) in g_cur.iter().enumerate().take(d) {
                    step += cov[(i, j)] * gj;
                }
                mu[i] = z_cur[i] - step;
            }
            let entropy = (d as f64) * HALF_ONE_PLUS_LN_2PI + log_det_l;
            let mut lp_sum = 0.0_f64;
            let mut ok_count = 0usize;
            for eps in &probes {
                for i in 0..d {
                    let mut delta = 0.0_f64;
                    for (j, &ej) in eps.iter().enumerate().take(i + 1) {
                        delta += l_mat[(i, j)] * ej;
                    }
                    z_probe[i] = mu[i] + delta;
                }
                if let Ok(lp) = ev.eval_logp(&z_probe)
                    && lp.is_finite()
                {
                    lp_sum += lp;
                    ok_count += 1;
                }
            }
            if ok_count == probes.len() {
                let elbo = lp_sum / (ok_count as f64) + entropy;
                if elbo.is_finite() && elbo > best_elbo {
                    best_elbo = elbo;
                    best_mean = mu;
                    best_chol = l_mat;
                    best_log_det_l = log_det_l;
                }
            }
        };

    // Evaluate initial isotropic fallback in case path converges in 0 steps.
    let eye = Mat::<f64>::identity(d, d);
    evaluate_candidate(&z, &g_neg, &eye, eval.as_mut());

    for iter in 0..config.max_iter {
        let g_inf = g_neg.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
        if g_inf <= config.grad_tol {
            break;
        }

        // Compute L-BFGS search direction p = -H_k g_k.
        let h_cur = build_lbfgs_inv_hessian(d, &s_hist, &y_hist);
        for (i, di) in dir.iter_mut().enumerate().take(d) {
            let mut acc = 0.0_f64;
            for (j, &gj) in g_neg.iter().enumerate().take(d) {
                acc += h_cur[(i, j)] * gj;
            }
            *di = -acc;
        }
        let mut dg: f64 = dir.iter().zip(g_neg.iter()).map(|(&a, &b)| a * b).sum();
        if dg >= 0.0 || !dg.is_finite() {
            for (di, &gi) in dir.iter_mut().zip(g_neg.iter()) {
                *di = -gi;
            }
            dg = -g_neg.iter().map(|&g| g * g).sum::<f64>();
        }

        // Armijo backtracking line search.
        let mut alpha = if iter == 0 {
            (1.0 / g_neg.iter().map(|&g| g * g).sum::<f64>().sqrt().max(1.0)).min(1.0)
        } else {
            1.0
        };
        let mut accepted = false;
        let mut f_next = f_val;
        for _ in 0..35 {
            for i in 0..d {
                z_next[i] = z[i] + alpha * dir[i];
            }
            if let Ok(lp_n) = eval.eval_logp_and_grad(&z_next, &mut g_next)
                && lp_n.is_finite()
                && g_next.iter().all(|g| g.is_finite())
            {
                let fn_cand = -lp_n;
                if fn_cand <= f_val + 1e-4 * alpha * dg {
                    f_next = fn_cand;
                    for g in &mut g_next {
                        *g = -*g;
                    }
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }

        let s_vec: Vec<f64> = z_next.iter().zip(z.iter()).map(|(&a, &b)| a - b).collect();
        let y_vec: Vec<f64> = g_next
            .iter()
            .zip(g_neg.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let sy: f64 = s_vec.iter().zip(y_vec.iter()).map(|(&a, &b)| a * b).sum();
        let sn = s_vec.iter().map(|&a| a * a).sum::<f64>().sqrt();
        let yn = y_vec.iter().map(|&a| a * a).sum::<f64>().sqrt();

        z.copy_from_slice(&z_next);
        g_neg.copy_from_slice(&g_next);
        f_val = f_next;

        if sy > 1e-12 * sn * yn && sn > 0.0 && yn > 0.0 {
            if s_hist.len() == config.history_size {
                s_hist.remove(0);
                y_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);

            let cov = build_lbfgs_inv_hessian(d, &s_hist, &y_hist);
            evaluate_candidate(&z, &g_neg, &cov, eval.as_mut());
        }
    }

    // Draw `draws_per_path` candidate points from this path's winning Gaussian.
    let mut candidates = Vec::with_capacity(config.draws_per_path);
    let mut eps = vec![0.0_f64; d];
    for _ in 0..config.draws_per_path {
        for e in &mut eps {
            *e = rng.standard_normal();
        }
        let mut cand = vec![0.0_f64; d];
        for i in 0..d {
            let mut delta = 0.0_f64;
            for (j, &ej) in eps.iter().enumerate().take(i + 1) {
                delta += best_chol[(i, j)] * ej;
            }
            cand[i] = best_mean[i] + delta;
        }
        let lp = eval.eval_logp(&cand).unwrap_or(f64::NEG_INFINITY);
        candidates.push((cand, lp));
    }

    Ok(WinningGaussian {
        mean: best_mean,
        chol_l: best_chol,
        log_det_l: best_log_det_l,
        elbo: best_elbo,
        candidates,
    })
}

/// Fit single- or multi-path Pathfinder (Zhang et al. 2022) to any differentiable [`LogDensity`].
///
/// # Errors
///
/// Returns validation errors for invalid configuration or if all paths fail to find finite candidates.
pub fn fit_pathfinder<D: LogDensity + ?Sized>(
    target: &D,
    config: &PathfinderConfig,
) -> SoResult<PathfinderResult> {
    let d = target.dim();
    if d == 0
        || config.n_paths == 0
        || config.max_iter == 0
        || config.history_size == 0
        || config.elbo_draws == 0
        || config.draws_per_path == 0
        || config.n_draws == 0
    {
        return Err(SoError::InvalidInput(
            "PathfinderConfig dimensions, paths, iterations, and draw counts must all be >= 1"
                .to_owned(),
        ));
    }
    validate_positive("grad_tol", config.grad_tol)?;
    if !config.init_radius.is_finite() || config.init_radius < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "PathfinderConfig::init_radius must be finite and non-negative, got {}",
            config.init_radius
        )));
    }
    if let Some(ref z0) = config.init {
        if z0.len() != d {
            return Err(SoError::DimensionMismatch {
                context: "PathfinderConfig::init".to_owned(),
                expected: d,
                actual: z0.len(),
            });
        }
        validate_finite_slice("init", z0)?;
    }

    let streams = SoRng::seed(config.seed).split_streams(config.n_paths);
    let paths: SoResult<Vec<WinningGaussian>> = streams
        .into_par_iter()
        .map(|mut rng| run_single_pathfinder_path(target, config, &mut rng))
        .collect();
    let paths = paths?;

    let path_elbos: Vec<f64> = paths.iter().map(|p| p.elbo).collect();
    let best_elbo = path_elbos.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    // Pool finite candidates and compute exact mixture importance ratios log p(z) - log q_mix(z).
    let ln_p = (paths.len() as f64).ln();
    let mut pool_z = Vec::with_capacity(paths.len() * config.draws_per_path);
    let mut pool_lp = Vec::with_capacity(paths.len() * config.draws_per_path);
    let mut log_ratios = Vec::with_capacity(paths.len() * config.draws_per_path);
    let mut comp_lqs = vec![0.0_f64; paths.len()];

    for path in &paths {
        for (cand, lp) in &path.candidates {
            if !lp.is_finite() {
                continue;
            }
            for (slot, comp) in comp_lqs.iter_mut().zip(paths.iter()) {
                *slot = mvn_chol_log_pdf(cand, &comp.mean, &comp.chol_l, comp.log_det_l);
            }
            let log_q_mix = logsumexp(&comp_lqs) - ln_p;
            let lr = *lp - log_q_mix;
            if lr.is_finite() {
                pool_z.push(cand.clone());
                pool_lp.push(*lp);
                log_ratios.push(lr);
            }
        }
    }

    if pool_z.len() < 5 {
        return Err(SoError::NumericalInstability(
            "fit_pathfinder: fewer than 5 finite importance candidates generated".to_owned(),
        ));
    }

    // Apply PSIS tail smoothing and systematic importance resampling.
    let (norm_log_w, pareto_k) = psis_smooth_log_weights(&log_ratios, 1.0)?;
    let weights: Vec<f64> = norm_log_w.iter().map(|&lw| lw.exp()).collect();

    let mut resamp_rng = SoRng::seed(config.seed).split_stream(u64::MAX - 7);
    let n_out = config.n_draws;
    let u0 = resamp_rng.next_f64();
    let mut resampled_z = Vec::with_capacity(n_out);
    let mut resampled_lp = Vec::with_capacity(n_out);

    let mut cdf = weights[0];
    let mut idx = 0usize;
    let inv_n = 1.0 / (n_out as f64);
    for i in 0..n_out {
        let thresh = ((i as f64) + u0) * inv_n;
        while thresh > cdf && idx + 1 < weights.len() {
            idx += 1;
            cdf += weights[idx];
        }
        resampled_z.push(pool_z[idx].clone());
        resampled_lp.push(pool_lp[idx]);
    }

    let nf = n_out as f64;
    let mut mean = vec![0.0_f64; d];
    for z in &resampled_z {
        for (m, &zi) in mean.iter_mut().zip(z.iter()) {
            *m += zi;
        }
    }
    for m in &mut mean {
        *m /= nf;
    }
    let mut std = vec![0.0_f64; d];
    if n_out > 1 {
        for z in &resampled_z {
            for ((s, &zi), &mi) in std.iter_mut().zip(z.iter()).zip(mean.iter()) {
                *s += (zi - mi) * (zi - mi);
            }
        }
        for s in &mut std {
            *s = (*s / (nf - 1.0)).max(0.0).sqrt();
        }
    }

    let draws = build_approx_inference_data(
        target,
        resampled_z,
        resampled_lp,
        config.compute_log_lik,
        Some(config.seed),
        "pathfinder",
    )?;

    Ok(PathfinderResult {
        mean,
        std,
        best_elbo,
        path_elbos,
        pareto_k,
        draws,
    })
}

// =============================================================================
// 3. Exact MAP + Laplace Approximation
// =============================================================================

/// Configuration for Laplace posterior approximation ([`fit_laplace`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LaplaceConfig {
    /// Maximum L-BFGS iterations for MAP estimation (default `500`).
    pub max_iter: usize,
    /// Gradient infinity-norm convergence tolerance (default `1e-9`).
    pub grad_tol: f64,
    /// Minimum eigenvalue floor for SPD precision stabilization if Hessian is indefinite (default `1e-6`).
    pub min_eig: f64,
    /// Number of posterior draws sampled from the Laplace Gaussian (default `1000`).
    pub n_draws: usize,
    /// Optional unconstrained starting point for MAP optimization.
    pub init: Option<Vec<f64>>,
    /// Automatically compute pointwise log-likelihoods if supported (default `false`).
    pub compute_log_lik: bool,
    /// Explicit deterministic PRNG seed.
    pub seed: u64,
}

impl Default for LaplaceConfig {
    fn default() -> Self {
        Self {
            max_iter: 500,
            grad_tol: 1e-9,
            min_eig: 1e-6,
            n_draws: 1000,
            init: None,
            compute_log_lik: false,
            seed: 42,
        }
    }
}

/// Exact MAP + Laplace Gaussian approximation returned by [`fit_laplace`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaplaceResult {
    /// Unconstrained MAP point $\hat{z} = \arg\max_z \ln p(z)$.
    pub mode_unconstrained: Vec<f64>,
    /// Constrained MAP point (plus deterministic transforms).
    pub mode_constrained: Vec<f64>,
    /// Posterior covariance $(-H)^{-1}$ flattened row-major (length $d^2$).
    pub cov_row_major: Vec<f64>,
    /// Unconstrained posterior standard deviations $\sqrt{\Sigma_{ii}}$.
    pub std_unconstrained: Vec<f64>,
    /// Unnormalized log-posterior evaluated at MAP $\ln p(\hat{z})$.
    pub logp_at_mode: f64,
    /// Laplace log marginal likelihood $\ln \hat{Z} = \ln p(\hat{z}) + \frac{d}{2}\ln(2\pi) - \frac{1}{2}\ln|-H(\hat{z})|$.
    pub log_marginal_likelihood: f64,
    /// Whether MAP L-BFGS optimization met `grad_tol`.
    pub converged: bool,
    /// Number of L-BFGS iterations performed.
    pub iterations: usize,
    /// Constrained posterior draws sampled from $\mathcal{N}(\hat{z}, (-H)^{-1})$.
    pub draws: InferenceData,
}

struct NegLogDensityObj<'a, D: LogDensity + ?Sized> {
    target: &'a D,
}

impl<D: LogDensity + ?Sized> ScalarObjective for NegLogDensityObj<'_, D> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        Ok(-self.target.logp(x)?)
    }
}

impl<D: LogDensity + ?Sized> DiffObjective for NegLogDensityObj<'_, D> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let lp = self.target.logp_and_grad(x, grad)?;
        for g in grad.iter_mut() {
            *g = -*g;
        }
        Ok(-lp)
    }
}

/// Fit an exact MAP + Laplace approximation to any differentiable [`LogDensity`]
/// (using exact Forward-over-Reverse Hessian evaluation on [`crate::CompiledBayesModel`]).
///
/// # Errors
///
/// Returns validation errors for invalid `config`, MAP optimization failure, or
/// non-invertible precision matrices.
pub fn fit_laplace<D: LogDensity + ?Sized>(
    target: &D,
    config: &LaplaceConfig,
) -> SoResult<LaplaceResult> {
    let d = target.dim();
    if d == 0 || config.max_iter == 0 || config.n_draws == 0 {
        return Err(SoError::InvalidInput(
            "LaplaceConfig requires dim >= 1, max_iter >= 1, n_draws >= 1".to_owned(),
        ));
    }
    validate_positive("grad_tol", config.grad_tol)?;
    validate_positive("min_eig", config.min_eig)?;
    let z0 = match &config.init {
        Some(v) => {
            if v.len() != d {
                return Err(SoError::DimensionMismatch {
                    context: "LaplaceConfig::init".to_owned(),
                    expected: d,
                    actual: v.len(),
                });
            }
            validate_finite_slice("init", v)?;
            v.clone()
        }
        None => vec![0.0_f64; d],
    };

    let obj = NegLogDensityObj { target };
    let lbfgs_cfg = LbfgsConfig {
        optim: OptimConfig {
            max_iter: config.max_iter,
            grad_tol: config.grad_tol,
            f_tol: 1e-14,
            x_tol: 1e-14,
        },
        ..LbfgsConfig::default()
    };
    let opt = minimize_lbfgs(&obj, &z0, &lbfgs_cfg)?;
    let z_hat = opt.x;
    let logp_at_mode = -opt.value;
    let mode_constrained = target.constrain(&z_hat)?;

    // Exact Hessian H = nabla^2 logp(z_hat), precision P = -H.
    let h = target.hessian(&z_hat)?;
    let mut prec = Mat::<f64>::zeros(d, d);
    for i in 0..d {
        for j in 0..d {
            prec[(i, j)] = -0.5 * (h[(i, j)] + h[(j, i)]);
        }
    }

    let prec_chol = match CholeskySolver::factor(prec.as_ref()) {
        Ok(ch) => ch,
        Err(_) => {
            let evd = SymEigSolver::factor(prec.as_ref())?;
            let stabilized = evd.nearest_psd(config.min_eig);
            CholeskySolver::factor(stabilized.as_ref())?
        }
    };

    let log_det_prec = prec_chol.log_det();
    let cov = prec_chol.inverse();
    let cov_chol = CholeskySolver::factor(cov.as_ref())?;
    let l_cov = cov_chol.lower_factor();

    let log_marginal_likelihood =
        logp_at_mode + 0.5 * (d as f64) * (2.0 * PI).ln() - 0.5 * log_det_prec;

    let mut cov_row_major = Vec::with_capacity(d * d);
    let mut std_unconstrained = Vec::with_capacity(d);
    for i in 0..d {
        std_unconstrained.push(cov[(i, i)].max(0.0).sqrt());
        for j in 0..d {
            cov_row_major.push(cov[(i, j)]);
        }
    }

    let mut eval = target.make_evaluator();
    let mut rng = SoRng::seed(config.seed);
    let mut eps = vec![0.0_f64; d];
    let mut unc_draws = Vec::with_capacity(config.n_draws);
    let mut lps = Vec::with_capacity(config.n_draws);
    for _ in 0..config.n_draws {
        for e in &mut eps {
            *e = rng.standard_normal();
        }
        let mut z = vec![0.0_f64; d];
        for i in 0..d {
            let mut delta = 0.0_f64;
            for (j, &ej) in eps.iter().enumerate().take(i + 1) {
                delta += l_cov[(i, j)] * ej;
            }
            z[i] = z_hat[i] + delta;
        }
        let lp = eval.eval_logp(&z).unwrap_or(f64::NEG_INFINITY);
        unc_draws.push(z);
        lps.push(lp);
    }

    let draws = build_approx_inference_data(
        target,
        unc_draws,
        lps,
        config.compute_log_lik,
        Some(config.seed),
        "laplace",
    )?;

    Ok(LaplaceResult {
        mode_unconstrained: z_hat,
        mode_constrained,
        cov_row_major,
        std_unconstrained,
        logp_at_mode,
        log_marginal_likelihood,
        converged: opt.converged,
        iterations: opt.iterations,
        draws,
    })
}
