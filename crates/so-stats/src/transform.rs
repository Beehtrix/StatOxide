//! Power transformations for variance stabilization and normality: Box–Cox (1964)
//! and Yeo–Johnson (2000) profile log-likelihoods and MLE transformers.
//!
//! Matches `scipy.stats.{boxcox, boxcox_llf, yeojohnson, yeojohnson_llf}` with
//! shift-invariant, overflow-safe log-variance evaluation and Brent 1D optimization.

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult};
use so_optim::{brent_min_try, brent_root_try};
use so_special::{NeumaierSum, norm_isf};

use crate::descriptive::{
    mean_and_sse, validate_alpha, validate_finite_scalar, validate_min_len_finite,
};

/// Result of a Box–Cox or Yeo–Johnson power transformation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoxCoxResult {
    /// Power-transformed observations.
    pub transformed: Vec<f64>,
    /// Power exponent $\lambda$ (user-supplied or MLE).
    pub lambda: f64,
    /// Profile log-likelihood evaluated at `lambda`.
    pub max_log_likelihood: f64,
    /// Optional $(1 - \alpha)$ profile-likelihood confidence interval for $\lambda$.
    pub conf_int: Option<ConfInt>,
}

/// Shift-invariant, cancellation-free log population variance of
/// $y_i = \operatorname{expm1}(\lambda \cdot u_i) / \lambda$ for transformed log-data `u`.
///
/// Uses $\ln \operatorname{Var}(e^{\lambda u} / \lambda) = 2 m + \ln \operatorname{Var}(\operatorname{expm1}(\lambda u - m)) - 2 \ln |\lambda|$
/// where $m = \max_i (\lambda u_i)$, preventing overflow for large $|\lambda|$ and
/// catastrophic cancellation as $\lambda \to 0$.
fn log_var_power_from_logs(u: &[f64], lambda: f64) -> SoResult<f64> {
    let n = u.len() as f64;
    if lambda.abs() < 1e-12 {
        let (_, sse) = mean_and_sse(u);
        let var = sse / n;
        if var <= 0.0 || !var.is_finite() {
            return Err(SoError::InvalidInput(
                "power transformation log-likelihood is undefined for constant data".to_owned(),
            ));
        }
        return Ok(var.ln());
    }

    let mut max_z = f64::NEG_INFINITY;
    for &ui in u {
        let z = lambda * ui;
        if z > max_z {
            max_z = z;
        }
    }
    if !max_z.is_finite() {
        return Ok(f64::INFINITY);
    }

    let shifted: Vec<f64> = u.iter().map(|&ui| (lambda * ui - max_z).exp_m1()).collect();
    if shifted.iter().any(|v| !v.is_finite()) {
        return Ok(f64::INFINITY);
    }
    let (_, sse) = mean_and_sse(&shifted);
    let var = sse / n;
    if var <= 0.0 {
        return Err(SoError::InvalidInput(
            "power transformation log-likelihood is undefined for constant data".to_owned(),
        ));
    }
    Ok(2.0 * max_z + var.ln() - 2.0 * lambda.abs().ln())
}

/// Apply the Box–Cox transform to a single positive observation $x > 0$.
#[inline]
fn boxcox_point(x: f64, lambda: f64) -> f64 {
    let lx = x.ln();
    if lambda.abs() < 1e-12 {
        lx
    } else {
        (lambda * lx).exp_m1() / lambda
    }
}

/// Apply the Yeo–Johnson transform to a single finite observation $x \in \mathbb{R}$.
#[inline]
fn yeojohnson_point(x: f64, lambda: f64) -> f64 {
    if x >= 0.0 {
        let lx = x.ln_1p();
        if lambda.abs() < 1e-12 {
            lx
        } else {
            (lambda * lx).exp_m1() / lambda
        }
    } else {
        let lmx = (-x).ln_1p();
        let two_minus = 2.0 - lambda;
        if two_minus.abs() < 1e-12 {
            -lmx
        } else {
            -((two_minus * lmx).exp_m1() / two_minus)
        }
    }
}

/// Maximize a unimodal profile log-likelihood `llf_fn(lambda)` over $\mathbb{R}$ via
/// adaptive bracket expansion followed by Brent parabolic/golden-section optimization.
fn maximize_profile_llf<F>(llf_fn: F) -> SoResult<(f64, f64)>
where
    F: Fn(f64) -> SoResult<f64>,
{
    // Evaluate on a dense initial grid over [-5, 5] to locate the peak cleanly even for skewed data.
    let mut best_lam = 0.0_f64;
    let mut best_llf = llf_fn(0.0)?;
    let lo = -5.0_f64;
    let hi = 5.0_f64;

    let grid_n = 40usize;
    let mut best_idx = grid_n / 2;
    let mut grid_lams = Vec::with_capacity(grid_n + 1);
    for i in 0..=grid_n {
        let lam = lo + (hi - lo) * (i as f64) / (grid_n as f64);
        grid_lams.push(lam);
        if let Ok(val) = llf_fn(lam)
            && val.is_finite()
            && val > best_llf
        {
            best_llf = val;
            best_lam = lam;
            best_idx = i;
        }
    }

    // Expand outward if the peak lies at either grid boundary (up to [-50, 50]).
    let (mut bracket_lo, mut bracket_hi) = if best_idx == 0 {
        let mut step = 5.0_f64;
        let mut cur_lam = best_lam;
        let mut cur_llf = best_llf;
        let mut right = grid_lams[1];
        let mut left = cur_lam - step;
        for _ in 0..8 {
            if left < -50.0 {
                left = -50.0;
                break;
            }
            if let Ok(val) = llf_fn(left)
                && val.is_finite()
                && val > cur_llf
            {
                right = cur_lam;
                cur_lam = left;
                cur_llf = val;
                step *= 2.0;
                left = (cur_lam - step).max(-50.0);
            } else {
                break;
            }
        }
        (left, right)
    } else if best_idx == grid_n {
        let mut step = 5.0_f64;
        let mut cur_lam = best_lam;
        let mut cur_llf = best_llf;
        let mut left = grid_lams[grid_n - 1];
        let mut right = cur_lam + step;
        for _ in 0..8 {
            if right > 50.0 {
                right = 50.0;
                break;
            }
            if let Ok(val) = llf_fn(right)
                && val.is_finite()
                && val > cur_llf
            {
                left = cur_lam;
                cur_lam = right;
                cur_llf = val;
                step *= 2.0;
                right = (cur_lam + step).min(50.0);
            } else {
                break;
            }
        }
        (left, right)
    } else {
        (grid_lams[best_idx - 1], grid_lams[best_idx + 1])
    };

    if bracket_lo >= bracket_hi {
        bracket_lo = best_lam - 1.0;
        bracket_hi = best_lam + 1.0;
    }

    let (opt_lam, neg_llf) = brent_min_try(
        |lam| {
            let v = llf_fn(lam)?;
            if v.is_finite() { Ok(-v) } else { Ok(1e300) }
        },
        bracket_lo,
        bracket_hi,
        1e-11,
        200,
    )?;

    let opt_llf = -neg_llf;
    if opt_llf >= best_llf {
        Ok((opt_lam, opt_llf))
    } else {
        Ok((best_lam, best_llf))
    }
}

/// Profile-likelihood $(1 - \alpha)$ confidence interval for $\lambda$ solving
/// $\ell(\lambda) = \ell(\hat{\lambda}) - \frac{1}{2} \chi^2_{1, 1 - \alpha}$.
fn profile_llf_conf_int<F>(
    llf_fn: F,
    lambda_hat: f64,
    max_llf: f64,
    alpha: f64,
) -> SoResult<ConfInt>
where
    F: Fn(f64) -> SoResult<f64>,
{
    let z = norm_isf(0.5 * alpha);
    let target = max_llf - 0.5 * z * z;

    // Bracket left endpoint.
    let mut step = 0.25_f64;
    let mut left_lo = lambda_hat - step;
    for _ in 0..24 {
        let v = llf_fn(left_lo).unwrap_or(f64::NEG_INFINITY);
        if v <= target {
            break;
        }
        step *= 2.0;
        left_lo = lambda_hat - step;
    }
    let ci_low = brent_root_try(
        |lam| {
            let v = llf_fn(lam).unwrap_or(f64::NEG_INFINITY);
            Ok(if v.is_finite() { v - target } else { -1e100 })
        },
        left_lo,
        lambda_hat,
        1e-10,
        120,
    )?;

    // Bracket right endpoint.
    let mut step = 0.25_f64;
    let mut right_hi = lambda_hat + step;
    for _ in 0..24 {
        let v = llf_fn(right_hi).unwrap_or(f64::NEG_INFINITY);
        if v <= target {
            break;
        }
        step *= 2.0;
        right_hi = lambda_hat + step;
    }
    let ci_high = brent_root_try(
        |lam| {
            let v = llf_fn(lam).unwrap_or(f64::NEG_INFINITY);
            Ok(if v.is_finite() { v - target } else { -1e100 })
        },
        lambda_hat,
        right_hi,
        1e-10,
        120,
    )?;

    ConfInt::new(ci_low, ci_high, 1.0 - alpha)
}

/// Evaluate the Box–Cox profile log-likelihood (matching `scipy.stats.boxcox_llf`):
///
/// $$\ell(\lambda) = (\lambda - 1) \sum_{i=1}^n \ln x_i - \frac{n}{2} \ln \widehat{\sigma}^2(y(\lambda))$$
///
/// where $\widehat{\sigma}^2(y)$ is the MLE population variance (`ddof = 0`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.len() < 2`,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if any
/// observation is $\le 0$ or the sample is constant.
pub fn boxcox_llf(x: &[f64], lambda: f64) -> SoResult<f64> {
    validate_min_len_finite("boxcox_llf", "x", x, 2)?;
    validate_finite_scalar("lambda", lambda)?;

    let mut logdata = Vec::with_capacity(x.len());
    let mut sum_log = NeumaierSum::new();
    for (idx, &xi) in x.iter().enumerate() {
        if xi <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "boxcox_llf requires strictly positive data; x[{idx}] = {xi}"
            )));
        }
        let lx = xi.ln();
        logdata.push(lx);
        sum_log.add(lx);
    }

    let log_var = log_var_power_from_logs(&logdata, lambda)?;
    if !log_var.is_finite() {
        return Ok(f64::NEG_INFINITY);
    }
    let n = x.len() as f64;
    Ok((lambda - 1.0) * sum_log.sum() - 0.5 * n * log_var)
}

/// Apply the Box–Cox power transformation (matching `scipy.stats.boxcox`).
///
/// When `lambda` is `None`, maximizes [`boxcox_llf`] via Brent's method to obtain the
/// profile-likelihood MLE $\hat{\lambda}$, and optionally computes a $(1 - \alpha)$
/// profile-likelihood confidence interval when `alpha` is `Some`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.len() < 2`,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if any
/// $x_i \le 0$, `alpha` is outside `(0, 1)`, or the sample is constant.
pub fn boxcox_transform(
    x: &[f64],
    lambda: Option<f64>,
    alpha: Option<f64>,
) -> SoResult<BoxCoxResult> {
    validate_min_len_finite("boxcox_transform", "x", x, 2)?;
    if let Some(a) = alpha {
        validate_alpha("alpha", a)?;
    }

    let mut logdata = Vec::with_capacity(x.len());
    let mut sum_log = NeumaierSum::new();
    for (idx, &xi) in x.iter().enumerate() {
        if xi <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "boxcox_transform requires strictly positive data; x[{idx}] = {xi}"
            )));
        }
        let lx = xi.ln();
        logdata.push(lx);
        sum_log.add(lx);
    }
    let n = x.len() as f64;
    let sum_l = sum_log.sum();
    let llf_eval = |lam: f64| -> SoResult<f64> {
        let log_var = log_var_power_from_logs(&logdata, lam)?;
        if !log_var.is_finite() {
            return Ok(f64::NEG_INFINITY);
        }
        Ok((lam - 1.0) * sum_l - 0.5 * n * log_var)
    };

    let (opt_lam, max_llf, conf_int) = match lambda {
        Some(lam) => {
            validate_finite_scalar("lambda", lam)?;
            let llf = llf_eval(lam)?;
            (lam, llf, None)
        }
        None => {
            let (lam_hat, llf_hat) = maximize_profile_llf(llf_eval)?;
            let ci = match alpha {
                Some(a) => Some(profile_llf_conf_int(llf_eval, lam_hat, llf_hat, a)?),
                None => None,
            };
            (lam_hat, llf_hat, ci)
        }
    };

    let transformed: Vec<f64> = x.iter().map(|&xi| boxcox_point(xi, opt_lam)).collect();
    Ok(BoxCoxResult {
        transformed,
        lambda: opt_lam,
        max_log_likelihood: max_llf,
        conf_int,
    })
}

/// Internal Yeo–Johnson profile log-likelihood given precomputed sign classification and Jacobian sum.
fn yeojohnson_llf_precomputed(
    x: &[f64],
    all_non_neg: bool,
    all_neg: bool,
    log1p_abs: &[f64],
    jac_sum: f64,
    lambda: f64,
) -> SoResult<f64> {
    let n = x.len() as f64;
    let log_var = if all_non_neg {
        log_var_power_from_logs(log1p_abs, lambda)?
    } else if all_neg {
        log_var_power_from_logs(log1p_abs, 2.0 - lambda)?
    } else {
        let y: Vec<f64> = x.iter().map(|&xi| yeojohnson_point(xi, lambda)).collect();
        if y.iter().any(|v| !v.is_finite()) {
            return Ok(f64::NEG_INFINITY);
        }
        let (_, sse) = mean_and_sse(&y);
        let var = sse / n;
        if var <= 0.0 || !var.is_finite() {
            return Err(SoError::InvalidInput(
                "yeojohnson_llf is undefined for constant data".to_owned(),
            ));
        }
        var.ln()
    };

    if !log_var.is_finite() {
        return Ok(f64::NEG_INFINITY);
    }
    Ok((lambda - 1.0) * jac_sum - 0.5 * n * log_var)
}

/// Evaluate the Yeo–Johnson (2000) profile log-likelihood on arbitrary real-valued data
/// (matching `scipy.stats.yeojohnson_llf`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.len() < 2`,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if the
/// sample is constant.
pub fn yeojohnson_llf(x: &[f64], lambda: f64) -> SoResult<f64> {
    validate_min_len_finite("yeojohnson_llf", "x", x, 2)?;
    validate_finite_scalar("lambda", lambda)?;

    let mut all_non_neg = true;
    let mut all_neg = true;
    let mut log1p_abs = Vec::with_capacity(x.len());
    let mut jac_acc = NeumaierSum::new();
    for &xi in x {
        if xi >= 0.0 {
            all_neg = false;
            let l = xi.ln_1p();
            log1p_abs.push(l);
            jac_acc.add(l);
        } else {
            all_non_neg = false;
            let l = (-xi).ln_1p();
            log1p_abs.push(l);
            jac_acc.add(-l);
        }
    }

    yeojohnson_llf_precomputed(x, all_non_neg, all_neg, &log1p_abs, jac_acc.sum(), lambda)
}

/// Apply the Yeo–Johnson (2000) power transformation on arbitrary real-valued data
/// (matching `scipy.stats.yeojohnson`).
///
/// When `lambda` is `None`, maximizes [`yeojohnson_llf`] via Brent's method to obtain the
/// profile-likelihood MLE $\hat{\lambda}$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.len() < 2`,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if the
/// sample is constant.
pub fn yeojohnson_transform(x: &[f64], lambda: Option<f64>) -> SoResult<BoxCoxResult> {
    validate_min_len_finite("yeojohnson_transform", "x", x, 2)?;

    let mut all_non_neg = true;
    let mut all_neg = true;
    let mut log1p_abs = Vec::with_capacity(x.len());
    let mut jac_acc = NeumaierSum::new();
    for &xi in x {
        if xi >= 0.0 {
            all_neg = false;
            let l = xi.ln_1p();
            log1p_abs.push(l);
            jac_acc.add(l);
        } else {
            all_non_neg = false;
            let l = (-xi).ln_1p();
            log1p_abs.push(l);
            jac_acc.add(-l);
        }
    }
    let jac_sum = jac_acc.sum();
    let llf_eval = |lam: f64| -> SoResult<f64> {
        yeojohnson_llf_precomputed(x, all_non_neg, all_neg, &log1p_abs, jac_sum, lam)
    };

    let (opt_lam, max_llf) = match lambda {
        Some(lam) => {
            validate_finite_scalar("lambda", lam)?;
            let llf = llf_eval(lam)?;
            (lam, llf)
        }
        None => maximize_profile_llf(llf_eval)?,
    };

    let transformed: Vec<f64> = x.iter().map(|&xi| yeojohnson_point(xi, opt_lam)).collect();
    Ok(BoxCoxResult {
        transformed,
        lambda: opt_lam,
        max_log_likelihood: max_llf,
        conf_int: None,
    })
}
