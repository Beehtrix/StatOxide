//! Fixed-effect and random-effects inverse-variance meta-analysis:
//! Inverse-Variance Fixed Effect, DerSimonian–Laird (1986), Paule–Mandel (1982),
//! and Restricted Maximum Likelihood (REML, Viechtbauer 2005).
//!
//! Matches `statsmodels.stats.meta_analysis.combine_effects` and R `metafor::rma`.

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult};
use so_dist::{ChiSquared, ContinuousDist};
use so_optim::{brent_min, brent_root};
use so_special::{NeumaierSum, norm_ppf, norm_sf};

use crate::descriptive::{validate_alpha, validate_same_len_finite};

/// Between-study heterogeneity ($\tau^2$) estimator for [`meta_analysis`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetaMethod {
    /// Fixed-effect (common-effect) inverse-variance model ($\tau^2 = 0$).
    Fixed,
    /// DerSimonian & Laird (1986) non-iterative method-of-moments estimator.
    #[default]
    DerSimonianLaird,
    /// Paule & Mandel (1982) exact iterative generalized $Q$ estimating equation.
    PauleMandel,
    /// Restricted Maximum Likelihood (REML) estimator (Viechtbauer 2005).
    Reml,
}

/// Complete fixed- or random-effects meta-analysis summary returned by [`meta_analysis`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetaAnalysisResult {
    /// Pooled inverse-variance weighted effect estimate $\hat{\mu}$.
    pub effect: f64,
    /// Standard error of the pooled effect estimate.
    pub std_error: f64,
    /// Wald $z$-statistic $\hat{\mu} / \mathrm{SE}$ testing $H_0: \mu = 0$.
    pub z_stat: f64,
    /// Two-sided $p$-value testing $H_0: \mu = 0$.
    pub p_value: f64,
    /// Two-sided $(1 - \alpha)$ Wald confidence interval for the pooled effect.
    pub conf_int: ConfInt,
    /// Estimated between-study heterogeneity variance $\hat{\tau}^2 \ge 0$ (`0.0` for `Fixed`).
    pub tau2: f64,
    /// Cochran's homogeneity test statistic $Q$.
    pub q_stat: f64,
    /// Degrees of freedom $k - 1$ for Cochran's $Q$.
    pub q_df: f64,
    /// Upper-tail $\chi^2_{k-1}$ $p$-value for Cochran's $Q$ homogeneity test.
    pub q_p_value: f64,
    /// Higgins & Thompson heterogeneity share $I^2 = \max(0, (Q - (k - 1)) / Q) \in [0, 1]$.
    pub i2: f64,
    /// Heterogeneity ratio $H^2 = \max(1, Q / (k - 1))$.
    pub h2: f64,
    /// Relative study weights summing to `1.0`.
    pub weights: Vec<f64>,
    /// Estimator used for $\tau^2$.
    pub method: MetaMethod,
}

/// Evaluate generalized heterogeneity statistic $Q(\tau^2) = \sum w_i (y_i - \hat{\mu}(\tau^2))^2$
/// where $w_i = 1 / (v_i + \tau^2)$.
fn generalized_q(effects: &[f64], variances: &[f64], tau2: f64) -> (f64, f64, f64) {
    let mut w_sum = NeumaierSum::new();
    let mut wy_sum = NeumaierSum::new();
    for (&y, &v) in effects.iter().zip(variances.iter()) {
        let w = 1.0 / (v + tau2);
        w_sum.add(w);
        wy_sum.add(w * y);
    }
    let wt = w_sum.sum();
    let mu = wy_sum.sum() / wt;
    let mut q_acc = NeumaierSum::new();
    for (&y, &v) in effects.iter().zip(variances.iter()) {
        let w = 1.0 / (v + tau2);
        let d = y - mu;
        q_acc.add(w * d * d);
    }
    (q_acc.sum(), mu, wt)
}

/// Exact Paule–Mandel (1982) estimator solving $Q(\tau^2) = k - 1$ for $\tau^2 \ge 0$.
fn estimate_tau2_paule_mandel(
    effects: &[f64],
    variances: &[f64],
    q0: f64,
    df: f64,
) -> SoResult<f64> {
    if q0 <= df {
        return Ok(0.0);
    }
    let mut hi = variances.iter().copied().fold(0.0_f64, f64::max).max(1.0);
    for _ in 0..60 {
        let (q_hi, _, _) = generalized_q(effects, variances, hi);
        if q_hi <= df {
            break;
        }
        hi *= 4.0;
    }
    let root = brent_root(
        |tau2| generalized_q(effects, variances, tau2).0 - df,
        0.0,
        hi,
        1e-12,
        150,
    )?;
    Ok(root.max(0.0))
}

/// Negative REML profile log-likelihood (up to additive constant) for $\tau^2 \ge 0$:
/// $-2 \ell_{\mathrm{REML}}(\tau^2) = \sum \ln(v_i + \tau^2) + \ln\sum w_i + \sum w_i (y_i - \hat{\mu})^2$.
fn neg_reml_2ll(effects: &[f64], variances: &[f64], tau2: f64) -> f64 {
    let (q_val, _, w_sum) = generalized_q(effects, variances, tau2);
    let mut log_v_sum = NeumaierSum::new();
    for &v in variances {
        log_v_sum.add((v + tau2).ln());
    }
    log_v_sum.sum() + w_sum.ln() + q_val
}

/// Exact REML estimator via score check at boundary $\tau^2 = 0$ and bracketed Brent minimization
/// (with log-scale upper search for arbitrarily large heterogeneity).
fn estimate_tau2_reml(effects: &[f64], variances: &[f64], tau2_dl: f64) -> SoResult<f64> {
    let f0 = neg_reml_2ll(effects, variances, 0.0);

    // Build a wide adaptive upper bound covering small and large between-study variances.
    let v_max = variances.iter().copied().fold(0.0_f64, f64::max);
    let y_min = effects.iter().copied().fold(f64::INFINITY, f64::min);
    let y_max = effects.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let y_span2 = (y_max - y_min).powi(2);
    let scale = tau2_dl.max(v_max).max(y_span2).max(1.0);

    // Search a multi-scale grid over [0, 100 * scale] (logarithmically spaced) to bracket the minimum.
    let mut grid = Vec::with_capacity(48);
    grid.push(0.0_f64);
    let min_pos = (scale * 1e-8).max(1e-12);
    let max_pos = scale * 100.0;
    let steps = 45usize;
    let ratio = (max_pos / min_pos).powf(1.0 / (steps as f64));
    let mut cur = min_pos;
    for _ in 0..=steps {
        grid.push(cur);
        cur *= ratio;
    }

    let mut best_idx = 0usize;
    let mut best_val = f0;
    for (idx, &t2) in grid.iter().enumerate().skip(1) {
        let val = neg_reml_2ll(effects, variances, t2);
        if val < best_val {
            best_val = val;
            best_idx = idx;
        }
    }

    let (lo, hi) = if best_idx == 0 {
        // Check very close to 0 as well before accepting boundary optimum 0.0.
        (0.0, grid[1])
    } else if best_idx + 1 == grid.len() {
        (grid[best_idx - 1], grid[best_idx] * 10.0)
    } else {
        (grid[best_idx - 1], grid[best_idx + 1])
    };

    let (opt_t2, opt_val) = brent_min(
        |tau2| neg_reml_2ll(effects, variances, tau2),
        lo,
        hi,
        1e-12,
        200,
    )?;

    if f0 <= opt_val {
        Ok(0.0)
    } else {
        Ok(opt_t2.max(0.0))
    }
}

/// Combine independent study effect estimates and sampling variances via fixed-effect or
/// random-effects inverse-variance meta-analysis (matching
/// `statsmodels.stats.meta_analysis.combine_effects` and R `metafor::rma`).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `effects.len() != variances.len()`,
/// [`SoError::InsufficientObservations`] if fewer than 2 studies are provided,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if any
/// variance is $\le 0$ or `alpha` is outside `(0, 1)`.
pub fn meta_analysis(
    effects: &[f64],
    variances: &[f64],
    method: MetaMethod,
    alpha: f64,
) -> SoResult<MetaAnalysisResult> {
    validate_same_len_finite(
        "meta_analysis",
        "effects",
        effects,
        "variances",
        variances,
        2,
    )?;
    validate_alpha("alpha", alpha)?;

    for (idx, &v) in variances.iter().enumerate() {
        if v <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "meta_analysis: variances[{idx}] must be strictly positive, got {v}"
            )));
        }
    }

    let k = effects.len();
    let df = (k - 1) as f64;
    let (q_stat, _, w_fe_sum) = generalized_q(effects, variances, 0.0);

    let mut w_fe_sq = NeumaierSum::new();
    for &v in variances {
        let w = 1.0 / v;
        w_fe_sq.add(w * w);
    }
    let c_dl = w_fe_sum - w_fe_sq.sum() / w_fe_sum;
    let tau2_dl = if c_dl > 0.0 {
        ((q_stat - df) / c_dl).max(0.0)
    } else {
        0.0
    };

    let tau2 = match method {
        MetaMethod::Fixed => 0.0,
        MetaMethod::DerSimonianLaird => tau2_dl,
        MetaMethod::PauleMandel => estimate_tau2_paule_mandel(effects, variances, q_stat, df)?,
        MetaMethod::Reml => estimate_tau2_reml(effects, variances, tau2_dl)?,
    };

    let (_, effect, w_sum) = generalized_q(effects, variances, tau2);
    let weights: Vec<f64> = variances
        .iter()
        .map(|&v| (1.0 / (v + tau2)) / w_sum)
        .collect();
    let std_error = (1.0 / w_sum).sqrt();
    let z_stat = effect / std_error;
    let p_value = (2.0 * norm_sf(z_stat.abs())).clamp(0.0, 1.0);
    let z_crit = norm_ppf(1.0 - 0.5 * alpha);
    let conf_int = ConfInt::new(
        effect - z_crit * std_error,
        effect + z_crit * std_error,
        1.0 - alpha,
    )?;

    let q_p_value = ChiSquared::new(df)?.sf(q_stat).clamp(0.0, 1.0);
    let i2 = if q_stat > df && q_stat > 0.0 {
        ((q_stat - df) / q_stat).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let h2 = (q_stat / df).max(1.0);

    Ok(MetaAnalysisResult {
        effect,
        std_error,
        z_stat,
        p_value,
        conf_int,
        tau2,
        q_stat,
        q_df: df,
        q_p_value,
        i2,
        h2,
        weights,
        method,
    })
}
