//! High-level ergonomic Bayesian modeling presets built directly on [`ModelBuilder`],
//! fused `so-autodiff` likelihoods, dynamic multinomial NUTS, and `ArviZ`-grade
//! PSIS-LOO / WAIC diagnostics:
//!
//! - [`bayesian_linear_regression`]: Bayesian linear-Gaussian regression using fused
//!   `linear_normal_logpdf_sum`.
//! - [`bayesian_logistic_regression`]: Bayesian logistic regression using fused
//!   `linear_bernoulli_logit_logpmf_sum`.
//! - [`hierarchical_normal_model`] & [`fit_hierarchical_normal`]: Canonical
//!   hierarchical Normal-Normal shrinkage model (Eight Schools) supporting both
//!   centered and non-centered parameterizations.

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice, validate_non_empty, validate_positive};
use so_linalg::{MatRef, validate_finite_mat};

use crate::diagnostics::{PosteriorSummary, PsisLooResult, WaicResult, psis_loo, summarize, waic};
use crate::mcmc::{InferenceData, NutsConfig, sample_nuts};
use crate::model::{CompiledBayesModel, ModelBuilder};

// =============================================================================
// 1. Bayesian Linear & Logistic Regression
// =============================================================================

/// Scale prior family for the residual standard deviation $\sigma > 0$ in
/// [`bayesian_linear_regression`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SigmaPrior {
    /// $\sigma \sim \operatorname{HalfNormal}(s)$.
    HalfNormal(f64),
    /// $\sigma \sim \operatorname{HalfCauchy}(s)$.
    HalfCauchy(f64),
}

/// Configuration for [`bayesian_linear_regression`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BayesLinearConfig {
    /// Whether to include an intercept parameter `"intercept"` (default `true`).
    pub fit_intercept: bool,
    /// Prior standard deviation for regression slopes $\beta_j \sim \mathcal{N}(0, s_\beta^2)$ (default `5.0`).
    pub beta_prior_sd: f64,
    /// Prior standard deviation for the intercept $\alpha \sim \mathcal{N}(0, s_\alpha^2)$ (default `10.0`).
    pub intercept_prior_sd: f64,
    /// Prior for residual standard deviation $\sigma > 0$ (default `HalfNormal(5.0)`).
    pub sigma_prior: SigmaPrior,
    /// Credible interval probability level for summary HDI/ETI (default `0.94`).
    pub hdi_prob: f64,
    /// NUTS sampler configuration.
    pub nuts: NutsConfig,
}

impl Default for BayesLinearConfig {
    fn default() -> Self {
        Self {
            fit_intercept: true,
            beta_prior_sd: 5.0,
            intercept_prior_sd: 10.0,
            sigma_prior: SigmaPrior::HalfNormal(5.0),
            hdi_prob: 0.94,
            nuts: NutsConfig::default(),
        }
    }
}

/// Configuration for [`bayesian_logistic_regression`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BayesLogisticConfig {
    /// Whether to include an intercept parameter `"intercept"` (default `true`).
    pub fit_intercept: bool,
    /// Prior standard deviation for slopes $\beta_j \sim \mathcal{N}(0, s_\beta^2)$ (default `2.5`).
    pub beta_prior_sd: f64,
    /// Prior standard deviation for the intercept $\alpha \sim \mathcal{N}(0, s_\alpha^2)$ (default `5.0`).
    pub intercept_prior_sd: f64,
    /// Credible interval probability level for summary HDI/ETI (default `0.94`).
    pub hdi_prob: f64,
    /// NUTS sampler configuration.
    pub nuts: NutsConfig,
}

impl Default for BayesLogisticConfig {
    fn default() -> Self {
        Self {
            fit_intercept: true,
            beta_prior_sd: 2.5,
            intercept_prior_sd: 5.0,
            hdi_prob: 0.94,
            nuts: NutsConfig::default(),
        }
    }
}

/// Complete posterior fit returned by [`bayesian_linear_regression`],
/// [`bayesian_logistic_regression`], and [`fit_hierarchical_normal`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BayesRegressionResult {
    /// Full posterior draws, sample stats, and pointwise log-likelihoods.
    pub inference_data: InferenceData,
    /// `ArviZ`-grade posterior summary table (mean, sd, HDI/ETI, MCSE, Bulk/Tail ESS, $\hat{R}$, BFMI).
    pub summary: PosteriorSummary,
    /// Pareto-Smoothed Importance Sampling Leave-One-Out CV diagnostics.
    pub loo: PsisLooResult,
    /// Widely Applicable Information Criterion (WAIC).
    pub waic: WaicResult,
}

/// Fit Bayesian linear-Gaussian regression $y \sim \mathcal{N}(\alpha + X\beta, \sigma^2 I)$
/// using fused `linear_normal_logpdf_sum` and dynamic multinomial NUTS.
///
/// # Errors
///
/// Returns validation errors for dimension mismatch, non-finite inputs, or invalid priors/config.
pub fn bayesian_linear_regression(
    x: MatRef<'_, f64>,
    y: &[f64],
    config: &BayesLinearConfig,
) -> SoResult<BayesRegressionResult> {
    validate_non_empty("y", y)?;
    validate_finite_mat("x", x)?;
    validate_finite_slice("y", y)?;
    if x.nrows() != y.len() {
        return Err(SoError::DimensionMismatch {
            context: "bayesian_linear_regression x rows vs y".to_owned(),
            expected: x.nrows(),
            actual: y.len(),
        });
    }
    if x.ncols() == 0 {
        return Err(SoError::InvalidInput(
            "bayesian_linear_regression requires at least 1 feature column".to_owned(),
        ));
    }
    validate_positive("beta_prior_sd", config.beta_prior_sd)?;
    if config.fit_intercept {
        validate_positive("intercept_prior_sd", config.intercept_prior_sd)?;
    }

    let mut mb = ModelBuilder::new();
    let intercept = if config.fit_intercept {
        Some(
            mb.normal("intercept", 0.0, config.intercept_prior_sd)?
                .var(),
        )
    } else {
        None
    };
    let beta = mb.normal_vec("beta", x.ncols(), 0.0, config.beta_prior_sd)?;
    let sigma = match config.sigma_prior {
        SigmaPrior::HalfNormal(s) => {
            validate_positive("sigma_prior", s)?;
            mb.half_normal("sigma", s)?
        }
        SigmaPrior::HalfCauchy(s) => {
            validate_positive("sigma_prior", s)?;
            mb.half_cauchy("sigma", s)?
        }
    };
    mb.observe_linear_normal("y", x, beta.vars(), intercept, sigma, y)?;

    let model = mb.compile()?;
    let mut nuts_cfg = config.nuts.clone();
    nuts_cfg.compute_log_lik = true;
    let idata = sample_nuts(&model, &nuts_cfg)?;
    let summary = summarize(&idata, config.hdi_prob)?;
    let ll = idata.log_likelihood.as_ref().ok_or_else(|| {
        SoError::NumericalInstability(
            "expected pointwise log-likelihood to be populated".to_owned(),
        )
    })?;
    let loo_res = psis_loo(ll)?;
    let waic_res = waic(ll)?;

    Ok(BayesRegressionResult {
        inference_data: idata,
        summary,
        loo: loo_res,
        waic: waic_res,
    })
}

/// Fit Bayesian logistic regression $y_i \sim \operatorname{Bernoulli}(\operatorname{expit}(\alpha + x_i^\top \beta))$
/// using fused `linear_bernoulli_logit_logpmf_sum` and dynamic multinomial NUTS.
///
/// # Errors
///
/// Returns validation errors for dimension mismatch, non-finite inputs, or `y` outside `[0, 1]`.
pub fn bayesian_logistic_regression(
    x: MatRef<'_, f64>,
    y: &[f64],
    config: &BayesLogisticConfig,
) -> SoResult<BayesRegressionResult> {
    validate_non_empty("y", y)?;
    validate_finite_mat("x", x)?;
    validate_finite_slice("y", y)?;
    if x.nrows() != y.len() {
        return Err(SoError::DimensionMismatch {
            context: "bayesian_logistic_regression x rows vs y".to_owned(),
            expected: x.nrows(),
            actual: y.len(),
        });
    }
    if x.ncols() == 0 {
        return Err(SoError::InvalidInput(
            "bayesian_logistic_regression requires at least 1 feature column".to_owned(),
        ));
    }
    validate_positive("beta_prior_sd", config.beta_prior_sd)?;
    if config.fit_intercept {
        validate_positive("intercept_prior_sd", config.intercept_prior_sd)?;
    }

    let mut mb = ModelBuilder::new();
    let intercept = if config.fit_intercept {
        Some(
            mb.normal("intercept", 0.0, config.intercept_prior_sd)?
                .var(),
        )
    } else {
        None
    };
    let beta = mb.normal_vec("beta", x.ncols(), 0.0, config.beta_prior_sd)?;
    mb.observe_linear_bernoulli_logit("y", x, beta.vars(), intercept, y)?;

    let model = mb.compile()?;
    let mut nuts_cfg = config.nuts.clone();
    nuts_cfg.compute_log_lik = true;
    let idata = sample_nuts(&model, &nuts_cfg)?;
    let summary = summarize(&idata, config.hdi_prob)?;
    let ll = idata.log_likelihood.as_ref().ok_or_else(|| {
        SoError::NumericalInstability(
            "expected pointwise log-likelihood to be populated".to_owned(),
        )
    })?;
    let loo_res = psis_loo(ll)?;
    let waic_res = waic(ll)?;

    Ok(BayesRegressionResult {
        inference_data: idata,
        summary,
        loo: loo_res,
        waic: waic_res,
    })
}

// =============================================================================
// 2. Canonical Hierarchical Normal-Normal Model (Eight Schools)
// =============================================================================

/// Configuration for [`hierarchical_normal_model_configured`] and [`fit_hierarchical_normal`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HierarchicalNormalConfig {
    /// Use centered (`theta_j ~ N(mu, tau)`) vs non-centered (`eta_j ~ N(0, 1)`, `theta_j = mu + tau * eta_j`).
    /// Non-centered (`false`, default) eliminates Neal's Funnel geometry for NUTS!
    pub centered: bool,
    /// Hyperprior location for population mean $\mu \sim \mathcal{N}(\mu_0, s_\mu^2)$ (default `0.0`).
    pub mu_prior_loc: f64,
    /// Hyperprior scale for population mean $\mu$ (default `5.0`).
    pub mu_prior_scale: f64,
    /// Hyperprior scale for group-level SD $\tau \sim \operatorname{HalfCauchy}(s_\tau)$ (default `5.0`).
    pub tau_prior_scale: f64,
    /// Credible interval probability level (default `0.94`).
    pub hdi_prob: f64,
    /// NUTS sampler configuration (default targets `0.90` accept rate).
    pub nuts: NutsConfig,
}

impl Default for HierarchicalNormalConfig {
    fn default() -> Self {
        Self {
            centered: false,
            mu_prior_loc: 0.0,
            mu_prior_scale: 5.0,
            tau_prior_scale: 5.0,
            hdi_prob: 0.94,
            nuts: NutsConfig {
                target_accept: 0.90,
                ..NutsConfig::default()
            },
        }
    }
}

/// Build the canonical hierarchical Normal-Normal model (Eight Schools benchmark:
/// $\mu \sim \mathcal{N}(0, 5)$, $\tau \sim \operatorname{HalfCauchy}(5)$,
/// $y_j \sim \mathcal{N}(\theta_j, \sigma_j^2)$) in either centered (`centered = true`)
/// or non-centered (`centered = false`) parameterization.
///
/// # Errors
///
/// Returns dimension mismatch, non-finite, or non-positive `sigma` errors.
pub fn hierarchical_normal_model(
    y: &[f64],
    sigma: &[f64],
    centered: bool,
) -> SoResult<CompiledBayesModel> {
    let cfg = HierarchicalNormalConfig {
        centered,
        ..HierarchicalNormalConfig::default()
    };
    hierarchical_normal_model_configured(y, sigma, &cfg)
}

/// Build a customizable hierarchical Normal-Normal model with explicit hyperpriors.
///
/// # Errors
///
/// Returns validation errors for invalid hyperpriors or observation arrays.
pub fn hierarchical_normal_model_configured(
    y: &[f64],
    sigma: &[f64],
    config: &HierarchicalNormalConfig,
) -> SoResult<CompiledBayesModel> {
    validate_non_empty("y", y)?;
    validate_finite_slice("y", y)?;
    validate_finite_slice("sigma", sigma)?;
    if y.len() != sigma.len() {
        return Err(SoError::DimensionMismatch {
            context: "hierarchical_normal_model y vs sigma".to_owned(),
            expected: y.len(),
            actual: sigma.len(),
        });
    }
    if !config.mu_prior_loc.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "mu_prior_loc".to_owned(),
            index: 0,
        });
    }
    validate_positive("mu_prior_scale", config.mu_prior_scale)?;
    validate_positive("tau_prior_scale", config.tau_prior_scale)?;

    let j_groups = y.len();
    let mut mb = ModelBuilder::new();
    let mu = mb.normal("mu", config.mu_prior_loc, config.mu_prior_scale)?;
    let tau = mb.half_cauchy("tau", config.tau_prior_scale)?;

    if config.centered {
        let theta = mb.normal_vec("theta", j_groups, mu, tau)?;
        mb.observe_normal_known_sd("y", theta.vars(), sigma, y)?;
    } else {
        let eta = mb.normal_vec("theta_raw", j_groups, 0.0, 1.0)?;
        let mut theta_vars = Vec::with_capacity(j_groups);
        for (j, &ej) in eta.vars().iter().enumerate() {
            let scaled = mb.mul(tau.var(), ej);
            let tj = mb.add(mu.var(), scaled);
            mb.deterministic(format!("theta[{j}]"), tj);
            theta_vars.push(tj);
        }
        mb.observe_normal_known_sd("y", &theta_vars, sigma, y)?;
    }

    mb.compile()
}

/// Fit the hierarchical Normal-Normal model with dynamic multinomial NUTS and
/// return full posterior draws, summary diagnostics, PSIS-LOO, and WAIC.
///
/// # Errors
///
/// Propagates model compilation, NUTS sampling, or diagnostic errors.
pub fn fit_hierarchical_normal(
    y: &[f64],
    sigma: &[f64],
    config: &HierarchicalNormalConfig,
) -> SoResult<BayesRegressionResult> {
    let model = hierarchical_normal_model_configured(y, sigma, config)?;
    let mut nuts_cfg = config.nuts.clone();
    nuts_cfg.compute_log_lik = true;
    let idata = sample_nuts(&model, &nuts_cfg)?;
    let summary = summarize(&idata, config.hdi_prob)?;
    let ll = idata.log_likelihood.as_ref().ok_or_else(|| {
        SoError::NumericalInstability(
            "expected pointwise log-likelihood to be populated".to_owned(),
        )
    })?;
    let loo_res = psis_loo(ll)?;
    let waic_res = waic(ll)?;

    Ok(BayesRegressionResult {
        inference_data: idata,
        summary,
        loo: loo_res,
        waic: waic_res,
    })
}
