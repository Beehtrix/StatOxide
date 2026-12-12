//! Non-parametric survival and cumulative hazard estimators: Kaplan–Meier product-limit
//! curves with Greenwood variance, log-log / linear / log confidence intervals, Brookmeyer–Crowley
//! median survival CIs, Restricted Mean Survival Time (RMST) with exact Greenwood variance,
//! Nelson–Aalen cumulative hazard, and tie-adjusted Fleming–Harrington estimators.

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, validate_positive};
use so_special::NeumaierSum;

use crate::utils::{validate_alpha, validate_durations, validate_weights_opt, z_critical};

/// Confidence interval transformation for Kaplan–Meier survival curves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KmCiMethod {
    /// Complementary log-log transform $\ln(-\ln \hat{S}(t))$ (default, matching `lifelines`
    /// and R `survival::survfit(conf.type = "log-log")`). Guaranteed strictly inside $[0, 1]$.
    #[default]
    LogLog,
    /// Linear (plain) Greenwood interval $\hat{S}(t) \pm z_{1-\alpha/2} \widehat{\mathrm{SE}}(\hat{S}(t))$,
    /// clamped to $[0, 1]$.
    Linear,
    /// Log-transformed exponential interval $\hat{S}(t) \exp(\pm z_{1-\alpha/2} \sqrt{G(t)})$,
    /// matching R `survival::survfit(conf.type = "log")`.
    Log,
}

/// Single row of a survival life table at a distinct observed event or censoring time.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LifeTableRow {
    /// Observed time point $t_j$.
    pub time: f64,
    /// Weighted number at risk $n_j$ immediately prior to $t_j$.
    pub n_at_risk: f64,
    /// Weighted number of events $d_j$ occurring at $t_j$.
    pub n_events: f64,
    /// Weighted number of right-censored observations $c_j$ at $t_j$.
    pub n_censored: f64,
    /// Product-limit survival estimate $\hat{S}(t_j)$.
    pub survival: f64,
    /// Greenwood standard error $\widehat{\mathrm{SE}}(\hat{S}(t_j))$.
    pub std_error: f64,
    /// Lower confidence bound at the fitted coverage level.
    pub ci_lower: f64,
    /// Upper confidence bound at the fitted coverage level.
    pub ci_upper: f64,
}

/// Estimated median survival time with Brookmeyer–Crowley confidence interval.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MedianSurvival {
    /// Median survival point estimate (`None` if $\hat{S}(t)$ never reaches $\le 0.5$).
    pub estimate: Option<f64>,
    /// Brookmeyer–Crowley lower confidence bound (`None` if the lower CI never reaches $\le 0.5$).
    pub ci_lower: Option<f64>,
    /// Brookmeyer–Crowley upper confidence bound (`None` if the upper CI never reaches $\le 0.5$).
    pub ci_upper: Option<f64>,
    /// Nominal coverage level $1 - \alpha$.
    pub level: f64,
}

/// Restricted Mean Survival Time $\widehat{\mathrm{RMST}}(\tau) = \int_0^\tau \hat{S}(t)\,dt$
/// with exact Greenwood variance and confidence interval.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RmstResult {
    /// Restriction horizon $\tau > 0$.
    pub tau: f64,
    /// Estimated restricted mean survival time $\int_0^\tau \hat{S}(t)\,dt$.
    pub rmst: f64,
    /// Exact Greenwood variance $\sum_{t_j < \tau} A_j^2 \frac{d_j}{n_j (n_j - d_j)}$.
    pub variance: f64,
    /// Standard error $\sqrt{\text{variance}}$.
    pub std_error: f64,
    /// Two-sided normal confidence interval at the fitted coverage level.
    pub conf_int: ConfInt,
}

/// Aggregated weighted event table at sorted distinct observed times.
pub(crate) struct EventTable {
    pub(crate) timeline: Vec<f64>,
    pub(crate) n_at_risk: Vec<f64>,
    pub(crate) n_events: Vec<f64>,
    pub(crate) n_censored: Vec<f64>,
    /// Raw unweighted count of positive-weight event records at each time (for Fleming–Harrington).
    pub(crate) event_record_counts: Vec<usize>,
    pub(crate) total_weight: f64,
    pub(crate) total_events: f64,
}

pub(crate) fn build_event_table(
    durations: &[f64],
    events: &[bool],
    weights: Option<&[f64]>,
) -> SoResult<EventTable> {
    validate_durations("durations", durations, false)?;
    let n = durations.len();
    if events.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "events".to_owned(),
            expected: n,
            actual: events.len(),
        });
    }
    let w = validate_weights_opt(n, weights)?;

    let mut order: Vec<usize> = (0..n).filter(|&i| w[i] > 0.0).collect();
    order.sort_by(|&a, &b| durations[a].total_cmp(&durations[b]));

    let mut timeline = Vec::new();
    let mut n_events = Vec::new();
    let mut n_censored = Vec::new();
    let mut event_record_counts = Vec::new();

    let mut idx = 0usize;
    let m_ord = order.len();
    while idx < m_ord {
        let t = durations[order[idx]];
        let mut d_sum = NeumaierSum::new();
        let mut c_sum = NeumaierSum::new();
        let mut d_cnt = 0usize;

        while idx < m_ord && durations[order[idx]] == t {
            let row = order[idx];
            if events[row] {
                d_sum.add(w[row]);
                d_cnt += 1;
            } else {
                c_sum.add(w[row]);
            }
            idx += 1;
        }
        timeline.push(t);
        n_events.push(d_sum.sum());
        n_censored.push(c_sum.sum());
        event_record_counts.push(d_cnt);
    }

    let k = timeline.len();
    let mut n_at_risk = vec![0.0_f64; k];
    let mut risk_acc = NeumaierSum::new();
    let mut total_events = NeumaierSum::new();
    for j in (0..k).rev() {
        risk_acc.add(n_events[j]);
        risk_acc.add(n_censored[j]);
        n_at_risk[j] = risk_acc.sum();
        total_events.add(n_events[j]);
    }

    Ok(EventTable {
        timeline,
        n_at_risk,
        n_events,
        n_censored,
        event_record_counts,
        total_weight: risk_acc.sum(),
        total_events: total_events.sum(),
    })
}

/// Kaplan–Meier product-limit survival curve estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct KaplanMeier;

/// Fitted Kaplan–Meier survival curve with Greenwood variance, confidence bounds,
/// median survival, RMST, and life table views.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KaplanMeierFit {
    /// Sorted unique observed times $t_1 < t_2 < \dots < t_m$.
    pub timeline: Vec<f64>,
    /// Weighted number at risk $n_j$ immediately before $t_j$.
    pub n_at_risk: Vec<f64>,
    /// Weighted event counts $d_j$ at $t_j$.
    pub n_events: Vec<f64>,
    /// Weighted right-censored counts $c_j$ at $t_j$.
    pub n_censored: Vec<f64>,
    /// Product-limit survival probabilities $\hat{S}(t_j)$.
    pub survival: Vec<f64>,
    /// Greenwood variance $\widehat{\mathrm{Var}}(\hat{S}(t_j))$.
    pub variance: Vec<f64>,
    /// Greenwood standard errors $\widehat{\mathrm{SE}}(\hat{S}(t_j))$.
    pub std_error: Vec<f64>,
    /// Lower confidence bounds at level $1 - \alpha$.
    pub ci_lower: Vec<f64>,
    /// Upper confidence bounds at level $1 - \alpha$.
    pub ci_upper: Vec<f64>,
    /// Confidence interval transformation used.
    pub ci_method: KmCiMethod,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Number of input observations.
    pub n_obs: usize,
    /// Total weighted observation mass.
    pub total_weight: f64,
    /// Total weighted events observed.
    pub total_events: f64,
}

impl KaplanMeier {
    /// Fit a Kaplan–Meier survival curve with default log-log confidence intervals
    /// (matching `lifelines` and R `survival::survfit(conf.type = "log-log")`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `durations`, `events`, `weights`, or `alpha` are invalid.
    pub fn fit(
        durations: &[f64],
        events: &[bool],
        weights: Option<&[f64]>,
        alpha: f64,
    ) -> SoResult<KaplanMeierFit> {
        Self::fit_with_ci(durations, events, weights, alpha, KmCiMethod::LogLog)
    }

    /// Fit a Kaplan–Meier survival curve with an explicit confidence interval transformation.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `durations`, `events`, `weights`, or `alpha` are invalid.
    pub fn fit_with_ci(
        durations: &[f64],
        events: &[bool],
        weights: Option<&[f64]>,
        alpha: f64,
        ci_method: KmCiMethod,
    ) -> SoResult<KaplanMeierFit> {
        validate_alpha(alpha)?;
        let n_obs = durations.len();
        let tbl = build_event_table(durations, events, weights)?;
        let m = tbl.timeline.len();
        let z = z_critical(alpha);

        let mut survival = Vec::with_capacity(m);
        let mut variance = Vec::with_capacity(m);
        let mut std_error = Vec::with_capacity(m);
        let mut ci_lower = Vec::with_capacity(m);
        let mut ci_upper = Vec::with_capacity(m);

        let mut s_curr = 1.0_f64;
        let mut log_s_curr = 0.0_f64;
        let mut greenwood_sum = NeumaierSum::new();
        let mut hit_zero = false;

        for j in 0..m {
            let n_j = tbl.n_at_risk[j];
            let d_j = tbl.n_events[j];
            if d_j > 0.0 && !hit_zero {
                if d_j >= n_j {
                    s_curr = 0.0;
                    log_s_curr = f64::NEG_INFINITY;
                    hit_zero = true;
                } else {
                    let frac = d_j / n_j;
                    log_s_curr += (-frac).ln_1p();
                    s_curr = log_s_curr.exp().clamp(0.0, 1.0);
                    greenwood_sum.add(d_j / (n_j * (n_j - d_j)));
                }
            }

            let g_j = greenwood_sum.sum();
            let (var_j, se_j) = if hit_zero || s_curr <= 0.0 {
                (0.0, 0.0)
            } else {
                let v = (s_curr * s_curr * g_j).max(0.0);
                (v, v.sqrt())
            };

            let (lo, hi) = compute_km_ci(s_curr, log_s_curr, g_j, se_j, z, ci_method);

            survival.push(s_curr);
            variance.push(var_j);
            std_error.push(se_j);
            ci_lower.push(lo);
            ci_upper.push(hi);
        }

        Ok(KaplanMeierFit {
            timeline: tbl.timeline,
            n_at_risk: tbl.n_at_risk,
            n_events: tbl.n_events,
            n_censored: tbl.n_censored,
            survival,
            variance,
            std_error,
            ci_lower,
            ci_upper,
            ci_method,
            alpha,
            n_obs,
            total_weight: tbl.total_weight,
            total_events: tbl.total_events,
        })
    }
}

fn compute_km_ci(
    s: f64,
    log_s: f64,
    g_sum: f64,
    se: f64,
    z: f64,
    method: KmCiMethod,
) -> (f64, f64) {
    if s >= 1.0 {
        return (1.0, 1.0);
    }
    if s <= 0.0 {
        return (0.0, 0.0);
    }
    if g_sum <= 0.0 || !g_sum.is_finite() {
        return (s, s);
    }
    match method {
        KmCiMethod::LogLog => {
            let neg_log_s = -log_s;
            if neg_log_s <= 0.0 || !neg_log_s.is_finite() {
                return (s, s);
            }
            let se_ll = g_sum.sqrt() / neg_log_s;
            let lo = (log_s * (z * se_ll).exp()).exp().clamp(0.0, s);
            let hi = (log_s * (-z * se_ll).exp()).exp().clamp(s, 1.0);
            (lo, hi)
        }
        KmCiMethod::Linear => ((s - z * se).clamp(0.0, 1.0), (s + z * se).clamp(0.0, 1.0)),
        KmCiMethod::Log => {
            let delta = z * g_sum.sqrt();
            let lo = (log_s - delta).exp().clamp(0.0, s);
            let hi = (log_s + delta).exp().clamp(s, 1.0);
            (lo, hi)
        }
    }
}

impl KaplanMeierFit {
    /// Evaluate the right-continuous product-limit survival curve $\hat{S}(t)$ at time `t`.
    ///
    /// Returns `1.0` for `t < timeline[0]` and holds the terminal value for `t >= timeline.last()`.
    #[must_use]
    pub fn survival_at(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        let pos = self.timeline.partition_point(|&ti| ti <= t);
        if pos == 0 {
            1.0
        } else {
            self.survival[pos - 1]
        }
    }

    /// Evaluate the left-continuous limit $\hat{S}(t^-)$ strictly prior to time `t`.
    ///
    /// Returns `1.0` for `t <= timeline[0]`.
    #[must_use]
    pub fn left_survival_at(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        let pos = self.timeline.partition_point(|&ti| ti < t);
        if pos == 0 {
            1.0
        } else {
            self.survival[pos - 1]
        }
    }

    /// Evaluate the empirical failure CDF $\hat{F}(t) = 1 - \hat{S}(t)$ at time `t`.
    #[must_use]
    pub fn cumulative_density_at(&self, t: f64) -> f64 {
        1.0 - self.survival_at(t)
    }

    /// Compute the survival quantile $q \in (0, 1)$ (time at which $1 - \hat{S}(t)$ reaches $q$).
    ///
    /// Matches R `survival::quantile.survfit`: returns the midpoint of any horizontal plateau
    /// where $\hat{S}(t)$ equals $1 - q$ before dropping strictly below $1 - q$, and `None` if
    /// $\hat{S}(t)$ never reaches $\le 1 - q$.
    #[must_use]
    pub fn quantile(&self, q: f64) -> Option<f64> {
        if !q.is_finite() || q <= 0.0 || q >= 1.0 {
            return None;
        }
        let target_s = 1.0 - q;
        let first = self.survival.iter().position(|&s| s <= target_s + 1e-14)?;
        if (self.survival[first] - target_s).abs() <= 1e-14 {
            if let Some(next_drop) = self.survival[(first + 1)..]
                .iter()
                .position(|&s| s < target_s - 1e-14)
            {
                let j = first + 1 + next_drop;
                return Some(0.5 * (self.timeline[first] + self.timeline[j]));
            }
            return Some(self.timeline[first]);
        }
        Some(self.timeline[first])
    }

    /// Compute the median survival time together with its Brookmeyer–Crowley confidence interval.
    #[must_use]
    pub fn median_survival(&self) -> MedianSurvival {
        let estimate = self.quantile(0.5);
        let ci_lower = self
            .ci_lower
            .iter()
            .position(|&v| v <= 0.5 + 1e-14)
            .map(|i| self.timeline[i]);
        let ci_upper = self
            .ci_upper
            .iter()
            .position(|&v| v <= 0.5 + 1e-14)
            .map(|i| self.timeline[i]);

        MedianSurvival {
            estimate,
            ci_lower,
            ci_upper,
            level: 1.0 - self.alpha,
        }
    }

    /// Compute Restricted Mean Survival Time $\widehat{\mathrm{RMST}}(\tau) = \int_0^\tau \hat{S}(t)\,dt$
    /// with exact Greenwood variance $\sum_{t_j < \tau} A_j^2 \frac{d_j}{n_j(n_j - d_j)}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if `tau <= 0` or non-finite.
    pub fn rmst(&self, tau: f64) -> SoResult<RmstResult> {
        validate_positive("tau", tau)?;

        // Collect all breakpoints in (0, tau] where survival changes or at tau.
        let mut step_times = Vec::new();
        let mut step_indices = Vec::new();
        for (j, &t_j) in self.timeline.iter().enumerate() {
            if t_j < tau {
                step_times.push(t_j);
                step_indices.push(j);
            } else {
                break;
            }
        }

        // Compute total RMST = int_0^tau S(t) dt and remaining area A_j = int_{t_j}^tau S(u) du.
        let k = step_times.len();
        let mut rem_area = vec![0.0_f64; k];
        let mut right_t = tau;
        let mut suffix_area = NeumaierSum::new();
        for idx in (0..k).rev() {
            let j = step_indices[idx];
            let s_after = self.survival[j];
            suffix_area.add(s_after * (right_t - step_times[idx]));
            rem_area[idx] = suffix_area.sum();
            right_t = step_times[idx];
        }
        // Add leading rectangle [0, first_t] with height S(0) = 1.0.
        let rmst = suffix_area.sum() + 1.0 * right_t;

        // Exact Greenwood RMST variance over all event times strictly before tau.
        let mut var_sum = NeumaierSum::new();
        for idx in 0..k {
            let j = step_indices[idx];
            let d_j = self.n_events[j];
            let n_j = self.n_at_risk[j];
            if d_j > 0.0 && n_j > d_j {
                let a_j = rem_area[idx];
                var_sum.add(a_j * a_j * d_j / (n_j * (n_j - d_j)));
            }
        }
        let variance = var_sum.sum().max(0.0);
        let std_error = variance.sqrt();
        let z = z_critical(self.alpha);
        let conf_int = ConfInt::new(rmst - z * std_error, rmst + z * std_error, 1.0 - self.alpha)?;

        Ok(RmstResult {
            tau,
            rmst,
            variance,
            std_error,
            conf_int,
        })
    }

    /// Return the full structured life table across all observed timeline points.
    #[must_use]
    pub fn life_table(&self) -> Vec<LifeTableRow> {
        let mut rows = Vec::with_capacity(self.timeline.len());
        for j in 0..self.timeline.len() {
            rows.push(LifeTableRow {
                time: self.timeline[j],
                n_at_risk: self.n_at_risk[j],
                n_events: self.n_events[j],
                n_censored: self.n_censored[j],
                survival: self.survival[j],
                std_error: self.std_error[j],
                ci_lower: self.ci_lower[j],
                ci_upper: self.ci_upper[j],
            });
        }
        rows
    }
}

/// Nelson–Aalen non-parametric cumulative hazard estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct NelsonAalen;

/// Fitted Nelson–Aalen cumulative hazard curve with Aalen variance, log-transformed CIs,
/// and Breslow survival $\exp(-\hat{H}(t))$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NelsonAalenFit {
    /// Sorted unique observed times $t_1 < t_2 < \dots < t_m$.
    pub timeline: Vec<f64>,
    /// Weighted number at risk $n_j$ at each time.
    pub n_at_risk: Vec<f64>,
    /// Weighted event counts $d_j$ at each time.
    pub n_events: Vec<f64>,
    /// Weighted censored counts $c_j$ at each time.
    pub n_censored: Vec<f64>,
    /// Cumulative hazard $\hat{H}(t_j) = \sum_{k \le j} d_k / n_k$.
    pub cumulative_hazard: Vec<f64>,
    /// Aalen variance $\hat{V}_H(t_j) = \sum_{k \le j} d_k / n_k^2$.
    pub variance: Vec<f64>,
    /// Standard error $\sqrt{\hat{V}_H(t_j)}$.
    pub std_error: Vec<f64>,
    /// Lower log-transformed confidence bound for $\hat{H}(t_j)$.
    pub ci_lower: Vec<f64>,
    /// Upper log-transformed confidence bound for $\hat{H}(t_j)$.
    pub ci_upper: Vec<f64>,
    /// Breslow survival estimate $\exp(-\hat{H}(t_j))$.
    pub breslow_survival: Vec<f64>,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Number of input observations.
    pub n_obs: usize,
}

impl NelsonAalen {
    /// Fit a Nelson–Aalen cumulative hazard estimator.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `durations`, `events`, `weights`, or `alpha` are invalid.
    pub fn fit(
        durations: &[f64],
        events: &[bool],
        weights: Option<&[f64]>,
        alpha: f64,
    ) -> SoResult<NelsonAalenFit> {
        validate_alpha(alpha)?;
        let n_obs = durations.len();
        let tbl = build_event_table(durations, events, weights)?;
        let m = tbl.timeline.len();
        let z = z_critical(alpha);

        let mut cumulative_hazard = Vec::with_capacity(m);
        let mut variance = Vec::with_capacity(m);
        let mut std_error = Vec::with_capacity(m);
        let mut ci_lower = Vec::with_capacity(m);
        let mut ci_upper = Vec::with_capacity(m);
        let mut breslow_survival = Vec::with_capacity(m);

        let mut h_acc = NeumaierSum::new();
        let mut v_acc = NeumaierSum::new();

        for j in 0..m {
            let n_j = tbl.n_at_risk[j];
            let d_j = tbl.n_events[j];
            if d_j > 0.0 && n_j > 0.0 {
                h_acc.add(d_j / n_j);
                v_acc.add(d_j / (n_j * n_j));
            }
            let h = h_acc.sum();
            let v = v_acc.sum().max(0.0);
            let se = v.sqrt();
            let (lo, hi) = log_hazard_ci(h, se, z);

            cumulative_hazard.push(h);
            variance.push(v);
            std_error.push(se);
            ci_lower.push(lo);
            ci_upper.push(hi);
            breslow_survival.push((-h).exp().clamp(0.0, 1.0));
        }

        Ok(NelsonAalenFit {
            timeline: tbl.timeline,
            n_at_risk: tbl.n_at_risk,
            n_events: tbl.n_events,
            n_censored: tbl.n_censored,
            cumulative_hazard,
            variance,
            std_error,
            ci_lower,
            ci_upper,
            breslow_survival,
            alpha,
            n_obs,
        })
    }
}

impl NelsonAalenFit {
    /// Evaluate the right-continuous cumulative hazard $\hat{H}(t)$ at time `t`.
    #[must_use]
    pub fn cumulative_hazard_at(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        let pos = self.timeline.partition_point(|&ti| ti <= t);
        if pos == 0 {
            0.0
        } else {
            self.cumulative_hazard[pos - 1]
        }
    }

    /// Evaluate the Breslow survival function $\exp(-\hat{H}(t))$ at time `t`.
    #[must_use]
    pub fn survival_at(&self, t: f64) -> f64 {
        (-self.cumulative_hazard_at(t)).exp().clamp(0.0, 1.0)
    }
}

/// Tie-adjusted Fleming–Harrington cumulative hazard and survival estimator
/// (matching R `survival::survfit(type = "fh")`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FlemingHarrington;

/// Fitted Fleming–Harrington cumulative hazard and survival curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlemingHarringtonFit {
    /// Sorted unique observed times $t_1 < t_2 < \dots < t_m$.
    pub timeline: Vec<f64>,
    /// Weighted number at risk $n_j$ at each time.
    pub n_at_risk: Vec<f64>,
    /// Weighted event counts $d_j$ at each time.
    pub n_events: Vec<f64>,
    /// Weighted censored counts $c_j$ at each time.
    pub n_censored: Vec<f64>,
    /// Tie-adjusted Fleming–Harrington cumulative hazard $\hat{H}_{\mathrm{FH}}(t_j)$.
    pub cumulative_hazard: Vec<f64>,
    /// Tie-adjusted cumulative hazard variance.
    pub variance: Vec<f64>,
    /// Cumulative hazard standard errors.
    pub std_error: Vec<f64>,
    /// Lower log-transformed confidence bound for $\hat{H}_{\mathrm{FH}}(t_j)$.
    pub ci_lower: Vec<f64>,
    /// Upper log-transformed confidence bound for $\hat{H}_{\mathrm{FH}}(t_j)$.
    pub ci_upper: Vec<f64>,
    /// Fleming–Harrington survival estimate $\exp(-\hat{H}_{\mathrm{FH}}(t_j))$.
    pub survival: Vec<f64>,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Number of input observations.
    pub n_obs: usize,
}

impl FlemingHarrington {
    /// Fit the tie-adjusted Fleming–Harrington cumulative hazard estimator matching
    /// R `survival::survfit(type = "fh")`.
    ///
    /// At each tied event time $t_j$ with $m_j$ event records and total event weight $d_j$,
    /// computes $\Delta \hat{H}_{\mathrm{FH}}(t_j) = \sum_{l=0}^{m_j - 1} \frac{d_j / m_j}{n_j - (l / m_j) d_j}$,
    /// which reduces exactly to $\sum_{l=0}^{d_j - 1} \frac{1}{n_j - l}$ for unweighted data.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `durations`, `events`, `weights`, or `alpha` are invalid.
    pub fn fit(
        durations: &[f64],
        events: &[bool],
        weights: Option<&[f64]>,
        alpha: f64,
    ) -> SoResult<FlemingHarringtonFit> {
        validate_alpha(alpha)?;
        let n_obs = durations.len();
        let tbl = build_event_table(durations, events, weights)?;
        let m = tbl.timeline.len();
        let z = z_critical(alpha);

        let mut cumulative_hazard = Vec::with_capacity(m);
        let mut variance = Vec::with_capacity(m);
        let mut std_error = Vec::with_capacity(m);
        let mut ci_lower = Vec::with_capacity(m);
        let mut ci_upper = Vec::with_capacity(m);
        let mut survival = Vec::with_capacity(m);

        let mut h_acc = NeumaierSum::new();
        let mut v_acc = NeumaierSum::new();

        for j in 0..m {
            let n_j = tbl.n_at_risk[j];
            let d_j = tbl.n_events[j];
            let m_j = tbl.event_record_counts[j];
            if d_j > 0.0 && m_j > 0 && n_j > 0.0 {
                let w_bar = d_j / (m_j as f64);
                let rest = (n_j - d_j).max(0.0);
                for l in 0..m_j {
                    // Cancellation-free denominator: (n_j - d_j) + (1 - l / m_j) * d_j
                    let frac_rem = ((m_j - l) as f64) / (m_j as f64);
                    let denom = rest + frac_rem * d_j;
                    if denom > 0.0 {
                        let inc = w_bar / denom;
                        h_acc.add(inc);
                        v_acc.add(inc * inc);
                    }
                }
            }
            let h = h_acc.sum();
            let v = v_acc.sum().max(0.0);
            let se = v.sqrt();
            let (lo, hi) = log_hazard_ci(h, se, z);

            cumulative_hazard.push(h);
            variance.push(v);
            std_error.push(se);
            ci_lower.push(lo);
            ci_upper.push(hi);
            survival.push((-h).exp().clamp(0.0, 1.0));
        }

        Ok(FlemingHarringtonFit {
            timeline: tbl.timeline,
            n_at_risk: tbl.n_at_risk,
            n_events: tbl.n_events,
            n_censored: tbl.n_censored,
            cumulative_hazard,
            variance,
            std_error,
            ci_lower,
            ci_upper,
            survival,
            alpha,
            n_obs,
        })
    }
}

impl FlemingHarringtonFit {
    /// Evaluate the right-continuous Fleming–Harrington cumulative hazard at time `t`.
    #[must_use]
    pub fn cumulative_hazard_at(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        let pos = self.timeline.partition_point(|&ti| ti <= t);
        if pos == 0 {
            0.0
        } else {
            self.cumulative_hazard[pos - 1]
        }
    }

    /// Evaluate the Fleming–Harrington survival function $\exp(-\hat{H}_{\mathrm{FH}}(t))$ at time `t`.
    #[must_use]
    pub fn survival_at(&self, t: f64) -> f64 {
        (-self.cumulative_hazard_at(t)).exp().clamp(0.0, 1.0)
    }
}

#[inline]
fn log_hazard_ci(h: f64, se: f64, z: f64) -> (f64, f64) {
    if h <= 0.0 || se <= 0.0 || !se.is_finite() {
        (h.max(0.0), h.max(0.0))
    } else {
        let log_factor = z * se / h;
        let lo = h * (-log_factor).exp();
        let hi = h * log_factor.exp();
        (lo, hi)
    }
}
