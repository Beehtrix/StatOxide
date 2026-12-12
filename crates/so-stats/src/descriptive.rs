//! Numerically stable descriptive statistics, Hyndman–Fan quantiles,
//! robust location/scale estimators (MAD, Huber, Rousseeuw–Croux $S_n$/$Q_n$),
//! tie-aware ranking, and empirical CDFs.

use std::f64::consts::SQRT_2;

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, SoError, SoResult, validate_finite_slice, validate_non_empty, validate_positive,
    validate_probability,
};
use so_special::{NeumaierSum, norm_ppf};

/// Hyndman & Fan (1996) sample quantile definitions (`R1`–`R9`).
///
/// Defaults to [`QuantileMethod::R7`], matching NumPy (`method="linear"`) and
/// R (`type = 7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantileMethod {
    /// Inverse of the empirical distribution function (discontinuous).
    R1,
    /// Inverse ECDF with averaging at discontinuities.
    R2,
    /// Nearest even order statistic (SAS / NumPy `closest_observation`).
    R3,
    /// Piecewise linear interpolation of the ECDF ($p_k = k / n$).
    R4,
    /// Piecewise linear with Hazen plotting positions ($p_k = (k - 0.5) / n$).
    R5,
    /// Weibull plotting positions ($p_k = k / (n + 1)$, SPSS / Excel `PERCENTILE.EXC`).
    R6,
    /// Standard linear interpolation ($p_k = (k - 1) / (n - 1)$, R / NumPy default).
    #[default]
    R7,
    /// Approximately median-unbiased ($p_k = (k - 1/3) / (n + 1/3)$, Hyndman–Fan recommended).
    R8,
    /// Approximately unbiased for normal distributions ($p_k = (k - 3/8) / (n + 1/4)$, Blom).
    R9,
}

/// Tie-breaking rule for 1-based ranking in [`rank_data`].
///
/// Matches `scipy.stats.rankdata` conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TieMethod {
    /// Assign the average of the ranks spanned by each tie group.
    #[default]
    Average,
    /// Assign the minimum rank in each tie group (standard competition ranking).
    Min,
    /// Assign the maximum rank in each tie group.
    Max,
    /// Assign consecutive integers `1, 2, ...` to distinct values with no gaps.
    Dense,
    /// Assign distinct ranks `1..=n` preserving input order within ties.
    Ordinal,
}

/// Comprehensive univariate descriptive summary returned by [`describe`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DescribeSummary {
    /// Sample size $n$.
    pub count: usize,
    /// Compensated arithmetic mean.
    pub mean: f64,
    /// Sample standard deviation (`ddof = 1` for $n \ge 2$, `0.0` for $n = 1$).
    pub std: f64,
    /// Sample variance (`ddof = 1` for $n \ge 2$, `0.0` for $n = 1$).
    pub variance: f64,
    /// Minimum observation.
    pub min: f64,
    /// First quartile ($Q_{0.25}$, `R7`).
    pub q25: f64,
    /// Sample median ($Q_{0.50}$, `R7`).
    pub median: f64,
    /// Third quartile ($Q_{0.75}$, `R7`).
    pub q75: f64,
    /// Maximum observation.
    pub max: f64,
    /// Interquartile range ($Q_{0.75} - Q_{0.25}$).
    pub iqr: f64,
    /// Normal-consistent median absolute deviation.
    pub mad: f64,
    /// Unbiased Fisher–Pearson skewness ($G_1$), or `None` if $n < 3$ or zero variance.
    pub skewness: Option<f64>,
    /// Unbiased Fisher excess kurtosis ($G_2$), or `None` if $n < 4$ or zero variance.
    pub kurtosis: Option<f64>,
}

/// Validate that slice `x` is non-empty and finite.
pub(crate) fn validate_non_empty_finite(name: &str, x: &[f64]) -> SoResult<()> {
    validate_non_empty(name, x)?;
    validate_finite_slice(name, x)
}

/// Validate that slice `x` has at least `min_len` finite observations.
pub(crate) fn validate_min_len_finite(
    context: &str,
    name: &str,
    x: &[f64],
    min_len: usize,
) -> SoResult<()> {
    if x.len() < min_len {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: min_len,
            actual: x.len(),
        });
    }
    validate_finite_slice(name, x)
}

/// Validate that `x` and `y` share the same length `>= min_len` and are all finite.
pub(crate) fn validate_same_len_finite(
    context: &str,
    x_name: &str,
    x: &[f64],
    y_name: &str,
    y: &[f64],
    min_len: usize,
) -> SoResult<()> {
    if x.len() != y.len() {
        return Err(SoError::DimensionMismatch {
            context: context.to_owned(),
            expected: x.len(),
            actual: y.len(),
        });
    }
    if x.len() < min_len {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: min_len,
            actual: x.len(),
        });
    }
    validate_finite_slice(x_name, x)?;
    validate_finite_slice(y_name, y)
}

/// Validate that a significance or miscoverage level `alpha` lies strictly in `(0, 1)`.
pub(crate) fn validate_alpha(name: &str, alpha: f64) -> SoResult<()> {
    if !alpha.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "`{name}` must lie strictly in (0, 1), got {alpha}"
        )));
    }
    Ok(())
}

/// Validate that `value` is finite.
pub(crate) fn validate_finite_scalar(name: &str, value: f64) -> SoResult<()> {
    if !value.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    Ok(())
}

/// Map left-tail CDF, right-tail SF, and symmetric absolute-value SF to an exact p-value.
#[inline]
pub(crate) fn symmetric_p_value(cdf: f64, sf: f64, sf_abs: f64, alt: Alternative) -> f64 {
    match alt {
        Alternative::TwoSided => (2.0 * sf_abs).clamp(0.0, 1.0),
        Alternative::Less => cdf.clamp(0.0, 1.0),
        Alternative::Greater => sf.clamp(0.0, 1.0),
    }
}

/// Clone and sort a validated non-empty finite slice ascending using `f64::total_cmp`.
pub(crate) fn sorted_finite(name: &str, x: &[f64]) -> SoResult<Vec<f64>> {
    validate_non_empty_finite(name, x)?;
    let mut s = x.to_vec();
    s.sort_unstable_by(f64::total_cmp);
    Ok(s)
}

/// Two-pass Neumaier-compensated mean on an already-validated non-empty finite slice.
#[inline]
pub(crate) fn mean_unchecked(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let m0 = NeumaierSum::from_slice(x).sum() / n;
    let mut corr = NeumaierSum::new();
    for &v in x {
        corr.add(v - m0);
    }
    m0 + corr.sum() / n
}

/// Two-pass compensated `(mean, sum_sq_dev)` on a validated non-empty finite slice.
#[inline]
pub(crate) fn mean_and_sse(x: &[f64]) -> (f64, f64) {
    let mu = mean_unchecked(x);
    let mut s2 = NeumaierSum::new();
    let mut s1 = NeumaierSum::new();
    for &v in x {
        let d = v - mu;
        s2.add(d * d);
        s1.add(d);
    }
    let c = s1.sum();
    let sse = (s2.sum() - (c * c) / (x.len() as f64)).max(0.0);
    (mu, sse)
}

/// Compensated sample variance on a validated slice with `x.len() > ddof`.
#[inline]
pub(crate) fn variance_unchecked(x: &[f64], ddof: usize) -> f64 {
    let (_, sse) = mean_and_sse(x);
    sse / ((x.len() - ddof) as f64)
}

/// Evaluate a Hyndman–Fan quantile on an already-sorted non-empty slice.
pub(crate) fn quantile_sorted(sorted: &[f64], q: f64, method: QuantileMethod) -> f64 {
    let n = sorted.len();
    if n == 1 || q <= 0.0 {
        return sorted[0];
    }
    if q >= 1.0 {
        return sorted[n - 1];
    }
    let nf = n as f64;

    match method {
        QuantileMethod::R1 => {
            let h = nf * q;
            let j = h.floor();
            let fuzz = 4.0 * f64::EPSILON * h.max(1.0);
            let idx_1based = if (h - j).abs() <= fuzz {
                j as usize
            } else {
                (j as usize) + 1
            };
            sorted[idx_1based.clamp(1, n) - 1]
        }
        QuantileMethod::R2 => {
            let h = nf * q;
            let j = h.floor();
            let fuzz = 4.0 * f64::EPSILON * h.max(1.0);
            if (h - j).abs() <= fuzz {
                let ju = j as usize;
                if ju == 0 {
                    sorted[0]
                } else if ju >= n {
                    sorted[n - 1]
                } else {
                    0.5 * (sorted[ju - 1] + sorted[ju])
                }
            } else {
                let ju = ((j as usize) + 1).clamp(1, n);
                sorted[ju - 1]
            }
        }
        QuantileMethod::R3 => {
            let idx_1based = (nf * q).round_ties_even().clamp(1.0, nf) as usize;
            sorted[idx_1based - 1]
        }
        QuantileMethod::R4
        | QuantileMethod::R5
        | QuantileMethod::R6
        | QuantileMethod::R7
        | QuantileMethod::R8
        | QuantileMethod::R9 => {
            let (a, b) = match method {
                QuantileMethod::R4 => (0.0, 1.0),
                QuantileMethod::R5 => (0.5, 0.5),
                QuantileMethod::R6 => (0.0, 0.0),
                QuantileMethod::R7 => (1.0, 1.0),
                QuantileMethod::R8 => (1.0 / 3.0, 1.0 / 3.0),
                QuantileMethod::R9 => (0.375, 0.375),
                QuantileMethod::R1 | QuantileMethod::R2 | QuantileMethod::R3 => (1.0, 1.0),
            };
            let h = ((nf + 1.0 - a - b) * q + a).clamp(1.0, nf);
            let j = (h.floor() as usize).clamp(1, n);
            let gamma = h - (j as f64);
            let lo = sorted[j - 1];
            let hi = sorted[j.min(n - 1)];
            lo + gamma * (hi - lo)
        }
    }
}

/// Compute 1-based average ranks and tie sum $\sum (t_k^3 - t_k)$ on a validated finite slice.
pub(crate) fn rank_average_and_tie_sum(x: &[f64]) -> (Vec<f64>, f64) {
    let n = x.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));

    let mut ranks = vec![0.0_f64; n];
    let mut tie_sum = 0.0_f64;
    let mut start = 0usize;
    while start < n {
        let val = x[order[start]];
        let mut end = start + 1;
        while end < n && x[order[end]] == val {
            end += 1;
        }
        let count = (end - start) as f64;
        if end - start > 1 {
            tie_sum += count * count * count - count;
        }
        let avg_rank = 0.5 * ((start + 1) as f64 + (end as f64));
        for &idx in &order[start..end] {
            ranks[idx] = avg_rank;
        }
        start = end;
    }
    (ranks, tie_sum)
}

/// Compensated arithmetic mean $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$.
///
/// Uses two-pass Neumaier compensation to prevent catastrophic cancellation on
/// large-offset inputs.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty, or
/// [`SoError::NonFiniteInput`] if any observation is `NaN` or infinite.
pub fn mean(x: &[f64]) -> SoResult<f64> {
    validate_non_empty_finite("x", x)?;
    Ok(mean_unchecked(x))
}

/// Weighted arithmetic mean $\bar{x}_w = \frac{\sum w_i x_i}{\sum w_i}$.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `x.len() != weights.len()`,
/// [`SoError::InsufficientObservations`] if empty, [`SoError::NonFiniteInput`]
/// if any entry is non-finite, or [`SoError::InvalidInput`] if any weight is
/// negative or total weight is not strictly positive.
pub fn weighted_mean(x: &[f64], weights: &[f64]) -> SoResult<f64> {
    validate_same_len_finite("weighted_mean", "x", x, "weights", weights, 1)?;
    let mut w_sum = NeumaierSum::new();
    for (idx, &w) in weights.iter().enumerate() {
        if w < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "weighted_mean: weight at index {idx} must be non-negative, got {w}"
            )));
        }
        w_sum.add(w);
    }
    let total_w = w_sum.sum();
    if total_w <= 0.0 {
        return Err(SoError::InvalidInput(
            "weighted_mean: sum of weights must be strictly positive".to_owned(),
        ));
    }
    let mut wx0 = NeumaierSum::new();
    for (&xi, &wi) in x.iter().zip(weights.iter()) {
        wx0.add(wi * xi);
    }
    let m0 = wx0.sum() / total_w;
    let mut corr = NeumaierSum::new();
    for (&xi, &wi) in x.iter().zip(weights.iter()) {
        corr.add(wi * (xi - m0));
    }
    Ok(m0 + corr.sum() / total_w)
}

/// Compensated variance $\frac{1}{n - \mathrm{ddof}} \sum_{i=1}^n (x_i - \bar{x})^2$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.len() <= ddof`, or
/// [`SoError::NonFiniteInput`] if any observation is non-finite.
pub fn variance(x: &[f64], ddof: usize) -> SoResult<f64> {
    validate_min_len_finite("variance", "x", x, ddof.saturating_add(1))?;
    Ok(variance_unchecked(x, ddof))
}

/// Compensated standard deviation $\sqrt{\operatorname{variance}(x, \mathrm{ddof})}$.
///
/// # Errors
///
/// Propagates validation errors from [`variance`].
pub fn std_dev(x: &[f64], ddof: usize) -> SoResult<f64> {
    variance(x, ddof).map(f64::sqrt)
}

/// Weighted variance with optional reliability-weight unbiased denominator.
///
/// - When `reliability_weights == false`: population/frequency formula
///   $\frac{\sum w_i (x_i - \bar{x}_w)^2}{\sum w_i}$.
/// - When `reliability_weights == true`: Kish unbiased reliability-weight formula
///   $\frac{\sum w_i (x_i - \bar{x}_w)^2}{V_1 - V_2 / V_1}$ where $V_1 = \sum w_i$
///   and $V_2 = \sum w_i^2$.
///
/// # Errors
///
/// Returns validation errors from [`weighted_mean`], or [`SoError::InvalidInput`]
/// when `reliability_weights` is `true` and fewer than two positive weights exist.
pub fn weighted_variance(x: &[f64], weights: &[f64], reliability_weights: bool) -> SoResult<f64> {
    let mu = weighted_mean(x, weights)?;
    let mut v1 = NeumaierSum::new();
    let mut v2 = NeumaierSum::new();
    let mut num = NeumaierSum::new();
    for (&xi, &wi) in x.iter().zip(weights.iter()) {
        let d = xi - mu;
        v1.add(wi);
        v2.add(wi * wi);
        num.add(wi * d * d);
    }
    let s1 = v1.sum();
    let denom = if reliability_weights {
        let d = s1 - v2.sum() / s1;
        if d <= 0.0 {
            return Err(SoError::InvalidInput(
                "weighted_variance: reliability weights require at least two positive weights"
                    .to_owned(),
            ));
        }
        d
    } else {
        s1
    };
    Ok((num.sum() / denom).max(0.0))
}

/// Sample skewness matching `scipy.stats.skew(x, bias=bias)`.
///
/// - `bias = true`: $g_1 = m_3 / m_2^{3/2}$.
/// - `bias = false`: adjusted Fisher–Pearson $G_1 = \frac{\sqrt{n(n - 1)}}{n - 2} g_1$ ($n \ge 3$).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 1$ (or $n < 3$ when `bias == false`),
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or [`SoError::InvalidInput`]
/// if the sample has zero variance.
pub fn skewness(x: &[f64], bias: bool) -> SoResult<f64> {
    let min_len = if bias { 1 } else { 3 };
    validate_min_len_finite("skewness", "x", x, min_len)?;
    let mu = mean_unchecked(x);
    let mut s2 = NeumaierSum::new();
    let mut s3 = NeumaierSum::new();
    for &v in x {
        let d = v - mu;
        let d2 = d * d;
        s2.add(d2);
        s3.add(d2 * d);
    }
    let n = x.len() as f64;
    let m2 = s2.sum() / n;
    if m2 <= 0.0 {
        return Err(SoError::InvalidInput(
            "skewness: sample has zero variance".to_owned(),
        ));
    }
    let m3 = s3.sum() / n;
    let g1 = m3 / (m2 * m2.sqrt());
    if bias {
        Ok(g1)
    } else {
        Ok((n * (n - 1.0)).sqrt() / (n - 2.0) * g1)
    }
}

/// Sample kurtosis matching `scipy.stats.kurtosis(x, fisher=fisher, bias=bias)`.
///
/// - `fisher = true`: excess kurtosis (normal $= 0$).
/// - `fisher = false`: Pearson kurtosis (normal $= 3$).
/// - `bias = false`: unbiased adjusted $G_2$ ($n \ge 4$).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 1$ (or $n < 4$ when `bias == false`),
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or [`SoError::InvalidInput`]
/// if the sample has zero variance.
pub fn kurtosis(x: &[f64], fisher: bool, bias: bool) -> SoResult<f64> {
    let min_len = if bias { 1 } else { 4 };
    validate_min_len_finite("kurtosis", "x", x, min_len)?;
    let mu = mean_unchecked(x);
    let mut s2 = NeumaierSum::new();
    let mut s4 = NeumaierSum::new();
    for &v in x {
        let d = v - mu;
        let d2 = d * d;
        s2.add(d2);
        s4.add(d2 * d2);
    }
    let n = x.len() as f64;
    let m2 = s2.sum() / n;
    if m2 <= 0.0 {
        return Err(SoError::InvalidInput(
            "kurtosis: sample has zero variance".to_owned(),
        ));
    }
    let m4 = s4.sum() / n;
    let b2 = m4 / (m2 * m2);
    let excess = if bias {
        b2 - 3.0
    } else {
        ((n * n - 1.0) * b2 - 3.0 * (n - 1.0) * (n - 1.0)) / ((n - 2.0) * (n - 3.0))
    };
    Ok(if fisher { excess } else { excess + 3.0 })
}

/// Sample quantile at probability `q` in `[0, 1]` using Hyndman–Fan method `method`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty,
/// [`SoError::NonFiniteInput`] if `x` or `q` is non-finite, or
/// [`SoError::InvalidInput`] if `q` lies outside `[0, 1]`.
pub fn quantile(x: &[f64], q: f64, method: QuantileMethod) -> SoResult<f64> {
    validate_probability("q", q)?;
    let sorted = sorted_finite("x", x)?;
    Ok(quantile_sorted(&sorted, q, method))
}

/// Evaluate multiple quantiles in `[0, 1]` with a single sort of `x`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty,
/// [`SoError::NonFiniteInput`] if any entry of `x` or `qs` is non-finite, or
/// [`SoError::InvalidInput`] if any probability lies outside `[0, 1]`.
pub fn quantiles(x: &[f64], qs: &[f64], method: QuantileMethod) -> SoResult<Vec<f64>> {
    for &q in qs {
        validate_probability("q", q)?;
    }
    let sorted = sorted_finite("x", x)?;
    Ok(qs
        .iter()
        .map(|&q| quantile_sorted(&sorted, q, method))
        .collect())
}

/// Sample median (equivalent to `quantile(x, 0.5, QuantileMethod::R7)`).
///
/// # Errors
///
/// Propagates validation errors from [`quantile`].
pub fn median(x: &[f64]) -> SoResult<f64> {
    quantile(x, 0.5, QuantileMethod::R7)
}

/// Interquartile range $Q_{0.75} - Q_{0.25}$ using Hyndman–Fan `method`.
///
/// # Errors
///
/// Propagates validation errors from [`quantiles`].
pub fn iqr(x: &[f64], method: QuantileMethod) -> SoResult<f64> {
    let sorted = sorted_finite("x", x)?;
    Ok(quantile_sorted(&sorted, 0.75, method) - quantile_sorted(&sorted, 0.25, method))
}

/// Median absolute deviation $\operatorname{median}(|x_i - \operatorname{median}(x)|)$.
///
/// When `scale_to_normal` is `true`, multiplies by the exact normal consistency
/// constant $1 / \Phi^{-1}(3/4) \approx 1.482602218505602$, matching R `mad()`
/// and `scipy.stats.median_abs_deviation(scale="normal")`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty or
/// [`SoError::NonFiniteInput`] if any entry is non-finite.
pub fn mad(x: &[f64], scale_to_normal: bool) -> SoResult<f64> {
    let sorted = sorted_finite("x", x)?;
    let med = quantile_sorted(&sorted, 0.5, QuantileMethod::R7);
    let mut devs: Vec<f64> = sorted.iter().map(|&v| (v - med).abs()).collect();
    devs.sort_unstable_by(f64::total_cmp);
    let raw = quantile_sorted(&devs, 0.5, QuantileMethod::R7);
    if scale_to_normal {
        Ok(raw / norm_ppf(0.75))
    } else {
        Ok(raw)
    }
}

/// Symmetric trimmed mean discarding `floor(n * proportion_to_cut)` observations
/// from each tail (matching `scipy.stats.trim_mean`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `proportion_to_cut` is outside `[0, 0.5)`,
/// [`SoError::InsufficientObservations`] if `x` is empty or trimming leaves no elements,
/// or [`SoError::NonFiniteInput`] on non-finite input.
pub fn trimmed_mean(x: &[f64], proportion_to_cut: f64) -> SoResult<f64> {
    validate_finite_scalar("proportion_to_cut", proportion_to_cut)?;
    if !(0.0..0.5).contains(&proportion_to_cut) {
        return Err(SoError::InvalidInput(format!(
            "trimmed_mean: proportion_to_cut must lie in [0, 0.5), got {proportion_to_cut}"
        )));
    }
    let sorted = sorted_finite("x", x)?;
    let n = sorted.len();
    let k = ((n as f64) * proportion_to_cut).floor() as usize;
    if 2 * k >= n {
        return Err(SoError::InsufficientObservations {
            context: "trimmed_mean after trimming".to_owned(),
            required: 2 * k + 1,
            actual: n,
        });
    }
    Ok(mean_unchecked(&sorted[k..n - k]))
}

/// Winsorize `x` by clamping the lowest `floor(n * lower_prop)` and highest
/// `floor(n * upper_prop)` order statistics to their boundary values, preserving
/// original element ordering.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if proportions are negative or sum to `>= 1.0`,
/// [`SoError::InsufficientObservations`] if `x` is empty, or [`SoError::NonFiniteInput`]
/// on non-finite inputs.
pub fn winsorize(x: &[f64], lower_prop: f64, upper_prop: f64) -> SoResult<Vec<f64>> {
    validate_finite_scalar("lower_prop", lower_prop)?;
    validate_finite_scalar("upper_prop", upper_prop)?;
    if lower_prop < 0.0 || upper_prop < 0.0 || lower_prop + upper_prop >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "winsorize requires lower_prop >= 0, upper_prop >= 0, lower_prop + upper_prop < 1, got ({lower_prop}, {upper_prop})"
        )));
    }
    let sorted = sorted_finite("x", x)?;
    let n = sorted.len();
    let lo_idx = (((n as f64) * lower_prop).floor() as usize).min(n - 1);
    let hi_drop = (((n as f64) * upper_prop).floor() as usize).min(n - 1);
    let hi_idx = (n - 1 - hi_drop).max(lo_idx);
    let lo_val = sorted[lo_idx];
    let hi_val = sorted[hi_idx];
    Ok(x.iter().map(|&v| v.clamp(lo_val, hi_val)).collect())
}

/// Huber M-estimator of location with fixed normal-consistent MAD scale
/// (matching `MASS::huber` when scale is held at MAD).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty,
/// [`SoError::NonFiniteInput`] on non-finite inputs, [`SoError::InvalidInput`]
/// if `c <= 0`, `tol <= 0`, or `max_iter == 0`, or [`SoError::ConvergenceFailure`]
/// if IRLS does not converge within `max_iter` iterations.
pub fn huber_location(x: &[f64], c: f64, tol: f64, max_iter: usize) -> SoResult<f64> {
    validate_positive("c", c)?;
    validate_positive("tol", tol)?;
    if max_iter == 0 {
        return Err(SoError::InvalidInput(
            "huber_location: max_iter must be at least 1".to_owned(),
        ));
    }
    let sorted = sorted_finite("x", x)?;
    let mut mu = quantile_sorted(&sorted, 0.5, QuantileMethod::R7);
    let mut devs: Vec<f64> = sorted.iter().map(|&v| (v - mu).abs()).collect();
    devs.sort_unstable_by(f64::total_cmp);
    let scale = quantile_sorted(&devs, 0.5, QuantileMethod::R7) / norm_ppf(0.75);
    if scale == 0.0 {
        return Ok(mu);
    }

    for _ in 0..max_iter {
        let mut w_sum = NeumaierSum::new();
        let mut wx_sum = NeumaierSum::new();
        for &xi in x {
            let r = (xi - mu).abs() / scale;
            let w = if r <= c { 1.0 } else { c / r };
            w_sum.add(w);
            wx_sum.add(w * xi);
        }
        let mu_next = wx_sum.sum() / w_sum.sum();
        if (mu_next - mu).abs() <= tol * scale {
            return Ok(mu_next);
        }
        mu = mu_next;
    }

    Err(SoError::ConvergenceFailure {
        algorithm: "huber_location".to_owned(),
        iterations: max_iter,
        detail: format!("step size exceeded tol * scale ({:.3e})", tol * scale),
    })
}

/// Find the 0-based `k`-th smallest value in the union of two sorted virtual slices
/// `L` (length `nl`, values `y[i] - y[i - 1 - a]`) and `R` (length `nr`, values `y[i + b] - y[i]`).
fn kth_distance_from_sorted(y: &[f64], i: usize, k: usize) -> f64 {
    let nl = i;
    let nr = y.len() - i;
    let yi = y[i];
    let target = k + 1;

    let mut lo = target.saturating_sub(nr);
    let mut hi = target.min(nl);
    while lo < hi {
        let a = lo + (hi - lo) / 2;
        let b = target - a;
        let l_right = yi - y[i - 1 - a];
        let r_left = y[i + b - 1] - yi;
        if l_right < r_left {
            lo = a + 1;
        } else {
            hi = a;
        }
    }
    let a = lo;
    let b = target - a;
    let cand_l = if a > 0 {
        yi - y[i - a]
    } else {
        f64::NEG_INFINITY
    };
    let cand_r = if b > 0 {
        y[i + b - 1] - yi
    } else {
        f64::NEG_INFINITY
    };
    cand_l.max(cand_r)
}

/// Rousseeuw & Croux (1993) highly robust $S_n$ scale estimator in $O(n \log n)$ time.
///
/// Computes $S_n = c_n \cdot 1.1926 \cdot \operatorname{lomed}_i \operatorname{himed}_j |x_i - x_j|$
/// with the Croux & Rousseeuw (1992) finite-sample consistency factor $c_n$
/// (matching R `robustbase::Sn(..., finite.corr = TRUE)`). Achieves 50% breakdown point
/// and 58% Gaussian efficiency without requiring symmetry.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.len() < 2`, or
/// [`SoError::NonFiniteInput`] if any observation is non-finite.
pub fn sn_scale(x: &[f64]) -> SoResult<f64> {
    validate_min_len_finite("sn_scale", "x", x, 2)?;
    let mut y = x.to_vec();
    y.sort_unstable_by(f64::total_cmp);
    let n = y.len();

    let hi_idx = n / 2;
    let mut a = Vec::with_capacity(n);
    for i in 0..n {
        a.push(kth_distance_from_sorted(&y, i, hi_idx));
    }
    a.sort_unstable_by(f64::total_cmp);
    let lomed = a[(n - 1) / 2];

    let cn = match n {
        2 => 0.743,
        3 => 1.851,
        4 => 0.954,
        5 => 1.351,
        6 => 0.993,
        7 => 1.198,
        8 => 1.005,
        9 => 1.131,
        _ if !n.is_multiple_of(2) => (n as f64) / ((n as f64) - 0.9),
        _ => 1.0,
    };
    Ok(cn * 1.1926 * lomed)
}

/// Count pairwise differences `y[j] - y[i] <= threshold` ($i < j$) on sorted `y`,
/// also returning `(max_le, min_gt)` for exact endpoint snapping.
fn count_pairwise_diffs_le(y: &[f64], threshold: f64) -> (u64, f64, f64) {
    let n = y.len();
    let mut count = 0u64;
    let mut max_le = f64::NEG_INFINITY;
    let mut min_gt = f64::INFINITY;
    let mut j = 1usize;

    for (i, &yi) in y.iter().enumerate() {
        if j <= i {
            j = i + 1;
        }
        while j < n && y[j] - yi <= threshold {
            j += 1;
        }
        if j > i + 1 {
            count += (j - i - 1) as u64;
            let cand_le = y[j - 1] - yi;
            if cand_le > max_le {
                max_le = cand_le;
            }
        }
        if j < n {
            let cand_gt = y[j] - yi;
            if cand_gt < min_gt {
                min_gt = cand_gt;
            }
        }
    }
    (count, max_le, min_gt)
}

/// Rousseeuw & Croux (1993) highly robust $Q_n$ scale estimator in $O(n \log n)$ time
/// and $O(1)$ extra space beyond sorting.
///
/// Computes $Q_n = d_n \cdot \frac{1}{\sqrt{2}\,\Phi^{-1}(5/8)} \cdot \{|x_i - x_j| : i < j\}_{(k)}$
/// where $h = \lfloor n / 2 \rfloor + 1$ and $k = \binom{h}{2}$, with Croux & Rousseeuw (1992)
/// finite-sample correction $d_n$ (matching R `robustbase::Qn(..., finite.corr = TRUE)`).
/// Achieves 50% breakdown point and 82% Gaussian efficiency.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.len() < 2`, or
/// [`SoError::NonFiniteInput`] if any observation is non-finite.
pub fn qn_scale(x: &[f64]) -> SoResult<f64> {
    validate_min_len_finite("qn_scale", "x", x, 2)?;
    let mut y = x.to_vec();
    y.sort_unstable_by(f64::total_cmp);
    let n = y.len();
    let h = (n / 2 + 1) as u64;
    let k = h * (h - 1) / 2;

    let (cnt0, _, min_pos) = count_pairwise_diffs_le(&y, 0.0);
    let kth_diff = if cnt0 >= k {
        0.0
    } else {
        let mut lo = min_pos;
        let mut hi = y[n - 1] - y[0];
        for _ in 0..64 {
            if lo >= hi {
                break;
            }
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                let (cnt_lo, _, _) = count_pairwise_diffs_le(&y, lo);
                if cnt_lo >= k {
                    hi = lo;
                }
                break;
            }
            let (cnt, max_le, min_gt) = count_pairwise_diffs_le(&y, mid);
            if cnt >= k {
                hi = max_le;
            } else {
                lo = min_gt;
            }
        }
        hi
    };

    let consistency = 1.0 / (SQRT_2 * norm_ppf(0.625));
    let dn = match n {
        2 => 0.399_356,
        3 => 0.993_65,
        4 => 0.513_21,
        5 => 0.844_01,
        6 => 0.612_20,
        7 => 0.858_77,
        8 => 0.669_93,
        9 => 0.873_44,
        10 => 0.720_14,
        11 => 0.889_06,
        12 => 0.757_43,
        _ if !n.is_multiple_of(2) => (n as f64) / ((n as f64) + 1.4),
        _ => (n as f64) / ((n as f64) + 3.8),
    };
    Ok(dn * consistency * kth_diff)
}

/// Assign 1-based ranks to `x` according to [`TieMethod`], matching `scipy.stats.rankdata`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty, or
/// [`SoError::NonFiniteInput`] if any observation is non-finite.
pub fn rank_data(x: &[f64], method: TieMethod) -> SoResult<Vec<f64>> {
    validate_non_empty_finite("x", x)?;
    let n = x.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));

    let mut ranks = vec![0.0_f64; n];
    let mut start = 0usize;
    let mut dense_rank = 0usize;
    while start < n {
        let val = x[order[start]];
        let mut end = start + 1;
        while end < n && x[order[end]] == val {
            end += 1;
        }
        dense_rank += 1;
        match method {
            TieMethod::Average => {
                let r = 0.5 * ((start + 1) as f64 + (end as f64));
                for &idx in &order[start..end] {
                    ranks[idx] = r;
                }
            }
            TieMethod::Min => {
                let r = (start + 1) as f64;
                for &idx in &order[start..end] {
                    ranks[idx] = r;
                }
            }
            TieMethod::Max => {
                let r = end as f64;
                for &idx in &order[start..end] {
                    ranks[idx] = r;
                }
            }
            TieMethod::Dense => {
                let r = dense_rank as f64;
                for &idx in &order[start..end] {
                    ranks[idx] = r;
                }
            }
            TieMethod::Ordinal => {
                for (offset, &idx) in order[start..end].iter().enumerate() {
                    ranks[idx] = (start + offset + 1) as f64;
                }
            }
        }
        start = end;
    }
    Ok(ranks)
}

/// Empirical cumulative distribution function returning `(unique_sorted_values, cdf)`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty, or
/// [`SoError::NonFiniteInput`] if any observation is non-finite.
pub fn ecdf(x: &[f64]) -> SoResult<(Vec<f64>, Vec<f64>)> {
    let sorted = sorted_finite("x", x)?;
    let n = sorted.len();
    let nf = n as f64;
    let mut values = Vec::new();
    let mut cdf = Vec::new();
    let mut i = 0usize;
    while i < n {
        let v = sorted[i];
        let mut end = i + 1;
        while end < n && sorted[end] == v {
            end += 1;
        }
        values.push(v);
        cdf.push((end as f64) / nf);
        i = end;
    }
    Ok((values, cdf))
}

/// Compute a comprehensive [`DescribeSummary`] in one pass over sorted data.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty, or
/// [`SoError::NonFiniteInput`] if any observation is non-finite.
pub fn describe(x: &[f64]) -> SoResult<DescribeSummary> {
    let sorted = sorted_finite("x", x)?;
    let n = sorted.len();
    let (mu, sse) = mean_and_sse(x);
    let var = if n >= 2 { sse / ((n - 1) as f64) } else { 0.0 };
    let q25 = quantile_sorted(&sorted, 0.25, QuantileMethod::R7);
    let med = quantile_sorted(&sorted, 0.50, QuantileMethod::R7);
    let q75 = quantile_sorted(&sorted, 0.75, QuantileMethod::R7);
    let mut devs: Vec<f64> = sorted.iter().map(|&v| (v - med).abs()).collect();
    devs.sort_unstable_by(f64::total_cmp);
    let mad_val = quantile_sorted(&devs, 0.5, QuantileMethod::R7) / norm_ppf(0.75);

    let skew_opt = if n >= 3 && sse > 0.0 {
        skewness(x, false).ok()
    } else {
        None
    };
    let kurt_opt = if n >= 4 && sse > 0.0 {
        kurtosis(x, true, false).ok()
    } else {
        None
    };

    Ok(DescribeSummary {
        count: n,
        mean: mu,
        std: var.sqrt(),
        variance: var,
        min: sorted[0],
        q25,
        median: med,
        q75,
        max: sorted[n - 1],
        iqr: q75 - q25,
        mad: mad_val,
        skewness: skew_opt,
        kurtosis: kurt_opt,
    })
}

#[cfg(test)]
mod tests {
    use so_core::SoRng;

    use super::*;

    #[test]
    fn compensated_moments_resist_catastrophic_cancellation() {
        let base = 1e9;
        let x = [base + 1.0, base + 2.0, base + 3.0, base + 4.0, base + 5.0];
        assert!((mean(&x).unwrap() - (base + 3.0)).abs() < 1e-12);
        assert!((variance(&x, 1).unwrap() - 2.5).abs() < 1e-12);
        assert!((variance(&x, 0).unwrap() - 2.0).abs() < 1e-12);
        assert!((std_dev(&x, 1).unwrap() - 2.5_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn weighted_moments_match_unweighted_for_equal_weights() {
        let x = [2.0, 4.0, 7.0, 11.0];
        let w = [3.0, 3.0, 3.0, 3.0];
        assert!((weighted_mean(&x, &w).unwrap() - mean(&x).unwrap()).abs() < 1e-14);
        assert!(
            (weighted_variance(&x, &w, false).unwrap() - variance(&x, 0).unwrap()).abs() < 1e-14
        );
        assert!(
            (weighted_variance(&x, &w, true).unwrap() - variance(&x, 1).unwrap()).abs() < 1e-14
        );
    }

    #[test]
    fn skewness_and_kurtosis_match_exact_formulas() {
        // Symmetric data -> zero skewness
        let sym = [-2.0, -1.0, 0.0, 1.0, 2.0];
        assert!(skewness(&sym, true).unwrap().abs() < 1e-15);
        assert!(skewness(&sym, false).unwrap().abs() < 1e-15);
        // m2 = 2.0, m4 = (16+1+0+1+16)/5 = 6.8 => b2 = 1.7, excess = -1.3
        assert!((kurtosis(&sym, true, true).unwrap() - (-1.3)).abs() < 1e-14);
        assert!((kurtosis(&sym, false, true).unwrap() - 1.7).abs() < 1e-14);
        // Unbiased G2 = ((24 * 1.7) - 3 * 16) / (3 * 2) = (40.8 - 48.0) / 6 = -1.2
        assert!((kurtosis(&sym, true, false).unwrap() - (-1.2)).abs() < 1e-14);
        assert!((kurtosis(&sym, false, false).unwrap() - 1.8).abs() < 1e-14);

        // Right-skewed sample [1, 2, 2, 3, 10]
        let skew_x = [1.0, 2.0, 2.0, 3.0, 10.0];
        let g1_biased = skewness(&skew_x, true).unwrap();
        let g1_unbiased = skewness(&skew_x, false).unwrap();
        assert!((g1_unbiased - (20.0_f64.sqrt() / 3.0) * g1_biased).abs() < 1e-14);
        assert!(g1_biased > 1.0);
    }

    #[test]
    fn hyndman_fan_quantiles_r1_through_r9_satisfy_definitions() {
        let x = [10.0, 20.0, 30.0, 40.0];
        // Median at p = 0.5: R5..R9 all equal 25.0; R1=20, R2=25, R3=20, R4=20
        assert_eq!(quantile(&x, 0.5, QuantileMethod::R1).unwrap(), 20.0);
        assert_eq!(quantile(&x, 0.5, QuantileMethod::R2).unwrap(), 25.0);
        assert_eq!(quantile(&x, 0.5, QuantileMethod::R3).unwrap(), 20.0);
        assert_eq!(quantile(&x, 0.5, QuantileMethod::R4).unwrap(), 20.0);
        for m in [
            QuantileMethod::R5,
            QuantileMethod::R6,
            QuantileMethod::R7,
            QuantileMethod::R8,
            QuantileMethod::R9,
        ] {
            assert!((quantile(&x, 0.5, m).unwrap() - 25.0).abs() < 1e-14);
        }
        // R7 quartiles on [10, 20, 30, 40]: h(0.25) = 1.75 -> 17.5, h(0.75) = 3.25 -> 32.5
        let qs = quantiles(&x, &[0.25, 0.75], QuantileMethod::R7).unwrap();
        assert!((qs[0] - 17.5).abs() < 1e-14);
        assert!((qs[1] - 32.5).abs() < 1e-14);
        assert!((iqr(&x, QuantileMethod::R7).unwrap() - 15.0).abs() < 1e-14);
    }

    #[test]
    fn robust_estimators_sn_qn_match_brute_force_and_consistency() {
        // Verify O(n log n) Sn and Qn match brute-force O(n^2) definitions on small & tied samples
        for data in [
            vec![1.0_f64, 2.0, 4.0, 7.0, 11.0, 18.0, 29.0],
            vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0],
            vec![-5.0, -2.0, 0.0, 100.0, 1.0, 2.0],
        ] {
            let n = data.len();
            // Brute force Sn
            let mut row_himeds = Vec::with_capacity(n);
            for &xi in &data {
                let mut dists: Vec<f64> = data.iter().map(|&xj| (xi - xj).abs()).collect();
                dists.sort_unstable_by(f64::total_cmp);
                row_himeds.push(dists[n / 2]);
            }
            row_himeds.sort_unstable_by(f64::total_cmp);
            let raw_sn = row_himeds[(n - 1) / 2];
            let cn = match n {
                6 => 0.993,
                7 => 1.198,
                8 => 1.005,
                _ => 1.0,
            };
            assert!(
                (sn_scale(&data).unwrap() - cn * 1.1926 * raw_sn).abs() < 1e-13,
                "Sn mismatch for n={n}"
            );

            // Brute force Qn
            let mut diffs = Vec::new();
            for i in 0..n {
                for j in (i + 1)..n {
                    diffs.push((data[i] - data[j]).abs());
                }
            }
            diffs.sort_unstable_by(f64::total_cmp);
            let h = n / 2 + 1;
            let k = h * (h - 1) / 2;
            let raw_qn = diffs[k - 1];
            let dn = match n {
                6 => 0.612_20,
                7 => 0.858_77,
                8 => 0.669_93,
                _ => 1.0,
            };
            let expected_qn = dn * (1.0 / (SQRT_2 * norm_ppf(0.625))) * raw_qn;
            assert!(
                (qn_scale(&data).unwrap() - expected_qn).abs() < 1e-13,
                "Qn mismatch for n={n}"
            );
        }

        // Gaussian consistency on N(0, 2.5^2)
        let mut rng = SoRng::seed(42);
        let gauss: Vec<f64> = (0..2000).map(|_| 2.5 * rng.standard_normal()).collect();
        assert!((mad(&gauss, true).unwrap() - 2.5).abs() < 0.12);
        assert!((sn_scale(&gauss).unwrap() - 2.5).abs() < 0.12);
        assert!((qn_scale(&gauss).unwrap() - 2.5).abs() < 0.10);

        // Outlier resistance of Huber, trimmed_mean, winsorize
        let mut contaminated = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1000.0];
        let hub = huber_location(&contaminated, 1.345, 1e-10, 100).unwrap();
        assert!((hub - 5.2).abs() < 0.6, "huber={hub}");
        assert!((trimmed_mean(&contaminated, 0.1).unwrap() - 5.5).abs() < 1e-12);
        let w = winsorize(&contaminated, 0.1, 0.1).unwrap();
        assert_eq!(w[0], 2.0);
        assert_eq!(w[9], 9.0);
        contaminated[9] = 10.0;
        let desc = describe(&contaminated).unwrap();
        assert_eq!(desc.count, 10);
        assert!((desc.mean - 5.5).abs() < 1e-14);
        assert!((desc.median - 5.5).abs() < 1e-14);
    }

    #[test]
    fn rank_data_and_ecdf_handle_ties_correctly() {
        let x = [10.0, 30.0, 20.0, 20.0, 40.0];
        assert_eq!(
            rank_data(&x, TieMethod::Average).unwrap(),
            vec![1.0, 4.0, 2.5, 2.5, 5.0]
        );
        assert_eq!(
            rank_data(&x, TieMethod::Min).unwrap(),
            vec![1.0, 4.0, 2.0, 2.0, 5.0]
        );
        assert_eq!(
            rank_data(&x, TieMethod::Max).unwrap(),
            vec![1.0, 4.0, 3.0, 3.0, 5.0]
        );
        assert_eq!(
            rank_data(&x, TieMethod::Dense).unwrap(),
            vec![1.0, 3.0, 2.0, 2.0, 4.0]
        );
        assert_eq!(
            rank_data(&x, TieMethod::Ordinal).unwrap(),
            vec![1.0, 4.0, 2.0, 3.0, 5.0]
        );

        let (vals, probs) = ecdf(&x).unwrap();
        assert_eq!(vals, vec![10.0, 20.0, 30.0, 40.0]);
        assert_eq!(probs, vec![0.2, 0.6, 0.8, 1.0]);
    }
}
