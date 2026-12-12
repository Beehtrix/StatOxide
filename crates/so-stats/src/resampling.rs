//! Deterministic Rayon-parallel resampling methods: nonparametric bootstrap
//! (Percentile, Basic, BCa, and Studentized), leave-one-out jackknife, and
//! two-sample / paired / correlation permutation tests.
//!
//! Every parallel routine splits per-replicate RNG streams via [`SoRng::split_stream`],
//! guaranteeing bit-identical results across thread counts and CPU schedules.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{Alternative, ConfInt, HypothesisTest, SoError, SoResult, SoRng};
use so_special::{NeumaierSum, norm_cdf, norm_ppf};

use crate::correlation::pearson_r_raw;
use crate::descriptive::{
    QuantileMethod, mean_and_sse, mean_unchecked, quantile_sorted, validate_alpha,
    validate_min_len_finite, validate_non_empty_finite, validate_same_len_finite,
};

/// Confidence interval construction method for [`bootstrap_ci`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BootstrapMethod {
    /// Efron's percentile interval $[Q_{\alpha/2}(\theta^*), Q_{1-\alpha/2}(\theta^*)]$.
    Percentile,
    /// Basic (reverse-percentile / pivotal) interval $[2\hat{\theta} - Q_{1-\alpha/2}, 2\hat{\theta} - Q_{\alpha/2}]$.
    Basic,
    /// Efron (1987) bias-corrected and accelerated (BCa) interval with exact jackknife acceleration.
    #[default]
    Bca,
    /// Bootstrap-$t$ (studentized) pivotal interval using nested SE estimation.
    Studentized,
}

/// Output of [`bootstrap_ci`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BootstrapResult {
    /// Observed statistic $\hat{\theta}$ evaluated on the original sample.
    pub estimate: f64,
    /// Bootstrap bias estimate $\bar{\theta}^* - \hat{\theta}$.
    pub bias: f64,
    /// Bootstrap standard error (sample SD of replicates, `ddof = 1`).
    pub std_error: f64,
    /// Constructed confidence interval at the requested confidence level.
    pub conf_int: ConfInt,
    /// Interval construction method used.
    pub method: BootstrapMethod,
    /// Number of bootstrap replicates $B$.
    pub n_boot: usize,
    /// All $B$ deterministic bootstrap replicate values in replicate index order.
    pub replicates: Vec<f64>,
}

/// Output of [`jackknife`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JackknifeResult {
    /// Observed statistic $\hat{\theta}$ evaluated on the full sample.
    pub estimate: f64,
    /// Quenouille–Tukey jackknife bias estimate $(n - 1)(\bar{\theta}_{(\cdot)} - \hat{\theta})$.
    pub bias: f64,
    /// Bias-corrected jackknife estimator $n\hat{\theta} - (n - 1)\bar{\theta}_{(\cdot)}$.
    pub bias_corrected_estimate: f64,
    /// Jackknife standard error $\sqrt{\frac{n - 1}{n}\sum_i (\hat{\theta}_{(-i)} - \bar{\theta}_{(\cdot)})^2}$.
    pub std_error: f64,
    /// Leave-one-out replicate values $\hat{\theta}_{(-i)}$ for $i = 0 \dots n - 1$.
    pub leave_one_out: Vec<f64>,
    /// Tukey pseudo-values $\tilde{\theta}_i = n\hat{\theta} - (n - 1)\hat{\theta}_{(-i)}$.
    pub pseudo_values: Vec<f64>,
}

/// Design structure for [`permutation_test`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermutationKind {
    /// Independent two-sample difference-in-means permutation test ($\bar{x} - \bar{y}$).
    #[default]
    TwoSample,
    /// Paired sign-flip randomization test on mean difference $\overline{x - y}$.
    Paired,
    /// Exact shuffle test of Pearson correlation $r(x, y)$.
    Correlation,
}

/// Leave-one-out jackknife bias, standard error, and Tukey pseudo-values.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `data.len() < 2`,
/// [`SoError::NonFiniteInput`] if `data` contains non-finite values, or
/// [`SoError::NumericalInstability`] if `statistic` returns a non-finite value.
pub fn jackknife<F>(data: &[f64], statistic: F) -> SoResult<JackknifeResult>
where
    F: Fn(&[f64]) -> f64,
{
    validate_min_len_finite("jackknife", "data", data, 2)?;
    let n = data.len();
    let nf = n as f64;
    let estimate = statistic(data);
    if !estimate.is_finite() {
        return Err(SoError::NumericalInstability(
            "jackknife: statistic returned non-finite value on full sample".to_owned(),
        ));
    }

    let mut leave_one_out = Vec::with_capacity(n);
    let mut sub = Vec::with_capacity(n - 1);
    for drop_idx in 0..n {
        sub.clear();
        sub.extend_from_slice(&data[..drop_idx]);
        sub.extend_from_slice(&data[drop_idx + 1..]);
        let val = statistic(&sub);
        if !val.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "jackknife: statistic returned non-finite value when omitting index {drop_idx}"
            )));
        }
        leave_one_out.push(val);
    }

    let (loo_mean, loo_sse) = mean_and_sse(&leave_one_out);
    let bias = (nf - 1.0) * (loo_mean - estimate);
    let bias_corrected_estimate = estimate - bias;
    let std_error = (((nf - 1.0) / nf) * loo_sse).sqrt();
    let pseudo_values: Vec<f64> = leave_one_out
        .iter()
        .map(|&v| nf * estimate - (nf - 1.0) * v)
        .collect();

    Ok(JackknifeResult {
        estimate,
        bias,
        bias_corrected_estimate,
        std_error,
        leave_one_out,
        pseudo_values,
    })
}

/// Compute a fast within-replicate SE for studentized bootstrap (exact jackknife for $n \le 60$,
/// nested 50-draw bootstrap using the replicate's child stream for $n > 60$).
fn inner_se<F>(sample: &[f64], statistic: &F, rng: &mut SoRng) -> SoResult<f64>
where
    F: Fn(&[f64]) -> f64,
{
    let n = sample.len();
    if n <= 60 {
        return Ok(jackknife(sample, statistic)?.std_error);
    }
    const M_INNER: usize = 50;
    let mut inner_vals = Vec::with_capacity(M_INNER);
    let mut buf = vec![0.0_f64; n];
    for _ in 0..M_INNER {
        let idxs = rng.sample_indices_with_replacement(n, n)?;
        for (slot, &idx) in buf.iter_mut().zip(idxs.iter()) {
            *slot = sample[idx];
        }
        let v = statistic(&buf);
        if !v.is_finite() {
            return Err(SoError::NumericalInstability(
                "bootstrap_ci (studentized): inner statistic returned non-finite value".to_owned(),
            ));
        }
        inner_vals.push(v);
    }
    let (_, sse) = mean_and_sse(&inner_vals);
    Ok((sse / ((M_INNER - 1) as f64)).sqrt())
}

/// Deterministic Rayon-parallel nonparametric bootstrap confidence interval.
///
/// Replicate `b` uses `SoRng::seed(seed).split_stream(b as u64)`, guaranteeing bitwise
/// reproducibility regardless of `RAYON_NUM_THREADS`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `data.len() < 2`,
/// [`SoError::InvalidInput`] if `n_boot < 10` or `confidence_level` lies outside `(0, 1)`,
/// [`SoError::NonFiniteInput`] on non-finite input, or [`SoError::NumericalInstability`] if
/// `statistic` yields non-finite values.
pub fn bootstrap_ci<F>(
    data: &[f64],
    statistic: F,
    n_boot: usize,
    confidence_level: f64,
    method: BootstrapMethod,
    seed: u64,
) -> SoResult<BootstrapResult>
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    validate_min_len_finite("bootstrap_ci", "data", data, 2)?;
    validate_alpha("confidence_level", confidence_level)?;
    if n_boot < 10 {
        return Err(SoError::InvalidInput(format!(
            "bootstrap_ci requires n_boot >= 10, got {n_boot}"
        )));
    }

    let n = data.len();
    let estimate = statistic(data);
    if !estimate.is_finite() {
        return Err(SoError::NumericalInstability(
            "bootstrap_ci: statistic returned non-finite value on original sample".to_owned(),
        ));
    }

    let parent = SoRng::seed(seed);
    let alpha = 1.0 - confidence_level;
    let half_alpha = 0.5 * alpha;

    let (replicates, t_pivots) = if method == BootstrapMethod::Studentized {
        let pairs: Vec<(f64, f64)> = (0..n_boot)
            .into_par_iter()
            .map(|b| -> SoResult<(f64, f64)> {
                let mut rng = parent.split_stream(b as u64);
                let idxs = rng.sample_indices_with_replacement(n, n)?;
                let sample: Vec<f64> = idxs.iter().map(|&idx| data[idx]).collect();
                let val = statistic(&sample);
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "bootstrap_ci: statistic returned non-finite value on replicate".to_owned(),
                    ));
                }
                let se_b = inner_se(&sample, &statistic, &mut rng)?;
                let t_val = if se_b > 0.0 {
                    (val - estimate) / se_b
                } else {
                    0.0
                };
                Ok((val, t_val))
            })
            .collect::<SoResult<Vec<_>>>()?;
        let mut reps = Vec::with_capacity(n_boot);
        let mut pivs = Vec::with_capacity(n_boot);
        for (v, t) in pairs {
            reps.push(v);
            pivs.push(t);
        }
        (reps, Some(pivs))
    } else {
        let reps: Vec<f64> = (0..n_boot)
            .into_par_iter()
            .map(|b| -> SoResult<f64> {
                let mut rng = parent.split_stream(b as u64);
                let idxs = rng.sample_indices_with_replacement(n, n)?;
                let sample: Vec<f64> = idxs.iter().map(|&idx| data[idx]).collect();
                let val = statistic(&sample);
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "bootstrap_ci: statistic returned non-finite value on replicate".to_owned(),
                    ));
                }
                Ok(val)
            })
            .collect::<SoResult<Vec<_>>>()?;
        (reps, None)
    };

    let (rep_mean, rep_sse) = mean_and_sse(&replicates);
    let bias = rep_mean - estimate;
    let std_error = (rep_sse / ((n_boot - 1) as f64)).sqrt();

    let mut sorted = replicates.clone();
    sorted.sort_unstable_by(f64::total_cmp);

    let (lo, hi) = if sorted[0] == sorted[n_boot - 1] {
        (estimate, estimate)
    } else {
        match method {
            BootstrapMethod::Percentile => (
                quantile_sorted(&sorted, half_alpha, QuantileMethod::R7),
                quantile_sorted(&sorted, 1.0 - half_alpha, QuantileMethod::R7),
            ),
            BootstrapMethod::Basic => {
                let q_lo = quantile_sorted(&sorted, half_alpha, QuantileMethod::R7);
                let q_hi = quantile_sorted(&sorted, 1.0 - half_alpha, QuantileMethod::R7);
                (2.0 * estimate - q_hi, 2.0 * estimate - q_lo)
            }
            BootstrapMethod::Bca => {
                let below = replicates.iter().filter(|&&v| v < estimate).count() as f64;
                let bf = n_boot as f64;
                let prop = (below / bf).clamp(0.5 / bf, 1.0 - 0.5 / bf);
                let z0 = norm_ppf(prop);

                let jk = jackknife(data, &statistic)?;
                let loo_mean = mean_unchecked(&jk.leave_one_out);
                let mut sum2 = NeumaierSum::new();
                let mut sum3 = NeumaierSum::new();
                for &v in &jk.leave_one_out {
                    let d = loo_mean - v;
                    let d2 = d * d;
                    sum2.add(d2);
                    sum3.add(d2 * d);
                }
                let s2 = sum2.sum();
                let acc = if s2 > 0.0 {
                    sum3.sum() / (6.0 * s2 * s2.sqrt())
                } else {
                    0.0
                };

                let adj_alpha = |z: f64| -> f64 {
                    let num = z0 + z;
                    let den = 1.0 - acc * num;
                    if den.abs() <= 1e-12 {
                        norm_cdf(z0 + z)
                    } else {
                        norm_cdf(z0 + num / den)
                    }
                };
                let z_lo = norm_ppf(half_alpha);
                let z_hi = norm_ppf(1.0 - half_alpha);
                let a1 = adj_alpha(z_lo);
                let a2 = adj_alpha(z_hi);
                let p_lo = a1.min(a2).clamp(0.0, 1.0);
                let p_hi = a1.max(a2).clamp(0.0, 1.0);
                (
                    quantile_sorted(&sorted, p_lo, QuantileMethod::R7),
                    quantile_sorted(&sorted, p_hi, QuantileMethod::R7),
                )
            }
            BootstrapMethod::Studentized => {
                let se_hat = jackknife(data, &statistic)?.std_error;
                let effective_se = if se_hat > 0.0 { se_hat } else { std_error };
                let mut pivs = t_pivots.unwrap_or_default();
                pivs.sort_unstable_by(f64::total_cmp);
                let q_lo = quantile_sorted(&pivs, half_alpha, QuantileMethod::R7);
                let q_hi = quantile_sorted(&pivs, 1.0 - half_alpha, QuantileMethod::R7);
                (
                    estimate - q_hi * effective_se,
                    estimate - q_lo * effective_se,
                )
            }
        }
    };

    let conf_int = ConfInt::new(lo.min(hi), lo.max(hi), confidence_level)?;
    Ok(BootstrapResult {
        estimate,
        bias,
        std_error,
        conf_int,
        method,
        n_boot,
        replicates,
    })
}

/// Deterministic Rayon-parallel permutation test supporting independent two-sample,
/// paired sign-flip, and correlation randomization designs.
///
/// Computes exact Phipson–Smyth (2010) Monte Carlo p-values $(1 + \#\{\text{extreme}\}) / (B + 1)$
/// using independent child RNG streams (`SoRng::seed(seed).split_stream(b as u64)`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `n_perm == 0` or correlation inputs are constant,
/// [`SoError::DimensionMismatch`] for paired/correlation length mismatch,
/// [`SoError::InsufficientObservations`] if samples are too small, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn permutation_test(
    x: &[f64],
    y: &[f64],
    kind: PermutationKind,
    alt: Alternative,
    n_perm: usize,
    seed: u64,
) -> SoResult<HypothesisTest> {
    if n_perm == 0 {
        return Err(SoError::InvalidInput(
            "permutation_test requires n_perm >= 1".to_owned(),
        ));
    }
    let parent = SoRng::seed(seed);

    let (test_name, t_obs, extreme_count) = match kind {
        PermutationKind::TwoSample => {
            validate_non_empty_finite("x", x)?;
            validate_non_empty_finite("y", y)?;
            let n1 = x.len();
            let n2 = y.len();
            let total = n1 + n2;
            let nf1 = n1 as f64;
            let nf2 = n2 as f64;
            let obs = mean_unchecked(x) - mean_unchecked(y);
            let mut pooled = Vec::with_capacity(total);
            pooled.extend_from_slice(x);
            pooled.extend_from_slice(y);
            let total_sum = NeumaierSum::from_slice(&pooled).sum();
            let tol = 1e-12 * obs.abs().max(1.0);

            let count: usize = (0..n_perm)
                .into_par_iter()
                .map(|b| -> SoResult<usize> {
                    let mut rng = parent.split_stream(b as u64);
                    let chosen = rng.sample_indices_without_replacement(total, n1)?;
                    let mut s1 = NeumaierSum::new();
                    for &idx in &chosen {
                        s1.add(pooled[idx]);
                    }
                    let sum1 = s1.sum();
                    let diff = sum1 / nf1 - (total_sum - sum1) / nf2;
                    let hit = match alt {
                        Alternative::Greater => diff >= obs - tol,
                        Alternative::Less => diff <= obs + tol,
                        Alternative::TwoSided => diff.abs() >= obs.abs() - tol,
                    };
                    Ok(usize::from(hit))
                })
                .try_reduce(|| 0usize, |a, b| Ok(a + b))?;
            ("Two-sample permutation test", obs, count)
        }
        PermutationKind::Paired => {
            validate_same_len_finite("permutation_test (paired)", "x", x, "y", y, 1)?;
            let diffs: Vec<f64> = x.iter().zip(y.iter()).map(|(&a, &b)| a - b).collect();
            let nf = diffs.len() as f64;
            let obs = mean_unchecked(&diffs);
            let tol = 1e-12 * obs.abs().max(1.0);

            let count: usize = (0..n_perm)
                .into_par_iter()
                .map(|b| {
                    let mut rng = parent.split_stream(b as u64);
                    let mut s = NeumaierSum::new();
                    for &d in &diffs {
                        if (rng.next_u64() & 1) == 0 {
                            s.add(d);
                        } else {
                            s.add(-d);
                        }
                    }
                    let stat = s.sum() / nf;
                    let hit = match alt {
                        Alternative::Greater => stat >= obs - tol,
                        Alternative::Less => stat <= obs + tol,
                        Alternative::TwoSided => stat.abs() >= obs.abs() - tol,
                    };
                    usize::from(hit)
                })
                .sum();
            ("Paired sign-flip permutation test", obs, count)
        }
        PermutationKind::Correlation => {
            validate_same_len_finite("permutation_test (correlation)", "x", x, "y", y, 3)?;
            let obs = pearson_r_raw(x, y)?;
            let tol = 1e-12;

            let count: usize = (0..n_perm)
                .into_par_iter()
                .map(|b| -> SoResult<usize> {
                    let mut rng = parent.split_stream(b as u64);
                    let mut y_perm = y.to_vec();
                    rng.shuffle(&mut y_perm);
                    let r_perm = pearson_r_raw(x, &y_perm)?;
                    let hit = match alt {
                        Alternative::Greater => r_perm >= obs - tol,
                        Alternative::Less => r_perm <= obs + tol,
                        Alternative::TwoSided => r_perm.abs() >= obs.abs() - tol,
                    };
                    Ok(usize::from(hit))
                })
                .try_reduce(|| 0usize, |a, b| Ok(a + b))?;
            ("Correlation permutation test", obs, count)
        }
    };

    let p_value = ((extreme_count + 1) as f64) / ((n_perm + 1) as f64);
    Ok(HypothesisTest {
        test_name: test_name.to_owned(),
        statistic: t_obs,
        p_value: p_value.clamp(0.0, 1.0),
        df: None,
        alternative: alt,
        estimate: Some(t_obs),
        null_value: Some(0.0),
        conf_int: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_is_bit_reproducible_and_all_four_methods_cover_true_mean() {
        let mut rng = SoRng::seed(2026);
        let data: Vec<f64> = (0..80).map(|_| 5.0 + 2.0 * rng.standard_normal()).collect();

        let b1 = bootstrap_ci(&data, mean_unchecked, 500, 0.95, BootstrapMethod::Bca, 77).unwrap();
        let b2 = bootstrap_ci(&data, mean_unchecked, 500, 0.95, BootstrapMethod::Bca, 77).unwrap();
        assert_eq!(b1.replicates, b2.replicates);
        assert_eq!(b1.conf_int, b2.conf_int);

        for method in [
            BootstrapMethod::Percentile,
            BootstrapMethod::Basic,
            BootstrapMethod::Bca,
            BootstrapMethod::Studentized,
        ] {
            let res = bootstrap_ci(&data, mean_unchecked, 400, 0.95, method, 77).unwrap();
            assert!(
                res.conf_int.contains(5.0),
                "{method:?} CI {:?} missed true mean 5.0",
                res.conf_int
            );
        }
    }

    #[test]
    fn jackknife_removes_biased_variance_bias_exactly() {
        // For biased variance s_n^2 = (n-1)/n * s^2, jackknife bias-corrected estimate equals exact s^2!
        let data = [2.0, 5.0, 7.0, 11.0, 14.0, 19.0];
        let biased_var = |s: &[f64]| {
            let (_, sse) = mean_and_sse(s);
            sse / (s.len() as f64)
        };
        let jk = jackknife(&data, biased_var).unwrap();
        let exact_unbiased = crate::descriptive::variance(&data, 1).unwrap();
        assert!((jk.bias_corrected_estimate - exact_unbiased).abs() < 1e-12);
    }

    #[test]
    fn permutation_tests_are_deterministic_and_detect_effects() {
        let x = [10.0, 11.2, 12.1, 10.8, 11.5, 12.4, 11.9, 10.7];
        let y = [1.2, 2.0, 1.5, 1.8, 2.3, 1.1, 1.9, 2.1];

        let p1 = permutation_test(
            &x,
            &y,
            PermutationKind::TwoSample,
            Alternative::Greater,
            500,
            42,
        )
        .unwrap();
        let p2 = permutation_test(
            &x,
            &y,
            PermutationKind::TwoSample,
            Alternative::Greater,
            500,
            42,
        )
        .unwrap();
        assert_eq!(p1, p2);
        assert!(p1.p_value < 0.01);

        let pp = permutation_test(
            &x,
            &y,
            PermutationKind::Paired,
            Alternative::Greater,
            500,
            42,
        )
        .unwrap();
        assert!(pp.p_value < 0.01);

        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let b = [1.1, 2.2, 2.9, 4.1, 5.2, 5.8, 7.1, 8.3];
        let pc = permutation_test(
            &a,
            &b,
            PermutationKind::Correlation,
            Alternative::Greater,
            500,
            42,
        )
        .unwrap();
        assert!(pc.p_value < 0.01);
    }
}
