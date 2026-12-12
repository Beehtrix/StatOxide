//! Distribution-free finite-sample conformal prediction for regression and classification.
//!
//! - [`split_conformal_regression`]: Inductive split conformal intervals with exact
//!   $\lceil (n + 1)(1 - \alpha) \rceil$ finite-sample quantile calibration (Lei et al. 2018).
//! - [`cqr_intervals`]: Conformalized Quantile Regression (Romano, Patterson & Candès 2019).
//! - [`jackknife_plus_intervals`]: Out-of-fold Jackknife+ intervals guaranteeing
//!   $\ge 1 - 2\alpha$ coverage without data splitting (Barber et al. 2021).
//! - [`adaptive_prediction_sets`]: Multi-class Adaptive Prediction Sets (APS), both
//!   deterministic and randomized (Romano, Sesia & Candès 2020).

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng};
use so_linalg::{MatRef, validate_finite_mat};

use crate::descriptive::{validate_alpha, validate_non_empty_finite, validate_same_len_finite};

/// Regression prediction intervals returned by [`split_conformal_regression`],
/// [`cqr_intervals`], and [`jackknife_plus_intervals`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConformalIntervals {
    /// Lower interval endpoints for each test observation.
    pub lower: Vec<f64>,
    /// Upper interval endpoints for each test observation.
    pub upper: Vec<f64>,
    /// Global finite-sample calibration quantile $\hat{q}$ (`None` for per-point Jackknife+).
    pub quantile: Option<f64>,
    /// Target miscoverage level $\alpha \in (0, 1)$ (nominal coverage $1 - \alpha$).
    pub alpha: f64,
}

impl ConformalIntervals {
    /// Number of test prediction intervals.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lower.len()
    }

    /// Returns `true` if there are no intervals.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lower.is_empty()
    }

    /// Mean interval width $\frac{1}{m}\sum_{j=1}^m (\mathrm{upper}_j - \mathrm{lower}_j)$.
    #[must_use]
    pub fn mean_width(&self) -> f64 {
        if self.lower.is_empty() {
            return 0.0;
        }
        let total: f64 = self
            .lower
            .iter()
            .zip(self.upper.iter())
            .map(|(&lo, &hi)| hi - lo)
            .sum();
        total / (self.lower.len() as f64)
    }

    /// Empirical coverage fraction $\frac{1}{m}\sum_{j=1}^m \mathbf{1}\{y_j \in [\mathrm{lower}_j, \mathrm{upper}_j]\}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `y_true.len() != self.len()`.
    pub fn coverage(&self, y_true: &[f64]) -> SoResult<f64> {
        if y_true.len() != self.lower.len() {
            return Err(SoError::DimensionMismatch {
                context: "ConformalIntervals::coverage".to_owned(),
                expected: self.lower.len(),
                actual: y_true.len(),
            });
        }
        if y_true.is_empty() {
            return Ok(0.0);
        }
        let covered = self
            .lower
            .iter()
            .zip(self.upper.iter())
            .zip(y_true.iter())
            .filter(|&((&lo, &hi), &y)| y >= lo && y <= hi)
            .count();
        Ok((covered as f64) / (y_true.len() as f64))
    }
}

/// Multi-class conformal prediction sets returned by [`adaptive_prediction_sets`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApsResult {
    /// Predicted label sets (0-based class indices ordered by descending model probability).
    pub sets: Vec<Vec<usize>>,
    /// Finite-sample APS nonconformity quantile $\hat{q}$.
    pub quantile: f64,
    /// Target miscoverage level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Whether randomized tie/boundary smoothing was applied.
    pub randomized: bool,
}

impl ApsResult {
    /// Average cardinality $\frac{1}{m}\sum_{j=1}^m |C(X_j)|$ across test points.
    #[must_use]
    pub fn mean_set_size(&self) -> f64 {
        if self.sets.is_empty() {
            return 0.0;
        }
        let total: usize = self.sets.iter().map(Vec::len).sum();
        (total as f64) / (self.sets.len() as f64)
    }

    /// Empirical coverage fraction $\frac{1}{m}\sum_{j=1}^m \mathbf{1}\{y_j \in C(X_j)\}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `y_true.len() != self.sets.len()`.
    pub fn coverage(&self, y_true: &[usize]) -> SoResult<f64> {
        if y_true.len() != self.sets.len() {
            return Err(SoError::DimensionMismatch {
                context: "ApsResult::coverage".to_owned(),
                expected: self.sets.len(),
                actual: y_true.len(),
            });
        }
        if y_true.is_empty() {
            return Ok(0.0);
        }
        let covered = self
            .sets
            .iter()
            .zip(y_true.iter())
            .filter(|(set, y)| set.contains(y))
            .count();
        Ok((covered as f64) / (y_true.len() as f64))
    }
}

/// Finite-sample exact conformal upper quantile: $\lceil (n + 1)(1 - \alpha) \rceil$-th
/// smallest score in `scores`, or `f64::INFINITY` if $\lceil (n + 1)(1 - \alpha) \rceil > n$.
fn finite_sample_conformal_quantile(scores: &mut [f64], alpha: f64) -> f64 {
    let n = scores.len();
    let raw = ((n + 1) as f64) * (1.0 - alpha);
    let k = ((raw - 1e-12 * raw).ceil().max(1.0)) as usize;
    if k > n {
        return f64::INFINITY;
    }
    scores.sort_unstable_by(f64::total_cmp);
    scores[k - 1]
}

/// Split conformal regression intervals with exact finite-sample marginal coverage
/// $P(Y_{\mathrm{test}} \in [\hat{y} - \hat{q}, \hat{y} + \hat{q}]) \ge 1 - \alpha$
/// under exchangeability (Lei et al. 2018).
///
/// Calibration nonconformity scores are $s_i = |y_i - \hat{y}_i|$, calibrated at order
/// statistic $k = \lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil$ (returning $(-\infty, +\infty)$
/// when $k > n_{\mathrm{cal}}$ so the finite-sample theorem holds unconditionally).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `cal_y.len() != cal_pred.len()`,
/// [`SoError::InsufficientObservations`] if calibration or test slices are empty,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if
/// `alpha` lies outside `(0, 1)`.
pub fn split_conformal_regression(
    cal_y: &[f64],
    cal_pred: &[f64],
    test_pred: &[f64],
    alpha: f64,
) -> SoResult<ConformalIntervals> {
    validate_same_len_finite(
        "split_conformal_regression calibration",
        "cal_y",
        cal_y,
        "cal_pred",
        cal_pred,
        1,
    )?;
    validate_non_empty_finite("test_pred", test_pred)?;
    validate_alpha("alpha", alpha)?;

    let mut scores: Vec<f64> = cal_y
        .iter()
        .zip(cal_pred.iter())
        .map(|(&y, &yh)| (y - yh).abs())
        .collect();
    let q = finite_sample_conformal_quantile(&mut scores, alpha);

    let lower: Vec<f64> = test_pred.iter().map(|&yh| yh - q).collect();
    let upper: Vec<f64> = test_pred.iter().map(|&yh| yh + q).collect();

    Ok(ConformalIntervals {
        lower,
        upper,
        quantile: Some(q),
        alpha,
    })
}

/// Conformalized Quantile Regression (CQR, Romano, Patterson & Candès 2019).
///
/// Calibrates signed nonconformity scores $E_i = \max(\hat{q}_{\mathrm{lo}}(X_i) - Y_i,\ Y_i - \hat{q}_{\mathrm{hi}}(X_i))$
/// at exact level $\lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil$ and outputs adaptive-width
/// heteroskedastic prediction intervals $[\hat{q}_{\mathrm{lo}}(X_{\mathrm{test}}) - \hat{q},\ \hat{q}_{\mathrm{hi}}(X_{\mathrm{test}}) + \hat{q}]$.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] on mismatched calibration or test lengths,
/// [`SoError::InsufficientObservations`] if calibration or test sets are empty,
/// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::InvalidInput`] if
/// `alpha` lies outside `(0, 1)`.
pub fn cqr_intervals(
    cal_y: &[f64],
    cal_q_lo: &[f64],
    cal_q_hi: &[f64],
    test_q_lo: &[f64],
    test_q_hi: &[f64],
    alpha: f64,
) -> SoResult<ConformalIntervals> {
    validate_same_len_finite(
        "cqr_intervals cal_y vs cal_q_lo",
        "cal_y",
        cal_y,
        "cal_q_lo",
        cal_q_lo,
        1,
    )?;
    validate_same_len_finite(
        "cqr_intervals cal_y vs cal_q_hi",
        "cal_y",
        cal_y,
        "cal_q_hi",
        cal_q_hi,
        1,
    )?;
    validate_same_len_finite(
        "cqr_intervals test_q_lo vs test_q_hi",
        "test_q_lo",
        test_q_lo,
        "test_q_hi",
        test_q_hi,
        1,
    )?;
    validate_alpha("alpha", alpha)?;

    let mut scores: Vec<f64> = cal_y
        .iter()
        .zip(cal_q_lo.iter())
        .zip(cal_q_hi.iter())
        .map(|((&y, &lo), &hi)| (lo - y).max(y - hi))
        .collect();
    let q = finite_sample_conformal_quantile(&mut scores, alpha);

    let lower: Vec<f64> = test_q_lo.iter().map(|&lo| lo - q).collect();
    let upper: Vec<f64> = test_q_hi.iter().map(|&hi| hi + q).collect();

    Ok(ConformalIntervals {
        lower,
        upper,
        quantile: Some(q),
        alpha,
    })
}

/// Jackknife+ distribution-free prediction intervals (Barber, Candès, Ramdas & Tibshirani 2021).
///
/// Given leave-one-out absolute training residuals `loo_residuals` ($R_i^{\mathrm{LOO}} = |Y_i - \hat{\mu}_{-i}(X_i)| \ge 0$,
/// length $n$) and the $m \times n$ matrix `loo_test_preds` whose entry `(j, i)` is
/// $\hat{\mu}_{-i}(X_{\mathrm{test}, j})$, computes for each test point $j$:
/// $$\left[q_{n,\alpha}^-\{\hat{\mu}_{-i}(X_{\mathrm{test},j}) - R_i^{\mathrm{LOO}}\},\ q_{n,\alpha}^+\{\hat{\mu}_{-i}(X_{\mathrm{test},j}) + R_i^{\mathrm{LOO}}\}\right],$$
/// guaranteeing finite-sample coverage $\ge 1 - 2\alpha$ without holding out a calibration split.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `loo_residuals` is empty or
/// `loo_test_preds.nrows() == 0`, [`SoError::DimensionMismatch`] if
/// `loo_test_preds.ncols() != loo_residuals.len()`, [`SoError::InvalidInput`] if any
/// residual is negative or `alpha` lies outside `(0, 1)`, or [`SoError::NonFiniteInput`]
/// on non-finite values.
pub fn jackknife_plus_intervals(
    loo_residuals: &[f64],
    loo_test_preds: MatRef<'_, f64>,
    alpha: f64,
) -> SoResult<ConformalIntervals> {
    validate_non_empty_finite("loo_residuals", loo_residuals)?;
    validate_alpha("alpha", alpha)?;
    for (idx, &r) in loo_residuals.iter().enumerate() {
        if r < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "jackknife_plus_intervals: residual at index {idx} must be non-negative, got {r}"
            )));
        }
    }

    let n = loo_residuals.len();
    let m = loo_test_preds.nrows();
    if m == 0 {
        return Err(SoError::InsufficientObservations {
            context: "jackknife_plus_intervals test points".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if loo_test_preds.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: "jackknife_plus_intervals loo_test_preds columns".to_owned(),
            expected: n,
            actual: loo_test_preds.ncols(),
        });
    }
    validate_finite_mat("loo_test_preds", loo_test_preds)?;

    let raw_lo = alpha * ((n + 1) as f64);
    let k_lo = (raw_lo + 1e-12 * raw_lo).floor() as usize; // 1-based; 0 => -inf
    let raw_hi = (1.0 - alpha) * ((n + 1) as f64);
    let k_hi = ((raw_hi - 1e-12 * raw_hi).ceil().max(1.0)) as usize; // 1-based; > n => +inf

    let mut lower = Vec::with_capacity(m);
    let mut upper = Vec::with_capacity(m);
    let mut lo_buf = vec![0.0_f64; n];
    let mut hi_buf = vec![0.0_f64; n];

    for j in 0..m {
        for (i, &ri) in loo_residuals.iter().enumerate() {
            let pred = loo_test_preds[(j, i)];
            lo_buf[i] = pred - ri;
            hi_buf[i] = pred + ri;
        }
        let lo_val = if k_lo == 0 {
            f64::NEG_INFINITY
        } else {
            lo_buf.sort_unstable_by(f64::total_cmp);
            lo_buf[(k_lo - 1).min(n - 1)]
        };
        let hi_val = if k_hi > n {
            f64::INFINITY
        } else {
            hi_buf.sort_unstable_by(f64::total_cmp);
            hi_buf[k_hi - 1]
        };
        lower.push(lo_val);
        upper.push(hi_val);
    }

    Ok(ConformalIntervals {
        lower,
        upper,
        quantile: None,
        alpha,
    })
}

/// Sort class indices `0..k` descending by row `row_idx` probabilities (deterministic tie-break).
fn sorted_class_order(probs: MatRef<'_, f64>, row_idx: usize) -> Vec<usize> {
    let k = probs.ncols();
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| {
        probs[(row_idx, b)]
            .total_cmp(&probs[(row_idx, a)])
            .then_with(|| a.cmp(&b))
    });
    order
}

/// Adaptive Prediction Sets (APS, Romano, Sesia & Candès 2020) for multi-class classification.
///
/// - When `randomized == false`: non-randomized conservative APS with exact coverage $\ge 1 - \alpha$.
/// - When `randomized == true`: randomized boundary smoothing using an explicit deterministic
///   [`SoRng`], achieving exact finite-sample coverage in $[1 - \alpha,\ 1 - \alpha + \frac{1}{n+1})$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if calibration/test rows are empty or
/// `num_classes < 2`, [`SoError::DimensionMismatch`] if row/column dimensions mismatch,
/// [`SoError::InvalidInput`] if any probability is negative, any label is out of range,
/// `alpha` is outside `(0, 1)`, or `randomized == true` with `rng.is_none()`, or
/// [`SoError::NonFiniteInput`] on non-finite probabilities.
pub fn adaptive_prediction_sets(
    cal_probs: MatRef<'_, f64>,
    cal_labels: &[usize],
    test_probs: MatRef<'_, f64>,
    alpha: f64,
    randomized: bool,
    mut rng: Option<&mut SoRng>,
) -> SoResult<ApsResult> {
    validate_alpha("alpha", alpha)?;
    let n_cal = cal_probs.nrows();
    let k = cal_probs.ncols();
    let n_test = test_probs.nrows();
    if n_cal == 0 {
        return Err(SoError::InsufficientObservations {
            context: "adaptive_prediction_sets calibration".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if n_test == 0 {
        return Err(SoError::InsufficientObservations {
            context: "adaptive_prediction_sets test".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if k < 2 {
        return Err(SoError::InvalidInput(format!(
            "adaptive_prediction_sets requires at least 2 classes, got {k}"
        )));
    }
    if cal_labels.len() != n_cal {
        return Err(SoError::DimensionMismatch {
            context: "adaptive_prediction_sets cal_labels".to_owned(),
            expected: n_cal,
            actual: cal_labels.len(),
        });
    }
    if test_probs.ncols() != k {
        return Err(SoError::DimensionMismatch {
            context: "adaptive_prediction_sets test_probs columns".to_owned(),
            expected: k,
            actual: test_probs.ncols(),
        });
    }
    validate_finite_mat("cal_probs", cal_probs)?;
    validate_finite_mat("test_probs", test_probs)?;

    for i in 0..n_cal {
        if cal_labels[i] >= k {
            return Err(SoError::InvalidInput(format!(
                "adaptive_prediction_sets: cal_labels[{i}] = {} >= num_classes ({k})",
                cal_labels[i]
            )));
        }
        for c in 0..k {
            if cal_probs[(i, c)] < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "adaptive_prediction_sets: negative cal_probs at ({i}, {c})"
                )));
            }
        }
    }
    for j in 0..n_test {
        for c in 0..k {
            if test_probs[(j, c)] < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "adaptive_prediction_sets: negative test_probs at ({j}, {c})"
                )));
            }
        }
    }
    if randomized && rng.is_none() {
        return Err(SoError::InvalidInput(
            "adaptive_prediction_sets: randomized APS requires an explicit SoRng".to_owned(),
        ));
    }

    // 1. Calibration APS scores.
    let mut scores = Vec::with_capacity(n_cal);
    for (i, &label) in cal_labels.iter().enumerate() {
        let order = sorted_class_order(cal_probs, i);
        let mut cum = 0.0_f64;
        for c in order {
            let p_c = cal_probs[(i, c)];
            if c == label {
                let score = if randomized {
                    let u = rng.as_deref_mut().map_or(1.0, SoRng::next_f64);
                    cum + u * p_c
                } else {
                    cum + p_c
                };
                scores.push(score);
                break;
            }
            cum += p_c;
        }
    }

    let q_hat = finite_sample_conformal_quantile(&mut scores, alpha);

    // 2. Test prediction sets.
    let mut sets = Vec::with_capacity(n_test);
    for j in 0..n_test {
        let order = sorted_class_order(test_probs, j);
        let u_test = if randomized {
            rng.as_deref_mut().map_or(1.0, SoRng::next_f64)
        } else {
            1.0
        };
        let mut pred_set = Vec::new();
        let mut cum = 0.0_f64;

        if !q_hat.is_finite() {
            pred_set.extend(order);
        } else if randomized {
            for c in order {
                let p_c = test_probs[(j, c)];
                let score_c = cum + u_test * p_c;
                if score_c <= q_hat {
                    pred_set.push(c);
                }
                cum += p_c;
                if cum > q_hat {
                    break;
                }
            }
        } else {
            for c in order {
                let p_c = test_probs[(j, c)];
                pred_set.push(c);
                cum += p_c;
                if cum >= q_hat {
                    break;
                }
            }
        }
        sets.push(pred_set);
    }

    Ok(ApsResult {
        sets,
        quantile: q_hat,
        alpha,
        randomized,
    })
}

#[cfg(test)]
mod tests {
    use so_linalg::Mat;

    use super::*;

    #[test]
    fn split_conformal_and_cqr_achieve_finite_sample_coverage() {
        let mut rng = SoRng::seed(2026);
        let n_cal = 500;
        let n_test = 1000;
        // Heavy-tailed Student-like heteroskedastic noise: y = 2x + (1 + |x|) * noise
        let draw_xy = |r: &mut SoRng| {
            let x = r.standard_normal();
            let scale = 1.0 + x.abs();
            let y = 2.0 * x + scale * r.standard_normal();
            (x, y, scale)
        };

        let mut cal_y = Vec::with_capacity(n_cal);
        let mut cal_pred = Vec::with_capacity(n_cal);
        let mut cal_q_lo = Vec::with_capacity(n_cal);
        let mut cal_q_hi = Vec::with_capacity(n_cal);
        for _ in 0..n_cal {
            let (x, y, s) = draw_xy(&mut rng);
            cal_y.push(y);
            cal_pred.push(2.0 * x);
            cal_q_lo.push(2.0 * x - 1.2 * s);
            cal_q_hi.push(2.0 * x + 1.2 * s);
        }

        let mut test_y = Vec::with_capacity(n_test);
        let mut test_pred = Vec::with_capacity(n_test);
        let mut test_q_lo = Vec::with_capacity(n_test);
        let mut test_q_hi = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let (x, y, s) = draw_xy(&mut rng);
            test_y.push(y);
            test_pred.push(2.0 * x);
            test_q_lo.push(2.0 * x - 1.2 * s);
            test_q_hi.push(2.0 * x + 1.2 * s);
        }

        let sc = split_conformal_regression(&cal_y, &cal_pred, &test_pred, 0.10).unwrap();
        let cov_sc = sc.coverage(&test_y).unwrap();
        assert!((0.86..=0.95).contains(&cov_sc), "split cov={cov_sc}");

        let cqr =
            cqr_intervals(&cal_y, &cal_q_lo, &cal_q_hi, &test_q_lo, &test_q_hi, 0.10).unwrap();
        let cov_cqr = cqr.coverage(&test_y).unwrap();
        assert!((0.86..=0.95).contains(&cov_cqr), "cqr cov={cov_cqr}");
        // CQR adapts to heteroskedasticity and produces tighter average intervals than constant-width split conformal!
        assert!(
            cqr.mean_width() < sc.mean_width(),
            "CQR width {} >= Split width {}",
            cqr.mean_width(),
            sc.mean_width()
        );
    }

    #[test]
    fn jackknife_plus_and_aps_verify_coverage_bounds() {
        let mut rng = SoRng::seed(314);
        let n = 60;
        let m = 200;
        let y_train: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let sum_y: f64 = y_train.iter().sum();
        // LOO mean predictor: mu_{-i} = (sum_y - y_i) / (n - 1)
        let loo_preds: Vec<f64> = y_train
            .iter()
            .map(|&yi| (sum_y - yi) / ((n - 1) as f64))
            .collect();
        let loo_resids: Vec<f64> = y_train
            .iter()
            .zip(loo_preds.iter())
            .map(|(&yi, &pi)| (yi - pi).abs())
            .collect();
        let loo_test = Mat::from_fn(m, n, |_, i| loo_preds[i]);
        let y_test: Vec<f64> = (0..m).map(|_| rng.standard_normal()).collect();

        let jp = jackknife_plus_intervals(&loo_resids, loo_test.as_ref(), 0.10).unwrap();
        let cov_jp = jp.coverage(&y_test).unwrap();
        assert!(cov_jp >= 0.80, "jackknife+ cov={cov_jp}");

        // 3-class APS (deterministic & randomized)
        let k = 3;
        let n_cal = 400;
        let n_test = 600;
        let sample_class_probs = |r: &mut SoRng| -> ([f64; 3], usize) {
            let logits = [
                r.standard_normal(),
                r.standard_normal(),
                r.standard_normal(),
            ];
            let max_l = logits[0].max(logits[1]).max(logits[2]);
            let exps = [
                (logits[0] - max_l).exp(),
                (logits[1] - max_l).exp(),
                (logits[2] - max_l).exp(),
            ];
            let s = exps[0] + exps[1] + exps[2];
            let p = [exps[0] / s, exps[1] / s, exps[2] / s];
            let u = r.next_f64();
            let y = if u < p[0] {
                0
            } else if u < p[0] + p[1] {
                1
            } else {
                2
            };
            (p, y)
        };

        let mut cal_p = Mat::<f64>::zeros(n_cal, k);
        let mut cal_y = Vec::with_capacity(n_cal);
        for i in 0..n_cal {
            let (p, y) = sample_class_probs(&mut rng);
            for c in 0..k {
                cal_p[(i, c)] = p[c];
            }
            cal_y.push(y);
        }
        let mut test_p = Mat::<f64>::zeros(n_test, k);
        let mut test_y = Vec::with_capacity(n_test);
        for j in 0..n_test {
            let (p, y) = sample_class_probs(&mut rng);
            for c in 0..k {
                test_p[(j, c)] = p[c];
            }
            test_y.push(y);
        }

        let aps_det =
            adaptive_prediction_sets(cal_p.as_ref(), &cal_y, test_p.as_ref(), 0.10, false, None)
                .unwrap();
        let cov_det = aps_det.coverage(&test_y).unwrap();
        assert!(cov_det >= 0.87, "APS det cov={cov_det}");

        let mut aps_rng = SoRng::seed(999);
        let aps_rand = adaptive_prediction_sets(
            cal_p.as_ref(),
            &cal_y,
            test_p.as_ref(),
            0.10,
            true,
            Some(&mut aps_rng),
        )
        .unwrap();
        let cov_rand = aps_rand.coverage(&test_y).unwrap();
        assert!((0.85..=0.95).contains(&cov_rand), "APS rand cov={cov_rand}");
        assert!(aps_rand.mean_set_size() <= aps_det.mean_set_size() + 0.05);
    }
}
