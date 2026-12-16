//! Deterministic one-way group aggregation and accurate compensated/exact summation primitives.
//!
//! Shared by cluster-robust / Driscoll–Kraay covariance aggregation in `so-reg`
//! and unit/cluster influence-function reductions in `so-infer`.
//!
//! # Numerical Accuracy
//!
//! Summation runs a fast single-pass Neumaier compensated loop while tracking the
//! absolute magnitude sum $\sum |x_i|$ and element count per group. Whenever a group
//! exhibits high cancellation risk (including any nonzero input summing to zero,
//! near-cancellation where Neumaier's second-order error bound is no longer negligible,
//! or intermediate overflow), that group is re-evaluated with an internal `ExactAccumulator`: a
//! 2176-bit fixed-point exact integer superaccumulator (34 `u64` words each for positive
//! and negative sums, exact in units of $2^{-1074}$) followed by a single correctly rounded
//! IEEE-754 round-to-nearest-even conversion. This eliminates all cross-bucket cancellation
//! artifacts across the entire finite `f64` domain while keeping $O(N + G)$ fast-path speed
//! on well-conditioned data.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use faer::{Mat, MatRef};
use so_core::{SoError, SoResult};

/// Number of 64-bit limbs per sign in [`ExactAccumulator`].
///
/// Every finite binary64 is an exact integer multiple of $2^{-1074}$ with magnitude strictly
/// below $2^{2098}$ units. Summing up to $2^{64} - 1$ finite terms requires strictly fewer
/// than $2098 + 64 = 2162$ bits; 34 `u64` words provide 2176 bits with zero overflow risk.
const ACC_WORDS: usize = 34;

/// Conservative condition-number ceiling for accepting the fast Neumaier pass directly.
const MAX_FAST_CONDITION: f64 = 1e6;

/// Exact powers of 2 used to keep `two_sum` free of overflow and subnormal low-bit loss.
const MEAN_HUGE_SCALE_DOWN: f64 = f64::from_bits(((1023 - 64) as u64) << 52); // 2^-64
const MEAN_HUGE_SCALE_UP: f64 = f64::from_bits(((1023 + 64) as u64) << 52); // 2^64
const MEAN_TINY_SCALE_UP: f64 = f64::from_bits(((1023 + 500) as u64) << 52); // 2^500
const MEAN_TINY_SCALE_DOWN: f64 = f64::from_bits(((1023 - 500) as u64) << 52); // 2^-500
const MEAN_TINY_THRESHOLD: f64 = f64::from_bits(((1023 - 900) as u64) << 52); // 2^-900

/// Knuth's error-free floating-point sum `(hi, lo)` satisfying `a + b = hi + lo` exactly in
/// real arithmetic whenever no overflow or subnormal underflow occurs.
#[inline]
#[must_use]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let hi = a + b;
    let t = hi - a;
    let lo = (a - (hi - t)) + (b - t);
    (hi, lo)
}

/// Add two normalized double-double scalars `(a_hi + a_lo) + (b_hi + b_lo)`, returning
/// `((res_hi, res_lo), step_err_bound)` where `step_err_bound` bounds any 3rd-order tail
/// discarded beyond two `f64` limbs.
///
/// # Errors
///
/// Returns [`SoError::NumericalInstability`] if the sum overflows to a non-finite value.
pub fn dd_add_with_err(a_hi: f64, a_lo: f64, b_hi: f64, b_lo: f64) -> SoResult<((f64, f64), f64)> {
    let (mut s1, mut s2) = two_sum(a_hi, b_hi);
    if !s1.is_finite() {
        return Err(SoError::NumericalInstability(
            "two-part scalar addition overflowed to non-finite value".to_owned(),
        ));
    }
    if !s2.is_finite() {
        // Rare boundary near ±f64::MAX where `hi - a` inside `two_sum` overflows by <= 1 ulp.
        // Scaling by exact power of 2 (0.25) avoids internal overflow with zero rounding loss.
        let (q1, q2) = two_sum(a_hi * 0.25, b_hi * 0.25);
        s1 = q1 * 4.0;
        s2 = q2 * 4.0;
        if !s1.is_finite() || !s2.is_finite() {
            return Err(SoError::NumericalInstability(
                "two-part scalar addition overflowed to non-finite value".to_owned(),
            ));
        }
    }
    let (t1, t2) = two_sum(a_lo, b_lo);
    let (c, e1) = two_sum(s2, t1);
    let (hi, lo1) = two_sum(s1, c);
    let (e2, e3) = two_sum(e1, t2);
    let (lo_sum, e4) = two_sum(lo1, e2);
    let (res_hi, res_lo) = two_sum(hi, lo_sum);
    if !res_hi.is_finite() || !res_lo.is_finite() {
        return Err(SoError::NumericalInstability(
            "two-part scalar addition overflowed to non-finite value".to_owned(),
        ));
    }
    let step_err = e3.abs() + e4.abs();
    if !step_err.is_finite() {
        return Err(SoError::NumericalInstability(
            "two-part scalar error bound overflowed".to_owned(),
        ));
    }
    if res_hi == 0.0 {
        Ok(((0.0, 0.0), step_err))
    } else {
        Ok(((res_hi, res_lo), step_err))
    }
}

/// Accumulate `x` into `(sum, comp)` using Neumaier's improved Kahan–Babuška rule.
#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if sum.abs() >= x.abs() {
        *comp += (*sum - t) + x;
    } else {
        *comp += (x - t) + *sum;
    }
    *sum = t;
}

/// Return `true` when the fast Neumaier pass for a group cannot certify full accuracy and
/// must be re-summed with [`ExactAccumulator`].
#[inline]
fn needs_exact_resum(total: f64, abs_sum: f64, count: usize) -> bool {
    if !total.is_finite() || !abs_sum.is_finite() {
        return true;
    }
    if abs_sum == 0.0 {
        return false;
    }
    let abs_total = total.abs();
    if abs_total == 0.0 {
        // Nonzero inputs summed to zero: always verify with exact accumulator so we never
        // emit an unconfirmed zero.
        return true;
    }
    let gamma = (count as f64) * f64::EPSILON;
    if gamma >= 0.5 {
        return true;
    }
    // Trigger exact pass whenever condition number exceeds 1e6 OR Ogita–Rump–Oishi
    // second-order error bound is not negligible relative to `|total|`.
    abs_sum >= abs_total * MAX_FAST_CONDITION || (gamma * gamma) * abs_sum >= abs_total * 1e-15
}

/// Exact fixed-point binary64 superaccumulator with zero cross-bucket rounding error.
///
/// Stores exact non-negative sums of positive and negative finite `f64` addends in units of
/// $2^{-1074}$ and rounds once at finalization via IEEE-754 round-to-nearest-even.
#[derive(Debug, Clone)]
pub(crate) struct ExactAccumulator {
    pos: [u64; ACC_WORDS],
    neg: [u64; ACC_WORDS],
}

impl Default for ExactAccumulator {
    fn default() -> Self {
        Self {
            pos: [0_u64; ACC_WORDS],
            neg: [0_u64; ACC_WORDS],
        }
    }
}

impl ExactAccumulator {
    /// Add one finite `f64` value with zero rounding error.
    #[inline]
    pub(crate) fn add(&mut self, x: f64) {
        if x == 0.0 {
            return;
        }
        let bits = x.to_bits();
        let is_neg = (bits >> 63) != 0;
        let exp_bits = ((bits >> 52) & 0x7ff) as usize;
        let frac = bits & ((1_u64 << 52) - 1);

        let (sig, shift) = if exp_bits == 0 {
            // Subnormal: value = frac * 2^-1074.
            (frac, 0usize)
        } else {
            // Normal: value = (2^52 + frac) * 2^(exp_bits - 1 - 1074).
            ((1_u64 << 52) | frac, exp_bits - 1)
        };

        let limbs = if is_neg { &mut self.neg } else { &mut self.pos };
        let w = shift / 64;
        let b = shift % 64;
        let lo = sig << b;
        let hi = if b == 0 { 0 } else { sig >> (64 - b) };

        let (sum0, c0) = limbs[w].overflowing_add(lo);
        limbs[w] = sum0;
        let mut carry = u64::from(c0);

        if hi != 0 || carry != 0 {
            let mut idx = w + 1;
            let (s1, c1) = limbs[idx].overflowing_add(hi);
            let (s2, c2) = s1.overflowing_add(carry);
            limbs[idx] = s2;
            carry = u64::from(c1) + u64::from(c2);
            idx += 1;
            while carry != 0 && idx < ACC_WORDS {
                let (s, c) = limbs[idx].overflowing_add(carry);
                limbs[idx] = s;
                carry = u64::from(c);
                idx += 1;
            }
        }
    }

    /// Return the correctly rounded (round-to-nearest-even) finite `f64` sum, or `None` if
    /// the exact sum overflows `f64::MAX`.
    pub(crate) fn finalize_checked(&self) -> Option<f64> {
        let mut cmp = Ordering::Equal;
        for w in (0..ACC_WORDS).rev() {
            match self.pos[w].cmp(&self.neg[w]) {
                Ordering::Equal => {}
                ord => {
                    cmp = ord;
                    break;
                }
            }
        }
        let (larger, smaller, sign_bit) = match cmp {
            Ordering::Equal => return Some(0.0),
            Ordering::Greater => (&self.pos, &self.neg, 0_u64),
            Ordering::Less => (&self.neg, &self.pos, 1_u64 << 63),
        };

        let mut mag = [0_u64; ACC_WORDS];
        let mut borrow = 0_u64;
        for w in 0..ACC_WORDS {
            let (d1, b1) = larger[w].overflowing_sub(smaller[w]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            mag[w] = d2;
            borrow = u64::from(b1) + u64::from(b2);
        }

        // Locate highest nonzero limb and most-significant bit index.
        let mut top = ACC_WORDS;
        for w in (0..ACC_WORDS).rev() {
            if mag[w] != 0 {
                top = w;
                break;
            }
        }
        if top == ACC_WORDS {
            return Some(0.0);
        }
        let msb = top * 64 + (63 - mag[top].leading_zeros() as usize);

        if msb < 52 {
            // Exact subnormal (all bits lie strictly below bit 52; zero rounding needed).
            return Some(f64::from_bits(sign_bit | mag[0]));
        }

        let shift_right = msb - 52;
        let mut exp_bits = (shift_right + 1) as u64;
        let mut sig53 = extract_bits_53(&mag, shift_right);

        let round_bit = shift_right >= 1 && get_bit(&mag, shift_right - 1);
        let sticky = shift_right >= 2 && has_any_bit_below(&mag, shift_right - 1);
        if round_bit && (sticky || (sig53 & 1) == 1) {
            sig53 += 1;
            if sig53 == (1_u64 << 53) {
                sig53 >>= 1;
                exp_bits += 1;
            }
        }

        if exp_bits >= 2047 {
            return None;
        }
        let frac = sig53 & ((1_u64 << 52) - 1);
        Some(f64::from_bits(sign_bit | (exp_bits << 52) | frac))
    }
}

#[inline]
fn extract_bits_53(mag: &[u64; ACC_WORDS], shift: usize) -> u64 {
    let w = shift / 64;
    let b = shift % 64;
    let raw = if b <= 11 {
        mag[w] >> b
    } else {
        (mag[w] >> b) | (mag[w + 1] << (64 - b))
    };
    raw & ((1_u64 << 53) - 1)
}

#[inline]
fn get_bit(mag: &[u64; ACC_WORDS], pos: usize) -> bool {
    ((mag[pos / 64] >> (pos % 64)) & 1) != 0
}

#[inline]
fn has_any_bit_below(mag: &[u64; ACC_WORDS], limit: usize) -> bool {
    let w = limit / 64;
    let b = limit % 64;
    if mag[..w].iter().any(|&limb| limb != 0) {
        return true;
    }
    b > 0 && (mag[w] & ((1_u64 << b) - 1)) != 0
}

/// Deterministically sum a finite slice with a fast Neumaier pass and an exact 2176-bit
/// fixed-point superaccumulator fallback under cancellation risk.
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if any entry of `values` is non-finite, or
/// [`SoError::NumericalInstability`] if the exact sum overflows `f64::MAX`.
pub fn neumaier_sum(values: &[f64]) -> SoResult<f64> {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    let mut abs_sum = 0.0_f64;
    for (index, &x) in values.iter().enumerate() {
        if !x.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "values".to_owned(),
                index,
            });
        }
        abs_sum += x.abs();
        neumaier_add(&mut sum, &mut comp, x);
    }
    let total = sum + comp;
    if !needs_exact_resum(total, abs_sum, values.len()) {
        return Ok(total);
    }

    let mut exact = ExactAccumulator::default();
    for &x in values {
        exact.add(x);
    }
    exact.finalize_checked().ok_or_else(|| {
        SoError::NumericalInstability("compensated sum overflowed to a non-finite value".to_owned())
    })
}

/// Two-part sample mean `(mean + mean_lo)` with scalar rounding bound and signed unit
/// contributions $c_i = (y_i - \bar y) / m$.
#[derive(Debug, Clone)]
pub struct MeanEstimateParts {
    /// Primary `f64` point estimate.
    pub mean: f64,
    /// Signed low-order residual such that `mean + mean_lo` preserves two-part accuracy.
    pub mean_lo: f64,
    /// Upper bound on residual scalar error beyond `(mean, mean_lo)`.
    pub err_bound: f64,
    /// Signed unit contributions $(y_i - \bar y) / m$.
    pub contributions: Vec<f64>,
}

/// Two-part sample mean `(mean + mean_lo)` with scalar rounding bound and centered residuals
/// $y_i - \bar y$.
#[derive(Debug, Clone)]
pub struct MeanResidualsParts {
    /// Primary `f64` point estimate.
    pub mean: f64,
    /// Signed low-order residual such that `mean + mean_lo` preserves two-part accuracy.
    pub mean_lo: f64,
    /// Upper bound on residual scalar error beyond `(mean, mean_lo)`.
    pub err_bound: f64,
    /// Centered residuals $y_i - \bar y$.
    pub residuals: Vec<f64>,
}

/// Output mode for [`accurate_mean_core`].
#[derive(Clone, Copy)]
enum MeanOutputMode {
    MeanOnly,
    Residuals,
    Contributions,
}

/// Internal return bundle from [`accurate_mean_core`] and [`accurate_mean_dispatch`].
struct MeanCoreOutput {
    mean: f64,
    mean_lo: f64,
    err_bound: f64,
    values: Vec<f64>,
}

/// Internal two-part mean computation using Knuth's [`two_sum`] residual splitting and
/// [`ExactAccumulator`] fallback on high-cancellation or overflow inputs.
///
/// Returns `Ok(None)` when unscaled intermediates overflow `f64::MAX` so the caller can retry
/// with an exact power-of-2 downscale.
fn accurate_mean_core(
    xs: &[f64],
    scale_back: f64,
    mode: MeanOutputMode,
) -> SoResult<Option<MeanCoreOutput>> {
    let m = xs.len();
    let mf = m as f64;
    let Ok(total) = neumaier_sum(xs) else {
        return Ok(None);
    };
    let m0 = total / mf;
    if !m0.is_finite() {
        return Ok(None);
    }

    // Error-free TwoSum residual split: x_i - m0 = hi_i + lo_i with zero dropped low bits.
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    let mut abs_sum = 0.0_f64;
    for &x in xs {
        let (hi, lo) = two_sum(x, -m0);
        if !hi.is_finite() || !lo.is_finite() {
            return Ok(None);
        }
        abs_sum += hi.abs() + lo.abs();
        neumaier_add(&mut sum, &mut comp, hi);
        neumaier_add(&mut sum, &mut comp, lo);
    }
    let corr_total = sum + comp;
    let corr_sum = if !needs_exact_resum(corr_total, abs_sum, m.saturating_mul(2)) {
        corr_total
    } else {
        let mut exact = ExactAccumulator::default();
        for &x in xs {
            let (hi, lo) = two_sum(x, -m0);
            exact.add(hi);
            exact.add(lo);
        }
        let Some(exact_corr) = exact.finalize_checked() else {
            return Ok(None);
        };
        exact_corr
    };

    let delta = corr_sum / mf;
    if !delta.is_finite() {
        return Ok(None);
    }
    let (mut mu_hi, mut mu_lo) = two_sum(m0, delta);
    if !mu_hi.is_finite() || !mu_lo.is_finite() {
        return Ok(None);
    }
    let raw_delta_err = 4.0 * f64::EPSILON * delta.abs();
    let mut err_bound = if delta != 0.0 && raw_delta_err == 0.0 {
        f64::from_bits(1) * scale_back
    } else {
        raw_delta_err * scale_back
    };
    if scale_back != 1.0 {
        let raw_lo = mu_lo;
        mu_hi *= scale_back;
        mu_lo *= scale_back;
        if raw_lo != 0.0 && mu_lo == 0.0 {
            err_bound += f64::from_bits(1);
        }
    }
    if !mu_hi.is_finite() || !mu_lo.is_finite() || !err_bound.is_finite() {
        return Err(SoError::NumericalInstability(
            "accurate_mean: sample mean is non-finite".to_owned(),
        ));
    }
    if mu_hi == 0.0 {
        mu_lo = 0.0;
    }

    let out_vec = match mode {
        MeanOutputMode::MeanOnly => Vec::new(),
        MeanOutputMode::Residuals => {
            let mut res = Vec::with_capacity(m);
            for (idx, &x) in xs.iter().enumerate() {
                let (hi, lo) = two_sum(x, -m0);
                let r_scaled = neumaier_sum(&[hi, lo, -delta])?;
                let r = if scale_back == 1.0 {
                    r_scaled
                } else {
                    r_scaled * scale_back
                };
                if !r.is_finite() || (r_scaled != 0.0 && r == 0.0) {
                    return Err(SoError::NumericalInstability(format!(
                        "accurate_mean_and_residuals: residual not representable at index {idx}"
                    )));
                }
                res.push(r);
            }
            res
        }
        MeanOutputMode::Contributions => {
            let mut signed = Vec::with_capacity(m);
            for (idx, &x) in xs.iter().enumerate() {
                let (hi, lo) = two_sum(x, -m0);
                let r_scaled = neumaier_sum(&[hi, lo, -delta])?;
                let c_scaled = r_scaled / mf;
                let c = if scale_back == 1.0 {
                    c_scaled
                } else {
                    c_scaled * scale_back
                };
                if !c.is_finite() || (r_scaled != 0.0 && c == 0.0) {
                    return Err(SoError::NumericalInstability(format!(
                        "mean_estimate: nonzero contribution not representable at local index {idx}"
                    )));
                }
                signed.push(c);
            }
            signed
        }
    };

    Ok(Some(MeanCoreOutput {
        mean: mu_hi,
        mean_lo: mu_lo,
        err_bound,
        values: out_vec,
    }))
}

fn accurate_mean_dispatch(values: &[f64], mode: MeanOutputMode) -> SoResult<MeanCoreOutput> {
    let m = values.len();
    if m == 0 {
        return Err(SoError::InsufficientObservations {
            context: "accurate_mean".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let mut max_abs = 0.0_f64;
    let first = values[0];
    let mut all_equal = true;
    for (index, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "values".to_owned(),
                index,
            });
        }
        if v != first {
            all_equal = false;
        }
        max_abs = max_abs.max(v.abs());
    }

    if all_equal {
        let out_vec = match mode {
            MeanOutputMode::MeanOnly => Vec::new(),
            MeanOutputMode::Residuals | MeanOutputMode::Contributions => vec![0.0_f64; m],
        };
        return Ok(MeanCoreOutput {
            mean: first,
            mean_lo: 0.0,
            err_bound: 0.0,
            values: out_vec,
        });
    }

    if max_abs < MEAN_TINY_THRESHOLD {
        let scaled: Vec<f64> = values.iter().map(|&v| v * MEAN_TINY_SCALE_UP).collect();
        if let Some(res) = accurate_mean_core(&scaled, MEAN_TINY_SCALE_DOWN, mode)? {
            return Ok(res);
        }
    } else if let Some(res) = accurate_mean_core(values, 1.0, mode)? {
        return Ok(res);
    }

    // Overflow fallback for huge finite values (e.g. `[1.5e308, 1.5e308, -1.5e308]`).
    let scaled: Vec<f64> = values.iter().map(|&v| v * MEAN_HUGE_SCALE_DOWN).collect();
    accurate_mean_core(&scaled, MEAN_HUGE_SCALE_UP, mode)?.ok_or_else(|| {
        SoError::NumericalInstability(
            "accurate_mean: unable to evaluate mean safely in f64".to_owned(),
        )
    })
}

/// Compute the arithmetic mean of `values` using exact-fallback summation and [`two_sum`]
/// residual refinement so cancellation inputs such as `[2^60, 1, -2^60]` retain full accuracy.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `values` is empty,
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or
/// [`SoError::NumericalInstability`] if scaled evaluation fails.
pub fn accurate_mean(values: &[f64]) -> SoResult<f64> {
    Ok(accurate_mean_dispatch(values, MeanOutputMode::MeanOnly)?.mean)
}

/// Compute two-part `(mean + mean_lo)`, scalar rounding bound, and centered residuals
/// `residuals[i] = values[i] - mean` using [`two_sum`] refinement and exact zero handling on
/// constant inputs.
///
/// Shared by intercept-only OLS (`OlsModel::fit`), binary-treatment OLS (`OlsModel::estimate`),
/// and descriptive statistics.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `values` is empty,
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or
/// [`SoError::NumericalInstability`] if any residual overflows or underflows non-zero to zero.
pub fn accurate_mean_and_residuals(values: &[f64]) -> SoResult<MeanResidualsParts> {
    let out = accurate_mean_dispatch(values, MeanOutputMode::Residuals)?;
    Ok(MeanResidualsParts {
        mean: out.mean,
        mean_lo: out.mean_lo,
        err_bound: out.err_bound,
        residuals: out.values,
    })
}

/// Compute two-part `(mean + mean_lo)`, scalar rounding bound, and signed unit contributions
/// $c_i = (y_i - \bar y) / m$ for composable first-order inference (`so-stats::mean_estimate`
/// and single-column intercept OLS in `so-reg`).
///
/// Preserves the signed low-order component `mean_lo` so downstream subtractions, constant
/// shifts, and request-specific null tests (including CR0 when CR0 SE is orders of magnitude
/// smaller than HC0 SE) retain the exact center instead of silently rounding away `mean_lo`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `values.len() < 2`,
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or
/// [`SoError::NumericalInstability`] on non-representable contributions.
pub fn mean_estimate_parts(values: &[f64]) -> SoResult<MeanEstimateParts> {
    if values.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "mean_estimate requires at least 2 selected units".to_owned(),
            required: 2,
            actual: values.len(),
        });
    }
    let out = accurate_mean_dispatch(values, MeanOutputMode::Contributions)?;
    Ok(MeanEstimateParts {
        mean: out.mean,
        mean_lo: out.mean_lo,
        err_bound: out.err_bound,
        contributions: out.values,
    })
}

fn resum_flagged_groups_slice(
    values: &[f64],
    codes: &[usize],
    out: &mut [f64],
    flagged_slots: &[usize],
    n_flagged: usize,
) -> SoResult<()> {
    let mut accumulators: Vec<ExactAccumulator> = vec![ExactAccumulator::default(); n_flagged];
    for (&x, &code) in values.iter().zip(codes.iter()) {
        if let Some(&slot) = flagged_slots.get(code)
            && slot != usize::MAX
            && let Some(acc) = accumulators.get_mut(slot)
        {
            acc.add(x);
        }
    }
    for (g, &slot) in flagged_slots.iter().enumerate() {
        if slot != usize::MAX
            && let (Some(acc), Some(out_slot)) = (accumulators.get(slot), out.get_mut(g))
        {
            let exact_val = acc.finalize_checked().ok_or_else(|| {
                SoError::NumericalInstability(format!(
                    "one-way group sum overflowed to non-finite value at group {g}"
                ))
            })?;
            *out_slot = exact_val;
        }
    }
    Ok(())
}

/// Accumulate `values` into pre-allocated scratch buffers `out` and `comp` according to
/// dense zero-based group codes `codes[i] < out.len()`.
///
/// Uses a fast $O(N + G)$ Neumaier pass while monitoring per-group cancellation risk; any
/// group with high cancellation or intermediate overflow is automatically re-evaluated via
/// the exact 2176-bit superaccumulator so catastrophic and cross-bucket cancellation never
/// produce an unconfirmed zero or corrupted nonzero sum.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `values.len() != codes.len()` or
/// `out.len() != comp.len()`, [`SoError::InvalidInput`] if any code is `>= out.len()`,
/// [`SoError::NonFiniteInput`] if any entry of `values` is non-finite, or
/// [`SoError::NumericalInstability`] if any group's true sum overflows `f64::MAX`.
pub fn group_sum_slice_coded_into(
    values: &[f64],
    codes: &[usize],
    out: &mut [f64],
    comp: &mut [f64],
) -> SoResult<()> {
    if values.len() != codes.len() {
        return Err(SoError::DimensionMismatch {
            context: "group_sum_slice_coded_into codes".to_owned(),
            expected: values.len(),
            actual: codes.len(),
        });
    }
    let n_groups = out.len();
    if comp.len() != n_groups {
        return Err(SoError::DimensionMismatch {
            context: "group_sum_slice_coded_into compensation buffer".to_owned(),
            expected: n_groups,
            actual: comp.len(),
        });
    }

    out.fill(0.0);
    comp.fill(0.0);
    let mut abs_sums = vec![0.0_f64; n_groups];
    let mut counts = vec![0_usize; n_groups];

    for (index, (&x, &code)) in values.iter().zip(codes.iter()).enumerate() {
        if !x.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "values".to_owned(),
                index,
            });
        }
        let (Some(sum_slot), Some(comp_slot), Some(abs_slot), Some(cnt_slot)) = (
            out.get_mut(code),
            comp.get_mut(code),
            abs_sums.get_mut(code),
            counts.get_mut(code),
        ) else {
            return Err(SoError::InvalidInput(format!(
                "group code {code} at index {index} is out of bounds for {n_groups} group(s)"
            )));
        };
        *abs_slot += x.abs();
        *cnt_slot += 1;
        neumaier_add(sum_slot, comp_slot, x);
    }

    let mut flagged_slots: Vec<usize> = Vec::new();
    let mut n_flagged = 0usize;
    for g in 0..n_groups {
        let total = out[g] + comp[g];
        out[g] = total;
        if needs_exact_resum(total, abs_sums[g], counts[g]) {
            if flagged_slots.is_empty() {
                flagged_slots = vec![usize::MAX; n_groups];
            }
            flagged_slots[g] = n_flagged;
            n_flagged += 1;
        }
    }

    if n_flagged > 0 {
        resum_flagged_groups_slice(values, codes, out, &flagged_slots, n_flagged)?;
    }

    Ok(())
}

/// Sum rows of `values` ($n \times p$) by dense zero-based group codes `codes[i] < n_groups`,
/// returning a `(n_groups, p)` matrix with exact superaccumulator fallback on every column
/// (both contiguous column-major and strided layouts).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `codes.len() != values.nrows()`,
/// [`SoError::InvalidInput`] if any code is `>= n_groups`, [`SoError::NonFiniteInput`] if
/// any entry of `values` is non-finite, or [`SoError::NumericalInstability`] if any group
/// sum genuinely overflows `f64::MAX`.
pub fn group_sum_rows_coded(
    values: MatRef<'_, f64>,
    codes: &[usize],
    n_groups: usize,
) -> SoResult<Mat<f64>> {
    let n = values.nrows();
    let p = values.ncols();
    if codes.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "group_sum_rows_coded codes".to_owned(),
            expected: n,
            actual: codes.len(),
        });
    }
    for (index, &code) in codes.iter().enumerate() {
        if code >= n_groups {
            return Err(SoError::InvalidInput(format!(
                "group code {code} at row {index} is out of bounds for {n_groups} group(s)"
            )));
        }
    }

    let mut out = Mat::<f64>::zeros(n_groups, p);
    if n == 0 || p == 0 {
        return Ok(out);
    }

    let mut sums = vec![0.0_f64; n_groups];
    let mut comp = vec![0.0_f64; n_groups];
    let mut abs_sums = vec![0.0_f64; n_groups];
    let mut counts = vec![0_usize; n_groups];

    for j in 0..p {
        if let Some(col_slice) = values.col(j).try_as_col_major() {
            group_sum_slice_coded_into(col_slice.as_slice(), codes, &mut sums, &mut comp).map_err(
                |err| match err {
                    SoError::NonFiniteInput { name, index } => SoError::NonFiniteInput {
                        name,
                        index: j * n + index,
                    },
                    other => other,
                },
            )?;
        } else {
            sums.fill(0.0);
            comp.fill(0.0);
            abs_sums.fill(0.0);
            counts.fill(0);
            for (i, &code) in codes.iter().enumerate() {
                let x = values[(i, j)];
                if !x.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "values".to_owned(),
                        index: j * n + i,
                    });
                }
                abs_sums[code] += x.abs();
                counts[code] += 1;
                neumaier_add(&mut sums[code], &mut comp[code], x);
            }

            let mut flagged_slots: Vec<usize> = Vec::new();
            let mut n_flagged = 0usize;
            for g in 0..n_groups {
                let total = sums[g] + comp[g];
                sums[g] = total;
                if needs_exact_resum(total, abs_sums[g], counts[g]) {
                    if flagged_slots.is_empty() {
                        flagged_slots = vec![usize::MAX; n_groups];
                    }
                    flagged_slots[g] = n_flagged;
                    n_flagged += 1;
                }
            }

            if n_flagged > 0 {
                let mut accumulators: Vec<ExactAccumulator> =
                    vec![ExactAccumulator::default(); n_flagged];
                for (i, &code) in codes.iter().enumerate() {
                    let slot = flagged_slots[code];
                    if slot != usize::MAX {
                        accumulators[slot].add(values[(i, j)]);
                    }
                }
                for (g, &slot) in flagged_slots.iter().enumerate() {
                    if slot != usize::MAX {
                        sums[g] = accumulators[slot].finalize_checked().ok_or_else(|| {
                            SoError::NumericalInstability(format!(
                                "one-way group sum overflowed at group {g}, column {j}"
                            ))
                        })?;
                    }
                }
            }
        }
        for (g, &val) in sums.iter().enumerate() {
            out[(g, j)] = val;
        }
    }

    Ok(out)
}

/// Sum rows of `values` ($n \times p$) by arbitrary one-way group identifiers `groups`,
/// returning `(sorted_keys, group_sums)` where `sorted_keys` contains the distinct group
/// labels in deterministic ascending order and row `g` of `group_sums` is the accurate
/// sum of all rows belonging to `sorted_keys[g]`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `groups.len() != values.nrows()`,
/// [`SoError::NonFiniteInput`] if any entry of `values` is non-finite, or
/// [`SoError::NumericalInstability`] if any group sum genuinely overflows `f64::MAX`.
pub fn group_sum_rows(
    values: MatRef<'_, f64>,
    groups: &[usize],
) -> SoResult<(Vec<usize>, Mat<f64>)> {
    let n = values.nrows();
    if groups.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "group identifiers".to_owned(),
            expected: n,
            actual: groups.len(),
        });
    }

    let mut key_to_code: BTreeMap<usize, usize> = BTreeMap::new();
    for &gid in groups {
        key_to_code.entry(gid).or_insert(0);
    }

    let mut keys = Vec::with_capacity(key_to_code.len());
    for (code, (&key, slot)) in key_to_code.iter_mut().enumerate() {
        *slot = code;
        keys.push(key);
    }

    let mut codes = Vec::with_capacity(n);
    for &gid in groups {
        let Some(&code) = key_to_code.get(&gid) else {
            return Err(SoError::InvalidInput(format!(
                "missing indexed group key {gid}"
            )));
        };
        codes.push(code);
    }

    let sums = group_sum_rows_coded(values, &codes, keys.len())?;
    Ok((keys, sums))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::{mat_from_row_major, mat_ref_row_major};

    #[test]
    fn neumaier_sum_handles_multi_tier_and_cross_bucket_cancellation() {
        // Classic 2-tier cancellation.
        assert_eq!(neumaier_sum(&[1.0, 1e16, 1.0, -1e16]).unwrap(), 2.0);
        assert_eq!(neumaier_sum(&[]).unwrap(), 0.0);

        // 3-tier catastrophic cancellation: A = 2^120, B = 2^60.
        let a = 2.0_f64.powi(120);
        let b = 2.0_f64.powi(60);
        assert_eq!(neumaier_sum(&[a, b, 1.0, -b, -a]).unwrap(), 1.0);
        assert_eq!(neumaier_sum(&[a, b, -b, -a, 1.0]).unwrap(), 1.0);
        assert_eq!(neumaier_sum(&[a, b, 129.0, -b, -a]).unwrap(), 129.0);
        assert_eq!(neumaier_sum(&[a, b, -b, -a, 129.0]).unwrap(), 129.0);
        assert_eq!(neumaier_sum(&[a, b, -b, -a]).unwrap(), 0.0);

        // Round 2 P1 cross-bucket cancellation: A = 2^256, -A/2, -A/2, t = ±2^-950,
        // plus permutations, exact cancellation, and 1-ULP near-cancellation!
        let big = 2.0_f64.powi(256);
        let half = big / 2.0;
        let tiny = 2.0_f64.powi(-950);
        for t in [tiny, -tiny, f64::from_bits(1), -f64::from_bits(1), 0.0] {
            assert_eq!(neumaier_sum(&[big, -half, -half, t]).unwrap(), t);
            assert_eq!(neumaier_sum(&[t, -half, big, -half]).unwrap(), t);
            assert_eq!(neumaier_sum(&[-half, t, -half, big]).unwrap(), t);
        }
        // 1-ULP near-cancellation at 2^255: big - half - half.next_down() + tiny
        // = ulp(half)/2 + tiny = 2^202 + 2^-950 -> rounds to 2^202!
        let near = (-half).next_up(); // -2^255 + 2^202 (closer to 0 by 1 ULP of 2^254 = 2^202)
        assert_eq!(
            neumaier_sum(&[big, -half, near, tiny]).unwrap(),
            2.0_f64.powi(202)
        );
        // Exact halfway tie breaking with tiny positive/negative tail on ExactAccumulator:
        let ulp_half = 2.0_f64.powi(-53);
        let run_exact = |vals: &[f64]| -> f64 {
            let mut acc = ExactAccumulator::default();
            for &v in vals {
                acc.add(v);
            }
            acc.finalize_checked().unwrap()
        };
        assert_eq!(run_exact(&[1.0, ulp_half, tiny]), 1.0_f64.next_up());
        assert_eq!(run_exact(&[1.0, ulp_half, -tiny]), 1.0);
        assert_eq!(run_exact(&[1.0, ulp_half]), 1.0); // round-to-even

        // Intermediate overflow cancelling back to exact subnormal.
        let min_sub = f64::from_bits(1);
        assert_eq!(
            neumaier_sum(&[f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, min_sub]).unwrap(),
            min_sub
        );

        // True overflow still errors.
        assert!(matches!(
            neumaier_sum(&[f64::MAX, f64::MAX]),
            Err(SoError::NumericalInstability(_))
        ));
        assert!(matches!(
            neumaier_sum(&[1.0, f64::NAN]),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
    }

    #[test]
    fn group_sum_survives_severe_and_cross_bucket_cancellation_across_all_paths() {
        let a = 2.0_f64.powi(120);
        let b = 2.0_f64.powi(60);
        let big = 2.0_f64.powi(256);
        let half = big / 2.0;
        let tiny = 2.0_f64.powi(-950);

        // Case 1: 3-tier A = 2^120, B = 2^60 across slice, contiguous matrix, strided matrix.
        for unit in [1.0_f64, 129.0_f64, 0.0_f64] {
            let perms = [
                vec![a, b, unit, -b, -a, -a, -b, -unit, b, a],
                vec![a, b, -b, -a, unit, -a, -b, b, a, -unit],
            ];
            let codes = [0usize, 0, 0, 0, 0, 1, 1, 1, 1, 1];
            for vals in &perms {
                let mut out = [0.0; 2];
                let mut comp = [0.0; 2];
                group_sum_slice_coded_into(vals, &codes, &mut out, &mut comp).unwrap();
                assert_eq!(out, [unit, -unit]);

                let mut row_data = Vec::with_capacity(20);
                for &v in vals {
                    row_data.push(v);
                    row_data.push(-v);
                }
                let strided = mat_ref_row_major(&row_data, 10, 2).unwrap();
                let owned = mat_from_row_major(&row_data, 10, 2).unwrap();
                let sums_contig = group_sum_rows_coded(owned.as_ref(), &codes, 2).unwrap();
                let sums_strided = group_sum_rows_coded(strided, &codes, 2).unwrap();
                assert_eq!(sums_contig[(0, 0)], unit);
                assert_eq!(sums_contig[(1, 0)], -unit);
                assert_eq!(sums_strided, sums_contig);
            }
        }

        // Case 2: Cross-bucket [2^256, -2^255, -2^255, ±2^-950] across slice, contiguous & strided.
        for t in [tiny, -tiny, 0.0] {
            let perms = [
                vec![big, -half, -half, t, -big, half, half, -t],
                vec![t, -half, big, -half, -t, half, -big, half],
            ];
            let codes = [0usize, 0, 0, 0, 1, 1, 1, 1];
            for vals in &perms {
                let mut out = [0.0; 2];
                let mut comp = [0.0; 2];
                group_sum_slice_coded_into(vals, &codes, &mut out, &mut comp).unwrap();
                assert_eq!(out, [t, -t]);

                let mut row_data = Vec::with_capacity(16);
                for &v in vals {
                    row_data.push(v);
                    row_data.push(-v);
                }
                let strided = mat_ref_row_major(&row_data, 8, 2).unwrap();
                let owned = mat_from_row_major(&row_data, 8, 2).unwrap();
                let sums_c = group_sum_rows_coded(owned.as_ref(), &codes, 2).unwrap();
                let sums_s = group_sum_rows_coded(strided, &codes, 2).unwrap();
                assert_eq!(sums_c[(0, 0)], t);
                assert_eq!(sums_c[(1, 0)], -t);
                assert_eq!(sums_s, sums_c);
            }
        }
    }

    #[test]
    fn group_sum_slice_and_rows_match_exact_and_strided_layouts() {
        let vals = [1.0, 1e16, -2.0, 1.0, 5.0, -1e16];
        let codes = [0, 0, 1, 0, 1, 0];
        let mut out = [0.0; 2];
        let mut comp = [0.0; 2];
        group_sum_slice_coded_into(&vals, &codes, &mut out, &mut comp).unwrap();
        assert_eq!(out, [2.0, 3.0]);

        let row_data = [
            1.0, 10.0, // g = 8
            1e16, -3.0, // g = 8
            -2.0, 4.0, // g = 2
            1.0, 2.0, // g = 8
            5.0, 6.0, // g = 2
            -1e16, 1.0, // g = 8
        ];
        let strided = mat_ref_row_major(&row_data, 6, 2).unwrap();
        let owned = mat_from_row_major(&row_data, 6, 2).unwrap();
        let raw_groups = [8, 8, 2, 8, 2, 8];

        let (keys_s, sums_s) = group_sum_rows(strided, &raw_groups).unwrap();
        let (keys_o, sums_o) = group_sum_rows(owned.as_ref(), &raw_groups).unwrap();
        assert_eq!(keys_s, vec![2, 8]);
        assert_eq!(keys_o, vec![2, 8]);
        assert_eq!(sums_s[(0, 0)], 3.0);
        assert_eq!(sums_s[(0, 1)], 10.0);
        assert_eq!(sums_s[(1, 0)], 2.0);
        assert_eq!(sums_s[(1, 1)], 10.0);
        assert_eq!(sums_s, sums_o);
    }

    #[test]
    fn group_sum_rejects_mismatched_and_invalid_inputs() {
        let mut out = [0.0; 2];
        let mut comp = [0.0; 2];
        assert!(matches!(
            group_sum_slice_coded_into(&[1.0, 2.0], &[0], &mut out, &mut comp),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            group_sum_slice_coded_into(&[1.0, 2.0], &[0, 2], &mut out, &mut comp),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            group_sum_slice_coded_into(&[1.0, f64::INFINITY], &[0, 1], &mut out, &mut comp),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            group_sum_slice_coded_into(&[f64::MAX, f64::MAX], &[0, 0], &mut out, &mut comp),
            Err(SoError::NumericalInstability(_))
        ));
    }

    #[test]
    fn accurate_mean_twosum_cancellation_and_precision_guard() {
        // TwoSum exactness on non-overflowing cancellation input.
        let big = 2.0_f64.powi(60);
        let (hi, lo) = two_sum(big, -1.0 / 3.0);
        assert_eq!(hi, big);
        assert_eq!(lo, -1.0 / 3.0);

        // Severe cancellation across all permutations returns exact 1/3 within 1 ULP.
        for y in [[big, 1.0, -big], [-big, big, 1.0], [1.0, -big, big]] {
            let mu = accurate_mean(&y).unwrap();
            assert!((mu - 1.0 / 3.0).abs() <= f64::EPSILON, "got {mu:?}");
            let parts = mean_estimate_parts(&y).unwrap();
            assert!((parts.mean - 1.0 / 3.0).abs() <= f64::EPSILON);
            assert_eq!(parts.contributions.len(), 3);
        }

        // Constants (including non-dyadic 0.1) produce exact zero residuals and contributions.
        for val in [1.0, 0.1, 1e308] {
            let res_parts = accurate_mean_and_residuals(&[val; 3]).unwrap();
            assert_eq!(res_parts.mean, val);
            assert_eq!(res_parts.mean_lo, 0.0);
            assert_eq!(res_parts.err_bound, 0.0);
            assert_eq!(res_parts.residuals, vec![0.0; 3]);
            let est_parts = mean_estimate_parts(&[val; 3]).unwrap();
            assert_eq!(est_parts.mean, val);
            assert_eq!(est_parts.mean_lo, 0.0);
            assert_eq!(est_parts.err_bound, 0.0);
            assert_eq!(est_parts.contributions, vec![0.0; 3]);
        }

        // Unrepresentable f64 center (2^53 + 1) preserves signed low-order limb `mean_lo = 1.0`
        // and tight error bound so downstream arithmetic and null tests retain full accuracy.
        let b = 2.0_f64.powi(53);
        let p4 = mean_estimate_parts(&[b, b + 2.0, b, b + 2.0]).unwrap();
        assert_eq!(p4.mean, b);
        assert_eq!(p4.mean_lo, 1.0);
        assert!(p4.err_bound <= 1e-14);
        assert_eq!(p4.contributions, vec![-0.25, 0.25, -0.25, 0.25]);

        let p_lo = mean_estimate_parts(&[b + 2.0, b + 4.0]).unwrap();
        let p_hi = mean_estimate_parts(&[b + 4.0, b + 6.0]).unwrap();
        let ((diff_hi, diff_lo), step_err) =
            dd_add_with_err(p_hi.mean, p_hi.mean_lo, -p_lo.mean, -p_lo.mean_lo).unwrap();
        assert_eq!(diff_hi, 2.0);
        assert_eq!(diff_lo, 0.0);
        assert_eq!(step_err, 0.0);

        // Two-part addition captures 3rd-order truncation error exactly and handles ±f64::MAX.
        let q = 2.0_f64.powi(-53);
        let ((s_hi, s_lo), e0) = dd_add_with_err(1.0, q, -1.0, 0.0).unwrap();
        assert_eq!(s_hi, q);
        assert_eq!(s_lo, 0.0);
        assert_eq!(e0, 0.0);

        let ((t_hi, t_lo), e3) = dd_add_with_err(big, q, 1.0, 0.0).unwrap();
        assert_eq!(t_hi, big);
        assert_eq!(t_lo, 1.0);
        assert_eq!(e3, q);

        let ((m_hi, m_lo), em) = dd_add_with_err(-f64::MAX, 0.0, 1.0, 0.0).unwrap();
        assert_eq!(m_hi, -f64::MAX);
        assert_eq!(m_lo, 1.0);
        assert_eq!(em, 0.0);

        assert!(matches!(
            dd_add_with_err(f64::MAX, 0.0, f64::MAX, 0.0),
            Err(SoError::NumericalInstability(_))
        ));
        // Representable shifted center (2^53 + 2) succeeds with exact contributions.
        let rep = mean_estimate_parts(&[b, b + 4.0, b, b + 4.0]).unwrap();
        assert_eq!(rep.mean, b + 2.0);
        assert_eq!(rep.mean_lo, 0.0);
        assert_eq!(rep.contributions, vec![-0.5, 0.5, -0.5, 0.5]);

        // Huge overflow-prone mix stays finite for mean and contributions.
        let huge = mean_estimate_parts(&[1.5e308, 1.5e308, -1.5e308]).unwrap();
        assert!((huge.mean - 5e307).abs() <= 1e293);
        assert!(huge.contributions.iter().all(|v| v.is_finite()));

        // Subnormal nonzero-to-zero contribution underflow fails explicitly.
        assert!(matches!(
            mean_estimate_parts(&[0.0, f64::from_bits(1)]),
            Err(SoError::NumericalInstability(_))
        ));
    }
}
