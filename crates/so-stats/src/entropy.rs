//! Information-theoretic discrete Shannon entropy, Kullback–Leibler divergence,
//! and continuous nonparametric differential entropy estimators (Vasicek, van Es,
//! Ebrahimi, Correa).
//!
//! Matches `scipy.stats.entropy` and `scipy.stats.differential_entropy`.

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult};
use so_special::NeumaierSum;

use crate::descriptive::{
    sorted_finite, validate_finite_scalar, validate_min_len_finite, validate_non_empty_finite,
};

/// Nonparametric sample differential entropy estimator for [`differential_entropy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffEntropyMethod {
    /// Vasicek (1976) $m$-spacing order-statistic estimator.
    Vasicek,
    /// van Es (1992) bias-corrected, asymptotically normal spacing estimator.
    VanEs,
    /// Ebrahimi, Pflughoeft & Soofi (1994) boundary-corrected spacing estimator.
    #[default]
    Ebrahimi,
    /// Correa (1995) local linear regression density-slope estimator.
    Correa,
}

/// Validate an optional logarithm base (`base > 0`, `base != 1`, finite) and return `1.0 / ln(base)`.
fn resolve_log_scale(base: Option<f64>) -> SoResult<f64> {
    match base {
        None => Ok(1.0),
        Some(b) => {
            validate_finite_scalar("base", b)?;
            if b <= 0.0 || (b - 1.0).abs() <= f64::EPSILON {
                return Err(SoError::InvalidInput(format!(
                    "logarithm base must be strictly positive and not equal to 1, got {b}"
                )));
            }
            Ok(1.0 / b.ln())
        }
    }
}

/// Compute discrete Shannon entropy $H(P) = -\sum_i p_i \log_b p_i$ or
/// Kullback–Leibler divergence $D_{\mathrm{KL}}(P \| Q) = \sum_i p_i \log_b(p_i / q_i)$
/// (matching `scipy.stats.entropy`).
///
/// Input weights `pk` (and optional `qk`) are automatically normalized to sum to 1.
/// When `base` is `None`, natural logarithms (nats) are used.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `pk` is empty,
/// [`SoError::DimensionMismatch`] if `qk` has a different length from `pk`,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`]
/// if any weight is negative, total weight is zero, or `base` is invalid.
pub fn shannon_entropy(pk: &[f64], qk: Option<&[f64]>, base: Option<f64>) -> SoResult<f64> {
    validate_non_empty_finite("pk", pk)?;
    let log_scale = resolve_log_scale(base)?;

    let mut sum_p = NeumaierSum::new();
    for (idx, &v) in pk.iter().enumerate() {
        if v < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "shannon_entropy: pk[{idx}] must be non-negative, got {v}"
            )));
        }
        sum_p.add(v);
    }
    let total_p = sum_p.sum();
    if total_p <= 0.0 || !total_p.is_finite() {
        return Err(SoError::InvalidInput(
            "shannon_entropy: pk must have a strictly positive finite sum".to_owned(),
        ));
    }

    let result_nats = match qk {
        None => {
            let mut acc = NeumaierSum::new();
            for &v in pk {
                if v > 0.0 {
                    let p = v / total_p;
                    acc.add(-p * p.ln());
                }
            }
            acc.sum().max(0.0)
        }
        Some(q) => {
            if q.len() != pk.len() {
                return Err(SoError::DimensionMismatch {
                    context: "shannon_entropy qk".to_owned(),
                    expected: pk.len(),
                    actual: q.len(),
                });
            }
            validate_non_empty_finite("qk", q)?;
            let mut sum_q = NeumaierSum::new();
            for (idx, &v) in q.iter().enumerate() {
                if v < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "shannon_entropy: qk[{idx}] must be non-negative, got {v}"
                    )));
                }
                sum_q.add(v);
            }
            let total_q = sum_q.sum();
            if total_q <= 0.0 || !total_q.is_finite() {
                return Err(SoError::InvalidInput(
                    "shannon_entropy: qk must have a strictly positive finite sum".to_owned(),
                ));
            }
            let mut acc = NeumaierSum::new();
            for (&vp, &vq) in pk.iter().zip(q.iter()) {
                if vp > 0.0 {
                    if vq == 0.0 {
                        return Ok(f64::INFINITY);
                    }
                    let p = vp / total_p;
                    let qi = vq / total_q;
                    acc.add(p * (p / qi).ln());
                }
            }
            acc.sum().max(0.0)
        }
    };

    Ok(result_nats * log_scale)
}

/// Edge-padded index lookup on sorted slice `xs`: clamps `idx` into `[0, xs.len() - 1]`.
#[inline]
fn padded_at(xs: &[f64], idx: isize) -> f64 {
    if idx <= 0 {
        xs[0]
    } else {
        let u = idx as usize;
        if u >= xs.len() {
            xs[xs.len() - 1]
        } else {
            xs[u]
        }
    }
}

/// Nonparametric differential entropy estimate $h(X) = -\int f(x) \log_b f(x)\,dx$
/// from a 1D continuous sample (matching `scipy.stats.differential_entropy`).
///
/// When `window_length` is `None`, uses the standard heuristic
/// $m = \lfloor \sqrt{n} + 0.5 \rfloor$ clamped to $[1, \lfloor (n - 1)/2 \rfloor]$.
/// When `base` is `None`, natural logarithms (nats) are returned.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.len() < 3` (or `< 2` for `VanEs`),
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if
/// `window_length` is outside the valid spacing range or `base` is invalid.
pub fn differential_entropy(
    x: &[f64],
    method: DiffEntropyMethod,
    window_length: Option<usize>,
    base: Option<f64>,
) -> SoResult<f64> {
    let min_n = match method {
        DiffEntropyMethod::VanEs => 2,
        DiffEntropyMethod::Vasicek | DiffEntropyMethod::Ebrahimi | DiffEntropyMethod::Correa => 3,
    };
    validate_min_len_finite("differential_entropy", "x", x, min_n)?;
    let log_scale = resolve_log_scale(base)?;

    let xs = sorted_finite("x", x)?;
    let n = xs.len();
    let nf = n as f64;
    let max_m = match method {
        DiffEntropyMethod::VanEs => n - 1,
        DiffEntropyMethod::Vasicek | DiffEntropyMethod::Ebrahimi | DiffEntropyMethod::Correa => {
            (n - 1) / 2
        }
    };

    let m = match window_length {
        Some(w) => {
            if w < 1 || w > max_m {
                return Err(SoError::InvalidInput(format!(
                    "differential_entropy: window_length must satisfy 1 <= m <= {max_m} for n={n}, got {w}"
                )));
            }
            w
        }
        None => ((nf.sqrt() + 0.5).floor() as usize).clamp(1, max_m),
    };
    let mf = m as f64;
    let mi = m as isize;

    let h_nats = match method {
        DiffEntropyMethod::Vasicek => {
            let factor = nf / (2.0 * mf);
            let mut acc = NeumaierSum::new();
            for i in 0..n {
                let ii = i as isize;
                let diff = padded_at(&xs, ii + mi) - padded_at(&xs, ii - mi);
                if diff <= 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }
                acc.add((factor * diff).ln());
            }
            acc.sum() / nf
        }
        DiffEntropyMethod::VanEs => {
            let factor = (nf + 1.0) / mf;
            let mut term1 = NeumaierSum::new();
            for i in 0..(n - m) {
                let diff = xs[i + m] - xs[i];
                if diff <= 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }
                term1.add((factor * diff).ln());
            }
            let mut harmonic = NeumaierSum::new();
            for k in m..=n {
                harmonic.add(1.0 / (k as f64));
            }
            term1.sum() / ((n - m) as f64) + harmonic.sum() + mf.ln() - (nf + 1.0).ln()
        }
        DiffEntropyMethod::Ebrahimi => {
            let mut acc = NeumaierSum::new();
            for i in 0..n {
                let ii = i as isize;
                let diff = padded_at(&xs, ii + mi) - padded_at(&xs, ii - mi);
                if diff <= 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }
                let i1 = i + 1;
                let ci = if i1 <= m {
                    1.0 + ((i1 - 1) as f64) / mf
                } else if i1 > n - m {
                    1.0 + ((n - i1) as f64) / mf
                } else {
                    2.0
                };
                acc.add((nf * diff / (ci * mf)).ln());
            }
            acc.sum() / nf
        }
        DiffEntropyMethod::Correa => {
            let win_len = (2 * m + 1) as f64;
            let mut acc = NeumaierSum::new();
            for i in 0..n {
                let ii = i as isize;
                let mut sum_w = NeumaierSum::new();
                for d in -mi..=mi {
                    sum_w.add(padded_at(&xs, ii + d));
                }
                let mean_w = sum_w.sum() / win_len;
                let mut num = NeumaierSum::new();
                let mut den = NeumaierSum::new();
                for d in -mi..=mi {
                    let delta = padded_at(&xs, ii + d) - mean_w;
                    num.add(delta * (d as f64));
                    den.add(delta * delta);
                }
                let num_v = num.sum();
                let den_v = nf * den.sum();
                if num_v <= 0.0 || den_v <= 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }
                acc.add((num_v / den_v).ln());
            }
            -acc.sum() / nf
        }
    };

    Ok(h_nats * log_scale)
}
