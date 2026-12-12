//! Regularized Incomplete Beta function $I_x(a, b)$, its complement, and inverse.
//!
//! Eliminates catastrophic cancellation in large-$(a, b)$ prefactors via Stirling
//! residuals, evaluates via modified Lentz continued fractions using the symmetry
//! boundary $x_t = (a + 1)/(a + b + 2)$, and inverts via AS 109 initialization +
//! safeguarded bracketed Halley-Newton refinement.

use std::f64::consts::PI;

use crate::erf::norm_ppf;
use crate::gamma::{lbeta, ln1p_minus_x, stirling_delta};

/// Exact $2\pi$.
const TWO_PI: f64 = 2.0 * PI;

/// Computes $\ln\bigl(\frac{x^a y^b}{B(a, b)}\bigr)$ where $y = 1 - x$, avoiding
/// catastrophic cancellation when both $a \ge 10$ and $b \ge 10$.
pub(crate) fn ln_beta_prefactor(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if a >= 10.0 && b >= 10.0 {
        let r = b * x - a * y;
        let u = r / a;
        let v = -r / b;
        if u > -0.9 && v > -0.9 {
            let ab = a + b;
            let p = a / ab;
            let q = b / ab;
            return a * ln1p_minus_x(u) + b * ln1p_minus_x(v) + 0.5 * (p * q * ab / TWO_PI).ln()
                - (stirling_delta(a) + stirling_delta(b) - stirling_delta(ab));
        }
    }
    let ln_y = if x < 0.5 { (-x).ln_1p() } else { y.ln() };
    a * x.ln() + b * ln_y - lbeta(a, b)
}

/// Evaluates $\ln I_x(a, b)$ directly via the modified Lentz continued fraction.
/// Assumes $x \le (a + 1) / (a + b + 2)$ and $x \in (0, 1)$, $y = 1 - x$.
fn ln_betainc_cf(a: f64, b: f64, x: f64, y: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let ln_pre = ln_beta_prefactor(a, b, x, y) - a.ln();

    let mut c = 1.0;
    let mut d = 1.0 - (a + b) * x / (a + 1.0);
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..20_000u32 {
        let mf = f64::from(m);
        let m2 = 2.0 * mf;

        // Even step d_{2m}
        let aa_even = mf * (b - mf) * x / ((a + m2 - 1.0) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step d_{2m+1}
        let aa_odd = -(a + mf) * (a + b + mf) * x / ((a + m2) * (a + m2 + 1.0));
        d = 1.0 + aa_odd * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;

        if (delta - 1.0).abs() <= 1e-15 {
            break;
        }
    }

    ln_pre + h.ln()
}

/// Evaluates $I_x(a, b)$ (when `complement == false`) or $1 - I_x(a, b)$ (when `complement == true`)
/// while retaining both $x$ and $y = 1 - x$ to avoid rounding cancellation near 0 or 1.
fn betainc_impl(a: f64, b: f64, x: f64, y: f64, complement: bool) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() || a <= 0.0 || b <= 0.0 || !(0.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return if complement { 1.0 } else { 0.0 };
    }
    if x == 1.0 {
        return if complement { 0.0 } else { 1.0 };
    }

    let threshold = (a + 1.0) / (a + b + 2.0);
    if x <= threshold {
        let val = ln_betainc_cf(a, b, x, y).exp().min(1.0);
        if complement { 1.0 - val } else { val }
    } else {
        let val = ln_betainc_cf(b, a, y, x).exp().min(1.0);
        if complement { val } else { 1.0 - val }
    }
}

/// Computes the regularized incomplete Beta function
/// $I_x(a, b) = \frac{1}{B(a, b)} \int_0^x t^{a-1}(1 - t)^{b-1}\,dt$.
#[must_use]
pub fn betainc(a: f64, b: f64, x: f64) -> f64 {
    betainc_impl(a, b, x, 1.0 - x, false)
}

/// Computes the upper-tail regularized incomplete Beta function
/// $1 - I_x(a, b) = I_{1 - x}(b, a)$ directly without tail cancellation.
#[must_use]
pub fn betaincc(a: f64, b: f64, x: f64) -> f64 {
    betainc_impl(a, b, x, 1.0 - x, true)
}

/// Solves $I_x(a, b) = p$ for $0 < p \le 0.5$ via AS 109 / asymptotic initialization
/// and safeguarded bracketed Halley-Newton refinement.
fn betaincinv_lower(a: f64, b: f64, p: f64) -> f64 {
    if a == 1.0 {
        return -((-p).ln_1p() / b).exp_m1();
    }
    if b == 1.0 {
        return (p.ln() / a).exp();
    }

    let ln_b = lbeta(a, b);
    let ln_p = p.ln();
    let ln_x_asym = (ln_p + a.ln() + ln_b) / a;
    if ln_x_asym < -745.0 {
        return 0.0;
    }

    // Initial guess x0.
    let mut x = if a >= 1.0 && b >= 1.0 {
        // Cran-Martin-Thomas (AS 109) Cornish-Fisher approximation.
        let yp = -norm_ppf(p);
        let r = (yp * yp - 3.0) / 6.0;
        let s = 1.0 / (2.0 * a - 1.0);
        let t = 1.0 / (2.0 * b - 1.0);
        let h = 2.0 / (s + t);
        let w = yp * (h + r).sqrt() / h - (t - s) * (r + 5.0 / 6.0 - 2.0 / (3.0 * h));
        let exp2w = (2.0 * w).exp();
        if exp2w.is_finite() {
            a / (a + b * exp2w)
        } else {
            ln_x_asym.exp()
        }
    } else {
        // Small-parameter asymptotic initialization (Cephes / Boost).
        let ab = a + b;
        let t = (a * (a / ab).ln()).exp() / a;
        let u = (b * (b / ab).ln()).exp() / b;
        let w = t + u;
        if p < t / w {
            let x_small = ln_x_asym.exp();
            if x_small > 0.0 && x_small < 0.5 {
                x_small
            } else {
                (a * w * p).powf(1.0 / a)
            }
        } else {
            1.0 - (b * w * (1.0 - p)).powf(1.0 / b)
        }
    };

    if !x.is_finite() || x <= 0.0 || x >= 1.0 {
        let asym = ln_x_asym.exp();
        x = if asym.is_finite() && asym > 0.0 && asym < 1.0 {
            asym
        } else {
            a / (a + b)
        };
    }

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let use_log = p < 1e-4;

    for _ in 0..80 {
        let y = 1.0 - x;
        let (f_val, ln_ix) = if use_log {
            let cur = betainc_impl(a, b, x, y, false);
            let ln_v = if cur > 0.0 {
                cur.ln()
            } else {
                ln_betainc_cf(a, b, x, y)
            };
            (ln_v - ln_p, ln_v)
        } else {
            (betainc_impl(a, b, x, y, false) - p, 0.0)
        };

        if f_val == 0.0 {
            return x;
        }
        if f_val < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }

        if use_log {
            if f_val.abs() <= 1e-15 * ln_p.abs().max(1.0) {
                return x;
            }
        } else if f_val.abs() <= 1e-15 * p {
            return x;
        }

        let ln_y = if x < 0.5 { (-x).ln_1p() } else { y.ln() };
        let ln_pdf = ln_beta_prefactor(a, b, x, y) - x.ln() - ln_y;
        let mut x_next = f64::NAN;

        if use_log {
            // Multiplicative Newton in (ln x, ln I_x): d(ln I_x)/d(ln x) = x * pdf / I_x ~ a.
            let g_t = (ln_pdf + x.ln() - ln_ix).exp();
            if g_t > 0.0 && g_t.is_finite() {
                let dt = -f_val / g_t;
                if dt.abs() <= 2e-15 {
                    return x;
                }
                if dt.abs() < 50.0 {
                    x_next = x * dt.exp();
                }
            }
        } else {
            let pdf = ln_pdf.exp();
            if pdf > 0.0 && pdf.is_finite() {
                let h = -f_val / pdf;
                let r = (a - 1.0) / x - (b - 1.0) / y;
                let denom = 1.0 + 0.5 * h * r;
                let delta = if denom.abs() > 0.1 { h / denom } else { h };
                if delta.abs() <= 2e-15 * x.abs().max(f64::MIN_POSITIVE) {
                    return x;
                }
                x_next = x + delta;
            }
        }

        if !x_next.is_finite() || x_next <= lo || x_next >= hi {
            x_next = if lo > 0.0 && hi / lo > 16.0 {
                (lo * hi).sqrt()
            } else {
                0.5 * (lo + hi)
            };
        }

        if x_next == x {
            return x;
        }
        let rel_change = (x_next - x).abs() / x_next.abs().max(f64::MIN_POSITIVE);
        x = x_next;
        if rel_change <= 1e-14 && (hi - lo) <= 1e-12 * x.max(1e-300) {
            break;
        }
        if (hi - lo) <= 2.0 * f64::EPSILON * x.max(f64::MIN_POSITIVE) {
            break;
        }
    }

    x
}

/// Computes the inverse regularized incomplete Beta function:
/// finds $x \in [0, 1]$ such that $I_x(a, b) = p$ for $a > 0, b > 0, p \in [0, 1]$.
#[must_use]
pub fn betaincinv(a: f64, b: f64, p: f64) -> f64 {
    if a.is_nan() || b.is_nan() || p.is_nan() || a <= 0.0 || b <= 0.0 || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return 0.0;
    }
    if p == 1.0 {
        return 1.0;
    }
    if p <= 0.5 {
        betaincinv_lower(a, b, p)
    } else {
        1.0 - betaincinv_lower(b, a, 1.0 - p)
    }
}

/// Computes the upper-tail inverse regularized incomplete Beta function:
/// finds $x \in [0, 1]$ such that $1 - I_x(a, b) = q$ for $a > 0, b > 0, q \in [0, 1]$.
#[must_use]
pub fn betainccinv(a: f64, b: f64, q: f64) -> f64 {
    if a.is_nan() || b.is_nan() || q.is_nan() || a <= 0.0 || b <= 0.0 || !(0.0..=1.0).contains(&q) {
        return f64::NAN;
    }
    if q == 0.0 {
        return 1.0;
    }
    if q == 1.0 {
        return 0.0;
    }
    if q <= 0.5 {
        1.0 - betaincinv_lower(b, a, q)
    } else {
        betaincinv_lower(a, b, 1.0 - q)
    }
}
