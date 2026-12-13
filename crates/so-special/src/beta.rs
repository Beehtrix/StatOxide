//! Regularized Incomplete Beta function $I_x(a, b)$, its complement, and inverse.
//!
//! Eliminates catastrophic cancellation in large-$(a, b)$ prefactors via Stirling
//! residuals, evaluates via modified Lentz continued fractions using the symmetry
//! boundary $x_t = (a + 1)/(a + b + 2)$, and inverts via AS 109 initialization +
//! safeguarded bracketed Halley-Newton refinement.

use std::f64::consts::{LN_2, PI};

use crate::gamma::{lbeta, ln1p_minus_x, stirling_delta};
use crate::numerics::log1mexp;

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

/// Evaluates $(\ln I_x(a, b), \ln I_y(b, a))$ simultaneously without overflow,
/// underflow, or upper-tail cancellation using the continued-fraction threshold.
fn ln_betainc_pair(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    let threshold = (a + 1.0) / (a + b + 2.0);
    if x <= threshold {
        let ln_p = ln_betainc_cf(a, b, x, y).min(0.0);
        let ln_q = log1mexp(ln_p);
        (ln_p, ln_q)
    } else {
        let ln_q = ln_betainc_cf(b, a, y, x).min(0.0);
        let ln_p = log1mexp(ln_q);
        (ln_p, ln_q)
    }
}

/// Solves for $x \in (0, 0.5]$ such that $\ln I_x(a, b) = \text{ln\_p}$ and
/// $\ln(1 - I_x(a, b)) = \text{ln\_q}$ in log-coordinate space $u = \ln x \in (-\infty, -\ln 2]$.
///
/// Always operating on $x \le 0.5$ guarantees $y = 1 - x \ge 0.5$ (zero cancellation near 1)
/// and ensures geometric bracket contraction across extreme-skew parameter ratios.
fn betaincinv_half(a: f64, b: f64, ln_p: f64, ln_q: f64) -> f64 {
    if a == 1.0 {
        return -(ln_q / b).exp_m1();
    }
    if b == 1.0 {
        return (ln_p / a).exp();
    }

    let ln_b = lbeta(a, b);
    let ln_x_asym = (ln_p + a.ln() + ln_b) / a;
    let u_hi_max = -LN_2;
    let mut u = ln_x_asym;
    if !u.is_finite() || u >= u_hi_max - 1e-9 {
        let mean = a / (a + b);
        u = if mean > 0.0 {
            mean.min(0.45).ln()
        } else {
            -1.0
        };
    }

    if u < -700.0 {
        let (ln_p_min, _) = ln_betainc_pair(a, b, (-700.0_f64).exp(), 1.0);
        if ln_p_min > ln_p {
            let u_est = -700.0 + (ln_p - ln_p_min) / a;
            if u_est < -745.14 {
                return 0.0;
            }
            u = u_est.max(-745.0);
        } else {
            u = -700.0;
        }
    }

    let solve_q = ln_q < ln_p;
    let mut lo = -745.14_f64;
    let mut hi = u_hi_max;
    u = u.clamp(lo + 1e-6, hi - 1e-12);

    for _ in 0..100 {
        let x = u.exp();
        if x == 0.0 {
            return 0.0;
        }
        let y = 1.0 - x;
        let (ln_ix, ln_icx) = ln_betainc_pair(a, b, x, y);
        let (f_val, ln_denom, tol_ref) = if solve_q {
            (ln_q - ln_icx, ln_icx, ln_q.abs().max(1.0))
        } else {
            (ln_ix - ln_p, ln_ix, ln_p.abs().max(1.0))
        };

        if f_val == 0.0 {
            return x;
        }
        if f_val < 0.0 {
            lo = lo.max(u);
        } else {
            hi = hi.min(u);
        }
        if f_val.abs() <= 1e-15 * tol_ref {
            return x;
        }

        // Exact derivative in u = ln(x): d(ln I_x)/du = x * pdf / I_x,
        // and d(-ln(1 - I_x))/du = x * pdf / (1 - I_x).
        let ln_y = (-x).ln_1p();
        let ln_gp = ln_beta_prefactor(a, b, x, y) - ln_y - ln_denom;
        let mut u_next = f64::NAN;
        if (-700.0..700.0).contains(&ln_gp) {
            let gp = ln_gp.exp();
            if gp > 0.0 && gp.is_finite() {
                let du = -f_val / gp;
                if du.abs() <= 1e-15 {
                    return x;
                }
                if du.abs() < 100.0 {
                    u_next = u + du;
                }
            }
        }

        if !u_next.is_finite() || u_next <= lo || u_next >= hi {
            u_next = 0.5 * (lo + hi);
        }
        if u_next == u {
            return x;
        }
        u = u_next;
        if (hi - lo) <= 2e-15 * u.abs().max(1.0) {
            break;
        }
    }

    u.exp()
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
    let ln_p = p.ln();
    let ln_q = (-p).ln_1p();
    let (ln_p_mid, _) = ln_betainc_pair(a, b, 0.5, 0.5);
    if ln_p == ln_p_mid {
        return 0.5;
    }
    if ln_p < ln_p_mid {
        betaincinv_half(a, b, ln_p, ln_q)
    } else {
        1.0 - betaincinv_half(b, a, ln_q, ln_p)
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
    let ln_q = q.ln();
    let ln_p = (-q).ln_1p();
    let (_, ln_q_mid) = ln_betainc_pair(a, b, 0.5, 0.5);
    if ln_q == ln_q_mid {
        return 0.5;
    }
    if ln_q < ln_q_mid {
        1.0 - betaincinv_half(b, a, ln_q, ln_p)
    } else {
        betaincinv_half(a, b, ln_p, ln_q)
    }
}
