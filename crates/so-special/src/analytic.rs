//! Analytic special functions: exponential integrals ($E_1, \operatorname{Ei}$),
//! Riemann and Hurwitz zeta functions ($\zeta(s), \zeta(s, q)$), and Spence's dilogarithm
//! ($\operatorname{Li}_2(1 - z)$).
//!
//! Pure-Rust implementations achieving $\le 10^{-13}$ relative accuracy across interior,
//! near-singularity, near-zero, and large-argument asymptotic regimes without cancellation.

use std::f64::consts::{EULER_GAMMA, FRAC_1_SQRT_2, LN_2, PI};

use crate::gamma::{BERNOULLI_EVEN, tgamma};

/// $\pi^2 / 6 = \zeta(2)$.
const PI_SQ_OVER_6: f64 = PI * PI / 6.0;

/// Exact double-double split of $\ln 2$.
const LN2_DD: (f64, f64) = (LN_2, 2.319_046_813_846_299_6e-17);

/// Exact double-double split of $2\pi e$ for reflection prefactor accuracy.
const TWO_PI_E_DD: (f64, f64) = (17.079_468_445_347_135, -1.354_763_058_100_484_9e-15);

/// Exact double-double splits of even Bernoulli numbers $B_2, B_4, \dots, B_{24}$.
const BERNOULLI_EVEN_DD: [(f64, f64); 12] = [
    (0.166_666_666_666_666_66, 9.251_858_538_542_97e-18),
    (-0.033_333_333_333_333_33, -4.625_929_269_271_486e-19),
    (0.023_809_523_809_523_808, 1.321_694_076_934_71e-18),
    (-0.033_333_333_333_333_33, -4.625_929_269_271_486e-19),
    (0.075_757_575_757_575_76, -2.102_695_122_396_13e-18),
    (-0.253_113_553_113_553_1, -1.106_156_273_619_203_7e-17),
    (1.166_666_666_666_666_7, -7.401_486_830_834_377e-17),
    (-7.092_156_862_745_098, -3.274_069_468_698_501e-16),
    (54.971_177_944_862_156, -1.958_889_747_709_549_3e-16),
    (-529.124_242_424_242_4, 6.890_111_377_067_638e-16),
    (6_192.123_188_405_797, 9.226_757_844_073_186e-14),
    (-86_580.253_113_553_12, 3.592_670_646_124_270_5e-12),
];

/// High-precision split of the unique real zero $x_0 \approx 0.37250741078136663446$ of
/// $\operatorname{Ei}(x) = 0$ so $x_0 = \text{EI\_ZERO\_HI} + \text{EI\_ZERO\_LO}$ to $> 30$ digits.
const EI_ZERO_HI: f64 = 0.3725074107813666;
const EI_ZERO_LO: f64 = 1.3140183414386028e-17;

/// Positive nodes and weights of the 8-point Gauss–Legendre rule on $[-1, 1]$.
const GL8_POS: [(f64, f64); 4] = [
    (0.1834346424956498, 0.362683783378362),
    (0.525532409916329, 0.3137066458778873),
    (0.7966664774136267, 0.2223810344533745),
    (0.9602898564975363, 0.1012285362903763),
];

/// Computes the exponential integral $E_1(x) = \int_x^{\infty} \frac{e^{-t}}{t}\,dt$ for $x \ge 0$.
///
/// Uses the alternating power series on $(0, 1]$ and the modified Lentz Legendre continued
/// fraction for $x > 1$. Returns $+\infty$ at $x = 0$, $0$ at $x = +\infty$, and `NaN` for $x < 0$.
#[must_use]
pub fn exp1(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }

    if x <= 1.0 {
        let mut sum = 0.0;
        let mut term = 1.0;
        for k in 1..100u32 {
            let kf = f64::from(k);
            term *= -x / kf;
            let add = term / kf;
            sum += add;
            if add.abs() <= f64::EPSILON * sum.abs() {
                break;
            }
        }
        return -EULER_GAMMA - x.ln() - sum;
    }

    // Modified Lentz Legendre continued fraction for Gamma(0, x) = E_1(x).
    const TINY: f64 = 1e-300;
    let mut b = x + 1.0;
    let mut f = b;
    let mut c = f;
    let mut d = 0.0;
    for n in 1..5_000u32 {
        let nf = f64::from(n);
        let an = -(nf * nf);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() <= 1e-15 {
            break;
        }
    }

    if x > 700.0 {
        (-x - f.ln()).exp()
    } else {
        (-x).exp() / f
    }
}

/// Computes the Cauchy principal value exponential integral
/// $\operatorname{Ei}(x) = -\operatorname{P.V.}\int_{-x}^{\infty} \frac{e^{-t}}{t}\,dt$
/// for all real $x \in (-\infty, +\infty)$.
///
/// Uses $\operatorname{Ei}(x) = -E_1(-x)$ for $x < 0$, cancellation-free Gauss–Legendre
/// integration from the double-double root $x_0 \approx 0.37250741078136663$ near the zero,
/// positive power series on $(0, 40)$, and optimal asymptotic truncation for $x \ge 40$.
#[must_use]
pub fn expi(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    if x < 0.0 {
        return -exp1(-x);
    }

    let dx = (x - EI_ZERO_HI) - EI_ZERO_LO;
    if dx.abs() < 0.12 {
        let half = 0.5 * dx;
        let mut acc = 0.0;
        for &(node, weight) in &GL8_POS {
            let t1 = EI_ZERO_HI + (EI_ZERO_LO + half * (1.0 - node));
            let t2 = EI_ZERO_HI + (EI_ZERO_LO + half * (1.0 + node));
            acc += weight * (t1.exp() / t1 + t2.exp() / t2);
        }
        return half * acc;
    }

    if x < 40.0 {
        let mut sum = 0.0;
        let mut term = 1.0;
        for k in 1..300u32 {
            let kf = f64::from(k);
            term *= x / kf;
            let add = term / kf;
            sum += add;
            if add <= f64::EPSILON * sum {
                break;
            }
        }
        return EULER_GAMMA + x.ln() + sum;
    }

    // Optimal asymptotic expansion: Ei(x) ~ (e^x / x) * sum_{k >= 0} k! / x^k.
    let mut sum = 1.0;
    let mut term = 1.0;
    let mut prev = f64::INFINITY;
    for k in 1..100u32 {
        let next = term * f64::from(k) / x;
        if next > prev {
            break;
        }
        prev = next;
        term = next;
        sum += term;
        if term <= f64::EPSILON * sum {
            break;
        }
    }

    if x > 700.0 {
        (x - x.ln() + sum.ln()).exp()
    } else {
        (x.exp() / x) * sum
    }
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

#[inline]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

#[inline]
fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s, e) = two_sum(a.0, b.0);
    quick_two_sum(s, e + a.1 + b.1)
}

#[inline]
fn dd_sub(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    dd_add(a, (-b.0, -b.1))
}

#[inline]
fn dd_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (p, e) = two_prod(a.0, b.0);
    quick_two_sum(p, e + a.0 * b.1 + a.1 * b.0)
}

#[inline]
fn dd_div(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let q1 = a.0 / b.0;
    let r1 = dd_sub(a, dd_mul((q1, 0.0), b));
    let q2 = r1.0 / b.0;
    let r2 = dd_sub(r1, dd_mul((q2, 0.0), b));
    let q3 = r2.0 / b.0;
    let (s, e) = quick_two_sum(q1, q2);
    dd_add((s, e), (q3, 0.0))
}

#[inline]
fn dd_norm(a: (f64, f64)) -> ((f64, f64), i32) {
    let (_, e) = libm::frexp(a.0);
    let scale = libm::ldexp(1.0, -e);
    ((a.0 * scale, a.1 * scale), e)
}

fn dd_ln(x: (f64, f64)) -> (f64, f64) {
    let (_, mut e) = libm::frexp(x.0);
    let scale = libm::ldexp(1.0, -e);
    let mut m = (x.0 * scale, x.1 * scale);
    if m.0 < FRAC_1_SQRT_2 {
        m = (2.0 * m.0, 2.0 * m.1);
        e -= 1;
    }
    let u = dd_div(dd_sub(m, (1.0, 0.0)), dd_add(m, (1.0, 0.0)));
    let u2 = dd_mul(u, u);
    let mut term = u;
    let mut acc = u;
    for k in 1..22u32 {
        term = dd_mul(term, u2);
        let c = dd_div(term, (f64::from(2 * k + 1), 0.0));
        acc = dd_add(acc, c);
        if c.0.abs() < 1e-33 {
            break;
        }
    }
    acc = (2.0 * acc.0, 2.0 * acc.1);
    if e != 0 {
        acc = dd_add(acc, dd_mul((f64::from(e), 0.0), LN2_DD));
    }
    acc
}

fn dd_exp(x: (f64, f64)) -> (f64, f64) {
    if x.0 > 710.0 {
        return (f64::INFINITY, 0.0);
    }
    if x.0 < -750.0 {
        return (0.0, 0.0);
    }
    let k = (x.0 / LN_2).round() as i32;
    let r = dd_sub(x, dd_mul((f64::from(k), 0.0), LN2_DD));
    let t = (0.25 * r.0, 0.25 * r.1);
    let mut acc = (1.0, 0.0);
    let mut term = (1.0, 0.0);
    for n in 1..22u32 {
        term = dd_div(dd_mul(term, t), (f64::from(n), 0.0));
        acc = dd_add(acc, term);
        if term.0.abs() < 1e-33 {
            break;
        }
    }
    acc = dd_mul(acc, acc);
    acc = dd_mul(acc, acc);
    (libm::ldexp(acc.0, k), libm::ldexp(acc.1, k))
}

fn dd_pow(base: (f64, f64), exp_s: f64) -> (f64, f64) {
    dd_exp(dd_mul((exp_s, 0.0), dd_ln(base)))
}

fn dd_pow_u64(base: (f64, f64), mut n: u64) -> ((f64, f64), i32) {
    let mut res = (1.0, 0.0);
    let mut res_e = 0i32;
    let (mut b, mut b_e) = dd_norm(base);
    while n > 0 {
        if (n & 1) != 0 {
            res = dd_mul(res, b);
            let (nr, de) = dd_norm(res);
            res = nr;
            res_e = res_e.saturating_add(b_e).saturating_add(de);
        }
        n >>= 1;
        if n > 0 {
            b = dd_mul(b, b);
            let (nb, de) = dd_norm(b);
            b = nb;
            b_e = b_e.saturating_mul(2).saturating_add(de);
        }
    }
    (res, res_e)
}

/// Computes `(mantissa, exp2)` such that $2 \Gamma(a) / (2\pi)^a = \text{mantissa} \cdot 2^{\text{exp2}}$
/// to full `f64` accuracy without intermediate overflow, for $1 < a \le 500$.
fn reflection_prefactor_scaled(a: f64) -> (f64, i32) {
    if a < 12.0 {
        let val = 2.0 * tgamma(a) / (2.0 * PI).powf(a);
        return libm::frexp(val);
    }
    let n = a.floor() as u64;
    let f = a - (n as f64);
    let b = dd_div((a, 0.0), TWO_PI_E_DD);
    let (p_dd, p_e) = dd_pow_u64(b, n);
    let bf = (f * b.0.ln()).exp();

    let inv_a = 1.0 / a;
    let inv_a2 = inv_a * inv_a;
    let mut pow_inv = inv_a;
    let mut rem = 0.0;
    for (idx, &b2m) in BERNOULLI_EVEN.iter().enumerate() {
        let m = idx + 1;
        let denom = ((2 * m) * (2 * m - 1)) as f64;
        let term = b2m * pow_inv / denom;
        rem += term;
        if term.abs() <= 1e-17 * rem.abs() {
            break;
        }
        pow_inv *= inv_a2;
    }

    let fac = 2.0 * (2.0 * PI / a).sqrt() * rem.exp() * bf * p_dd.0;
    let (m, de) = libm::frexp(fac);
    (m, p_e.saturating_add(de))
}

#[inline]
fn scale_mul_exp2(c: f64, mantissa: f64, exp2: i32) -> f64 {
    if c == 0.0 {
        return 0.0;
    }
    let val = c * mantissa;
    if !(-1000..=1000).contains(&exp2) {
        let half = exp2 / 2;
        libm::ldexp(libm::ldexp(val, half), exp2 - half)
    } else {
        libm::ldexp(val, exp2)
    }
}

/// Computes $\cos(\pi u)$ with exact reduction modulo 2 so zeros at half-integers are exact.
#[inline]
fn cos_pi_exact(u: f64) -> f64 {
    let reduced = u - 2.0 * (0.5 * u).round();
    let au = reduced.abs();
    if au <= 0.25 {
        (PI * au).cos()
    } else if au <= 0.75 {
        (PI * (0.5 - au)).sin()
    } else {
        -(PI * (1.0 - au)).cos()
    }
}

/// Double-double Euler–Maclaurin summation for $\zeta(s, q)$ on $s < 0$ where
/// moderate cancellation between the shifted direct sum and integral requires > 53 bits.
fn hurwitz_em_dd(s: f64, q: f64) -> f64 {
    let target = (0.5 * s.abs() + 12.0).max(14.0);
    let n_shift = ((target - q).ceil().max(0.0) as usize).min(200);

    let mut direct = (0.0, 0.0);
    let neg_s = -s;
    let q_dd = (q, 0.0);
    for k in 0..n_shift {
        let qk = dd_add(q_dd, (k as f64, 0.0));
        direct = dd_add(direct, dd_pow(qk, neg_s));
    }

    let a = dd_add(q_dd, (n_shift as f64, 0.0));
    let sm1 = s - 1.0;
    let a_neg_s = dd_pow(a, neg_s);
    let integral = dd_div(dd_mul(a, a_neg_s), (sm1, 0.0));
    let half_term = (0.5 * a_neg_s.0, 0.5 * a_neg_s.1);
    let mut total = dd_add(dd_add(direct, integral), half_term);

    let inv_a = dd_div((1.0, 0.0), a);
    let inv_a2 = dd_mul(inv_a, inv_a);
    let mut prod = dd_mul(dd_mul((0.5 * s, 0.0), a_neg_s), inv_a);
    let mut prev_abs = f64::INFINITY;

    for (idx, &b2m) in BERNOULLI_EVEN_DD.iter().enumerate() {
        let m = idx + 1;
        if m > 1 {
            let two_m = (2 * m) as f64;
            let num = dd_mul((s + two_m - 3.0, 0.0), (s + two_m - 2.0, 0.0));
            let den = ((two_m - 1.0) * two_m, 0.0);
            prod = dd_div(dd_mul(dd_mul(prod, num), inv_a2), den);
        }
        let term = dd_mul(b2m, prod);
        let t_abs = term.0.abs();
        if m > 2 && t_abs > prev_abs {
            break;
        }
        prev_abs = t_abs;
        total = dd_add(total, term);
        if t_abs <= 1e-32 * total.0.abs().max(1e-300) {
            break;
        }
    }

    total.0
}

/// Hurwitz functional equation for $s \le -7$ and $q \in (0, 1]$:
/// $\zeta(1 - a, q) = \frac{2\Gamma(a)}{(2\pi)^a} \sum_{k=1}^{\infty} \frac{\cos(\pi a / 2 - 2\pi k q)}{k^a}$.
fn hurwitz_reflect(s: f64, q: f64) -> f64 {
    if q == 1.0 {
        return zeta(s);
    }
    if q == 0.5 && (0.5 * s).fract() == 0.0 {
        return 0.0;
    }

    let a = 1.0 - s;
    let half_a = 0.5 * a;
    let frac_a = half_a - 2.0 * (0.5 * half_a).round();

    let mut total = 0.0;
    for k in 1..500u32 {
        let kf = f64::from(k);
        let kq = kf * q;
        let frac_kq = kq - kq.round();
        let c = cos_pi_exact(frac_a - 2.0 * frac_kq);
        let mag = if k == 1 { 1.0 } else { (-a * kf.ln()).exp() };
        total += c * mag;
        if k > 2 && mag <= 1e-17 * total.abs().max(1e-300) {
            break;
        }
        if k > 4 && total == 0.0 && mag < 1e-17 {
            break;
        }
    }

    if total == 0.0 {
        return 0.0;
    }
    if a > 500.0 {
        return total.signum() * f64::INFINITY;
    }
    let (m, exp2) = reflection_prefactor_scaled(a);
    scale_mul_exp2(total, m, exp2)
}

/// Computes the Hurwitz zeta function $\zeta(s, q) = \sum_{k=0}^{\infty} (q + k)^{-s}$
/// (and its analytic continuation for $s < 1$) for real $s \ne 1$ and $q > 0$ via
/// shifted Euler–Maclaurin summation ($s > 0$), compensated double-double Euler–Maclaurin
/// ($s \in (-7, 0)$ or large $q$), and Hurwitz's exact functional equation ($s \le -7$).
///
/// Returns $+\infty$ at the pole $s = 1$ and `NaN` for $q \le 0$ or `NaN` inputs.
#[must_use]
pub fn hurwitz_zeta(s: f64, q: f64) -> f64 {
    if s.is_nan() || q.is_nan() || q <= 0.0 {
        return f64::NAN;
    }
    if s == 1.0 {
        return f64::INFINITY;
    }
    if s.is_infinite() {
        return if s > 0.0 {
            if q > 1.0 {
                0.0
            } else if q == 1.0 {
                1.0
            } else {
                f64::INFINITY
            }
        } else {
            f64::NAN
        };
    }
    if q.is_infinite() {
        return if s > 1.0 { 0.0 } else { f64::NAN };
    }
    if s == 0.0 {
        return 0.5 - q;
    }

    if s < 0.0 {
        if q == 1.0 {
            return zeta(s);
        }
        if q >= s.abs() + 14.0 || s > -7.0 {
            return hurwitz_em_dd(s, q);
        }
        if q > 1.0 {
            let m = (q.ceil() as usize).saturating_sub(1);
            let q_frac = q - (m as f64);
            let base = hurwitz_reflect(s, q_frac);
            let qf_dd = (q_frac, 0.0);
            let neg_s = -s;
            let mut shift = (0.0, 0.0);
            for k in 0..m {
                let qk = dd_add(qf_dd, (k as f64, 0.0));
                shift = dd_add(shift, dd_pow(qk, neg_s));
            }
            return base - shift.0;
        }
        return hurwitz_reflect(s, q);
    }

    let target = (0.5 * s.abs() + 8.0).max(12.0);
    let n_shift = ((target - q).ceil().max(0.0) as usize).min(200);

    let mut direct = 0.0;
    for k in 0..n_shift {
        let qk = q + (k as f64);
        direct += (-s * qk.ln()).exp();
    }

    let a = q + (n_shift as f64);
    let ln_a = a.ln();
    let sm1 = s - 1.0;
    let integral = (-sm1 * ln_a).exp() / sm1;
    let a_neg_s = (-s * ln_a).exp();
    let half_term = 0.5 * a_neg_s;
    let base_sum = direct + integral + half_term;

    // Euler–Maclaurin Bernoulli remainder: sum_{m=1}^{12} B_{2m} / (2m)! * (s)_{2m-1} * a^{-s - 2m + 1}.
    let inv_a2 = 1.0 / (a * a);
    let mut prod = 0.5 * s * a_neg_s / a;
    let mut tail = 0.0;
    let mut prev_abs = f64::INFINITY;

    for (idx, &b2m) in BERNOULLI_EVEN.iter().enumerate() {
        let m = idx + 1;
        if m > 1 {
            let two_m = (2 * m) as f64;
            prod *= (s + two_m - 3.0) * (s + two_m - 2.0) * inv_a2 / ((two_m - 1.0) * two_m);
        }
        let term = b2m * prod;
        let term_abs = term.abs();
        if m > 2 && term_abs > prev_abs {
            break;
        }
        prev_abs = term_abs;
        tail += term;
        if term_abs <= f64::EPSILON * (base_sum + tail).abs().max(1e-300) {
            break;
        }
    }

    base_sum + tail
}

/// Computes the Riemann zeta function $\zeta(s)$ for all real $s \in \mathbb{R}$.
///
/// Uses Riemann's functional equation for $s < 0$ (returning exact trivial zeros at negative
/// even integers) and Euler–Maclaurin summation via [`hurwitz_zeta`] for $s > 0$.
#[must_use]
pub fn zeta(s: f64) -> f64 {
    if s.is_nan() {
        return f64::NAN;
    }
    if s == 1.0 {
        return f64::INFINITY;
    }
    if s == 0.0 {
        return -0.5;
    }
    if s == f64::INFINITY {
        return 1.0;
    }
    if s == f64::NEG_INFINITY {
        return f64::NAN;
    }

    if s < 0.0 {
        let half_s = 0.5 * s;
        if half_s.fract() == 0.0 {
            return 0.0;
        }
        let k_floor = half_s.floor();
        let r = half_s - k_floor;
        let mut sin_val = if r <= 0.5 {
            (PI * r).sin()
        } else {
            (PI * (1.0 - r)).sin()
        };
        if ((k_floor as i64) & 1) != 0 {
            sin_val = -sin_val;
        }
        if sin_val == 0.0 {
            return 0.0;
        }
        let a = 1.0 - s;
        if a > 500.0 {
            return sin_val.signum() * f64::INFINITY;
        }
        let z_ref = zeta(a);
        let (m, exp2) = reflection_prefactor_scaled(a);
        return scale_mul_exp2(sin_val * z_ref, m, exp2);
    }

    if s > 55.0 {
        return 1.0;
    }
    hurwitz_zeta(s, 1.0)
}

/// Evaluates Spence's dilogarithm $\operatorname{spence}(z) = \operatorname{Li}_2(1 - z)$
/// on $z \in [0.5, 2.0]$ via the rapidly convergent Bernoulli–Debye expansion in
/// $u = -\ln z \in [-\ln 2, \ln 2]$.
fn spence_near_one(z: f64) -> f64 {
    let u = -(z - 1.0).ln_1p();
    let u2 = u * u;
    let mut sum = u - 0.25 * u2;
    let mut pow_u = u * u2;
    let mut fact = 6.0;

    for (idx, &b2k) in BERNOULLI_EVEN.iter().enumerate() {
        let k = idx + 1;
        if k > 1 {
            let two_k = (2 * k) as f64;
            pow_u *= u2;
            fact *= two_k * (two_k + 1.0);
        }
        let term = b2k * pow_u / fact;
        sum += term;
        if term.abs() <= f64::EPSILON * sum.abs().max(1e-300) {
            break;
        }
    }
    sum
}

/// Computes Spence's dilogarithm following SciPy's convention:
/// $\operatorname{spence}(z) = \operatorname{Li}_2(1 - z) = \int_1^z \frac{\ln t}{1 - t}\,dt$
/// for $z \ge 0$.
///
/// Uses Euler's reflection identity on $(0, 0.5)$, the Bernoulli–Debye series on $[0.5, 2]$,
/// and the Landen inversion + reflection reduction on $(2, +\infty)$. Returns $\pi^2 / 6$ at
/// $z = 0$, $0$ at $z = 1$, $-\infty$ at $z = +\infty$, and `NaN` for $z < 0$.
#[must_use]
pub fn spence(z: f64) -> f64 {
    if z.is_nan() || z < 0.0 {
        return f64::NAN;
    }
    if z == 0.0 {
        return PI_SQ_OVER_6;
    }
    if z == 1.0 {
        return 0.0;
    }
    if z.is_infinite() {
        return f64::NEG_INFINITY;
    }

    if z < 0.5 {
        PI_SQ_OVER_6 - z.ln() * (-z).ln_1p() - spence_near_one(1.0 - z)
    } else if z <= 2.0 {
        spence_near_one(z)
    } else {
        let w = 1.0 / z;
        let lz = z.ln();
        -0.5 * lz * lz - PI_SQ_OVER_6 - lz * (-w).ln_1p() + spence_near_one(1.0 - w)
    }
}
