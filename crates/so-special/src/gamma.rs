//! Gamma, Beta, Polygamma, and Regularized Incomplete Gamma functions and inverses.
//!
//! All large-argument and tail regimes avoid catastrophic cancellation via
//! DiDonato-Morris Stirling residuals, Temme's uniform asymptotic expansion,
//! modified Lentz continued fractions, and safeguarded bracketed Halley-Newton inversion.

use std::f64::consts::{EULER_GAMMA, LN_2, PI};

use crate::erf::norm_ppf;
use crate::numerics::{horner, log1mexp};

/// Exact $\frac{1}{2}\ln(2\pi)$.
const HALF_LN_2PI: f64 = 0.9189385332046727;

/// Exact $2\pi$.
const TWO_PI: f64 = 2.0 * PI;

/// Exact $\ln(n!)$ for $n = 0, \dots, 20$.
const LN_FACTORIAL_TABLE: [f64; 21] = [
    0.0,
    0.0,
    LN_2,
    1.791759469228055,
    3.1780538303479458,
    4.787491742782046,
    6.579251212010101,
    8.525161361065415,
    10.60460290274525,
    12.801827480081469,
    15.104412573075516,
    17.502307845873887,
    19.987214495661885,
    22.552163853123425,
    25.19122118273868,
    27.89927138384089,
    30.671860106080672,
    33.50507345013689,
    36.39544520803305,
    39.339884187199495,
    42.335616460753485,
];

/// Stirling correction coefficients $B_{2k} / (2k (2k - 1))$ for $k = 1, \dots, 8$.
const STIRLING_COEFFS: [f64; 8] = [
    0.08333333333333333,
    -0.002777777777777778,
    0.0007936507936507937,
    -0.0005952380952380953,
    0.0008417508417508417,
    -0.0019175269175269176,
    0.00641025641025641,
    -0.029550653594771242,
];

/// Even Bernoulli numbers $B_{2k}$ for $k = 1, \dots, 12$.
pub(crate) const BERNOULLI_EVEN: [f64; 12] = [
    0.16666666666666666,
    -0.03333333333333333,
    0.023809523809523808,
    -0.03333333333333333,
    0.07575757575757576,
    -0.2531135531135531,
    1.1666666666666667,
    -7.092156862745098,
    54.971177944862156,
    -529.1242424242424,
    6192.123188405797,
    -86580.25311355312,
];

/// Digamma asymptotic coefficients $-B_{2k} / (2k)$ for $k = 1, \dots, 8$.
const DIGAMMA_COEFFS: [f64; 8] = [
    -0.08333333333333333,
    0.008333333333333333,
    -0.003968253968253968,
    0.004166666666666667,
    -0.007575757575757576,
    0.021092796092796094,
    -0.08333333333333333,
    0.4432598039215686,
];

/// Temme uniform asymptotic polynomials $d_0(\eta) \dots d_4(\eta)$ for large-$a$ incomplete gamma.
const TEMME_D0: [f64; 14] = [
    -0.3333333333333333,
    0.08333333333333333,
    -0.014814814814814815,
    0.0011574074074074073,
    0.0003527336860670194,
    -0.0001787551440329218,
    3.919263178522438e-5,
    -2.185448510679992e-6,
    -1.85406221071516e-6,
    8.296711340953087e-7,
    -1.7665952736826078e-7,
    6.707853543401498e-9,
    1.0261809784240309e-8,
    -4.382036018453353e-9,
];
const TEMME_D1: [f64; 12] = [
    -0.02962962962962963,
    0.003472222222222222,
    0.0014109347442680777,
    -0.000893775720164609,
    0.00023515579071134627,
    -1.5298139574759944e-5,
    -1.483249768572128e-5,
    7.467040206857778e-6,
    -1.766595273682608e-6,
    7.378638897741648e-8,
    1.231417174108837e-7,
    -5.696646823989359e-8,
];
const TEMME_D2: [f64; 10] = [
    0.0028218694885361554,
    -0.0026813271604938273,
    0.0009406231628453851,
    -7.649069787379973e-5,
    -8.899498611432768e-5,
    5.226928144800444e-5,
    -1.4132762189460864e-5,
    6.640775007967483e-7,
    1.231417174108837e-6,
    -6.266311506388295e-7,
];
const TEMME_D3: [f64; 8] = [
    0.0018812463256907702,
    -0.00022947209362139917,
    -0.0003559799444573107,
    0.0002613464072400222,
    -8.479657313676519e-5,
    4.6485425055772385e-6,
    9.851337392870696e-6,
    -5.639680355749465e-6,
];
const TEMME_D4: [f64; 6] = [
    -0.0007119598889146215,
    0.0007840392217200666,
    -0.00033918629254706074,
    2.3242712527886193e-5,
    5.9108024357224175e-5,
    -3.947776249024626e-5,
];

/// Taylor coefficients of $\ln\Gamma(1 + a) / a = -\gamma + \sum_{k=2}^{25} \frac{(-1)^k \zeta(k)}{k} a^{k-1}$
/// for $|a| \le 0.25$, avoiding `1.0 + a` precision loss as $a \to 0$.
const LGAMMA1P_COEFFS: [f64; 25] = [
    -EULER_GAMMA,
    0.8224670334241132,
    -0.40068563438653143,
    0.27058080842778454,
    -0.20738555102867398,
    0.1695571769974082,
    -0.1440498967688461,
    0.12550966952474304,
    -0.11133426586956469,
    0.1000994575127818,
    -0.09095401714582904,
    0.083353840546109,
    -0.0769325164113522,
    0.07143294629536133,
    -0.06666870588242046,
    0.06250095514121304,
    -0.058823978658684585,
    0.055555767627403614,
    -0.05263167937961666,
    0.05000004769810169,
    -0.047619070330142226,
    0.04545455629320467,
    -0.04347826605304026,
    0.04166666915034121,
    -0.04000000119214014,
];

/// Computes $\ln\Gamma(1 + a)$ accurately for small $|a|$ without cancellation in `1.0 + a`.
#[inline]
fn lgamma1p(a: f64) -> f64 {
    if a.abs() <= 0.25 {
        a * horner(&LGAMMA1P_COEFFS, a)
    } else {
        lgamma(1.0 + a)
    }
}

/// Stirling correction residual $\Delta(x) = \ln\Gamma(x) - (x - \frac{1}{2})\ln x + x - \frac{1}{2}\ln(2\pi)$
/// accurate to full `f64` precision for $x \ge 10$.
#[inline]
pub(crate) fn stirling_delta(x: f64) -> f64 {
    let inv = 1.0 / x;
    inv * horner(&STIRLING_COEFFS, inv * inv)
}

/// Computes $\ln(1 + u) - u$ accurately without cancellation for small $|u|$.
#[inline]
pub(crate) fn ln1p_minus_x(u: f64) -> f64 {
    if u.abs() < 0.05 {
        let mut sum = 0.0;
        let mut p = -u * u;
        for k in 2..32 {
            let term = p / (k as f64);
            sum += term;
            if term.abs() <= f64::EPSILON * sum.abs() {
                break;
            }
            p *= -u;
        }
        sum
    } else {
        u.ln_1p() - u
    }
}

/// Computes $\ln\bigl(\frac{x^a e^{-x}}{\Gamma(a)}\bigr)$ without catastrophic cancellation
/// when $a$ is large and $x \approx a$.
pub(crate) fn ln_gamma_prefactor(a: f64, x: f64) -> f64 {
    if a >= 10.0 {
        let lam = (x - a) / a;
        if lam > -0.9 {
            return a * ln1p_minus_x(lam) + 0.5 * (a / TWO_PI).ln() - stirling_delta(a);
        }
    }
    a * x.ln() - x - lgamma(a)
}

/// Computes $\ln\bigl(\frac{\lambda^k e^{-\lambda}}{\Gamma(k + 1)}\bigr)$ without cancellation
/// for large $k \approx \lambda$.
pub(crate) fn ln_poisson_pmf(k: f64, lambda: f64) -> f64 {
    if lambda == 0.0 {
        return if k == 0.0 { 0.0 } else { f64::NEG_INFINITY };
    }
    if k == 0.0 {
        return -lambda;
    }
    if k >= 10.0 {
        let u = (lambda - k) / k;
        if u > -0.9 {
            return k * ln1p_minus_x(u) - 0.5 * (TWO_PI * k).ln() - stirling_delta(k);
        }
    }
    k * lambda.ln() - lambda - lgamma(k + 1.0)
}

/// Computes $\ln |\Gamma(x)|$ via `libm::lgamma`.
#[inline]
#[must_use]
pub fn lgamma(x: f64) -> f64 {
    libm::lgamma(x)
}

/// Computes $(\ln |\Gamma(x)|, \operatorname{sign}(\Gamma(x)))$ via `libm::lgamma_r`.
#[inline]
#[must_use]
pub fn lgamma_sign(x: f64) -> (f64, i32) {
    libm::lgamma_r(x)
}

/// Computes the Gamma function $\Gamma(x)$ via `libm::tgamma`.
#[inline]
#[must_use]
pub fn tgamma(x: f64) -> f64 {
    libm::tgamma(x)
}

/// Computes $\ln(n!)$ accurately for any `u64`.
#[must_use]
pub fn ln_factorial(n: u64) -> f64 {
    if let Some(val) = usize::try_from(n)
        .ok()
        .and_then(|i| LN_FACTORIAL_TABLE.get(i).copied())
    {
        return val;
    }
    let nf = n as f64;
    if n >= (1u64 << 52) {
        // Above 2^52, `nf + 1.0 == nf`, so Stirling's expansion is exact to 53 bits.
        return nf * nf.ln() - nf + 0.5 * (TWO_PI * nf).ln() + stirling_delta(nf);
    }
    lgamma(nf + 1.0)
}

/// Computes $\ln \binom{n}{k}$ without catastrophic cancellation for large $n, k$.
///
/// Returns $-\infty$ when $k > n$.
#[must_use]
pub fn ln_binomial(n: u64, k: u64) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    if k == 0 || k == n {
        return 0.0;
    }
    let m = k.min(n - k);
    if m <= 16 {
        let mut sum = 0.0;
        for i in 0..m {
            sum += (((n - i) as f64) / ((i + 1) as f64)).ln();
        }
        return sum;
    }
    let nf = n as f64;
    let mf = m as f64;
    -(nf + 1.0).ln() - lbeta(mf + 1.0, (n - m) as f64 + 1.0)
}

/// Computes the natural logarithm of the Beta function $\ln B(a, b)$ for $a > 0, b > 0$.
///
/// Uses DiDonato & Morris's Stirling-corrected formulation when $\max(a, b) \ge 10$
/// to prevent catastrophic cancellation in `lgamma(a) + lgamma(b) - lgamma(a + b)`.
#[must_use]
pub fn lbeta(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a < 0.0 || b < 0.0 {
        return f64::NAN;
    }
    if a == 0.0 || b == 0.0 {
        return f64::INFINITY;
    }
    if a.is_infinite() || b.is_infinite() {
        return f64::NEG_INFINITY;
    }

    let (p, q) = if a <= b { (a, b) } else { (b, a) };

    if q < 10.0 {
        lgamma(p) + lgamma(q) - lgamma(p + q)
    } else if p < 10.0 {
        let u = p / q;
        lgamma(p) - q * ln1p_minus_x(u) + 0.5 * u.ln_1p() - p * (p + q).ln()
            + (stirling_delta(q) - stirling_delta(p + q))
    } else {
        let u = p / q;
        (p - 0.5) * (u / (1.0 + u)).ln() - (q - 0.5) * u.ln_1p() - 0.5 * (p + q).ln()
            + HALF_LN_2PI
            + (stirling_delta(p) + stirling_delta(q) - stirling_delta(p + q))
    }
}

/// Computes the Beta function $B(a, b) = \frac{\Gamma(a)\Gamma(b)}{\Gamma(a + b)}$.
#[must_use]
pub fn beta(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a > 0.0 && b > 0.0 {
        return lbeta(a, b).exp();
    }
    if a == 0.0 || b == 0.0 {
        return if a + b == 0.0 {
            f64::NAN
        } else {
            f64::INFINITY
        };
    }
    // Analytic continuation for non-integer negative arguments.
    let a_int = a <= 0.0 && a.fract() == 0.0;
    let b_int = b <= 0.0 && b.fract() == 0.0;
    let ab = a + b;
    let ab_int = ab <= 0.0 && ab.fract() == 0.0;
    if (a_int || b_int) && ab_int {
        return f64::NAN;
    }
    if a_int || b_int {
        return f64::INFINITY;
    }
    if ab_int {
        return 0.0;
    }
    let (la, sa) = lgamma_sign(a);
    let (lb, sb) = lgamma_sign(b);
    let (lab, sab) = lgamma_sign(ab);
    let sign = f64::from(sa * sb * sab);
    sign * (la + lb - lab).exp()
}

/// Computes $\cot(\pi x)$ accurately via range reduction to $r \in (0, 1)$.
#[inline]
fn cot_pi(x: f64) -> f64 {
    let r = x - x.floor();
    if r == 0.5 {
        0.0
    } else if r < 0.5 {
        1.0 / (PI * r).tan()
    } else {
        -1.0 / (PI * (1.0 - r)).tan()
    }
}

/// Computes the digamma function $\psi(x) = \frac{d}{dx} \ln\Gamma(x)$.
///
/// Uses the reflection formula for $x < 0$, recurrence shift to $x \ge 10$, and
/// the Bernoulli asymptotic expansion to full `f64` machine precision.
#[must_use]
pub fn digamma(mut x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x <= 0.0 {
        if x.fract() == 0.0 {
            return f64::NAN;
        }
        return digamma(1.0 - x) - PI * cot_pi(x);
    }

    let mut result = 0.0;
    while x < 10.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result + x.ln() - 0.5 * inv + inv2 * horner(&DIGAMMA_COEFFS, inv2)
}

/// Computes the trigamma function $\psi_1(x) = \frac{d^2}{dx^2} \ln\Gamma(x)$.
#[must_use]
pub fn trigamma(mut x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x <= 0.0 {
        if x.fract() == 0.0 {
            return f64::INFINITY;
        }
        let r = x - x.floor();
        let s = (PI * r.min(1.0 - r)).sin();
        let csc_pi = PI / s;
        return csc_pi * csc_pi - trigamma(1.0 - x);
    }

    let mut result = 0.0;
    while x < 10.0 {
        result += 1.0 / (x * x);
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result + inv * (1.0 + 0.5 * inv + inv2 * horner(&BERNOULLI_EVEN[..8], inv2))
}

/// Computes $P_n(u)$ where $\frac{d^n}{dz^n}\cot(z) = P_n(\cot z)$ via $P_{k+1}(u) = -(1 + u^2)P_k'(u)$.
fn cot_deriv_poly(n: u32, u: f64) -> f64 {
    let mut coeffs = Vec::with_capacity((n as usize) + 2);
    coeffs.push(0.0);
    coeffs.push(1.0);
    for _ in 0..n {
        let len = coeffs.len();
        let mut next = vec![0.0; len + 1];
        for i in 1..len {
            let d = (i as f64) * coeffs[i];
            next[i - 1] -= d;
            next[i + 1] -= d;
        }
        coeffs = next;
    }
    horner(&coeffs, u)
}

/// Computes the polygamma function $\psi^{(n)}(x) = \frac{d^{n+1}}{dx^{n+1}} \ln\Gamma(x)$
/// for order $n \ge 0$.
#[must_use]
pub fn polygamma(n: u32, mut x: f64) -> f64 {
    if n == 0 {
        return digamma(x);
    }
    if n == 1 {
        return trigamma(x);
    }
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x <= 0.0 {
        if x.fract() == 0.0 {
            return if !n.is_multiple_of(2) {
                f64::INFINITY
            } else {
                f64::NAN
            };
        }
        if n > 30 {
            return f64::NAN;
        }
        let sign = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
        let u = cot_pi(x);
        let pi_pow = PI.powi((n as i32) + 1);
        return sign * polygamma(n, 1.0 - x) - pi_pow * cot_deriv_poly(n, u);
    }

    let nf = f64::from(n);
    let sign = if n.is_multiple_of(2) { -1.0 } else { 1.0 };
    let x_min = (1.5 * nf + 8.0).max(10.0);
    let ln_n_fact = lgamma(nf + 1.0);

    let mut shift_sum = 0.0;
    while x < x_min {
        let term = (ln_n_fact - (nf + 1.0) * x.ln()).exp();
        shift_sum += term;
        x += 1.0;
    }

    // Factor out (n - 1)! / x^n in log-space to avoid factorial overflow.
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let leading = (lgamma(nf) - nf * x.ln()).exp();

    let mut series = 1.0 + 0.5 * nf * inv;
    let mut ratio = 1.0;
    let mut prev_abs = f64::INFINITY;
    for (idx, &b2k) in BERNOULLI_EVEN.iter().enumerate() {
        let k = (idx + 1) as f64;
        let two_k = 2.0 * k;
        ratio *= (nf + two_k - 2.0) * (nf + two_k - 1.0) * inv2 / ((two_k - 1.0) * two_k);
        let term = b2k * ratio;
        let term_abs = term.abs();
        if term_abs > prev_abs {
            break;
        }
        prev_abs = term_abs;
        series += term;
        if term_abs <= f64::EPSILON * series.abs() {
            break;
        }
    }

    sign * (shift_sum + leading * series)
}

/// Evaluates regularized incomplete gamma $(P(a, x), Q(a, x))$ via Temme's uniform
/// asymptotic expansion for large $a \ge 1000$ and $|\eta| \le 0.35$.
fn gammainc_temme(a: f64, x: f64) -> (f64, f64) {
    let sig = (x - a) / a;
    let eta2 = -2.0 * ln1p_minus_x(sig);
    let eta = eta2.max(0.0).sqrt().copysign(sig);
    let inv_a = 1.0 / a;
    let r = horner(&TEMME_D0, eta)
        + inv_a
            * (horner(&TEMME_D1, eta)
                + inv_a
                    * (horner(&TEMME_D2, eta)
                        + inv_a * (horner(&TEMME_D3, eta) + inv_a * horner(&TEMME_D4, eta))));
    let corr = (-0.5 * a * eta2 - stirling_delta(a)).exp() / (TWO_PI * a).sqrt() * r;
    let z = eta * (0.5 * a).sqrt();
    if eta <= 0.0 {
        let p = (0.5 * libm::erfc(-z) - corr).clamp(0.0, 1.0);
        (p, 1.0 - p)
    } else {
        let q = (0.5 * libm::erfc(z) + corr).clamp(0.0, 1.0);
        (1.0 - q, q)
    }
}

/// Computes $\ln P(a, x)$ via power series (for $x < a + 1$).
fn ln_gammainc_series(a: f64, x: f64) -> f64 {
    let ln_pre = if a < 0.5 {
        a * x.ln() - x - lgamma1p(a)
    } else {
        ln_gamma_prefactor(a, x) - a.ln()
    };
    let mut sum = 1.0;
    let mut term = 1.0;
    let mut ln_scale = 0.0;
    const LN_1E100: f64 = 230.25850929940458;

    for n in 1..100_000u32 {
        term *= x / (a + f64::from(n));
        sum += term;
        if sum > 1e100 {
            sum *= 1e-100;
            term *= 1e-100;
            ln_scale += LN_1E100;
        }
        if term <= f64::EPSILON * sum {
            break;
        }
    }
    ln_pre + ln_scale + sum.ln()
}

/// Computes $\ln P(a, e^u)$ via power series directly in $u = \ln x$ for small $a < 0.5$ and $e^u < 1.1$,
/// avoiding subnormal rounding of `x.ln()` when $u \in [-745, -708]$.
fn ln_gammainc_series_u(a: f64, u: f64) -> f64 {
    let x = u.exp();
    let lg1p = lgamma1p(a);
    if x == 0.0 {
        return a * u - lg1p;
    }
    let mut sum = 1.0;
    let mut term = 1.0;
    for n in 1..500u32 {
        term *= x / (a + f64::from(n));
        sum += term;
        if term <= f64::EPSILON * sum {
            break;
        }
    }
    a * u - x - lg1p + sum.ln()
}

/// Computes $Q(a, e^u)$ directly for $a < 0.5$ and $x = e^u < 1.1$ without
/// $1 - P(a, x)$ catastrophic cancellation, using `lgamma1p(a).exp_m1() - (a * u).exp_m1()`
/// and the alternating incomplete gamma series.
fn gammaincc_small_a_u(a: f64, u: f64) -> f64 {
    let lg1p = lgamma1p(a);
    let g1p = lg1p.exp();
    let a_u = a * u;
    let term1 = (lg1p.exp_m1() - a_u.exp_m1()) / g1p;
    let x = u.exp();
    if x == 0.0 {
        return term1.clamp(0.0, 1.0);
    }
    let mut sum = 0.0;
    let mut c = 1.0;
    for n in 1..200u32 {
        let nf = f64::from(n);
        c *= -x / nf;
        let term = c / (a + nf);
        sum += term;
        if term.abs() <= f64::EPSILON * sum.abs() {
            break;
        }
    }
    let term2 = a * (a_u - lg1p).exp() * sum;
    (term1 - term2).clamp(0.0, 1.0)
}

/// Computes $\ln Q(a, x)$ via modified Lentz Legendre continued fraction (for $x \ge a + 1$).
fn ln_gammaincc_cf(a: f64, x: f64) -> f64 {
    let ln_d = ln_gamma_prefactor(a, x);
    const TINY: f64 = 1e-300;
    let mut b = x + 1.0 - a;
    let mut f = if b.abs() < TINY { TINY } else { b };
    let mut c = f;
    let mut d = 0.0;

    for n in 1..100_000u32 {
        let nf = f64::from(n);
        let an = -nf * (nf - a);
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
    ln_d - f.ln()
}

/// Evaluates $(P(a, x), Q(a, x))$ simultaneously, computing the smaller tail directly.
fn gammainc_pair(a: f64, x: f64) -> (f64, f64) {
    if a.is_nan() || x.is_nan() || a <= 0.0 || x < 0.0 {
        return (f64::NAN, f64::NAN);
    }
    if a.is_infinite() && x.is_infinite() {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (0.0, 1.0);
    }
    if x.is_infinite() {
        return (1.0, 0.0);
    }
    if a.is_infinite() {
        return (0.0, 1.0);
    }
    if a >= 1000.0 {
        let sig = (x - a) / a;
        if (-0.30..=0.40).contains(&sig) {
            return gammainc_temme(a, x);
        }
    }
    if a < 0.5 {
        if x < 1.1 {
            let q = gammaincc_small_a_u(a, x.ln());
            let p = if q <= 0.5 {
                1.0 - q
            } else {
                ln_gammainc_series(a, x).exp().min(1.0)
            };
            return (p, q);
        }
        let q = ln_gammaincc_cf(a, x).exp().min(1.0);
        return (1.0 - q, q);
    }
    if x < a + 1.0 {
        let p = ln_gammainc_series(a, x).exp().min(1.0);
        (p, 1.0 - p)
    } else {
        let q = ln_gammaincc_cf(a, x).exp().min(1.0);
        (1.0 - q, q)
    }
}

/// Evaluates $(\ln P(a, e^u), \ln Q(a, e^u))$ in log-coordinate space $u = \ln x$ for $a < 0.5$.
fn ln_gamma_pair_u(a: f64, u: f64) -> (f64, f64) {
    let x = u.exp();
    if x < 1.1 {
        let q = gammaincc_small_a_u(a, u);
        if q <= 0.5 {
            let ln_q = if q > 0.0 { q.ln() } else { f64::NEG_INFINITY };
            let ln_p = (-q).ln_1p();
            (ln_p, ln_q)
        } else {
            let ln_p = ln_gammainc_series_u(a, u);
            let ln_q = q.ln();
            (ln_p, ln_q)
        }
    } else {
        let ln_q = ln_gammaincc_cf(a, x).min(0.0);
        let ln_p = log1mexp(ln_q);
        (ln_p, ln_q)
    }
}

/// Log-space ($u = \ln x$) bracketed Newton solver for small shape $a \in (0, 0.5)$,
/// eliminating small-$a$ saturation and arithmetic-bisection stalling.
fn gammainc_inv_small_a(a: f64, p: f64, q: f64, use_upper: bool) -> f64 {
    let ln_p = if use_upper { (-q).ln_1p() } else { p.ln() };
    let ln_q = if use_upper { q.ln() } else { (-p).ln_1p() };
    let upper_mode = if use_upper { q < 0.5 } else { p > 0.5 };
    let lg1p = lgamma1p(a);
    let u0 = (ln_p + lg1p) / a;
    if u0 < -745.14 {
        return 0.0;
    }

    let mut u = if upper_mode && ln_q < (0.5 * a).ln() {
        let c = a.ln() - ln_q - lg1p;
        let x0 = if c > 1.5 {
            (c + (a - 1.0) * c.ln()).max(0.5)
        } else {
            0.5
        };
        x0.ln()
    } else {
        u0.min(0.5)
    };

    let mut lo = -745.14_f64;
    let mut hi = 8.0_f64;
    u = u.clamp(lo + 1e-6, hi - 1e-6);

    for _ in 0..100 {
        let (ln_p_cur, ln_q_cur) = ln_gamma_pair_u(a, u);
        let (f_val, ln_denom, tol) = if upper_mode {
            (ln_q - ln_q_cur, ln_q_cur, 1e-15 * ln_q.abs().max(1.0))
        } else {
            (ln_p_cur - ln_p, ln_p_cur, 1e-15 * ln_p.abs().max(1.0))
        };

        if f_val == 0.0 {
            return u.exp();
        }
        if f_val < 0.0 {
            lo = lo.max(u);
        } else {
            hi = hi.min(u);
        }
        if f_val.abs() <= tol {
            return u.exp();
        }

        let x = u.exp();
        let ln_gp = a * u - x - (lg1p - a.ln()) - ln_denom;
        let mut u_next = f64::NAN;
        if ln_denom.is_finite() && (-700.0..700.0).contains(&ln_gp) {
            let gp = ln_gp.exp();
            if gp > 0.0 && gp.is_finite() {
                let du = -f_val / gp;
                if du.abs() <= 2e-15 * u.abs().max(1.0) {
                    return u.exp();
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
            return u.exp();
        }
        u = u_next;
        if (hi - lo) <= 2e-15 * u.abs().max(1.0) {
            break;
        }
    }

    u.exp()
}

/// Computes the regularized lower incomplete gamma function
/// $P(a, x) = \frac{1}{\Gamma(a)} \int_0^x t^{a-1} e^{-t}\,dt$.
#[must_use]
pub fn gammainc(a: f64, x: f64) -> f64 {
    gammainc_pair(a, x).0
}

/// Computes the regularized upper incomplete gamma function
/// $Q(a, x) = 1 - P(a, x) = \frac{1}{\Gamma(a)} \int_x^{\infty} t^{a-1} e^{-t}\,dt$
/// directly without $1 - P$ cancellation in the right tail.
#[must_use]
pub fn gammaincc(a: f64, x: f64) -> f64 {
    gammainc_pair(a, x).1
}

/// Core solver for $P(a, x) = p$ / $Q(a, x) = q$ with `use_upper` indicating whether $q$ is primary.
fn gammainc_inv_impl(a: f64, p: f64, q: f64, use_upper: bool) -> f64 {
    if a.is_nan() || p.is_nan() || q.is_nan() || a <= 0.0 {
        return f64::NAN;
    }
    if use_upper {
        if !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return 0.0;
        }
    } else {
        if !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return 0.0;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
    }

    // Exact closed form for Exponential (a = 1): P(1, x) = 1 - e^{-x}, Q(1, x) = e^{-x}.
    if a == 1.0 {
        return if use_upper { -q.ln() } else { -(-p).ln_1p() };
    }

    // Small-a log-space solver avoids saturation and arithmetic-bisection stalling.
    if a < 0.5 {
        return gammainc_inv_small_a(a, p, q, use_upper);
    }

    // Determine effective tail mode: solve P(a, x) = p when p <= 0.5, else Q(a, x) = q.
    let upper_mode = if use_upper { q < 0.5 } else { p > 0.5 };
    let target = if upper_mode {
        if use_upper { q } else { 1.0 - p }
    } else if use_upper {
        1.0 - q
    } else {
        p
    };

    let ln_target = target.ln();

    // Genuine underflow of extreme lower-tail quantile below f64 subnormal range.
    if !upper_mode {
        let ln_x_asym = (ln_target + lgamma(a + 1.0)) / a;
        if ln_x_asym < -745.0 {
            return 0.0;
        }
    }

    // Initial guess x0.
    let mut x = if a >= 1.0 {
        if upper_mode && -ln_target > 2.0 * a {
            // Extreme upper tail: x - (a - 1) ln(x) ~ -ln(q) - lgamma(a)
            let c = -ln_target - lgamma(a);
            let mut g = c.max(a + 1.0);
            for _ in 0..4 {
                g = (c + (a - 1.0) * g.ln()).max(a + 1.0);
            }
            g
        } else {
            let z = if upper_mode {
                -norm_ppf(target)
            } else {
                norm_ppf(target)
            };
            let t = 1.0 - 1.0 / (9.0 * a) + z / (3.0 * a.sqrt());
            if t > 0.15 {
                a * t * t * t
            } else if !upper_mode {
                // Extreme lower tail: P(a, x) ~ x^a / Gamma(a + 1)
                ((ln_target + lgamma(a + 1.0)) / a).exp()
            } else {
                let c = -ln_target - lgamma(a);
                let mut g = c.max(a + 1.0);
                for _ in 0..4 {
                    g = (c + (a - 1.0) * g.ln()).max(a + 1.0);
                }
                g
            }
        }
    } else if !upper_mode {
        ((ln_target + lgamma(a + 1.0)) / a).exp()
    } else {
        let c = -ln_target - lgamma(a);
        if c > 1.0 {
            c + (a - 1.0) * c.ln()
        } else {
            (-ln_target).max(0.5 * a)
        }
    };

    if !x.is_finite() || x <= 0.0 {
        x = a;
    }

    let mut lo = 0.0_f64;
    let mut hi = f64::INFINITY;
    let use_log = target < 1e-4;

    // Safeguarded bracketed Halley-Newton refinement.
    // Uses log-probability space for tail targets (< 1e-4) to eliminate exponential curvature stalling.
    for _ in 0..80 {
        let (f_val, ln_val) = if use_log {
            if upper_mode {
                let cur = gammaincc(a, x);
                let lv = if cur > 0.0 {
                    cur.ln()
                } else {
                    ln_gammaincc_cf(a, x)
                };
                (ln_target - lv, lv)
            } else {
                let cur = gammainc(a, x);
                let lv = if cur > 0.0 {
                    cur.ln()
                } else {
                    ln_gammainc_series(a, x)
                };
                (lv - ln_target, lv)
            }
        } else {
            let cur = if upper_mode {
                gammaincc(a, x)
            } else {
                gammainc(a, x)
            };
            let res = if upper_mode {
                target - cur
            } else {
                cur - target
            };
            (res, 0.0)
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
            if f_val.abs() <= 1e-15 * ln_target.abs().max(1.0) {
                return x;
            }
        } else if f_val.abs() <= 1e-15 * target {
            return x;
        }

        let ln_pdf = ln_gamma_prefactor(a, x) - x.ln();
        let mut x_next = f64::NAN;

        if use_log {
            if upper_mode {
                // Log-space Halley on g(x) = ln(q) - ln Q(a, x):
                // g'(x) = pdf / Q, g''/g' = (a - 1)/x - 1 + g'(x).
                let gp = (ln_pdf - ln_val).exp();
                if gp > 0.0 && gp.is_finite() {
                    let h = -f_val / gp;
                    let r = ((a - 1.0) / x - 1.0) + gp;
                    let denom = 1.0 + 0.5 * h * r;
                    let delta = if denom.abs() > 0.1 { h / denom } else { h };
                    if delta.abs() <= 2e-15 * x.abs().max(f64::MIN_POSITIVE) {
                        return x;
                    }
                    x_next = x + delta;
                }
            } else {
                // Multiplicative Newton in (ln x, ln P): d(ln P)/d(ln x) = x * pdf / P ~ a.
                let g_t = (ln_pdf + x.ln() - ln_val).exp();
                if g_t > 0.0 && g_t.is_finite() {
                    let dt = -f_val / g_t;
                    if dt.abs() <= 2e-15 {
                        return x;
                    }
                    if dt.abs() < 50.0 {
                        x_next = x * dt.exp();
                    }
                }
            }
        } else {
            let pdf = ln_pdf.exp();
            if pdf > 0.0 && pdf.is_finite() {
                let h = -f_val / pdf;
                let r = (a - 1.0) / x - 1.0;
                let denom = 1.0 + 0.5 * h * r;
                let delta = if denom.abs() > 0.1 { h / denom } else { h };
                if delta.abs() <= 2e-15 * x.abs().max(f64::MIN_POSITIVE) {
                    return x;
                }
                x_next = x + delta;
            }
        }

        // Safeguard: fall back to geometric/arithmetic bisection if step exits bracket.
        let out_of_bracket = !x_next.is_finite() || x_next <= lo || x_next >= hi;
        if out_of_bracket {
            if hi.is_finite() {
                x_next = if lo > 0.0 && hi / lo > 16.0 {
                    (lo * hi).sqrt()
                } else {
                    0.5 * (lo + hi)
                };
            } else {
                x_next = if x > 0.0 { 2.0 * x } else { 1.0 };
            }
        }

        if x_next == x {
            return x;
        }
        let rel_change = (x_next - x).abs() / x_next.abs().max(f64::MIN_POSITIVE);
        x = x_next;
        if rel_change <= 1e-14 && (!hi.is_finite() || (hi - lo) <= 1e-12 * x) {
            break;
        }
        if hi.is_finite() && (hi - lo) <= 2.0 * f64::EPSILON * x {
            break;
        }
    }

    // Final single Newton polish when strictly interior in linear probability mode.
    if !use_log && x > 0.0 && x.is_finite() {
        let cur = if upper_mode {
            gammaincc(a, x)
        } else {
            gammainc(a, x)
        };
        let f_val = if upper_mode {
            target - cur
        } else {
            cur - target
        };
        let pdf = (ln_gamma_prefactor(a, x) - x.ln()).exp();
        if pdf > 0.0 && pdf.is_finite() {
            let candidate = x - f_val / pdf;
            if candidate > lo && candidate < hi {
                x = candidate;
            }
        }
    }

    x
}

/// Computes the inverse regularized lower incomplete gamma function:
/// finds $x \ge 0$ such that $P(a, x) = p$ for $a > 0, p \in [0, 1]$.
#[must_use]
pub fn gammaincinv(a: f64, p: f64) -> f64 {
    gammainc_inv_impl(a, p, 1.0 - p, false)
}

/// Computes the inverse regularized upper incomplete gamma function:
/// finds $x \ge 0$ such that $Q(a, x) = q$ for $a > 0, q \in [0, 1]$.
///
/// Preserves full tail precision even for extreme upper-tail probabilities ($q = 10^{-200}$).
#[must_use]
pub fn gammainccinv(a: f64, q: f64) -> f64 {
    gammainc_inv_impl(a, 1.0 - q, q, true)
}
