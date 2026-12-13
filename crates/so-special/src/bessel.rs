//! Bessel functions ($J_0, J_1, J_n, Y_0, Y_1, Y_n$), Modified Bessel functions
//! ($I_0, I_1, K_0, K_1$, exponentially scaled variants, and general real-order $I_\nu, K_\nu$),
//! and Lambert $W$ branches ($W_0, W_{-1}$).

use std::f64::consts::{E, FRAC_2_PI, PI};

use crate::gamma::lgamma;
use crate::numerics::clenshaw;

/// Exact $-1 / e$, the real branch point of Lambert $W$.
const NEG_INV_E: f64 = -1.0 / E;

/// Exact $2\pi$.
const TWO_PI: f64 = 2.0 * PI;

/// Exact $\pi / 2$.
const HALF_PI: f64 = 0.5 * PI;

/// Chebyshev coefficients for $\sqrt{x}\, e^{-x} I_0(x)$ on $x \in [8, \infty)$ in $u = 16/x - 1$.
const C_I0_HI: [f64; 23] = [
    0.4022452055070544,
    0.0033691164782556943,
    6.889758346916825e-5,
    2.8913705208347567e-6,
    2.0489185894690638e-7,
    2.266668990498178e-8,
    3.396232025708386e-9,
    4.940602388224969e-10,
    1.1889147107846727e-11,
    -3.149916527963259e-11,
    -1.3215811840447936e-11,
    -1.7941785315061559e-12,
    7.180124451379976e-13,
    3.8527783827267147e-13,
    1.5400862178692247e-14,
    -4.150569347119215e-14,
    -9.554846715686571e-15,
    3.811680682135729e-15,
    1.7725601942418825e-15,
    -3.4254868871652967e-16,
    -2.827625482649536e-16,
    3.461298388863608e-17,
    4.46562013445529e-17,
];

/// Chebyshev coefficients for $\sqrt{x}\, e^{-x} I_1(x)$ on $x \in [8, \infty)$ in $u = 16/x - 1$.
const C_I1_HI: [f64; 23] = [
    0.38928811750914005,
    -0.009761097491361469,
    -0.00011058893876262371,
    -3.882564808877691e-6,
    -2.512236237870209e-7,
    -2.6314688468895196e-8,
    -3.835380385964237e-9,
    -5.589743462196583e-10,
    -1.8974958123505707e-11,
    3.2526035830155065e-11,
    1.4125807436614006e-11,
    2.0356285441464264e-12,
    -7.198551776241967e-13,
    -4.083551111076748e-13,
    -2.10154184313165e-14,
    4.272440016559145e-14,
    1.042027700129206e-14,
    -3.814403086297411e-15,
    -1.880354836857495e-15,
    3.3082036315010333e-16,
    2.9626304504362164e-16,
    -3.2096035455106206e-17,
    -4.650299563428801e-17,
];

/// Chebyshev coefficients for $K_0(x) + \ln(x/2) I_0(x)$ on $x \in (0, 2]$ in $u = x^2/2 - 1$.
const C_K0_LO: [f64; 10] = [
    -0.2676636966169514,
    0.3442898999246285,
    0.0359799365153615,
    0.001264615411446926,
    2.286212103119452e-5,
    2.5347910790261494e-7,
    1.904516377220209e-9,
    1.0349695257633625e-11,
    4.2598161427910826e-14,
    1.3744654358807508e-16,
];

/// Chebyshev coefficients for $\sqrt{x}\, e^x K_0(x)$ on $x \in [2, \infty)$ in $u = 4/x - 1$.
const C_K0_HI: [f64; 24] = [
    1.2201515410329777,
    -0.0314481013119645,
    0.0015698838857300533,
    -0.00012849549581627802,
    1.39498137188765e-5,
    -1.8317555227191195e-6,
    2.766813639445015e-7,
    -4.660489897687948e-8,
    8.574034017414225e-9,
    -1.6975345093890614e-9,
    3.5773972814003283e-10,
    -7.957489244477396e-11,
    1.8559491149549255e-11,
    -4.514597883374494e-12,
    1.1403405882072821e-12,
    -2.9800969231465997e-13,
    8.032890775027971e-14,
    -2.2275133266420368e-14,
    6.3400764735635515e-15,
    -1.8485933707991103e-15,
    5.512055810766276e-16,
    -1.6782306214037833e-16,
    5.210378161331105e-17,
    -1.6475434593683223e-17,
];

/// Chebyshev coefficients for $x(K_1(x) - \ln(x/2) I_1(x))$ on $x \in (0, 2]$ in $u = x^2/2 - 1$.
const C_K1_LO: [f64; 10] = [
    0.7626501136694739,
    -0.3531559607765449,
    -0.12261118082265715,
    -0.006975723859639864,
    -0.0001730288957513052,
    -2.4334061415659684e-6,
    -2.213387630734726e-8,
    -1.4114883926335278e-10,
    -6.666901694199329e-13,
    -2.427449850519366e-15,
];

/// Chebyshev coefficients for $\sqrt{x}\, e^x K_1(x)$ on $x \in [2, \infty)$ in $u = 4/x - 1$.
const C_K1_HI: [f64; 24] = [
    1.3603130952422213,
    0.10392373657681724,
    -0.002857816859622779,
    0.00019521551847135162,
    -1.936197974166083e-5,
    2.406484947837217e-6,
    -3.5019606030878126e-7,
    5.7410841254500495e-8,
    -1.0345762465678097e-8,
    2.0150497551970347e-9,
    -4.1903547593419254e-10,
    9.218315187605313e-11,
    -2.12996783842779e-11,
    5.139639673482317e-12,
    -1.2891739609497572e-12,
    3.348419666050573e-13,
    -8.97670518196736e-14,
    2.4771544241090746e-14,
    -7.019837086335536e-15,
    2.0387031586733734e-15,
    -6.057047069987633e-16,
    1.8380930380913018e-16,
    -5.689448328282811e-17,
    1.794011391437408e-17,
];

/// Chebyshev coefficients for Temme's $\Gamma_1(\mu)$ on $\mu \in [-0.5, 0.5]$ in $u = 8\mu^2 - 1$.
const TEMME_G1: [f64; 8] = [
    -0.571011340185584,
    0.006516511267073688,
    0.0003087090173085368,
    -3.470626964904318e-6,
    6.943766448667449e-9,
    3.67795398857441e-11,
    -1.3563951023664248e-13,
    -3.6802984806358554e-17,
];

/// Chebyshev coefficients for Temme's $\Gamma_2(\mu)$ on $\mu \in [-0.5, 0.5]$ in $u = 8\mu^2 - 1$.
const TEMME_G2: [f64; 9] = [
    0.9218702936504527,
    -0.07685284084478668,
    0.0012719271366545622,
    -4.9717367041957395e-6,
    -3.3126119768180853e-8,
    2.42309579004827e-10,
    -1.702377664251273e-13,
    -1.4943667065169001e-15,
    2.3826220476859634e-18,
];

/// Bessel function of the first kind of order 0, $J_0(x)$.
#[inline]
#[must_use]
pub fn bessel_j0(x: f64) -> f64 {
    libm::j0(x)
}

/// Bessel function of the first kind of order 1, $J_1(x)$.
#[inline]
#[must_use]
pub fn bessel_j1(x: f64) -> f64 {
    libm::j1(x)
}

/// Bessel function of the first kind of integer order $n$, $J_n(x)$.
#[inline]
#[must_use]
pub fn bessel_jn(n: i32, x: f64) -> f64 {
    libm::jn(n, x)
}

/// Bessel function of the second kind of order 0, $Y_0(x)$ for $x > 0$.
#[inline]
#[must_use]
pub fn bessel_y0(x: f64) -> f64 {
    libm::y0(x)
}

/// Bessel function of the second kind of order 1, $Y_1(x)$ for $x > 0$.
#[inline]
#[must_use]
pub fn bessel_y1(x: f64) -> f64 {
    libm::y1(x)
}

/// Bessel function of the second kind of integer order $n$, $Y_n(x)$ for $x > 0$.
#[inline]
#[must_use]
pub fn bessel_yn(n: i32, x: f64) -> f64 {
    libm::yn(n, x)
}

/// Positive power series for $I_0(x)$ on $0 \le x \le 8$ (zero cancellation, 0.5 ULP).
fn i0_series_small(x: f64) -> f64 {
    let t = 0.25 * x * x;
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..40u32 {
        let kf = f64::from(k);
        term *= t / (kf * kf);
        sum += term;
        if term <= f64::EPSILON * sum {
            break;
        }
    }
    sum
}

/// Positive power series for $I_1(x)$ on $0 \le x \le 8$ (zero cancellation, 0.5 ULP).
fn i1_series_small(x: f64) -> f64 {
    let t = 0.25 * x * x;
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..40u32 {
        let kf = f64::from(k);
        term *= t / (kf * (kf + 1.0));
        sum += term;
        if term <= f64::EPSILON * sum {
            break;
        }
    }
    0.5 * x * sum
}

/// Exponentially scaled modified Bessel function of the first kind, order 0: $e^{-|x|} I_0(x)$.
#[must_use]
pub fn bessel_i0e(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax.is_infinite() {
        return 0.0;
    }
    if ax <= 8.0 {
        i0_series_small(ax) * (-ax).exp()
    } else {
        clenshaw(16.0 / ax - 1.0, &C_I0_HI) / ax.sqrt()
    }
}

/// Modified Bessel function of the first kind of order 0, $I_0(x)$.
#[must_use]
pub fn bessel_i0(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax.is_infinite() {
        return f64::INFINITY;
    }
    if ax <= 8.0 {
        i0_series_small(ax)
    } else {
        // Guard against intermediate overflow near exp(709.78): split exp(ax) when large.
        let scaled = clenshaw(16.0 / ax - 1.0, &C_I0_HI) / ax.sqrt();
        if ax > 700.0 {
            let half = (0.5 * ax).exp();
            (scaled * half) * half
        } else {
            scaled * ax.exp()
        }
    }
}

/// Exponentially scaled modified Bessel function of the first kind, order 1: $e^{-|x|} I_1(x)$.
#[must_use]
pub fn bessel_i1e(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax == 0.0 {
        return 0.0;
    }
    if ax.is_infinite() {
        return 0.0;
    }
    let val = if ax <= 8.0 {
        i1_series_small(ax) * (-ax).exp()
    } else {
        clenshaw(16.0 / ax - 1.0, &C_I1_HI) / ax.sqrt()
    };
    val.copysign(x)
}

/// Modified Bessel function of the first kind of order 1, $I_1(x)$.
#[must_use]
pub fn bessel_i1(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax == 0.0 {
        return 0.0;
    }
    if ax.is_infinite() {
        return f64::INFINITY.copysign(x);
    }
    let val = if ax <= 8.0 {
        i1_series_small(ax)
    } else {
        let scaled = clenshaw(16.0 / ax - 1.0, &C_I1_HI) / ax.sqrt();
        if ax > 700.0 {
            let half = (0.5 * ax).exp();
            (scaled * half) * half
        } else {
            scaled * ax.exp()
        }
    };
    val.copysign(x)
}

/// Exponentially scaled modified Bessel function of the second kind, order 0: $e^{x} K_0(x)$ for $x > 0$.
#[must_use]
pub fn bessel_k0e(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x <= 2.0 {
        let k0 = clenshaw(0.5 * x * x - 1.0, &C_K0_LO) - (0.5 * x).ln() * i0_series_small(x);
        k0 * x.exp()
    } else {
        clenshaw(4.0 / x - 1.0, &C_K0_HI) / x.sqrt()
    }
}

/// Modified Bessel function of the second kind of order 0, $K_0(x)$ for $x > 0$.
#[must_use]
pub fn bessel_k0(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x <= 2.0 {
        clenshaw(0.5 * x * x - 1.0, &C_K0_LO) - (0.5 * x).ln() * i0_series_small(x)
    } else {
        let scaled = clenshaw(4.0 / x - 1.0, &C_K0_HI) / x.sqrt();
        scaled * (-x).exp()
    }
}

/// Exponentially scaled modified Bessel function of the second kind, order 1: $e^{x} K_1(x)$ for $x > 0$.
#[must_use]
pub fn bessel_k1e(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x <= 2.0 {
        let k1 = clenshaw(0.5 * x * x - 1.0, &C_K1_LO) / x + (0.5 * x).ln() * i1_series_small(x);
        k1 * x.exp()
    } else {
        clenshaw(4.0 / x - 1.0, &C_K1_HI) / x.sqrt()
    }
}

/// Modified Bessel function of the second kind of order 1, $K_1(x)$ for $x > 0$.
#[must_use]
pub fn bessel_k1(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x <= 2.0 {
        clenshaw(0.5 * x * x - 1.0, &C_K1_LO) / x + (0.5 * x).ln() * i1_series_small(x)
    } else {
        let scaled = clenshaw(4.0 / x - 1.0, &C_K1_HI) / x.sqrt();
        scaled * (-x).exp()
    }
}

/// Temme (1975) series for $(e^x K_\mu(x), e^x K_{\mu+1}(x))$ with $|\mu| \le 0.5$ and $0 < x \le 2$.
fn temme_k_mu_small_x(mu: f64, x: f64) -> (f64, f64) {
    let u = 8.0 * mu * mu - 1.0;
    let gam1 = clenshaw(u, &TEMME_G1);
    let gam2 = clenshaw(u, &TEMME_G2);

    let y = (2.0 / x).ln();
    let e = mu * y;
    let pimu = PI * mu;
    let fact = if pimu.abs() < 1e-8 {
        1.0
    } else {
        pimu / pimu.sin()
    };
    let d = y * if e.abs() < 1e-8 { 1.0 } else { e.sinh() / e };
    let mut f = fact * (e.cosh() * gam1 + d * gam2);

    let e_pos = e.exp();
    let mut p = 0.5 * e_pos / (gam2 - mu * gam1);
    let mut q = 0.5 / (e_pos * (gam2 + mu * gam1));
    let mut c = 1.0;
    let x2 = 0.25 * x * x;
    let mut sum0 = f;
    let mut sum1 = p;

    for k in 1..60u32 {
        let kf = f64::from(k);
        f = (kf * f + p + q) / (kf * kf - mu * mu);
        c *= x2 / kf;
        p /= kf - mu;
        q /= kf + mu;
        let h = p - kf * f;
        let add0 = c * f;
        let add1 = c * h;
        sum0 += add0;
        sum1 += add1;
        if add0.abs() <= f64::EPSILON * sum0.abs() && add1.abs() <= f64::EPSILON * sum1.abs() {
            break;
        }
    }

    let ex = x.exp();
    (ex * sum0, ex * sum1 * (2.0 / x))
}

/// Thompson & Barnett (1986) Steed continued fraction CF2 for $(e^x K_\mu(x), e^x K_{\mu+1}(x))$
/// with $|\mu| \le 0.5$ and $x > 2$.
fn steed_cf2_k_mu(mu: f64, x: f64) -> (f64, f64) {
    let a1 = 0.25 - mu * mu;
    let mut a = -a1;
    let mut b = 2.0 * (x + 1.0);
    let mut d = 1.0 / b;
    let mut delh = d;
    let mut h = delh;
    let mut q1 = 0.0;
    let mut q2 = 1.0;
    let mut c = a1;
    let mut q = c;
    let mut s = 1.0 + q * delh;

    for i in 2..2_000u32 {
        let fi = f64::from(i);
        a -= 2.0 * (fi - 1.0);
        c = -a * c / fi;
        let qnew = (q1 - b * q2) / a;
        q1 = q2;
        q2 = qnew;
        q += c * qnew;
        b += 2.0;
        d = 1.0 / (b + a * d);
        delh *= b * d - 1.0;
        h += delh;
        let dels = q * delh;
        s += dels;
        if dels.abs() <= f64::EPSILON * s.abs() {
            break;
        }
    }

    h *= a1;
    let k_mu_e = (HALF_PI / x).sqrt() / s;
    let k_mu1_e = k_mu_e * (mu + x + 0.5 - h) / x;
    (k_mu_e, k_mu1_e)
}

/// Computes $(e^x K_\nu(x), e^x K_{\nu+1}(x))$ with an optional log-rescale factor `ln_scale`
/// so upward recurrence never overflows intermediate `f64` values.
fn bessel_ke_pair_scaled(nu_abs: f64, x: f64) -> (f64, f64, f64) {
    let n = (nu_abs + 0.5).floor();
    let mu = nu_abs - n;
    let (mut k0, mut k1) = if x <= 2.0 {
        temme_k_mu_small_x(mu, x)
    } else {
        steed_cf2_k_mu(mu, x)
    };

    let n_steps = n as u64;
    let two_over_x = 2.0 / x;
    let mut ln_scale = 0.0;
    const LN_1E200: f64 = 460.51701859880916;

    for j in 0..n_steps {
        let order = mu + (j as f64) + 1.0;
        let k_next = two_over_x * order * k1 + k0;
        k0 = k1;
        k1 = k_next;
        if k1 > 1e200 {
            k0 *= 1e-200;
            k1 *= 1e-200;
            ln_scale += LN_1E200;
        }
    }
    (k0, k1, ln_scale)
}

/// Exponentially scaled modified Bessel function of the second kind of general real order $\nu$:
/// $e^{x} K_\nu(x)$ for $x > 0$.
#[must_use]
pub fn bessel_kve(nu: f64, x: f64) -> f64 {
    if nu.is_nan() || x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    let anu = nu.abs();
    if anu == 0.0 {
        return bessel_k0e(x);
    }
    if anu == 1.0 {
        return bessel_k1e(x);
    }
    if anu == 0.5 {
        return (HALF_PI / x).sqrt();
    }
    let (k0, _, ln_scale) = bessel_ke_pair_scaled(anu, x);
    if ln_scale == 0.0 {
        k0
    } else {
        (k0.ln() + ln_scale).exp()
    }
}

/// Modified Bessel function of the second kind of general real order $\nu$, $K_\nu(x)$ for $x > 0$.
///
/// Uses Temme's series ($x \le 2$), Thompson-Barnett Steed CF2 ($x > 2$), and
/// unconditionally stable upward recurrence in $\nu$.
#[must_use]
pub fn bessel_kv(nu: f64, x: f64) -> f64 {
    if nu.is_nan() || x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    let anu = nu.abs();
    if anu == 0.0 {
        return bessel_k0(x);
    }
    if anu == 1.0 {
        return bessel_k1(x);
    }
    if anu == 0.5 {
        return (HALF_PI / x).sqrt() * (-x).exp();
    }
    let (k0, _, ln_scale) = bessel_ke_pair_scaled(anu, x);
    (k0.ln() + ln_scale - x).exp()
}

/// Continued fraction CF1 for $r = I_{\nu+1}(x) / I_\nu(x)$ via modified Lentz ($\nu \ge 0, x > 0$).
fn cf1_i_ratio(nu: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let two_over_x = 2.0 / x;
    let b0 = two_over_x * (nu + 1.0);
    let mut f = if b0.abs() < TINY { TINY } else { b0 };
    let mut c = f;
    let mut d = 0.0;

    for k in 2..20_000u32 {
        let b = two_over_x * (nu + f64::from(k));
        d += b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + 1.0 / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() <= f64::EPSILON {
            break;
        }
    }
    1.0 / f
}

/// Computes $e^{-x} I_\nu(x)$ for $\nu \ge 0, x > 0$ via power series (small/moderate $x$),
/// Hankel asymptotic expansion (very large $x$), or CF1 + Wronskian with $K_\nu, K_{\nu+1}$.
fn bessel_ive_nonneg(nu: f64, x: f64) -> f64 {
    if x == 0.0 {
        return if nu == 0.0 { 1.0 } else { 0.0 };
    }
    if nu == 0.0 {
        return bessel_i0e(x);
    }
    if nu == 1.0 {
        return bessel_i1e(x);
    }
    if nu == 0.5 {
        return if x < 1e-150 {
            (FRAC_2_PI * x).sqrt()
        } else {
            (FRAC_2_PI / x).sqrt() * 0.5 * (-(-2.0 * x).exp_m1())
        };
    }

    // Regime 1: Power series (all positive terms, zero cancellation) for small/moderate x.
    if x <= 20.0 + 2.0 * nu {
        let ln_t0 = nu * (0.5 * x).ln() - lgamma(nu + 1.0) - x;
        let x2 = 0.25 * x * x;
        let mut sum = 1.0;
        let mut term = 1.0;
        let mut ln_scale = 0.0;
        const LN_1E100: f64 = 230.25850929940458;

        for k in 1..2_000u32 {
            let kf = f64::from(k);
            term *= x2 / (kf * (nu + kf));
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
        return (ln_t0 + ln_scale + sum.ln()).exp();
    }

    // Regime 2: Hankel asymptotic expansion when x dominates nu^2.
    if x > 25.0 + nu * nu {
        let four_nu2 = 4.0 * nu * nu;
        let inv_8x = 1.0 / (8.0 * x);
        let mut sum = 1.0;
        let mut term = 1.0;
        let mut prev_abs = f64::INFINITY;
        for k in 1..40u32 {
            let kf = f64::from(k);
            let odd = 2.0 * kf - 1.0;
            let next = -term * (four_nu2 - odd * odd) * inv_8x / kf;
            let next_abs = next.abs();
            if next_abs > prev_abs {
                break;
            }
            prev_abs = next_abs;
            term = next;
            sum += term;
            if next_abs <= f64::EPSILON * sum.abs() {
                break;
            }
        }
        return sum / (TWO_PI * x).sqrt();
    }

    // Regime 3: CF1 + exact Wronskian e^{-x} I_nu(x) = 1 / (x * (e^x K_{nu+1} + r * e^x K_nu)).
    let (k0, k1, ln_scale) = bessel_ke_pair_scaled(nu, x);
    let r = cf1_i_ratio(nu, x);
    let denom = x * (k1 + r * k0);
    if ln_scale == 0.0 {
        1.0 / denom
    } else {
        (-ln_scale - denom.ln()).exp()
    }
}

/// Exponentially scaled modified Bessel function of the first kind of general real order $\nu$:
/// $e^{-|x|} I_\nu(x)$.
#[must_use]
pub fn bessel_ive(nu: f64, x: f64) -> f64 {
    if nu.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        if nu.fract() == 0.0 {
            let sign = if (nu.abs() as u64).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            return sign * bessel_ive(nu, -x);
        }
        return f64::NAN;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if nu >= 0.0 {
        return bessel_ive_nonneg(nu, x);
    }
    let anu = -nu;
    if anu.fract() == 0.0 {
        return bessel_ive_nonneg(anu, x);
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    // Connection formula: I_{-nu}(x) = I_nu(x) + (2/pi) sin(pi*nu) K_nu(x)
    // Multiply both sides by e^{-x}: e^{-x} I_{-nu}(x) = e^{-x} I_nu(x) + (2/pi) sin(pi*nu) e^{-2x} (e^x K_nu(x))
    let sin_pi_nu = (PI * anu).sin();
    let iv_pos = bessel_ive_nonneg(anu, x);
    let (k0, _, ln_scale) = bessel_ke_pair_scaled(anu, x);
    let k_contrib = FRAC_2_PI * sin_pi_nu * (k0.ln() + ln_scale - 2.0 * x).exp();
    iv_pos + k_contrib
}

/// Modified Bessel function of the first kind of general real order $\nu$, $I_\nu(x)$.
#[must_use]
pub fn bessel_iv(nu: f64, x: f64) -> f64 {
    if nu.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        if nu.fract() == 0.0 {
            let sign = if (nu.abs() as u64).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            return sign * bessel_iv(nu, -x);
        }
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if nu == 0.0 {
        return bessel_i0(x);
    }
    if nu == 1.0 {
        return bessel_i1(x);
    }
    if x == 0.0 {
        return if nu > 0.0 || nu.fract() == 0.0 {
            0.0
        } else {
            f64::INFINITY
        };
    }
    let scaled = bessel_ive(nu, x);
    if scaled == 0.0 {
        return 0.0;
    }
    if x > 700.0 {
        let half = (0.5 * x).exp();
        (scaled * half) * half
    } else {
        scaled * x.exp()
    }
}

/// Computes the principal branch of the Lambert $W$ function $W_0(x)$ for $x \ge -1/e$,
/// solving $w e^w = x$ with $w \ge -1$ via Halley's cubic iteration to $10^{-15}$ accuracy.
#[must_use]
pub fn lambert_w0(x: f64) -> f64 {
    if x.is_nan() || x < NEG_INV_E {
        return f64::NAN;
    }
    if x == NEG_INV_E {
        return -1.0;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }

    // Small |x| Taylor series avoids loss near zero.
    if x.abs() < 1e-4 {
        return x * (1.0 + x * (-1.0 + x * (1.5 + x * (-8.0 / 3.0 + x * (125.0 / 24.0)))));
    }

    // Branch-point expansion near x = -1/e.
    let mut w = if x < -0.35 {
        let p = (2.0 * (E * x + 1.0)).max(0.0).sqrt();
        let approx = -1.0
            + p * (1.0
                + p * (-1.0 / 3.0
                    + p * (11.0 / 72.0 + p * (-43.0 / 540.0 + p * (769.0 / 17280.0)))));
        if p < 1e-7 {
            return approx;
        }
        approx
    } else if x <= E {
        let l1 = x.ln_1p();
        if x > 0.0 {
            l1 * (1.0 - (1.0 + l1).ln() / (2.0 + l1))
        } else {
            -1.0 + (2.0 * (E * x + 1.0)).max(0.0).sqrt()
        }
    } else {
        let l1 = x.ln();
        let l2 = l1.ln();
        l1 - l2 + l2 / l1
    };

    let use_log_form = x > 1e100;
    let ln_x = if use_log_form { x.ln() } else { 0.0 };

    for _ in 0..30 {
        let wp1 = w + 1.0;
        let step = if use_log_form {
            let q = w - (ln_x - w).exp();
            let denom = wp1 - (w + 2.0) * q / (2.0 * wp1);
            q / denom
        } else {
            let ew = w.exp();
            let r = w * ew - x;
            let denom = ew * wp1 - (w + 2.0) * r / (2.0 * wp1);
            r / denom
        };
        w -= step;
        if step.abs() <= 1e-15 * w.abs().max(1.0) {
            break;
        }
    }
    w
}

/// Computes the lower real branch of the Lambert $W$ function $W_{-1}(x)$ for $-1/e \le x < 0$,
/// solving $w e^w = x$ with $w \le -1$ via Halley's iteration to $10^{-15}$ accuracy.
#[must_use]
pub fn lambert_wm1(x: f64) -> f64 {
    if x.is_nan() || x < NEG_INV_E || x > 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == NEG_INV_E {
        return -1.0;
    }

    let mut w = if x < -0.35 {
        let p = -(2.0 * (E * x + 1.0)).max(0.0).sqrt();
        let approx = -1.0
            + p * (1.0
                + p * (-1.0 / 3.0
                    + p * (11.0 / 72.0 + p * (-43.0 / 540.0 + p * (769.0 / 17280.0)))));
        if p.abs() < 1e-7 {
            return approx;
        }
        approx
    } else {
        let l1 = (-x).ln();
        let l2 = (-l1).ln();
        l1 - l2 + l2 / l1
    };

    if x > -1e-200 {
        // Log-space Halley on f(w) = w + ln(-w) - ln(-x) = 0 prevents exp(w) underflow.
        let ln_neg_x = (-x).ln();
        for _ in 0..30 {
            let f = w + (-w).ln() - ln_neg_x;
            let fp = 1.0 + 1.0 / w;
            let fpp = -1.0 / (w * w);
            let denom = fp - 0.5 * f * fpp / fp;
            let step = f / denom;
            w -= step;
            if step.abs() <= 1e-15 * w.abs() {
                break;
            }
        }
    } else {
        for _ in 0..30 {
            let ew = w.exp();
            let r = w * ew - x;
            let wp1 = w + 1.0;
            let denom = ew * wp1 - (w + 2.0) * r / (2.0 * wp1);
            let step = r / denom;
            w -= step;
            if step.abs() <= 1e-15 * w.abs().max(1.0) {
                break;
            }
        }
    }

    w
}

/// Computes the real-valued Wright $\omega$ function $\omega(x) = W_0(e^x)$ solving
/// $\omega + \ln \omega = x$ for all real $x \in (-\infty, +\infty)$.
///
/// Uses asymptotic branches in the extreme tails and Lawrence–Corless–Jeffrey (2012)
/// fourth-order Fritsch iteration in the interior to full `f64` machine precision
/// without intermediate $e^x$ overflow or underflow.
#[must_use]
pub fn wright_omega(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::NEG_INFINITY || x < -745.2 {
        return 0.0;
    }
    if x == f64::INFINITY || x > 1e20 {
        return x;
    }
    if x == 1.0 {
        return 1.0;
    }
    if x < -38.0 {
        return x.exp();
    }

    let mut w = if x < -2.0 {
        let e = x.exp();
        e * (1.0 - e * (1.0 - 1.5 * e))
    } else if x <= 1.5 {
        (2.0 * (x - 1.0) / 3.0).exp()
    } else {
        let lx = x.ln();
        x - lx + lx / x + lx * (lx - 2.0) / (2.0 * x * x)
    };

    // Fourth-order Fritsch iteration on r = x - w - ln(w) = 0.
    for _ in 0..8 {
        let r = x - w - w.ln();
        let q1 = 1.0 + w;
        let q2 = 2.0 * q1 * (q1 + (2.0 / 3.0) * r);
        let step = (r / q1) * ((q2 - r) / (q2 - 2.0 * r));
        w *= 1.0 + step;
        if step.abs() <= f64::EPSILON {
            break;
        }
    }
    w
}
