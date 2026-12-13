//! Numerical primitives: compensated summation, overflow-safe log-space transforms,
//! and Gauss-Legendre, Gauss-Hermite, and adaptive Gauss-Kronrod quadrature.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f64::consts::{LN_2, PI};

/// Exact $\sqrt{\pi}$.
const SQRT_PI: f64 = 1.772453850905516;

/// Exact $\pi^{-1/4}$ for normalized Hermite polynomial recurrence.
const PI_NEG_QUARTER: f64 = 0.7511255444649425;

/// Non-negative Gauss-Kronrod K15 abscissae on $[0, 1]$ (ascending).
/// Even indices (`0, 2, 4, 6`) are the embedded 7-point Gauss-Legendre nodes.
const K15_NODES: [f64; 8] = [
    0.0,
    0.20778495500789848,
    0.4058451513773972,
    0.5860872354676911,
    0.7415311855993945,
    0.8648644233597691,
    0.9491079123427585,
    0.9914553711208126,
];

/// Weights for the 15-point Kronrod rule corresponding to [`K15_NODES`].
const K15_WEIGHTS: [f64; 8] = [
    0.20948214108472782,
    0.20443294007529889,
    0.19035057806478542,
    0.1690047266392679,
    0.14065325971552592,
    0.10479001032225019,
    0.06309209262997856,
    0.022935322010529224,
];

/// Weights for the embedded 7-point Gauss-Legendre rule at even indices (`0, 2, 4, 6`)
/// of [`K15_NODES`].
const G7_WEIGHTS: [f64; 4] = [
    0.4179591836734694,
    0.3818300505051189,
    0.27970539148927664,
    0.1294849661688697,
];

/// Evaluates $\sum_{k=0}^{m-1} c_k x^k$ via Horner's method.
pub(crate) fn horner(coeffs: &[f64], x: f64) -> f64 {
    let mut acc = 0.0;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Evaluates a Chebyshev expansion $\sum_{k=0}^{m-1} c_k T_k(u)$ for $u \in [-1, 1]$
/// via Clenshaw's recurrence (where $c_0$ is NOT pre-halved).
pub(crate) fn clenshaw(u: f64, coeffs: &[f64]) -> f64 {
    let Some((&c0, rest)) = coeffs.split_first() else {
        return 0.0;
    };
    let mut b1 = 0.0;
    let mut b2 = 0.0;
    let two_u = 2.0 * u;
    for &c in rest.iter().rev() {
        let b0 = two_u * b1 - b2 + c;
        b2 = b1;
        b1 = b0;
    }
    u * b1 - b2 + c0
}

/// Neumaier (1974) improved Kahan-Babuška compensated summation accumulator.
///
/// Tracks low-order rounding error even when incoming addends exceed the running sum
/// in magnitude, preserving accuracy across ill-conditioned sums of alternating signs.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    /// Creates an empty zero-initialized accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    /// Adds a single value `x` into the compensated accumulator.
    #[inline]
    pub fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if t.is_finite() {
            if self.sum.abs() >= x.abs() {
                self.comp += (self.sum - t) + x;
            } else {
                self.comp += (x - t) + self.sum;
            }
        }
        self.sum = t;
    }

    /// Adds all elements of `values` into the accumulator.
    pub fn extend_slice(&mut self, values: &[f64]) {
        for &v in values {
            self.add(v);
        }
    }

    /// Constructs a [`NeumaierSum`] populated from all elements of `values`.
    #[must_use]
    pub fn from_slice(values: &[f64]) -> Self {
        let mut acc = Self::new();
        acc.extend_slice(values);
        acc
    }

    /// Returns the compensated total sum.
    #[inline]
    #[must_use]
    pub fn sum(&self) -> f64 {
        if self.sum.is_finite() {
            self.sum + self.comp
        } else {
            self.sum
        }
    }
}

/// Computes $\ln \sum_{i} e^{x_i}$ without overflow or underflow.
///
/// Uses max-shifting combined with `ln_1p` around the single maximum entry and
/// Neumaier compensated summation for full precision even when one element dominates.
/// Returns $-\infty$ for an empty slice and `NaN` if any entry is `NaN`.
#[must_use]
pub fn logsumexp(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut max_idx = 0usize;
    let mut max_val = f64::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v.is_nan() {
            return f64::NAN;
        }
        if v > max_val {
            max_val = v;
            max_idx = i;
        }
    }
    if max_val == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if max_val == f64::INFINITY {
        return f64::INFINITY;
    }

    let mut rest = NeumaierSum::new();
    for (i, &v) in values.iter().enumerate() {
        if i != max_idx {
            rest.add((v - max_val).exp());
        }
    }
    max_val + rest.sum().ln_1p()
}

/// Computes $\ln(e^a + e^b)$ without overflow or underflow.
#[must_use]
pub fn logaddexp(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == b {
        if a == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        return a + LN_2;
    }
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    if hi == f64::INFINITY {
        return f64::INFINITY;
    }
    if lo == f64::NEG_INFINITY {
        return hi;
    }
    hi + (lo - hi).exp().ln_1p()
}

/// Computes $\ln(1 - e^x)$ for $x \le 0$ without catastrophic cancellation using
/// Mächler's (2012) exact split at $-\ln 2$.
///
/// Returns `NaN` for $x > 0$ or `NaN`, $-\infty$ at $x = 0$, and $0$ at $x = -\infty$.
#[must_use]
pub fn log1mexp(x: f64) -> f64 {
    if x.is_nan() || x > 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    if x > -LN_2 {
        (-x.exp_m1()).ln()
    } else {
        (-x.exp()).ln_1p()
    }
}

/// Computes $x \ln y$ with the convention $0 \cdot \ln y = 0$ (even for $y = 0$ or $y < 0$),
/// propagating `NaN` if either argument is `NaN`.
#[must_use]
pub fn xlogy(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    x * y.ln()
}

/// Computes $x \ln(1 + y)$ accurately for small $|y|$ with the convention
/// $0 \cdot \ln(1 + y) = 0$, propagating `NaN` if either argument is `NaN`.
#[must_use]
pub fn xlog1py(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    x * y.ln_1p()
}

/// Computes the Box–Cox power transformation
/// $\frac{x^\lambda - 1}{\lambda}$ for $\lambda \ne 0$ and $\ln x$ for $\lambda = 0$
/// ($x \ge 0$) without cancellation as $\lambda \to 0$.
#[must_use]
pub fn boxcox(x: f64, lmbda: f64) -> f64 {
    if x.is_nan() || lmbda.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return if lmbda > 0.0 {
            -1.0 / lmbda
        } else {
            f64::NEG_INFINITY
        };
    }
    if x.is_infinite() {
        return if lmbda < 0.0 {
            -1.0 / lmbda
        } else {
            f64::INFINITY
        };
    }
    if lmbda == 0.0 {
        return x.ln();
    }
    let lnx = x.ln();
    let z = lmbda * lnx;
    if z.abs() < 1e-15 {
        lnx * (1.0 + 0.5 * z)
    } else {
        z.exp_m1() / lmbda
    }
}

/// Computes the shifted Box–Cox transformation $\operatorname{boxcox}(1 + x, \lambda)$
/// for $x \ge -1$ without cancellation for small $|x|$ or small $|\lambda|$.
#[must_use]
pub fn boxcox1p(x: f64, lmbda: f64) -> f64 {
    if x.is_nan() || lmbda.is_nan() || x < -1.0 {
        return f64::NAN;
    }
    if x == -1.0 {
        return if lmbda > 0.0 {
            -1.0 / lmbda
        } else {
            f64::NEG_INFINITY
        };
    }
    if x.is_infinite() {
        return if lmbda < 0.0 {
            -1.0 / lmbda
        } else {
            f64::INFINITY
        };
    }
    if lmbda == 0.0 {
        return x.ln_1p();
    }
    let lnx = x.ln_1p();
    let z = lmbda * lnx;
    if z.abs() < 1e-15 {
        lnx * (1.0 + 0.5 * z)
    } else {
        z.exp_m1() / lmbda
    }
}

/// Computes $\ln(e^a - e^b)$ for $a \ge b$ using Mächler's cancellation-free `log1mexp`.
///
/// Returns `NaN` if $a < b$, either argument is `NaN`, or $a = b = +\infty$.
/// Returns $-\infty$ if $a = b$ (finite or $-\infty$).
#[must_use]
pub fn logsubexp(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() || b > a {
        return f64::NAN;
    }
    if a == b {
        if a == f64::INFINITY {
            return f64::NAN;
        }
        return f64::NEG_INFINITY;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    if a == f64::INFINITY {
        return f64::INFINITY;
    }
    a + log1mexp(b - a)
}

/// Computes the softplus function $\ln(1 + e^x)$ without overflow or precision loss.
#[must_use]
pub fn softplus(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 37.0 {
        return x;
    }
    if x < -37.0 {
        return x.exp();
    }
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Computes the log-odds function $\operatorname{logit}(p) = \ln\bigl(\frac{p}{1 - p}\bigr)$
/// for $p \in [0, 1]$.
///
/// Returns $-\infty$ at $p = 0$, $+\infty$ at $p = 1$, and `NaN` outside $[0, 1]$.
#[must_use]
pub fn logit(p: f64) -> f64 {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p < 0.5 {
        p.ln() - (-p).ln_1p()
    } else {
        let q = 1.0 - p;
        (-q).ln_1p() - q.ln()
    }
}

/// Computes the logistic sigmoid $\operatorname{expit}(x) = \frac{1}{1 + e^{-x}}$
/// without overflow for large negative $x$.
#[must_use]
pub fn expit(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Computes `n`-point Gauss-Legendre quadrature nodes and weights on $[-1, 1]$
/// sorted in strictly ascending order of nodes.
///
/// Uses Tricomi asymptotic initial guesses refined via Newton-Raphson on the
/// three-term Legendre recurrence $P_n(x)$ to full `f64` machine precision.
#[must_use]
pub fn gauss_legendre_nodes_weights(n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![0.0], vec![2.0]);
    }

    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    let nf = n as f64;
    let half = n / 2;

    for i in 0..half {
        let k = (i + 1) as f64;
        let theta = PI * (k - 0.25) / (nf + 0.5);
        let sin_t = theta.sin();
        let mut x = (1.0
            - (nf - 1.0) / (8.0 * nf * nf * nf)
            - (39.0 - 28.0 / (sin_t * sin_t)) / (384.0 * nf * nf * nf * nf))
            * theta.cos();

        let mut dp = 1.0;
        for _ in 0..20 {
            let mut p0 = 1.0;
            let mut p1 = x;
            for j in 2..=n {
                let jf = j as f64;
                let p2 = ((2.0 * jf - 1.0) * x * p1 - (jf - 1.0) * p0) / jf;
                p0 = p1;
                p1 = p2;
            }
            dp = nf * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() <= 1e-15 * x.abs().max(1.0) {
                break;
            }
        }

        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        // x is positive and descending with i, so place -x at i and +x at n - 1 - i.
        nodes[i] = -x;
        nodes[n - 1 - i] = x;
        weights[i] = w;
        weights[n - 1 - i] = w;
    }

    if !n.is_multiple_of(2) {
        let mid = half;
        let mut p0 = 1.0;
        let mut p1 = 0.0;
        for j in 2..=n {
            let jf = j as f64;
            let p2 = -((jf - 1.0) * p0) / jf;
            p0 = p1;
            p1 = p2;
        }
        // At x = 0, P_n'(0) = n * P_{n-1}(0)
        let dp = nf * p0;
        nodes[mid] = 0.0;
        weights[mid] = 2.0 / (dp * dp);
    }

    (nodes, weights)
}

/// Computes `n`-point physicist's Gauss-Hermite quadrature nodes and weights for
/// $\int_{-\infty}^{\infty} e^{-x^2} f(x)\,dx \approx \sum_{i=0}^{n-1} w_i f(x_i)$,
/// sorted in strictly ascending order of nodes.
///
/// Uses the orthonormalized Hermite recurrence $\tilde{H}_k(x) = \pi^{-1/4}(2^k k!)^{-1/2} H_k(x)$
/// to prevent factorial overflow for large $n$.
#[must_use]
pub fn gauss_hermite_nodes_weights(n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![0.0], vec![SQRT_PI]);
    }

    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    let nf = n as f64;
    let m = n.div_ceil(2);
    let mut z = 0.0;

    for i in 0..m {
        if i == 0 {
            let t = 2.0 * nf + 1.0;
            z = t.sqrt() - 1.85575 * t.powf(-1.0 / 6.0);
        } else if i == 1 {
            z -= 1.14 * nf.powf(0.426) / z;
        } else if i == 2 {
            z = 1.86 * z - 0.86 * nodes[n - 1];
        } else if i == 3 {
            z = 1.91 * z - 0.91 * nodes[n - 2];
        } else {
            z = 2.0 * z - nodes[n - i + 1];
        }

        let mut pp = 1.0;
        for _ in 0..30 {
            let mut p1 = PI_NEG_QUARTER;
            let mut p2 = 0.0;
            for j in 1..=n {
                let jf = j as f64;
                let p3 = p2;
                p2 = p1;
                p1 = z * (2.0 / jf).sqrt() * p2 - ((jf - 1.0) / jf).sqrt() * p3;
            }
            pp = (2.0 * nf).sqrt() * p2;
            let dz = p1 / pp;
            z -= dz;
            if dz.abs() <= 1e-15 * z.abs().max(1.0) {
                break;
            }
        }

        let w = 2.0 / (pp * pp);
        nodes[n - 1 - i] = z;
        nodes[i] = -z;
        weights[n - 1 - i] = w;
        weights[i] = w;
    }

    if !n.is_multiple_of(2) {
        nodes[n / 2] = 0.0;
    }

    (nodes, weights)
}

#[derive(Clone, Copy)]
struct QuadPanel {
    a: f64,
    b: f64,
    val: f64,
    err: f64,
}

impl PartialEq for QuadPanel {
    fn eq(&self, other: &Self) -> bool {
        self.err.total_cmp(&other.err).is_eq()
    }
}

impl Eq for QuadPanel {}

impl PartialOrd for QuadPanel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QuadPanel {
    fn cmp(&self, other: &Self) -> Ordering {
        self.err.total_cmp(&other.err)
    }
}

/// Evaluates the 15-point Gauss-Kronrod rule and embedded 7-point Gauss error estimate on $[a, b]$.
fn gk15_panel<F: Fn(f64) -> f64>(f: &F, a: f64, b: f64) -> QuadPanel {
    let center = 0.5 * (a + b);
    let half_len = 0.5 * (b - a);
    let abs_half = half_len.abs();

    let fc = f(center);
    let mut res_g = G7_WEIGHTS[0] * fc;
    let mut res_k = K15_WEIGHTS[0] * fc;
    let mut res_abs = K15_WEIGHTS[0] * fc.abs();

    let mut fv1 = [0.0; 7];
    let mut fv2 = [0.0; 7];

    for j in 1..8 {
        let absc = half_len * K15_NODES[j];
        let f1 = f(center - absc);
        let f2 = f(center + absc);
        fv1[j - 1] = f1;
        fv2[j - 1] = f2;
        let fsum = f1 + f2;
        res_k += K15_WEIGHTS[j] * fsum;
        res_abs += K15_WEIGHTS[j] * (f1.abs() + f2.abs());
        if j.is_multiple_of(2) {
            res_g += G7_WEIGHTS[j / 2] * fsum;
        }
    }

    let mean = 0.5 * res_k;
    let mut res_asc = K15_WEIGHTS[0] * (fc - mean).abs();
    for j in 1..8 {
        res_asc += K15_WEIGHTS[j] * ((fv1[j - 1] - mean).abs() + (fv2[j - 1] - mean).abs());
    }

    let val = res_k * half_len;
    let mut err = ((res_k - res_g) * half_len).abs();
    res_abs *= abs_half;
    res_asc *= abs_half;

    if res_asc != 0.0 && err != 0.0 {
        let scale = (200.0 * err / res_asc).powf(1.5);
        err = if scale < 1.0 {
            res_asc * scale
        } else {
            res_asc
        };
    }
    let eps_floor = 50.0 * f64::EPSILON;
    if res_abs > f64::MIN_POSITIVE / eps_floor {
        err = err.max(eps_floor * res_abs);
    }

    QuadPanel { a, b, val, err }
}

/// Internal adaptive G7-K15 driver on a finite ordered interval $[a, b]$ with $a < b$.
fn quad_adaptive_finite<F: Fn(f64) -> f64>(
    f: &F,
    a: f64,
    b: f64,
    abs_tol: f64,
    rel_tol: f64,
    max_subdivisions: usize,
) -> (f64, f64) {
    let limit = max_subdivisions.max(1);
    let init = gk15_panel(f, a, b);
    if !init.val.is_finite() || !init.err.is_finite() {
        return (init.val, init.err);
    }

    let mut total_val = init.val;
    let mut total_err = init.err;
    let tol = abs_tol.max(rel_tol * total_val.abs());
    if total_err <= tol || limit <= 1 {
        return (total_val, total_err);
    }

    let mut heap = BinaryHeap::with_capacity(limit.min(512));
    heap.push(init);

    for _ in 1..limit {
        let Some(panel) = heap.pop() else {
            break;
        };
        let mid = 0.5 * (panel.a + panel.b);
        if mid == panel.a || mid == panel.b {
            heap.push(panel);
            break;
        }
        let left = gk15_panel(f, panel.a, mid);
        let right = gk15_panel(f, mid, panel.b);

        total_val = total_val - panel.val + (left.val + right.val);
        total_err = (total_err - panel.err + (left.err + right.err)).max(0.0);

        heap.push(left);
        heap.push(right);

        if !total_val.is_finite() || !total_err.is_finite() {
            return (total_val, total_err);
        }
        let cur_tol = abs_tol.max(rel_tol * total_val.abs());
        if total_err <= cur_tol {
            break;
        }
    }

    // Re-sum panel values with Neumaier compensation to reduce accumulated cancellation.
    let mut sum_val = NeumaierSum::new();
    let mut sum_err = NeumaierSum::new();
    for panel in heap {
        sum_val.add(panel.val);
        sum_err.add(panel.err);
    }
    (sum_val.sum(), sum_err.sum())
}

/// Adaptive 15-point Gauss-Kronrod (G7-K15) numerical integration on $[a, b]$.
///
/// Supports finite, semi-infinite ($[a, +\infty)$ or $(-\infty, b]$), and doubly
/// infinite ($(-\infty, +\infty)$) limits via QUADPACK's rational change of variable.
/// Returns `(integral, error_estimate)`.
#[must_use]
pub fn quad_adaptive<F: Fn(f64) -> f64>(
    f: F,
    a: f64,
    b: f64,
    abs_tol: f64,
    rel_tol: f64,
    max_subdivisions: usize,
) -> (f64, f64) {
    if a.is_nan() || b.is_nan() || abs_tol.is_nan() || rel_tol.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if a == b {
        return (0.0, 0.0);
    }
    let abs_t = abs_tol.max(0.0);
    let rel_t = rel_tol.max(50.0 * f64::EPSILON);

    let (lo, hi, sign) = if a < b { (a, b, 1.0) } else { (b, a, -1.0) };

    let (val, err) = match (lo.is_finite(), hi.is_finite()) {
        (true, true) => quad_adaptive_finite(&f, lo, hi, abs_t, rel_t, max_subdivisions),
        (true, false) => {
            // [lo, +inf) via x = lo + (1 - t) / t, t in (0, 1]
            let transformed = |t: f64| -> f64 {
                let x = lo + (1.0 - t) / t;
                let y = f(x);
                if y == 0.0 { 0.0 } else { y / (t * t) }
            };
            quad_adaptive_finite(&transformed, 0.0, 1.0, abs_t, rel_t, max_subdivisions)
        }
        (false, true) => {
            // (-inf, hi] via x = hi - (1 - t) / t, t in (0, 1]
            let transformed = |t: f64| -> f64 {
                let x = hi - (1.0 - t) / t;
                let y = f(x);
                if y == 0.0 { 0.0 } else { y / (t * t) }
            };
            quad_adaptive_finite(&transformed, 0.0, 1.0, abs_t, rel_t, max_subdivisions)
        }
        (false, false) => {
            // (-inf, +inf) via x = ±(1 - t) / t, t in (0, 1]
            let transformed = |t: f64| -> f64 {
                let u = (1.0 - t) / t;
                let y = f(u) + f(-u);
                if y == 0.0 { 0.0 } else { y / (t * t) }
            };
            quad_adaptive_finite(&transformed, 0.0, 1.0, abs_t, rel_t, max_subdivisions)
        }
    };

    (sign * val, err)
}
