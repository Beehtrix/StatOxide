//! Pure-Rust $O(n \log n)$ Fast Fourier Transform (FFT) for arbitrary lengths.
//!
//! Combines iterative Cooley-Tukey radix-2 decimation-in-time for power-of-two sizes
//! with Bluestein's chirp-z transform (using exact `u128` modular phase reduction) for
//! arbitrary prime or composite lengths, plus real-input `rfft` and exact zero-padded
//! $O(n \log n)$ sample autocovariance.

use std::f64::consts::PI;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::numerics::NeumaierSum;

/// Lightweight double-precision complex number $z = \mathrm{re} + i\,\mathrm{im}$.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex64 {
    /// Constructs a new complex number `re + i * im`.
    #[inline]
    #[must_use]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Constructs a purely real complex number `re + 0i`.
    #[inline]
    #[must_use]
    pub const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Additive identity `0 + 0i`.
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self { re: 0.0, im: 0.0 }
    }

    /// Constructs $r e^{i\theta} = r\cos\theta + i\,r\sin\theta$.
    #[inline]
    #[must_use]
    pub fn from_polar(r: f64, theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self {
            re: r * c,
            im: r * s,
        }
    }

    /// Complex conjugate $\bar{z} = \mathrm{re} - i\,\mathrm{im}$.
    #[inline]
    #[must_use]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Squared modulus $|z|^2 = \mathrm{re}^2 + \mathrm{im}^2$.
    #[inline]
    #[must_use]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Overflow-safe Euclidean modulus $|z| = \operatorname{hypot}(\mathrm{re}, \mathrm{im})$.
    #[inline]
    #[must_use]
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Complex exponential $e^{z} = e^{\mathrm{re}}(\cos\mathrm{im} + i\sin\mathrm{im})$.
    #[inline]
    #[must_use]
    pub fn exp(self) -> Self {
        Self::from_polar(self.re.exp(), self.im)
    }
}

impl Add for Complex64 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl AddAssign for Complex64 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl Sub for Complex64 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl SubAssign for Complex64 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl Mul for Complex64 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl MulAssign for Complex64 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Div for Complex64 {
    type Output = Self;

    /// Smith's overflow-safe complex division algorithm.
    #[inline]
    fn div(self, rhs: Self) -> Self {
        if rhs.re.abs() >= rhs.im.abs() {
            let r = rhs.im / rhs.re;
            let denom = rhs.re + rhs.im * r;
            Self {
                re: (self.re + self.im * r) / denom,
                im: (self.im - self.re * r) / denom,
            }
        } else {
            let r = rhs.re / rhs.im;
            let denom = rhs.im + rhs.re * r;
            Self {
                re: (self.re * r + self.im) / denom,
                im: (self.im * r - self.re) / denom,
            }
        }
    }
}

impl Neg for Complex64 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

/// In-place iterative Cooley-Tukey radix-2 FFT for power-of-two buffers.
/// Computes forward DFT when `inverse == false`, unscaled inverse DFT when `inverse == true`.
fn fft_radix2_in_place(buf: &mut [Complex64], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle_step = sign * (2.0 * PI) / (len as f64);

        // Precompute stage twiddles accurately via sin_cos (zero cumulative phase drift).
        let twiddles: Vec<Complex64> = (0..half)
            .map(|k| {
                let (s, c) = (angle_step * (k as f64)).sin_cos();
                Complex64::new(c, s)
            })
            .collect();

        for chunk in buf.chunks_exact_mut(len) {
            let (left, right) = chunk.split_at_mut(half);
            for ((u, v), &w) in left.iter_mut().zip(right.iter_mut()).zip(twiddles.iter()) {
                let t = *v * w;
                let u_val = *u;
                *u = u_val + t;
                *v = u_val - t;
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for z in buf.iter_mut() {
            z.re *= inv_n;
            z.im *= inv_n;
        }
    }
}

/// Arbitrary-length forward DFT via Bluestein's chirp-z transform in $O(n \log n)$ time.
fn fft_bluestein(input: &[Complex64]) -> Vec<Complex64> {
    let n = input.len();
    let m = (2 * n - 1).next_power_of_two();
    let two_n = (2 * n) as u128;

    // Chirp factors c_k = exp(-i * pi * (k^2 mod 2n) / n) using u128 for exact phase reduction.
    let mut chirp = Vec::with_capacity(n);
    for k in 0..n {
        let k128 = k as u128;
        let rem = (k128 * k128) % two_n;
        let angle = -PI * (rem as f64) / (n as f64);
        let (s, c) = angle.sin_cos();
        chirp.push(Complex64::new(c, s));
    }

    let mut a = vec![Complex64::zero(); m];
    for ((slot, &x), &c) in a.iter_mut().zip(input.iter()).zip(chirp.iter()) {
        *slot = x * c;
    }

    let mut b = vec![Complex64::zero(); m];
    b[0] = chirp[0].conj();
    for i in 1..n {
        let conj_c = chirp[i].conj();
        b[i] = conj_c;
        b[m - i] = conj_c;
    }

    fft_radix2_in_place(&mut a, false);
    fft_radix2_in_place(&mut b, false);
    for (ai, bi) in a.iter_mut().zip(b.iter()) {
        *ai *= *bi;
    }
    fft_radix2_in_place(&mut a, true);

    a.iter()
        .take(n)
        .zip(chirp.iter())
        .map(|(&conv, &c)| conv * c)
        .collect()
}

/// Computes the forward Discrete Fourier Transform
/// $X_k = \sum_{j=0}^{n-1} x_j e^{-2\pi i j k / n}$ in $O(n \log n)$ time
/// for any input length $n \ge 0$.
#[must_use]
pub fn fft(input: &[Complex64]) -> Vec<Complex64> {
    let n = input.len();
    if n <= 1 {
        return input.to_vec();
    }
    if n.is_power_of_two() {
        let mut buf = input.to_vec();
        fft_radix2_in_place(&mut buf, false);
        buf
    } else {
        fft_bluestein(input)
    }
}

/// Computes the normalized inverse Discrete Fourier Transform
/// $x_j = \frac{1}{n} \sum_{k=0}^{n-1} X_k e^{+2\pi i j k / n}$ in $O(n \log n)$ time
/// for any input length $n \ge 0$.
#[must_use]
pub fn ifft(input: &[Complex64]) -> Vec<Complex64> {
    let n = input.len();
    if n <= 1 {
        return input.to_vec();
    }
    if n.is_power_of_two() {
        let mut buf = input.to_vec();
        fft_radix2_in_place(&mut buf, true);
        buf
    } else {
        let conj_in: Vec<Complex64> = input.iter().map(|z| z.conj()).collect();
        let mut out = fft_bluestein(&conj_in);
        let inv_n = 1.0 / (n as f64);
        for z in &mut out {
            z.re *= inv_n;
            z.im = -z.im * inv_n;
        }
        out
    }
}

/// Computes the one-sided real-input Discrete Fourier Transform of length `n / 2 + 1`
/// (matching NumPy/SciPy `rfft` Hermitian half-spectrum convention).
#[must_use]
pub fn rfft(input: &[f64]) -> Vec<Complex64> {
    let n = input.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![Complex64::from_real(input[0])];
    }

    if n.is_multiple_of(2) {
        // Pack real sequence of even length n into complex sequence of length n/2.
        let half = n / 2;
        let packed: Vec<Complex64> = (0..half)
            .map(|k| Complex64::new(input[2 * k], input[2 * k + 1]))
            .collect();
        let z = fft(&packed);

        let mut out = Vec::with_capacity(half + 1);
        out.push(Complex64::from_real(z[0].re + z[0].im));
        for k in 1..half {
            let zk = z[k];
            let znk_conj = z[half - k].conj();
            let even = Complex64::new(0.5 * (zk.re + znk_conj.re), 0.5 * (zk.im + znk_conj.im));
            let odd = Complex64::new(0.5 * (zk.im - znk_conj.im), -0.5 * (zk.re - znk_conj.re));
            let angle = -2.0 * PI * (k as f64) / (n as f64);
            let (s, c) = angle.sin_cos();
            out.push(even + odd * Complex64::new(c, s));
        }
        out.push(Complex64::from_real(z[0].re - z[0].im));
        out
    } else {
        let complex_in: Vec<Complex64> = input.iter().map(|&v| Complex64::from_real(v)).collect();
        let mut full = fft(&complex_in);
        full.truncate(n / 2 + 1);
        full
    }
}

/// Computes the exact biased sample autocovariance sequence
/// $\hat{\gamma}(h) = \frac{1}{n} \sum_{t=0}^{n-1-h} (x_t - \bar{x})(x_{t+h} - \bar{x})$
/// for lags $h = 0, \dots, n - 1$ in $O(n \log n)$ time via zero-padded FFT.
///
/// The $1/n$ normalization guarantees a positive-semidefinite Toeplitz autocovariance
/// structure suitable for ACF/PACF, Yule-Walker/Levinson-Durbin, and MCMC ESS estimators.
#[must_use]
pub fn autocovariance_fft(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0.0];
    }

    let nf = n as f64;
    let mean = NeumaierSum::from_slice(x).sum() / nf;
    let m = (2 * n - 1).next_power_of_two();

    let mut buf = vec![Complex64::zero(); m];
    for (slot, &val) in buf.iter_mut().zip(x.iter()) {
        slot.re = val - mean;
    }

    fft_radix2_in_place(&mut buf, false);
    for z in &mut buf {
        *z = Complex64::from_real(z.norm_sqr());
    }
    fft_radix2_in_place(&mut buf, true);

    let inv_n = 1.0 / nf;
    buf.iter().take(n).map(|z| z.re * inv_n).collect()
}
