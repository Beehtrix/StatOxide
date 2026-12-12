//! Deterministic, stream-splittable random number generation for StatOxide.
//!
//! [`SoRng`] wraps [`ChaCha8Rng`] with explicit little-endian SplitMix64 seed
//! expansion and asymmetric stream mixing. This guarantees:
//! - bit-identical sequences across CPU architectures and operating systems;
//! - order-independent parallel streams for Rayon workers (bootstrap replicates,
//!   random forest trees, cross-fitting folds, and MCMC chains);
//! - zero external distribution crate dependencies for core continuous variates
//!   and resampling primitives.

use std::collections::BTreeMap;

use rand::seq::SliceRandom;
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::error::{SoError, SoResult};

/// Golden-ratio odd Weyl increment for SplitMix64 state progression.
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
/// Independent odd constant for asymmetric stream-identifier domain separation.
const STREAM_DOMAIN_SALT: u64 = 0xD1B5_4A32_D192_ED03;
/// Exact IEEE-754 binary64 factor `2^-53` mapping 53 random bits into `[0.0, 1.0)`.
const INV_2_POW_53: f64 = 1.0 / ((1_u64 << 53) as f64);

#[inline]
const fn splitmix64_finalize(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministically expand a 64-bit seed into a 256-bit little-endian ChaCha key.
fn expand_seed(seed: u64) -> [u8; 32] {
    let mut state = seed;
    let mut key = [0_u8; 32];
    for chunk in key.as_chunks_mut::<8>().0 {
        state = state.wrapping_add(SPLITMIX_GAMMA);
        let word = splitmix64_finalize(state);
        *chunk = word.to_le_bytes();
    }
    key
}

/// Asymmetrically mix a parent seed and stream identifier into a child 64-bit seed.
#[inline]
const fn mix_stream_seed(base_seed: u64, stream_id: u64) -> u64 {
    let left = splitmix64_finalize(base_seed.wrapping_add(SPLITMIX_GAMMA));
    let right = splitmix64_finalize(stream_id.wrapping_add(STREAM_DOMAIN_SALT));
    splitmix64_finalize(left ^ right)
}

/// Deterministic, stream-splittable PRNG backed by [`ChaCha8Rng`].
#[derive(Debug, Clone)]
pub struct SoRng {
    seed: u64,
    inner: ChaCha8Rng,
    spare_normal: Option<f64>,
}

impl SoRng {
    /// Construct a deterministic generator from an explicit 64-bit seed.
    pub fn seed(seed: u64) -> Self {
        let key = expand_seed(seed);
        Self {
            seed,
            inner: ChaCha8Rng::from_seed(key),
            spare_normal: None,
        }
    }

    /// Return the 64-bit seed associated with this stream.
    #[inline]
    pub fn seed_value(&self) -> u64 {
        self.seed
    }

    /// Derive an independent child stream for `stream_id` via SplitMix64 mixing.
    ///
    /// Stream derivation is a pure function of `(self.seed_value(), stream_id)`:
    /// it does not mutate `self` and does not depend on prior draws or worker
    /// execution order.
    pub fn split_stream(&self, stream_id: u64) -> Self {
        Self::seed(mix_stream_seed(self.seed, stream_id))
    }

    /// Derive `count` independent child streams indexed `0..count`.
    ///
    /// Stream `k` matches `self.split_stream(k as u64)` bit-for-bit.
    pub fn split_streams(&self, count: usize) -> Vec<Self> {
        (0..count)
            .map(|idx| self.split_stream(idx as u64))
            .collect()
    }

    /// Generate the next uniformly distributed 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    /// Generate a uniform `f64` in `[0.0, 1.0)` with full 53-bit mantissa precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.inner.next_u64() >> 11) as f64) * INV_2_POW_53
    }

    /// Generate a uniform `f64` in `[low, high)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `low` or `high` is not finite, or
    /// [`SoError::InvalidInput`] if `low >= high`.
    pub fn uniform(&mut self, low: f64, high: f64) -> SoResult<f64> {
        if !low.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "low".to_owned(),
                index: 0,
            });
        }
        if !high.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "high".to_owned(),
                index: 0,
            });
        }
        if low >= high {
            return Err(SoError::InvalidInput(format!(
                "uniform interval requires low < high, got [{low}, {high})"
            )));
        }

        let u = self.next_f64();
        let span = high - low;
        let sample = if span.is_finite() {
            low + u * span
        } else {
            let half_low = low * 0.5;
            let half_high = high * 0.5;
            (half_low + u * (half_high - half_low)) * 2.0
        };
        if sample >= high {
            Ok(high.next_down())
        } else {
            Ok(sample)
        }
    }

    /// Generate a standard normal variate `N(0, 1)` using the Marsaglia polar method.
    ///
    /// Caches the paired independent variate internally for 2x throughput without
    /// trigonometric calls or external distribution crates.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let scale = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(v * scale);
                return u * scale;
            }
        }
    }

    /// Generate a standard exponential variate `Exp(1)` via inverse transform `-ln(1 - U)`.
    pub fn standard_exponential(&mut self) -> f64 {
        let u = self.next_f64();
        let value = -(-u).ln_1p();
        if value == 0.0 { 0.0 } else { value }
    }

    /// Shuffle a mutable slice uniformly in place.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        slice.shuffle(&mut self.inner);
    }

    /// Sample `k` indices in `0..n` uniformly with replacement (e.g. nonparametric bootstrap).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `n == 0` and `k > 0`.
    pub fn sample_indices_with_replacement(&mut self, n: usize, k: usize) -> SoResult<Vec<usize>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        if n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "sample_indices_with_replacement".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            out.push(self.inner.random_range(0..n));
        }
        Ok(out)
    }

    /// Sample `k` distinct indices in `0..n` without replacement via Fisher-Yates partial shuffle.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `k > n`.
    pub fn sample_indices_without_replacement(
        &mut self,
        n: usize,
        k: usize,
    ) -> SoResult<Vec<usize>> {
        if k > n {
            return Err(SoError::InvalidInput(format!(
                "cannot sample {k} distinct indices without replacement from population of size {n}"
            )));
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        let mut pool: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = i + self.inner.random_range(0..(n - i));
            pool.swap(i, j);
        }
        pool.truncate(k);
        Ok(pool)
    }

    /// Partition `0..n` into `k` deterministic randomized cross-validation / cross-fitting folds.
    ///
    /// The first `n % k` folds receive `n / k + 1` observations and the remaining folds
    /// receive `n / k` observations. Indices within each returned fold are sorted ascending
    /// for sequential memory access.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `k < 2`, or
    /// [`SoError::InsufficientObservations`] if `n < k`.
    pub fn kfold_indices(&mut self, n: usize, k: usize) -> SoResult<Vec<Vec<usize>>> {
        if k < 2 {
            return Err(SoError::InvalidInput(format!(
                "k-fold split requires k >= 2, got {k}"
            )));
        }
        if n < k {
            return Err(SoError::InsufficientObservations {
                context: "kfold_indices".to_owned(),
                required: k,
                actual: n,
            });
        }

        let mut perm: Vec<usize> = (0..n).collect();
        self.shuffle(&mut perm);

        let base_size = n / k;
        let remainder = n % k;
        let mut folds = Vec::with_capacity(k);
        let mut offset = 0;
        for fold_idx in 0..k {
            let size = base_size + usize::from(fold_idx < remainder);
            let mut fold = perm[offset..offset + size].to_vec();
            fold.sort_unstable();
            folds.push(fold);
            offset += size;
        }
        Ok(folds)
    }

    /// Partition `0..strata.len()` into `k` stratified folds preserving stratum proportions.
    ///
    /// Observations are grouped deterministically by `Ord` stratum key, shuffled within each
    /// stratum, and distributed round-robin across folds so both per-stratum counts and total
    /// fold sizes differ by at most 1. Indices within each returned fold are sorted ascending.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `k < 2`, or
    /// [`SoError::InsufficientObservations`] if `strata.len() < k`.
    pub fn stratified_kfold_indices<T: Ord>(
        &mut self,
        strata: &[T],
        k: usize,
    ) -> SoResult<Vec<Vec<usize>>> {
        if k < 2 {
            return Err(SoError::InvalidInput(format!(
                "stratified k-fold split requires k >= 2, got {k}"
            )));
        }
        let n = strata.len();
        if n < k {
            return Err(SoError::InsufficientObservations {
                context: "stratified_kfold_indices".to_owned(),
                required: k,
                actual: n,
            });
        }

        let mut groups: BTreeMap<&T, Vec<usize>> = BTreeMap::new();
        for (idx, label) in strata.iter().enumerate() {
            groups.entry(label).or_default().push(idx);
        }

        let mut folds: Vec<Vec<usize>> = (0..k).map(|_| Vec::with_capacity(n / k + 1)).collect();
        let mut cursor = 0_usize;
        for mut indices in groups.into_values() {
            self.shuffle(&mut indices);
            for idx in indices {
                folds[cursor].push(idx);
                cursor = (cursor + 1) % k;
            }
        }
        for fold in &mut folds {
            fold.sort_unstable();
        }
        Ok(folds)
    }
}

impl RngCore for SoRng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.inner.next_u32()
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    #[inline]
    fn fill_bytes(&mut self, dst: &mut [u8]) {
        self.inner.fill_bytes(dst);
    }
}
