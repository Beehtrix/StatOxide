//! Deterministic, bit-frozen, stream-splittable random number generation for StatOxide.
//!
//! [`SoRng`] is a self-contained, zero-dependency, `#![forbid(unsafe_code)]` pure-Rust
//! PRNG built on RFC 8439 ChaCha8 (4 double-rounds over a 512-bit state with a 64-bit
//! block counter and 64-bit domain/replicate stream nonce), SplitMix64 key/stream mixing,
//! and 64-bit Lemire (2019) unbiased integer range sampling.
//!
//! This design guarantees:
//! - bit-identical integer, byte, dyadic float, and index/shuffle streams across 32-bit
//!   (`wasm32`) and 64-bit (`x86_64`, `aarch64`) CPU architectures and operating systems;
//! - thread-schedule-independent parallel streams via both [`SoRng::split_stream`] and
//!   counter-keyed [`SoRng::replicate_stream`];
//! - zero external RNG or distribution dependencies in `so-core`.

use std::collections::BTreeMap;

use crate::error::{SoError, SoResult};

/// Golden-ratio odd Weyl increment for SplitMix64 state progression.
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
/// Independent odd constant for asymmetric stream-identifier domain separation.
const STREAM_DOMAIN_SALT: u64 = 0xD1B5_4A32_D192_ED03;
/// Independent odd constant for counter-keyed replicate stream nonce separation.
const REPLICATE_DOMAIN_SALT: u64 = 0x94D0_49BB_1331_11EB;
/// RFC 8439 ChaCha little-endian constant words (`"expand 32-byte k"`).
const CHACHA_CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646E, 0x7962_2D32, 0x6B20_6574];
/// Exact IEEE-754 binary64 factor `2^-53` mapping 53 random bits into `[0.0, 1.0)`.
const INV_2_POW_53: f64 = 1.0 / ((1_u64 << 53) as f64);
/// Exact IEEE-754 binary64 factor `2^-52` mapping 52 random bits + 0.5 into `(0.0, 1.0)`.
const INV_2_POW_52: f64 = 1.0 / ((1_u64 << 52) as f64);

#[inline]
const fn splitmix64_finalize(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministically expand a 64-bit seed into an 8-word (256-bit) ChaCha key.
///
/// Uses integer shifts so key expansion is identical on little- and big-endian CPUs.
#[inline]
const fn expand_seed_u32x8(seed: u64) -> [u32; 8] {
    let mut state = seed;
    let mut key = [0_u32; 8];
    let mut j = 0;
    while j < 4 {
        state = state.wrapping_add(SPLITMIX_GAMMA);
        let word = splitmix64_finalize(state);
        key[2 * j] = word as u32;
        key[2 * j + 1] = (word >> 32) as u32;
        j += 1;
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

/// Mix a resampling domain tag and replicate index into a 64-bit ChaCha stream nonce.
#[inline]
const fn mix_plan_stream_nonce(domain_tag: u64, replicate_idx: u64) -> u64 {
    let left = splitmix64_finalize(domain_tag.wrapping_add(STREAM_DOMAIN_SALT));
    let right = splitmix64_finalize(replicate_idx.wrapping_add(REPLICATE_DOMAIN_SALT));
    splitmix64_finalize(left ^ right)
}

/// RFC 8439 §2.1 ChaCha quarter-round on four 32-bit state words.
#[inline]
fn quarter_round_words(a: &mut u32, b: &mut u32, c: &mut u32, d: &mut u32) {
    *a = a.wrapping_add(*b);
    *d = (*d ^ *a).rotate_left(16);
    *c = c.wrapping_add(*d);
    *b = (*b ^ *c).rotate_left(12);
    *a = a.wrapping_add(*b);
    *d = (*d ^ *a).rotate_left(8);
    *c = c.wrapping_add(*d);
    *b = (*b ^ *c).rotate_left(7);
}

#[inline]
fn quarter_round(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    let mut xa = state[a];
    let mut xb = state[b];
    let mut xc = state[c];
    let mut xd = state[d];
    quarter_round_words(&mut xa, &mut xb, &mut xc, &mut xd);
    state[a] = xa;
    state[b] = xb;
    state[c] = xc;
    state[d] = xd;
}

/// Compute one 16-word (64-byte) ChaCha block with `DOUBLE_ROUNDS` double-rounds
/// (`DOUBLE_ROUNDS = 4` for ChaCha8) using a 64-bit counter and 64-bit stream nonce.
#[inline]
fn chacha_block<const DOUBLE_ROUNDS: usize>(
    key: &[u32; 8],
    counter: u64,
    stream_nonce: u64,
) -> [u32; 16] {
    let init = [
        CHACHA_CONSTANTS[0],
        CHACHA_CONSTANTS[1],
        CHACHA_CONSTANTS[2],
        CHACHA_CONSTANTS[3],
        key[0],
        key[1],
        key[2],
        key[3],
        key[4],
        key[5],
        key[6],
        key[7],
        counter as u32,
        (counter >> 32) as u32,
        stream_nonce as u32,
        (stream_nonce >> 32) as u32,
    ];
    let mut w = init;
    for _ in 0..DOUBLE_ROUNDS {
        // Column round
        quarter_round(&mut w, 0, 4, 8, 12);
        quarter_round(&mut w, 1, 5, 9, 13);
        quarter_round(&mut w, 2, 6, 10, 14);
        quarter_round(&mut w, 3, 7, 11, 15);
        // Diagonal round
        quarter_round(&mut w, 0, 5, 10, 15);
        quarter_round(&mut w, 1, 6, 11, 12);
        quarter_round(&mut w, 2, 7, 8, 13);
        quarter_round(&mut w, 3, 4, 9, 14);
    }
    for i in 0..16 {
        w[i] = w[i].wrapping_add(init[i]);
    }
    w
}

/// Deterministic, bit-frozen, stream-splittable PRNG backed by pure-Rust RFC 8439 ChaCha8.
#[derive(Debug, Clone)]
pub struct SoRng {
    seed: u64,
    key: [u32; 8],
    counter: u64,
    stream_nonce: u64,
    buf: [u32; 16],
    pos: usize,
    spare_normal: Option<f64>,
}

impl SoRng {
    #[inline]
    fn from_parts(seed: u64, key: [u32; 8], stream_nonce: u64) -> Self {
        Self {
            seed,
            key,
            counter: 0,
            stream_nonce,
            buf: [0_u32; 16],
            pos: 16,
            spare_normal: None,
        }
    }

    /// Construct a deterministic generator from an explicit 64-bit seed (`stream_nonce = 0`).
    #[must_use]
    pub fn seed(seed: u64) -> Self {
        Self::from_parts(seed, expand_seed_u32x8(seed), 0)
    }

    /// Construct a counter-keyed, domain-separated replicate stream for parallel resampling.
    ///
    /// Derives a dedicated 256-bit ChaCha8 key from `(base_seed, domain_tag)`, an
    /// independent 64-bit stream nonce from `(domain_tag, replicate_idx)`, and a unique
    /// per-replicate `seed_value()` (`mix_stream_seed(key_seed, stream_nonce)`) so nested
    /// [`SoRng::split_stream`] / [`SoRng::split_streams`] calls inside replicate `b` are
    /// independent across both `replicate_idx` and `domain_tag`. Every replicate draw
    /// sequence is a pure function of `(base_seed, domain_tag, replicate_idx)` and is
    /// invariant to thread count and work-stealing schedule.
    #[must_use]
    pub fn replicate_stream(base_seed: u64, domain_tag: u64, replicate_idx: u64) -> Self {
        let key_seed = mix_stream_seed(base_seed, domain_tag);
        let stream_nonce = mix_plan_stream_nonce(domain_tag, replicate_idx);
        let replicate_seed = mix_stream_seed(key_seed, stream_nonce);
        Self::from_parts(replicate_seed, expand_seed_u32x8(key_seed), stream_nonce)
    }

    /// Return the 64-bit seed associated with this stream.
    #[inline]
    #[must_use]
    pub fn seed_value(&self) -> u64 {
        self.seed
    }

    /// Derive an independent child stream for `stream_id` via SplitMix64 mixing.
    ///
    /// Stream derivation is a pure function of `(self.seed_value(), stream_id)`:
    /// it does not mutate `self` and does not depend on prior draws or worker
    /// execution order.
    #[must_use]
    pub fn split_stream(&self, stream_id: u64) -> Self {
        Self::seed(mix_stream_seed(self.seed, stream_id))
    }

    /// Derive `count` independent child streams indexed `0..count`.
    ///
    /// Stream `k` matches `self.split_stream(k as u64)` bit-for-bit.
    #[must_use]
    pub fn split_streams(&self, count: usize) -> Vec<Self> {
        (0..count)
            .map(|idx| self.split_stream(idx as u64))
            .collect()
    }

    #[inline]
    fn refill(&mut self) {
        self.buf = chacha_block::<4>(&self.key, self.counter, self.stream_nonce);
        self.counter = self.counter.wrapping_add(1);
        self.pos = 0;
    }

    /// Generate the next uniformly distributed 32-bit unsigned integer.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.pos >= 16 {
            self.refill();
        }
        let val = self.buf[self.pos];
        self.pos += 1;
        val
    }

    /// Generate the next uniformly distributed 64-bit unsigned integer by combining
    /// two consecutive little-endian `u32` words (`lo | (hi << 32)`).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let lo = u64::from(self.next_u32());
        let hi = u64::from(self.next_u32());
        lo | (hi << 32)
    }

    /// Fill `dst` with deterministic little-endian bytes from the ChaCha8 word stream.
    ///
    /// Full 4-byte chunks consume one `u32` word each; a non-empty trailing remainder of
    /// `1..=3` bytes consumes one final `u32` word and copies its lowest `rem` bytes.
    pub fn fill_bytes(&mut self, dst: &mut [u8]) {
        let (chunks, rem) = dst.as_chunks_mut::<4>();
        for chunk in chunks {
            *chunk = self.next_u32().to_le_bytes();
        }
        if !rem.is_empty() {
            let tail = self.next_u32().to_le_bytes();
            rem.copy_from_slice(&tail[..rem.len()]);
        }
    }

    /// Generate a uniform `f64` in `[0.0, 1.0)` with full 53-bit dyadic precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * INV_2_POW_53
    }

    /// Generate a strictly open-interval uniform `f64` in `(0.0, 1.0)` on the symmetric
    /// 52-bit midpoint grid `{(2k + 1) * 2^-53 : k in 0..2^52}`.
    ///
    /// Consumes deterministically one `u64` draw (zero rejection loops), guarantees
    /// `2^-53 <= u <= 1 - 2^-53` (so `0.0` and `1.0` are mathematically impossible and
    /// `1.0 - u >= 2^-53 > 0.0`), and preserves exact reflection symmetry `1 - U =^d U`.
    #[inline]
    pub fn next_f64_open01(&mut self) -> f64 {
        (((self.next_u64() >> 12) as f64) + 0.5) * INV_2_POW_52
    }

    /// Sample a uniform integer in `0..upper` with zero modulo bias using 64-bit
    /// Lemire (2019) multiply-high rejection sampling.
    ///
    /// When `upper == 1`, returns `Ok(0)` without consuming any RNG words.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `upper == 0`.
    pub fn gen_range_u64(&mut self, upper: u64) -> SoResult<u64> {
        if upper == 0 {
            return Err(SoError::InvalidInput(
                "gen_range_u64 requires upper >= 1, got 0".to_owned(),
            ));
        }
        if upper == 1 {
            return Ok(0);
        }
        let s = u128::from(upper);
        let mut x = u128::from(self.next_u64());
        let mut m = x * s;
        let mut lo = m as u64;
        if lo < upper {
            let threshold = upper.wrapping_neg() % upper;
            while lo < threshold {
                x = u128::from(self.next_u64());
                m = x * s;
                lo = m as u64;
            }
        }
        Ok((m >> 64) as u64)
    }

    /// Sample a uniform `usize` in `0..upper` routed through [`SoRng::gen_range_u64`]
    /// so index streams are bit-identical across 32-bit (`wasm32`) and 64-bit targets.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `upper == 0`.
    #[inline]
    pub fn gen_range_usize(&mut self, upper: usize) -> SoResult<usize> {
        let upper_u64 = u64::try_from(upper)
            .map_err(|_| SoError::InvalidInput(format!("upper bound {upper} exceeds u64::MAX")))?;
        let val = self.gen_range_u64(upper_u64)?;
        usize::try_from(val)
            .map_err(|_| SoError::InvalidInput(format!("sampled index {val} exceeds usize::MAX")))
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
    /// trigonometric calls or lookup tables.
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

    /// Generate a strictly positive standard exponential variate `Exp(1)` via
    /// `-self.next_f64_open01().ln()`.
    #[inline]
    pub fn standard_exponential(&mut self) -> f64 {
        -self.next_f64_open01().ln()
    }

    /// Shuffle a mutable slice uniformly in place via backward Fisher–Yates over
    /// 64-bit Lemire range sampling (identical across 32-bit and 64-bit targets).
    ///
    /// Slices of length `0` or `1` consume zero RNG words.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            if let Ok(j) = self.gen_range_usize(i + 1) {
                slice.swap(i, j);
            }
        }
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
            out.push(self.gen_range_usize(n)?);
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
            let j = i + self.gen_range_usize(n - i)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Self-contained FIPS 180-4 SHA-256 helper for pinning the 4 KiB stream digest
    /// without introducing any external hash crate dependency in `so-core`.
    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a_2f98,
            0x7137_4491,
            0xb5c0_fbcf,
            0xe9b5_dba5,
            0x3956_c25b,
            0x59f1_11f1,
            0x923f_82a4,
            0xab1c_5ed5,
            0xd807_aa98,
            0x1283_5b01,
            0x2431_85be,
            0x550c_7dc3,
            0x72be_5d74,
            0x80de_b1fe,
            0x9bdc_06a7,
            0xc19b_f174,
            0xe49b_69c1,
            0xefbe_4786,
            0x0fc1_9dc6,
            0x240c_a1cc,
            0x2de9_2c6f,
            0x4a74_84aa,
            0x5cb0_a9dc,
            0x76f9_88da,
            0x983e_5152,
            0xa831_c66d,
            0xb003_27c8,
            0xbf59_7fc7,
            0xc6e0_0bf3,
            0xd5a7_9147,
            0x06ca_6351,
            0x1429_2967,
            0x27b7_0a85,
            0x2e1b_2138,
            0x4d2c_6dfc,
            0x5338_0d13,
            0x650a_7354,
            0x766a_0abb,
            0x81c2_c92e,
            0x9272_2c85,
            0xa2bf_e8a1,
            0xa81a_664b,
            0xc24b_8b70,
            0xc76c_51a3,
            0xd192_e819,
            0xd699_0624,
            0xf40e_3585,
            0x106a_a070,
            0x19a4_c116,
            0x1e37_6c08,
            0x2748_774c,
            0x34b0_bcb5,
            0x391c_0cb3,
            0x4ed8_aa4a,
            0x5b9c_ca4f,
            0x682e_6ff3,
            0x748f_82ee,
            0x78a5_636f,
            0x84c8_7814,
            0x8cc7_0208,
            0x90be_fffa,
            0xa450_6ceb,
            0xbef9_a3f7,
            0xc671_78f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09_e667,
            0xbb67_ae85,
            0x3c6e_f372,
            0xa54f_f53a,
            0x510e_527f,
            0x9b05_688c,
            0x1f83_d9ab,
            0x5be0_cd19,
        ];

        let bit_len = (data.len() as u64) * 8;
        let mut msg = data.to_vec();
        msg.push(0x80);
        while (msg.len() % 64) != 56 {
            msg.push(0x00);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());

        let (blocks, _) = msg.as_chunks::<64>();
        for chunk in blocks {
            let mut w = [0_u32; 64];
            let (words, _) = chunk.as_chunks::<4>();
            for (slot, word_bytes) in w.iter_mut().zip(words.iter()) {
                *slot = u32::from_be_bytes(*word_bytes);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let temp1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let temp2 = s0.wrapping_add(maj);

                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(temp1);
                d = c;
                c = b;
                b = a;
                a = temp1.wrapping_add(temp2);
            }
            let delta = [a, b, c, d, e, f, g, hh];
            for i in 0..8 {
                h[i] = h[i].wrapping_add(delta[i]);
            }
        }

        let mut out = String::with_capacity(64);
        for word in h {
            use std::fmt::Write;
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }

    #[test]
    fn rfc8439_quarter_round_and_chacha20_block_vectors() {
        // RFC 8439 §2.1.1 quarter-round test vector
        let (mut a, mut b, mut c, mut d) = (0x1111_1111, 0x0102_0304, 0x9b8d_6f43, 0x0123_4567);
        quarter_round_words(&mut a, &mut b, &mut c, &mut d);
        assert_eq!(
            [a, b, c, d],
            [0xea2a_92f4, 0xcb1c_f8ce, 0x4581_472e, 0x5881_c4bb]
        );

        // RFC 8439 §2.3.2 ChaCha20 block test vector mapped onto our 64-bit counter + 64-bit nonce layout
        let mut rfc_key = [0_u32; 8];
        for (i, slot) in rfc_key.iter_mut().enumerate() {
            let base = (4 * i) as u8;
            *slot = u32::from_le_bytes([base, base + 1, base + 2, base + 3]);
        }
        let blk20 = chacha_block::<10>(&rfc_key, 1 | (0x0900_0000_u64 << 32), 0x4a00_0000_u64);
        assert_eq!(
            &blk20[..4],
            &[0xe4e7_f110, 0x1559_3bd1, 0x1fdd_0f50, 0xc471_20a3]
        );
        assert_eq!(
            &blk20[12..],
            &[0xd19c_12b5, 0xb94e_16de, 0xe883_d0cb, 0x4e3c_50a2]
        );
    }

    #[test]
    fn pinned_seed42_bit_frozen_vectors_and_sha256() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let mut rng_u32 = SoRng::seed(42);
        let u32s: Vec<u32> = (0..8).map(|_| rng_u32.next_u32()).collect();
        assert_eq!(
            u32s,
            vec![
                0x87c9_1afc,
                0x3115_9ef9,
                0xb416_9001,
                0x1755_9844,
                0x9ad9_a69f,
                0xf7d0_afbf,
                0xfd37_495a,
                0xb920_7ad5,
            ]
        );

        let mut rng = SoRng::seed(42);
        let u64s: Vec<u64> = (0..4).map(|_| rng.next_u64()).collect();
        assert_eq!(
            u64s,
            vec![
                0x3115_9ef9_87c9_1afc,
                0x1755_9844_b416_9001,
                0xf7d0_afbf_9ad9_a69f,
                0xb920_7ad5_fd37_495a,
            ]
        );

        let f64s: Vec<f64> = (0..4).map(|_| rng.next_f64()).collect();
        assert_eq!(f64s[0].to_bits(), 0x3f9c_b6c3_6d84_ca60);
        assert_eq!(f64s[1].to_bits(), 0x3fd0_146f_0efb_2898);

        let opens: Vec<f64> = (0..4).map(|_| rng.next_f64_open01()).collect();
        assert_eq!(opens[0].to_bits(), 0x3fee_d0ea_a24d_728f);
        assert_eq!(opens[1].to_bits(), 0x3fc3_3837_244a_9fcc);

        let mut bytes_4096 = vec![0_u8; 4096];
        SoRng::seed(42).fill_bytes(&mut bytes_4096);
        assert_eq!(
            sha256_hex(&bytes_4096),
            "43794b785b5b5b6f8f27315d7dcbe5119305f3213b074a884ce0a289407e7de0"
        );

        let mut rng_range = SoRng::seed(42);
        let ranges: Vec<u64> = (0..8)
            .map(|_| rng_range.gen_range_u64(100).expect("valid upper"))
            .collect();
        assert_eq!(ranges, vec![19, 9, 96, 72, 2, 25, 74, 68]);

        let mut rng_shuf = SoRng::seed(42);
        let mut perm: Vec<usize> = (0..16).collect();
        rng_shuf.shuffle(&mut perm);
        assert_eq!(
            perm,
            vec![11, 5, 10, 4, 15, 8, 14, 12, 6, 7, 2, 0, 9, 13, 1, 3]
        );

        let mut rng_norm = SoRng::seed(42);
        let z0 = rng_norm.standard_normal();
        let z1 = rng_norm.standard_normal();
        assert!((z0 - 1.099_434_797_613_685_f64).abs() <= 1e-15);
        assert!((z1 - 0.828_165_794_779_826_9_f64).abs() <= 1e-15);

        let mut rng_exp = SoRng::seed(42);
        let e0 = rng_exp.standard_exponential();
        let e1 = rng_exp.standard_exponential();
        assert!((e0 - 1.651_635_017_597_681_3_f64).abs() <= 1e-15);
        assert!((e1 - 2.395_250_720_014_135_f64).abs() <= 1e-15);
    }

    #[test]
    fn domain_separation_and_stream_boundary_invariants() {
        let base = SoRng::seed(42);
        let split_draws: Vec<u64> = (0..4).map(|k| base.split_stream(k).next_u64()).collect();
        assert_eq!(
            split_draws,
            vec![
                0x32b1_7fea_be18_b49b,
                0x4c9c_a16e_c0f6_f65f,
                0x9ffe_d6c9_eab6_230c,
                0xf788_f5cd_89e5_31ad,
            ]
        );

        let rep_draws: Vec<u64> = (0..4)
            .map(|b| SoRng::replicate_stream(42, 0x534F_504C_414E_0001, b).next_u64())
            .collect();
        assert_eq!(
            rep_draws,
            vec![
                0x4df4_81ed_7460_9d52,
                0x08ad_8fa5_2d7e_fe75,
                0x533e_53de_bf94_cea8,
                0xc79f_8e79_75db_7085,
            ]
        );

        // Replicate streams are schedule-independent and distinct across replicate_idx & domain_tag.
        let mut rep17_a = SoRng::replicate_stream(42, 0x4949_4401, 17);
        let mut rep17_b = SoRng::replicate_stream(42, 0x4949_4401, 17);
        let mut rep18 = SoRng::replicate_stream(42, 0x4949_4401, 18);
        let mut rep_tag = SoRng::replicate_stream(42, 0x434C_5502, 17);

        // Per-replicate seed_value() and nested split_stream() must NOT collide across replicates!
        assert_eq!(rep17_a.seed_value(), rep17_b.seed_value());
        assert_ne!(rep17_a.seed_value(), rep18.seed_value());
        assert_ne!(rep17_a.seed_value(), rep_tag.seed_value());
        assert_ne!(rep18.seed_value(), rep_tag.seed_value());
        assert_eq!(
            rep17_a.split_stream(0).next_u64(),
            rep17_b.split_stream(0).next_u64()
        );
        assert_ne!(
            rep17_a.split_stream(0).next_u64(),
            rep18.split_stream(0).next_u64()
        );
        assert_ne!(
            rep17_a.split_stream(0).next_u64(),
            rep_tag.split_stream(0).next_u64()
        );
        let child_17: Vec<u64> = rep17_a
            .split_streams(3)
            .into_iter()
            .map(|mut s| s.next_u64())
            .collect();
        let child_18: Vec<u64> = rep18
            .split_streams(3)
            .into_iter()
            .map(|mut s| s.next_u64())
            .collect();
        assert_ne!(child_17, child_18);

        let r17_a = rep17_a.next_u64();
        let r17_b = rep17_b.next_u64();
        let r18 = rep18.next_u64();
        let r_tag = rep_tag.next_u64();
        assert_eq!(r17_a, r17_b);
        assert_ne!(r17_a, r18);
        assert_ne!(r17_a, r_tag);
        assert_ne!(r18, r_tag);

        // Word-stream block-crossing invariant (`pos == 15` crossing block 0 -> 1).
        let mut r_seq = SoRng::seed(2026);
        let raw32: Vec<u32> = (0..20).map(|_| r_seq.next_u32()).collect();
        let mut r_mix = SoRng::seed(2026);
        for _ in 0..15 {
            let _ = r_mix.next_u32();
        }
        let cross_u64 = r_mix.next_u64();
        assert_eq!(
            cross_u64,
            u64::from(raw32[15]) | (u64::from(raw32[16]) << 32)
        );

        // Partial-word `fill_bytes` matches little-endian `next_u32` byte order.
        let mut r_b1 = SoRng::seed(99);
        let mut r_b2 = SoRng::seed(99);
        let mut empty = [];
        r_b1.fill_bytes(&mut empty);
        let mut partial = [0_u8; 7];
        r_b1.fill_bytes(&mut partial);
        let w0 = r_b2.next_u32().to_le_bytes();
        let w1 = r_b2.next_u32().to_le_bytes();
        assert_eq!(&partial[0..4], &w0);
        assert_eq!(&partial[4..7], &w1[0..3]);
        // Subsequent word cursor aligns identically after partial tail word consumption.
        assert_eq!(r_b1.next_u32(), r_b2.next_u32());
    }

    #[test]
    fn open01_bounds_and_lemire_unbiased_sampling() {
        // Exact IEEE-754 boundary check for `next_f64_open01` formula at u64 extremes.
        let u_min = (((0_u64 >> 12) as f64) + 0.5) * INV_2_POW_52;
        let u_max = (((u64::MAX >> 12) as f64) + 0.5) * INV_2_POW_52;
        assert_eq!(u_min, INV_2_POW_53);
        assert_eq!(u_max, 1.0 - INV_2_POW_53);
        assert!(u_min > 0.0 && u_max < 1.0);
        assert_eq!(1.0 - u_max, INV_2_POW_53);

        let mut rng = SoRng::seed(777);
        for _ in 0..10_000 {
            let u = rng.next_f64_open01();
            assert!(u > 0.0 && u < 1.0 && (1.0 - u) > 0.0);
            let e = rng.standard_exponential();
            assert!(e > 0.0 && e.is_finite());
        }

        // Lemire error handling and 0-draw singleton invariant.
        assert!(matches!(
            rng.gen_range_u64(0),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            rng.gen_range_usize(0),
            Err(SoError::InvalidInput(_))
        ));
        let mut r_single = SoRng::seed(555);
        let mut r_ref = SoRng::seed(555);
        assert_eq!(r_single.gen_range_u64(1).expect("singleton"), 0);
        assert_eq!(r_single.gen_range_usize(1).expect("singleton usize"), 0);
        let mut one = [42_usize];
        let mut zero: [usize; 0] = [];
        r_single.shuffle(&mut one);
        r_single.shuffle(&mut zero);
        assert_eq!(r_single.next_u64(), r_ref.next_u64());

        // Adversarial slow-path Lemire bound: s = (2^64 / 3) + 1 (~33% rejection rate).
        let adv_s = (u64::MAX / 3) + 1;
        for _ in 0..300 {
            let d = rng.gen_range_u64(adv_s).expect("valid adversarial bound");
            assert!(d < adv_s);
        }
        let max_draw = rng.gen_range_u64(u64::MAX).expect("u64::MAX bound");
        assert!(max_draw < u64::MAX);

        // Chi-square uniformity check on non-power-of-2 bucket count s = 7 over 70,000 draws.
        let mut counts = [0_usize; 7];
        for _ in 0..70_000 {
            let bucket = rng.gen_range_usize(7).expect("bucket");
            counts[bucket] += 1;
        }
        let chi2: f64 = counts
            .iter()
            .map(|&c| {
                let diff = (c as f64) - 10_000.0;
                diff * diff / 10_000.0
            })
            .sum();
        assert!(chi2 < 20.0, "unexpected Lemire bias: chi2={chi2}");
    }
}
