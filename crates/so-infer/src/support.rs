//! Compact root-aligned support bitset kept separate from numerical zeros.

use std::sync::Arc;

/// Immutable compact bitset over root indices `0..len`.
///
/// Cloning is $O(1)$ (shared `Arc<[u64]>`). Uses $\lceil N / 64 \rceil \times 8$ bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Support {
    len: usize,
    count: usize,
    words: Arc<[u64]>,
}

impl Support {
    /// Construct a full support with all root indices `0..len` set.
    pub(crate) fn full(len: usize) -> Self {
        let n_words = len.div_ceil(64);
        let mut words = vec![u64::MAX; n_words];
        let rem = len % 64;
        if rem != 0
            && let Some(last) = words.last_mut()
        {
            *last = (1_u64 << rem) - 1;
        }
        Self {
            len,
            count: len,
            words: Arc::from(words),
        }
    }

    /// Construct a support bitset from an iterator of root indices in `0..len`.
    pub(crate) fn from_indices(len: usize, indices: impl IntoIterator<Item = usize>) -> Self {
        let n_words = len.div_ceil(64);
        let mut words = vec![0_u64; n_words];
        let mut count = 0usize;
        for idx in indices {
            if idx < len {
                let word_idx = idx / 64;
                let mask = 1_u64 << (idx % 64);
                if let Some(word) = words.get_mut(word_idx)
                    && (*word & mask) == 0
                {
                    *word |= mask;
                    count += 1;
                }
            }
        }
        Self {
            len,
            count,
            words: Arc::from(words),
        }
    }

    /// Number of active root positions in this support.
    #[inline]
    pub(crate) fn count(&self) -> usize {
        self.count
    }

    /// Return `true` if `root_idx` is in the declared support.
    #[cfg(test)]
    #[inline]
    pub(crate) fn contains(&self, root_idx: usize) -> bool {
        if root_idx >= self.len {
            return false;
        }
        let word_idx = root_idx / 64;
        let mask = 1_u64 << (root_idx % 64);
        self.words
            .get(word_idx)
            .is_some_and(|word| (word & mask) != 0)
    }

    /// Return the bitwise union of two supports on the same root length.
    pub(crate) fn union(&self, other: &Self) -> Self {
        debug_assert_eq!(self.len, other.len);
        let mut words = Vec::with_capacity(self.words.len());
        let mut count = 0usize;
        for (&a, &b) in self.words.iter().zip(other.words.iter()) {
            let w = a | b;
            count += w.count_ones() as usize;
            words.push(w);
        }
        Self {
            len: self.len,
            count,
            words: Arc::from(words),
        }
    }

    /// Iterate over all set root indices in ascending order.
    pub(crate) fn iter_ones(&self) -> SupportOnes<'_> {
        let first_word = self.words.first().copied().unwrap_or(0);
        SupportOnes {
            words: &self.words,
            word_idx: 0,
            current: first_word,
        }
    }
}

/// Iterator yielding set bit positions of a [`Support`] in ascending root order.
pub(crate) struct SupportOnes<'a> {
    words: &'a [u64],
    word_idx: usize,
    current: u64,
}

impl Iterator for SupportOnes<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.current == 0 {
            self.word_idx += 1;
            self.current = *self.words.get(self.word_idx)?;
        }
        let tz = self.current.trailing_zeros() as usize;
        self.current &= self.current - 1;
        Some(self.word_idx * 64 + tz)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_full_indices_union_and_iteration() {
        let full = Support::full(70);
        assert_eq!(full.count(), 70);
        assert!(full.contains(0));
        assert!(full.contains(69));
        assert!(!full.contains(70));
        let ones: Vec<usize> = full.iter_ones().collect();
        assert_eq!(ones, (0..70).collect::<Vec<_>>());

        let a = Support::from_indices(8, [6, 4, 2, 0]);
        let b = Support::from_indices(8, [2, 3, 4, 5, 6, 7]);
        assert_eq!(a.count(), 4);
        assert_eq!(a.iter_ones().collect::<Vec<_>>(), vec![0, 2, 4, 6]);
        assert!(a.contains(4));
        assert!(!a.contains(5));

        let u = a.union(&b);
        assert_eq!(u.count(), 7);
        assert_eq!(u.iter_ones().collect::<Vec<_>>(), vec![0, 2, 3, 4, 5, 6, 7]);
    }
}
