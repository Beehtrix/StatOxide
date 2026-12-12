//! High-Dimensional Fixed-Effects (HDFE) multi-way demeaning engine.
//!
//! Implements Correia (2015) iterative singleton pruning, Union–Find connected-component
//! absorbed degrees-of-freedom calculation, exact single-pass $O(n)$ 1-way demeaning,
//! and Conjugate-Gradient-accelerated symmetric alternating projections (Halperin /
//! Gaure `lfe` / Berge `fixest`) for $G \ge 2$ fixed-effect dimensions with optional
//! analytic observation weights.

use std::collections::HashMap;

use so_core::{SoError, SoResult, validate_finite_slice, validate_positive};

const DEFAULT_HDFE_TOL: f64 = 1e-10;
const DEFAULT_HDFE_MAX_ITER: usize = 10_000;

/// Disjoint-set union (Union–Find) with path halving and union by rank.
struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl DisjointSet {
    fn new(size: usize) -> Self {
        Self {
            parent: (0..size).collect(),
            rank: vec![0; size],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        match self.rank[ra].cmp(&self.rank[rb]) {
            std::cmp::Ordering::Less => self.parent[ra] = rb,
            std::cmp::Ordering::Greater => self.parent[rb] = ra,
            std::cmp::Ordering::Equal => {
                self.parent[rb] = ra;
                self.rank[ra] = self.rank[ra].saturating_add(1);
            }
        }
    }
}

fn count_bipartite_components(
    g_left: &[usize],
    k_left: usize,
    g_right: &[usize],
    k_right: usize,
) -> usize {
    let total = k_left + k_right;
    let mut dsu = DisjointSet::new(total);
    for (&u, &v) in g_left.iter().zip(g_right.iter()) {
        dsu.union(u, k_left + v);
    }
    let mut components = 0usize;
    for node in 0..total {
        if dsu.find(node) == node {
            components += 1;
        }
    }
    components
}

/// Specification for multi-way High-Dimensional Fixed-Effects (HDFE) absorption.
#[derive(Debug, Clone)]
pub struct HdfeSpec {
    /// Fixed-effect category labels per dimension (`fe_groups[g][i]` is the raw label
    /// of observation `i` in dimension `g`). Labels may be arbitrary `usize` values.
    pub fe_groups: Vec<Vec<usize>>,
    /// Optional non-negative analytic observation weights of length `n`.
    pub weights: Option<Vec<f64>>,
    /// Relative convergence tolerance on weighted group-mean residuals (default: `1e-10`).
    pub tol: f64,
    /// Maximum CG iterations per demeaned column (default: `10_000`).
    pub max_iter: usize,
    /// Whether to iteratively prune singleton observations (Correia 2015; default: `true`).
    pub drop_singletons: bool,
}

impl HdfeSpec {
    /// Create a new HDFE specification for $G \ge 1$ fixed-effect dimensions.
    ///
    /// Defaults: unweighted (`weights = None`), `tol = 1e-10`, `max_iter = 10_000`,
    /// `drop_singletons = true`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `fe_groups` is empty or has zero observations,
    /// or [`SoError::DimensionMismatch`] if fixed-effect slices have different lengths.
    pub fn new(fe_groups: &[&[usize]]) -> SoResult<Self> {
        if fe_groups.is_empty() {
            return Err(SoError::InvalidInput(
                "HdfeSpec::new requires at least one fixed-effect dimension".to_owned(),
            ));
        }
        let n = fe_groups[0].len();
        if n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "HdfeSpec::new".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        for (dim, slice) in fe_groups.iter().enumerate() {
            if slice.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: format!("HdfeSpec fixed-effect dimension {dim}"),
                    expected: n,
                    actual: slice.len(),
                });
            }
        }
        Ok(Self {
            fe_groups: fe_groups.iter().map(|s| s.to_vec()).collect(),
            weights: None,
            tol: DEFAULT_HDFE_TOL,
            max_iter: DEFAULT_HDFE_MAX_ITER,
            drop_singletons: true,
        })
    }

    /// Attach non-negative analytic observation weights of length `n`.
    ///
    /// Observations with weight `0.0` are excluded from the active sample.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `weights.len() != n`,
    /// [`SoError::NonFiniteInput`] if any weight is non-finite, or
    /// [`SoError::InvalidInput`] if any weight is negative or all weights are zero.
    pub fn with_weights(mut self, weights: &[f64]) -> SoResult<Self> {
        let n = self.fe_groups.first().map_or(0, Vec::len);
        if weights.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "HdfeSpec::with_weights".to_owned(),
                expected: n,
                actual: weights.len(),
            });
        }
        validate_finite_slice("weights", weights)?;
        let mut has_positive = false;
        for (i, &w) in weights.iter().enumerate() {
            if w < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "HDFE weight at index {i} must be non-negative, got {w}"
                )));
            }
            if w > 0.0 {
                has_positive = true;
            }
        }
        if !has_positive {
            return Err(SoError::InvalidInput(
                "HDFE weights must contain at least one strictly positive value".to_owned(),
            ));
        }
        self.weights = Some(weights.to_vec());
        Ok(self)
    }

    /// Set convergence tolerance on the relative weighted group-mean norm.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `tol <= 0` or non-finite.
    pub fn with_tol(mut self, tol: f64) -> SoResult<Self> {
        validate_positive("tol", tol)?;
        self.tol = tol;
        Ok(self)
    }

    /// Set maximum CG iterations per column.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `max_iter == 0`.
    pub fn with_max_iter(mut self, max_iter: usize) -> SoResult<Self> {
        if max_iter == 0 {
            return Err(SoError::InvalidInput(
                "HdfeSpec::with_max_iter requires max_iter >= 1".to_owned(),
            ));
        }
        self.max_iter = max_iter;
        Ok(self)
    }

    /// Enable or disable iterative singleton pruning (Correia 2015).
    #[must_use]
    pub fn with_drop_singletons(mut self, drop_singletons: bool) -> Self {
        self.drop_singletons = drop_singletons;
        self
    }

    /// Validate specification, iteratively prune singletons (if enabled), compact active
    /// group indices, and compute connected components and absorbed degrees of freedom.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], or [`SoError::InsufficientObservations`] if no
    /// active observations remain after pruning.
    pub fn prepare(&self) -> SoResult<HdfeResult> {
        if self.fe_groups.is_empty() {
            return Err(SoError::InvalidInput(
                "HdfeSpec requires at least one fixed-effect dimension".to_owned(),
            ));
        }
        validate_positive("tol", self.tol)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "HdfeSpec max_iter must be at least 1".to_owned(),
            ));
        }

        let n_obs = self.fe_groups[0].len();
        if n_obs == 0 {
            return Err(SoError::InsufficientObservations {
                context: "HdfeSpec::prepare".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        for (dim, grp) in self.fe_groups.iter().enumerate() {
            if grp.len() != n_obs {
                return Err(SoError::DimensionMismatch {
                    context: format!("HdfeSpec fixed-effect dimension {dim}"),
                    expected: n_obs,
                    actual: grp.len(),
                });
            }
        }

        let mut active_mask = vec![true; n_obs];
        if let Some(ref w) = self.weights {
            if w.len() != n_obs {
                return Err(SoError::DimensionMismatch {
                    context: "HdfeSpec weights".to_owned(),
                    expected: n_obs,
                    actual: w.len(),
                });
            }
            validate_finite_slice("weights", w)?;
            for (i, (&wi, mask)) in w.iter().zip(active_mask.iter_mut()).enumerate() {
                if wi < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "HDFE weight at index {i} must be non-negative, got {wi}"
                    )));
                }
                if wi == 0.0 {
                    *mask = false;
                }
            }
        }

        let n_fe_dims = self.fe_groups.len();

        // Compact raw group labels to dense 0..k_init indices for fast singleton pruning.
        let mut dense_full: Vec<Vec<usize>> = Vec::with_capacity(n_fe_dims);
        let mut init_counts: Vec<usize> = Vec::with_capacity(n_fe_dims);
        for grp in &self.fe_groups {
            let mut map: HashMap<usize, usize> = HashMap::new();
            let mut ids = Vec::with_capacity(n_obs);
            for &raw in grp {
                let next_id = map.len();
                let id = *map.entry(raw).or_insert(next_id);
                ids.push(id);
            }
            init_counts.push(map.len());
            dense_full.push(ids);
        }

        let initial_active = active_mask.iter().filter(|&&a| a).count();
        if initial_active == 0 {
            return Err(SoError::InsufficientObservations {
                context: "HDFE active sample".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        // Iterative singleton pruning (Correia 2015) until fixed point.
        let mut n_singletons_dropped = 0usize;
        if self.drop_singletons {
            let mut counts: Vec<Vec<usize>> =
                init_counts.iter().map(|&k| vec![0usize; k]).collect();
            loop {
                for c in &mut counts {
                    c.fill(0);
                }
                for (g, ids) in dense_full.iter().enumerate() {
                    let c_g = &mut counts[g];
                    for (&id, &is_active) in ids.iter().zip(active_mask.iter()) {
                        if is_active {
                            c_g[id] += 1;
                        }
                    }
                }

                let mut dropped_this_pass = 0usize;
                for (i, is_active) in active_mask.iter_mut().enumerate() {
                    if !*is_active {
                        continue;
                    }
                    let is_singleton = dense_full
                        .iter()
                        .zip(counts.iter())
                        .any(|(ids, c_g)| c_g[ids[i]] <= 1);
                    if is_singleton {
                        *is_active = false;
                        dropped_this_pass += 1;
                    }
                }
                n_singletons_dropped += dropped_this_pass;
                if dropped_this_pass == 0 {
                    break;
                }
            }
        }

        let active_indices: Vec<usize> = active_mask
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| a.then_some(i))
            .collect();
        let n_active = active_indices.len();
        if n_active == 0 {
            return Err(SoError::InsufficientObservations {
                context: "HDFE active sample after singleton pruning".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        let active_weights = self.weights.as_ref().map(|w| {
            active_indices
                .iter()
                .map(|&idx| w[idx])
                .collect::<Vec<f64>>()
        });

        // Re-compact active observations into contiguous 0..K_g group indices.
        let mut compact_groups: Vec<Vec<usize>> = Vec::with_capacity(n_fe_dims);
        let mut group_counts: Vec<usize> = Vec::with_capacity(n_fe_dims);
        let mut group_inv_weights: Vec<Vec<f64>> = Vec::with_capacity(n_fe_dims);

        for (g, raw_ids) in dense_full.iter().enumerate() {
            let mut remap = vec![usize::MAX; init_counts[g]];
            let mut next_id = 0usize;
            let mut compact = Vec::with_capacity(n_active);
            for &orig_i in &active_indices {
                let raw_id = raw_ids[orig_i];
                let mapped = if remap[raw_id] == usize::MAX {
                    let id = next_id;
                    remap[raw_id] = id;
                    next_id += 1;
                    id
                } else {
                    remap[raw_id]
                };
                compact.push(mapped);
            }

            let mut weight_sums = vec![0.0_f64; next_id];
            if let Some(ref aw) = active_weights {
                for (&grp_id, &wt) in compact.iter().zip(aw.iter()) {
                    weight_sums[grp_id] += wt;
                }
            } else {
                for &grp_id in &compact {
                    weight_sums[grp_id] += 1.0;
                }
            }
            let inv_w: Vec<f64> = weight_sums.into_iter().map(|s| 1.0 / s).collect();

            group_counts.push(next_id);
            compact_groups.push(compact);
            group_inv_weights.push(inv_w);
        }

        // Exact absorbed degrees of freedom:
        // - G = 1: K_0
        // - G = 2: K_0 + K_1 - C(0, 1) (exact bipartite connected-components theorem, ACK 2002)
        // - G >= 3: sum_g K_g - sum_{g=1..G} max_{0 <= h < g} C(h, g) (Correia/Berge pairwise DSU)
        let (connected_components, redundant_fe) = if n_fe_dims == 1 {
            (1usize, 0usize)
        } else {
            let c01 = count_bipartite_components(
                &compact_groups[0],
                group_counts[0],
                &compact_groups[1],
                group_counts[1],
            );
            let mut redundant = c01;
            for g in 2..n_fe_dims {
                let mut max_comp = 0usize;
                for h in 0..g {
                    let c_hg = count_bipartite_components(
                        &compact_groups[h],
                        group_counts[h],
                        &compact_groups[g],
                        group_counts[g],
                    );
                    max_comp = max_comp.max(c_hg);
                }
                redundant += max_comp;
            }
            (c01, redundant)
        };

        let total_levels: usize = group_counts.iter().sum();
        let absorbed_dof = total_levels.saturating_sub(redundant_fe);

        Ok(HdfeResult {
            n_obs,
            n_active,
            n_singletons_dropped,
            active_mask,
            n_fe_dims,
            group_counts,
            connected_components,
            redundant_fe,
            absorbed_dof,
            active_indices,
            compact_groups,
            group_inv_weights,
            active_weights,
            tol: self.tol,
            max_iter: self.max_iter,
        })
    }

    /// Convenience wrapper that prepares the HDFE structure and demeans all columns.
    ///
    /// # Errors
    ///
    /// Returns any error from [`HdfeSpec::prepare`] or [`HdfeResult::demean_columns`].
    pub fn demean_columns(&self, cols: &[&[f64]]) -> SoResult<HdfeDemeanOutput> {
        let prepared = self.prepare()?;
        prepared.demean_columns(cols)
    }
}

/// Prepared HDFE structure containing singleton pruning masks, connected-component
/// diagnostics, exact absorbed degrees of freedom, and precomputed group weight tables.
#[derive(Debug, Clone)]
pub struct HdfeResult {
    /// Original number of input observations.
    pub n_obs: usize,
    /// Number of active observations retained after zero-weight and singleton pruning.
    pub n_active: usize,
    /// Number of singleton observations iteratively pruned.
    pub n_singletons_dropped: usize,
    /// Boolean mask of length `n_obs` (`true` for retained active observations).
    pub active_mask: Vec<bool>,
    /// Number of absorbed fixed-effect dimensions $G$.
    pub n_fe_dims: usize,
    /// Number of active distinct levels $K_g$ in each fixed-effect dimension.
    pub group_counts: Vec<usize>,
    /// Connected components of the primary bipartite graph `(FE 0, FE 1)` (`1` for 1-way FE).
    pub connected_components: usize,
    /// Number of redundant fixed-effect constraints deducted from $\sum_g K_g$.
    pub redundant_fe: usize,
    /// Absorbed fixed-effect degrees of freedom ($\sum_g K_g - \text{redundant\_fe}$).
    pub absorbed_dof: usize,

    active_indices: Vec<usize>,
    compact_groups: Vec<Vec<usize>>,
    group_inv_weights: Vec<Vec<f64>>,
    active_weights: Option<Vec<f64>>,
    tol: f64,
    max_iter: usize,
}

/// Output of [`HdfeSpec::demean_columns`] / [`HdfeResult::demean_columns`].
#[derive(Debug, Clone)]
pub struct HdfeDemeanOutput {
    /// Structural HDFE metadata (active mask, singletons dropped, connected components, DOF).
    pub info: HdfeResult,
    /// Demeaned columns over the active sample: `demeaned[c]` has length `info.n_active`.
    pub demeaned: Vec<Vec<f64>>,
    /// Number of iterations executed per column.
    pub iterations: Vec<usize>,
    /// Maximum weighted group-mean orthogonality residual across all demeaned columns.
    pub max_residual: f64,
}

impl HdfeDemeanOutput {
    /// Expand demeaned column `col_idx` back to original length `info.n_obs`, inserting
    /// `0.0` at dropped singleton / zero-weight rows.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `col_idx >= self.demeaned.len()`.
    pub fn expand_column(&self, col_idx: usize) -> SoResult<Vec<f64>> {
        let Some(col) = self.demeaned.get(col_idx) else {
            return Err(SoError::InvalidInput(format!(
                "HdfeDemeanOutput::expand_column: column index {col_idx} out of range (len={})",
                self.demeaned.len()
            )));
        };
        let mut out = vec![0.0_f64; self.info.n_obs];
        for (&orig_idx, &val) in self.info.active_indices.iter().zip(col.iter()) {
            out[orig_idx] = val;
        }
        Ok(out)
    }
}

struct CgScratch {
    group_sums: Vec<f64>,
    r: Vec<f64>,
    p: Vec<f64>,
    q: Vec<f64>,
    tmp: Vec<f64>,
}

impl CgScratch {
    fn new(n_active: usize, max_groups: usize) -> Self {
        Self {
            group_sums: vec![0.0_f64; max_groups],
            r: vec![0.0_f64; n_active],
            p: vec![0.0_f64; n_active],
            q: vec![0.0_f64; n_active],
            tmp: vec![0.0_f64; n_active],
        }
    }
}

impl HdfeResult {
    fn weighted_dot(&self, a: &[f64], b: &[f64]) -> f64 {
        if let Some(ref w) = self.active_weights {
            let mut sum = 0.0_f64;
            for ((&ai, &bi), &wi) in a.iter().zip(b.iter()).zip(w.iter()) {
                sum += wi * ai * bi;
            }
            sum
        } else {
            crate::view::dot_unchecked(a, b)
        }
    }

    fn demean_dim_in_place(&self, dim: usize, v: &mut [f64], group_sums: &mut [f64]) {
        let k_g = self.group_counts[dim];
        let sums = &mut group_sums[..k_g];
        sums.fill(0.0);
        let groups = &self.compact_groups[dim];
        let inv_w = &self.group_inv_weights[dim];

        if let Some(ref w) = self.active_weights {
            for ((&grp_id, &val), &wt) in groups.iter().zip(v.iter()).zip(w.iter()) {
                sums[grp_id] += wt * val;
            }
        } else {
            for (&grp_id, &val) in groups.iter().zip(v.iter()) {
                sums[grp_id] += val;
            }
        }

        for (s, &iw) in sums.iter_mut().zip(inv_w.iter()) {
            *s *= iw;
        }

        for (&grp_id, val) in groups.iter().zip(v.iter_mut()) {
            *val -= sums[grp_id];
        }
    }

    /// Apply the $W$-self-adjoint symmetric alternating demeaning operator
    /// $T = M_0 M_1 \cdots M_{G-1} \cdots M_1 M_0$ in place.
    fn apply_sym_demeaning(&self, v: &mut [f64], group_sums: &mut [f64]) {
        for g in 0..self.n_fe_dims {
            self.demean_dim_in_place(g, v, group_sums);
        }
        for g in (0..(self.n_fe_dims - 1)).rev() {
            self.demean_dim_in_place(g, v, group_sums);
        }
    }

    /// Compute $\max_{g \in 0..G} \|P_g e\|_W$, the exact weighted group-mean orthogonality error.
    fn max_group_mean_norm(&self, e: &[f64], group_sums: &mut [f64]) -> f64 {
        let mut max_err_sq = 0.0_f64;
        for dim in 0..self.n_fe_dims {
            let k_g = self.group_counts[dim];
            let sums = &mut group_sums[..k_g];
            sums.fill(0.0);
            let groups = &self.compact_groups[dim];
            let inv_w = &self.group_inv_weights[dim];

            if let Some(ref w) = self.active_weights {
                for ((&grp_id, &val), &wt) in groups.iter().zip(e.iter()).zip(w.iter()) {
                    sums[grp_id] += wt * val;
                }
            } else {
                for (&grp_id, &val) in groups.iter().zip(e.iter()) {
                    sums[grp_id] += val;
                }
            }

            let mut norm_sq = 0.0_f64;
            for (&s, &iw) in sums.iter().zip(inv_w.iter()) {
                norm_sq += s * s * iw;
            }
            max_err_sq = max_err_sq.max(norm_sq);
        }
        max_err_sq.sqrt()
    }

    fn compute_operator_residual(&self, e: &[f64], scratch: &mut CgScratch) -> f64 {
        scratch.tmp.copy_from_slice(e);
        self.apply_sym_demeaning(&mut scratch.tmp, &mut scratch.group_sums);
        for ((ri, &ei), &ti) in scratch.r.iter_mut().zip(e.iter()).zip(scratch.tmp.iter()) {
            *ri = ei - ti;
        }
        self.weighted_dot(&scratch.r, &scratch.r)
    }

    fn demean_single_active(
        &self,
        y_active: &[f64],
        scratch: &mut CgScratch,
    ) -> SoResult<(Vec<f64>, usize, f64)> {
        let y_norm_w = self.weighted_dot(y_active, y_active).sqrt();
        if y_norm_w == 0.0 {
            return Ok((vec![0.0_f64; self.n_active], 0, 0.0));
        }

        // Exact single-pass O(n) 1-way FE demeaning.
        if self.n_fe_dims == 1 {
            let mut e = y_active.to_vec();
            self.demean_dim_in_place(0, &mut e, &mut scratch.group_sums);
            let err = self.max_group_mean_norm(&e, &mut scratch.group_sums);
            return Ok((e, 1, err));
        }

        let target = self.tol * y_norm_w.max(1.0);
        let mut e = y_active.to_vec();
        self.demean_dim_in_place(0, &mut e, &mut scratch.group_sums);

        let mut last_err = self.max_group_mean_norm(&e, &mut scratch.group_sums);
        if last_err <= target {
            return Ok((e, 1, last_err));
        }

        let mut rho = self.compute_operator_residual(&e, scratch);
        scratch.p.copy_from_slice(&scratch.r);

        for iter in 1..=self.max_iter {
            scratch.tmp.copy_from_slice(&scratch.p);
            self.apply_sym_demeaning(&mut scratch.tmp, &mut scratch.group_sums);
            for ((qi, &pi), &ti) in scratch
                .q
                .iter_mut()
                .zip(scratch.p.iter())
                .zip(scratch.tmp.iter())
            {
                *qi = pi - ti;
            }

            let p_q = self.weighted_dot(&scratch.p, &scratch.q);
            let p_norm_sq = self.weighted_dot(&scratch.p, &scratch.p);
            if !p_q.is_finite() || !p_norm_sq.is_finite() {
                return Err(SoError::NumericalInstability(
                    "HDFE CG encountered non-finite inner product".to_owned(),
                ));
            }

            if p_q <= 1e-30 * p_norm_sq.max(1e-30) {
                last_err = self.max_group_mean_norm(&e, &mut scratch.group_sums);
                if last_err <= target {
                    return Ok((e, iter, last_err));
                }
                // One symmetric projection step guarantees strict descent before CG restart.
                self.apply_sym_demeaning(&mut e, &mut scratch.group_sums);
                last_err = self.max_group_mean_norm(&e, &mut scratch.group_sums);
                if last_err <= target {
                    return Ok((e, iter, last_err));
                }
                rho = self.compute_operator_residual(&e, scratch);
                scratch.p.copy_from_slice(&scratch.r);
                continue;
            }

            let alpha = rho / p_q;
            for (ei, &pi) in e.iter_mut().zip(scratch.p.iter()) {
                *ei -= alpha * pi;
            }
            for (ri, &qi) in scratch.r.iter_mut().zip(scratch.q.iter()) {
                *ri -= alpha * qi;
            }

            let rho_new = self.weighted_dot(&scratch.r, &scratch.r);
            if !rho_new.is_finite() {
                return Err(SoError::NumericalInstability(
                    "HDFE CG encountered non-finite residual norm".to_owned(),
                ));
            }

            let check_true_err =
                rho_new.sqrt() <= 0.1 * target || iter.is_multiple_of(25) || iter == self.max_iter;
            if check_true_err {
                last_err = self.max_group_mean_norm(&e, &mut scratch.group_sums);
                if last_err <= target {
                    return Ok((e, iter, last_err));
                }
                if rho_new.sqrt() <= 0.1 * target {
                    // Refresh CG residual recurrence from true operator residual.
                    rho = self.compute_operator_residual(&e, scratch);
                    scratch.p.copy_from_slice(&scratch.r);
                    continue;
                }
            }

            let beta = rho_new / rho;
            for (pi, &ri) in scratch.p.iter_mut().zip(scratch.r.iter()) {
                *pi = ri + beta * *pi;
            }
            rho = rho_new;
        }

        Err(SoError::ConvergenceFailure {
            algorithm: "HDFE CG-accelerated alternating projections".to_owned(),
            iterations: self.max_iter,
            detail: format!(
                "weighted group-mean residual {last_err:.3e} exceeded target {target:.3e}"
            ),
        })
    }

    /// Demean all supplied columns (each of length `self.n_obs`) against the prepared
    /// fixed effects.
    ///
    /// Returns demeaned columns over the retained active sample (`n_active` rows per column)
    /// together with iteration counts and the worst orthogonality residual.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if any column length differs from `self.n_obs`,
    /// [`SoError::NonFiniteInput`] if any active observation is non-finite, or
    /// [`SoError::ConvergenceFailure`] if CG fails to converge within `max_iter`.
    pub fn demean_columns(&self, cols: &[&[f64]]) -> SoResult<HdfeDemeanOutput> {
        for (c_idx, col) in cols.iter().enumerate() {
            if col.len() != self.n_obs {
                return Err(SoError::DimensionMismatch {
                    context: format!("HdfeResult::demean_columns column {c_idx}"),
                    expected: self.n_obs,
                    actual: col.len(),
                });
            }
        }

        let max_groups = self.group_counts.iter().copied().max().unwrap_or(0);
        let mut scratch = CgScratch::new(self.n_active, max_groups);
        let mut demeaned = Vec::with_capacity(cols.len());
        let mut iterations = Vec::with_capacity(cols.len());
        let mut max_residual = 0.0_f64;
        let mut y_active = Vec::with_capacity(self.n_active);

        for (c_idx, col) in cols.iter().enumerate() {
            y_active.clear();
            for &orig_idx in &self.active_indices {
                let v = col[orig_idx];
                if !v.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: format!("col[{c_idx}]"),
                        index: orig_idx,
                    });
                }
                y_active.push(v);
            }

            let (res_col, iters, err) = self.demean_single_active(&y_active, &mut scratch)?;
            demeaned.push(res_col);
            iterations.push(iters);
            max_residual = max_residual.max(err);
        }

        Ok(HdfeDemeanOutput {
            info: self.clone(),
            demeaned,
            iterations,
            max_residual,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decomp::ColPivQrSolver;
    use faer::{Col, Mat};

    /// Compute exact weighted projection residual y - D (D^T W D)^+ D^T W y via ColPivQr.
    fn exact_dummy_projection_residual(
        fe_groups: &[&[usize]],
        y: &[f64],
        weights: Option<&[f64]>,
    ) -> (Vec<f64>, usize) {
        let n = y.len();
        let mut cols: Vec<Vec<f64>> = Vec::new();
        for grp in fe_groups {
            let mut levels: Vec<usize> = grp.to_vec();
            levels.sort_unstable();
            levels.dedup();
            for lvl in levels {
                cols.push(
                    grp.iter()
                        .map(|&g| if g == lvl { 1.0 } else { 0.0 })
                        .collect(),
                );
            }
        }
        let p = cols.len();
        let d_mat = Mat::from_fn(n, p, |i, j| cols[j][i]);
        let sqrt_w: Vec<f64> = match weights {
            Some(w) => w.iter().map(|&wi| wi.sqrt()).collect(),
            None => vec![1.0; n],
        };
        let d_weighted = Mat::from_fn(n, p, |i, j| sqrt_w[i] * d_mat[(i, j)]);
        let y_weighted = Col::from_fn(n, |i| sqrt_w[i] * y[i]);

        let qr = ColPivQrSolver::factor(d_weighted.as_ref(), Some(1e-12)).unwrap();
        let gamma = qr.solve_ls(y_weighted.as_ref()).unwrap();
        let fitted = &d_mat * gamma.as_ref().as_mat();
        let resid: Vec<f64> = (0..n).map(|i| y[i] - fitted[(i, 0)]).collect();
        (resid, qr.rank())
    }

    #[test]
    fn hdfe_one_way_weighted_matches_exact_dummy_projection() {
        let g0 = [10, 10, 10, 20, 20, 30, 30, 30];
        let y = [1.5, 2.3, -0.4, 5.1, 4.9, -2.0, 0.7, 1.2];
        let w = [1.0, 2.5, 0.5, 3.0, 1.0, 0.8, 1.2, 2.0];

        let spec = HdfeSpec::new(&[&g0])
            .unwrap()
            .with_weights(&w)
            .unwrap()
            .with_tol(1e-12)
            .unwrap();
        let out = spec.demean_columns(&[&y]).unwrap();

        let (expected, exact_rank) = exact_dummy_projection_residual(&[&g0], &y, Some(&w));
        assert_eq!(out.info.absorbed_dof, exact_rank);
        assert_eq!(out.info.n_singletons_dropped, 0);
        assert_eq!(out.iterations[0], 1);
        for (i, (&got, &exp)) in out.demeaned[0].iter().zip(expected.iter()).enumerate() {
            assert!((got - exp).abs() < 1e-12, "1-way mismatch at {i}");
        }
    }

    #[test]
    fn hdfe_two_way_disconnected_and_weighted_matches_exact_dummy_ols() {
        // Two disconnected mobility groups:
        // Block A: firms {0, 1} x workers {0, 1, 2}
        // Block B: firms {2, 3} x workers {3, 4}
        let firms = [0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 2, 3];
        let workers = [0, 1, 2, 0, 1, 2, 3, 4, 3, 4, 3, 4];
        let y = [2.1, -1.3, 0.7, 3.4, 1.2, -0.5, 5.0, 2.2, 4.1, 1.8, 5.5, 2.9];
        let x = [
            0.5, 1.5, -0.2, 2.0, -1.0, 0.8, 1.1, -0.7, 0.3, 2.4, -0.4, 1.7,
        ];
        let w = [1.2, 0.8, 1.5, 2.0, 0.5, 1.0, 1.7, 0.9, 1.3, 2.1, 0.6, 1.4];

        let spec = HdfeSpec::new(&[&firms, &workers])
            .unwrap()
            .with_weights(&w)
            .unwrap()
            .with_tol(1e-12)
            .unwrap();
        let out = spec.demean_columns(&[&y, &x]).unwrap();

        let (exp_y, exact_rank) =
            exact_dummy_projection_residual(&[&firms, &workers], &y, Some(&w));
        let (exp_x, _) = exact_dummy_projection_residual(&[&firms, &workers], &x, Some(&w));

        assert_eq!(out.info.connected_components, 2);
        assert_eq!(out.info.group_counts, vec![4, 5]);
        assert_eq!(out.info.absorbed_dof, 4 + 5 - 2);
        assert_eq!(out.info.absorbed_dof, exact_rank);
        assert!(out.iterations[0] <= 20);

        for (i, (&got, &exp)) in out.demeaned[0].iter().zip(exp_y.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-11,
                "2-way y mismatch at {i}: {got} vs {exp}"
            );
        }
        for (i, (&got, &exp)) in out.demeaned[1].iter().zip(exp_x.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-11,
                "2-way x mismatch at {i}: {got} vs {exp}"
            );
        }
    }

    #[test]
    fn hdfe_three_way_weighted_matches_exact_dummy_projection() {
        // 3-way unbalanced panel: firm (3) x worker (4) x year (3)
        let f = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 1, 2, 0, 1, 2];
        let g = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 2, 3, 0];
        let t = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 1, 2, 0];
        let y: Vec<f64> = (0..f.len())
            .map(|i| ((i as f64) * 1.37).sin() * 3.0 + (f[i] as f64) - 0.5 * (t[i] as f64))
            .collect();
        let w: Vec<f64> = (0..f.len())
            .map(|i| 0.5 + ((i * 5) % 7) as f64 * 0.3)
            .collect();

        let spec = HdfeSpec::new(&[&f, &g, &t])
            .unwrap()
            .with_weights(&w)
            .unwrap()
            .with_tol(1e-12)
            .unwrap();
        let out = spec.demean_columns(&[&y]).unwrap();

        let (expected, exact_rank) = exact_dummy_projection_residual(&[&f, &g, &t], &y, Some(&w));
        assert_eq!(out.info.absorbed_dof, exact_rank);
        for (i, (&got, &exp)) in out.demeaned[0].iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-11,
                "3-way mismatch at {i}: got {got}, expected {exp}"
            );
        }
    }

    #[test]
    fn hdfe_cascading_singleton_pruning_correia_2015() {
        // Obs 0..3: core 2x2 block (firms 0,1 x workers 0,1)
        // Obs 4: firm 2, worker 2 -> firm 2 has size 2 (obs 4, 5), worker 2 has size 1 -> DROPPED in pass 1!
        // Obs 5: firm 2, worker 0 -> after obs 4 drops, firm 2 now has size 1 -> DROPPED in pass 2 (cascade)!
        let firms = [0, 0, 1, 1, 2, 2];
        let workers = [0, 1, 0, 1, 2, 0];
        let y = [1.0, 2.0, 3.0, 5.0, 100.0, -50.0];

        let spec = HdfeSpec::new(&[&firms, &workers])
            .unwrap()
            .with_drop_singletons(true)
            .with_tol(1e-12)
            .unwrap();
        let out = spec.demean_columns(&[&y]).unwrap();

        assert_eq!(out.info.n_obs, 6);
        assert_eq!(out.info.n_active, 4);
        assert_eq!(out.info.n_singletons_dropped, 2);
        assert_eq!(
            out.info.active_mask,
            vec![true, true, true, true, false, false]
        );
        assert_eq!(out.info.group_counts, vec![2, 2]);
        assert_eq!(out.info.connected_components, 1);
        assert_eq!(out.info.absorbed_dof, 3);

        // On core 2x2 [1, 2; 3, 5], exact double-demeaned residual is [+0.25, -0.25, -0.25, +0.25]
        let expected_core = [0.25, -0.25, -0.25, 0.25];
        for (&got, &exp) in out.demeaned[0].iter().zip(expected_core.iter()) {
            assert!((got - exp).abs() < 1e-12);
        }

        // Expanded column restores full length with 0.0 for dropped rows.
        let expanded = out.expand_column(0).unwrap();
        assert_eq!(expanded.len(), 6);
        assert_eq!(expanded[4], 0.0);
        assert_eq!(expanded[5], 0.0);
    }
}
