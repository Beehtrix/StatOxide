//! Composable first-order joint statistical inference kernel for **StatOxide**.
//!
//! `so-infer` owns root sample identity ([`Sample`]), explicit row selections and
//! permutations ([`Rows`]), composable scalar estimates carrying root-aligned signed
//! unit contributions ([`Estimate`], [`LeafInfo`], [`Cr0Restriction`]), and pointwise
//! first-order HC0 / one-way CR0 inference and explanations ([`InferenceRequest`],
//! [`InferenceVcov`], [`Inference`], [`InferenceStatus`], [`DenominatorCheck`],
//! [`Explanation`]).
//!
//! # Contribution Convention
//!
//! Each leaf stores signed, already-scaled unit contributions $c_{ij}$ in the units
//! of the point estimate: for a regular asymptotically linear estimator on declared
//! support $S_j$ of size $m_j$ with mean-zero influence function $\hat{\phi}_j$,
//! $c_{ij} = \mathbf{1}\{i \in S_j\}\,\hat{\phi}_j(Z_i)/m_j$. Reducers never divide
//! by the root sample size $N$ a second time.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

mod estimate;
mod infer;
mod reduce;
mod sample;
mod stage;
mod support;

pub use estimate::{Cr0Restriction, Cr0RestrictionKind, Estimate, LeafInfo};
pub use infer::{
    DenominatorCheck, Explanation, Inference, InferenceRequest, InferenceStatus, InferenceVcov,
    finish_inference_from_se,
};
pub use sample::{Rows, RowsClusterCodes, Sample};
pub use stage::{GeneratedColumn, StageIdentity, UpstreamPullback};
