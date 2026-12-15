//! Authoritative dense, sparse, banded, matrix-equation, and HDFE linear algebra kernel
//! for StatOxide.
//!
//! `so-linalg` is the sole workspace crate permitted to depend directly on `faer`.
//! Core vocabulary types (`Mat`, `MatRef`, `MatMut`, `Col`, `ColRef`, `ColMut`,
//! `Row`, `RowRef`, `RowMut`, `Side`, `Par`, `Scale`) are re-exported at the crate
//! root so higher tiers never depend on `faer` directly.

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

pub mod decomp;
pub mod group;
pub mod hdfe;
pub mod matrix_eq;
pub mod sparse;
pub mod view;

pub use faer::{Col, ColMut, ColRef, Mat, MatMut, MatRef, Par, Row, RowMut, RowRef, Scale, Side};

pub use decomp::{CholeskySolver, ColPivQrSolver, LuSolver, SvdSolver, SymEigSolver};
pub use group::{
    MeanEstimateParts, MeanResidualsParts, accurate_mean, accurate_mean_and_residuals,
    dd_add_with_err, group_sum_rows, group_sum_rows_coded, group_sum_slice_coded_into,
    mean_estimate_parts, neumaier_sum, two_sum,
};
pub use hdfe::{HdfeDemeanOutput, HdfeResult, HdfeSpec};
pub use matrix_eq::{
    khatri_rao, kronecker, solve_discrete_lyapunov, solve_discrete_sylvester, woodbury_update,
};
pub use sparse::{SparseCsc, solve_banded_spd};
pub use view::{
    col_ref_from_slice, col_to_vec, dot, frobenius_norm, gram_xtwx, gram_xtx, l2_norm,
    mat_from_row_major, mat_ref_col_major, mat_ref_row_major, mat_to_row_major, outer_product,
    trace, validate_finite_mat,
};
