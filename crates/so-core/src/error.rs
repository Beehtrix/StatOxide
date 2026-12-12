//! Core error hierarchy for StatOxide.

use thiserror::Error;

/// Canonical error type shared across all StatOxide crates.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SoError {
    /// Caller supplied an invalid argument or parameter value.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Two or more arrays, matrices, or series have incompatible dimensions.
    #[error("dimension mismatch ({context}): expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Human-readable description of the operation or operand.
        context: String,
        /// Expected dimension length.
        expected: usize,
        /// Observed dimension length.
        actual: usize,
    },

    /// Input contains `NaN`, `+inf`, or `-inf` where finite values are required.
    #[error("non-finite input in `{name}` at index {index}")]
    NonFiniteInput {
        /// Operand or column name.
        name: String,
        /// Zero-based index of the first non-finite element.
        index: usize,
    },

    /// Matrix is singular or numerically rank-deficient.
    #[error("singular or rank-deficient matrix: {0}")]
    SingularMatrix(String),

    /// Iterative optimizer or solver failed to converge within its budget.
    #[error("convergence failure in {algorithm} after {iterations} iteration(s): {detail}")]
    ConvergenceFailure {
        /// Name of the numerical algorithm.
        algorithm: String,
        /// Number of iterations executed before aborting.
        iterations: usize,
        /// Diagnostic reason for non-convergence.
        detail: String,
    },

    /// Sample size is too small for the requested estimator or degrees of freedom.
    #[error("insufficient observations ({context}): need at least {required}, got {actual}")]
    InsufficientObservations {
        /// Estimator or statistic requiring observations.
        context: String,
        /// Minimum required observation count.
        required: usize,
        /// Observed count.
        actual: usize,
    },

    /// Intermediate computation became numerically unstable (overflow, underflow, cancellation).
    #[error("numerical instability: {0}")]
    NumericalInstability(String),

    /// Wilkinson-style model formula failed lexing, parsing, or term resolution.
    #[error("formula error: {0}")]
    FormulaError(String),

    /// Requested operation or configuration is unsupported.
    #[error("unsupported operation: {0}")]
    UnsupportedOperation(String),
}

/// Convenient result alias using [`SoError`].
pub type SoResult<T> = Result<T, SoError>;
