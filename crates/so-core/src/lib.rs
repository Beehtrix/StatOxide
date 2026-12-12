//! Kernel error types, missing-data policies, and numerical validation primitives for StatOxide.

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

pub mod error;
pub mod policy;

pub use error::{SoError, SoResult};
pub use policy::{
    MissingPolicy, validate_finite_slice, validate_non_empty, validate_positive,
    validate_probability,
};

/// StatOxide workspace version string (SemVer, sourced from `Cargo.toml`).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_populated() {
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn error_variants_format_cleanly() {
        let cases = [
            (
                SoError::InvalidInput("bad parameter".to_owned()),
                "invalid input: bad parameter",
            ),
            (
                SoError::DimensionMismatch {
                    context: "design matrix".to_owned(),
                    expected: 10,
                    actual: 8,
                },
                "dimension mismatch (design matrix): expected 10, got 8",
            ),
            (
                SoError::NonFiniteInput {
                    name: "y".to_owned(),
                    index: 3,
                },
                "non-finite input in `y` at index 3",
            ),
            (
                SoError::SingularMatrix("X'X".to_owned()),
                "singular or rank-deficient matrix: X'X",
            ),
            (
                SoError::ConvergenceFailure {
                    algorithm: "IRLS".to_owned(),
                    iterations: 100,
                    detail: "step norm exceeded tolerance".to_owned(),
                },
                "convergence failure in IRLS after 100 iteration(s): step norm exceeded tolerance",
            ),
            (
                SoError::InsufficientObservations {
                    context: "sample variance".to_owned(),
                    required: 2,
                    actual: 1,
                },
                "insufficient observations (sample variance): need at least 2, got 1",
            ),
            (
                SoError::NumericalInstability("log-likelihood overflow".to_owned()),
                "numerical instability: log-likelihood overflow",
            ),
            (
                SoError::FormulaError("unexpected token `+`".to_owned()),
                "formula error: unexpected token `+`",
            ),
            (
                SoError::UnsupportedOperation("unimplemented link".to_owned()),
                "unsupported operation: unimplemented link",
            ),
        ];

        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
            assert_eq!(err.clone(), err);
        }
    }

    #[test]
    fn missing_policy_default_and_variants() {
        assert_eq!(MissingPolicy::default(), MissingPolicy::Propagate);
        assert_ne!(MissingPolicy::Propagate, MissingPolicy::Omit);
        assert_ne!(MissingPolicy::Omit, MissingPolicy::Raise);
    }

    #[test]
    fn validate_finite_slice_accepts_finite_and_rejects_non_finite() {
        assert!(validate_finite_slice("x", &[]).is_ok());
        assert!(validate_finite_slice("x", &[-1.5, 0.0, 42.25]).is_ok());

        assert_eq!(
            validate_finite_slice("x", &[1.0, f64::NAN, 3.0]),
            Err(SoError::NonFiniteInput {
                name: "x".to_owned(),
                index: 1,
            })
        );
        assert_eq!(
            validate_finite_slice("y", &[1.0, 2.0, f64::INFINITY]),
            Err(SoError::NonFiniteInput {
                name: "y".to_owned(),
                index: 2,
            })
        );
        assert_eq!(
            validate_finite_slice("z", &[f64::NEG_INFINITY]),
            Err(SoError::NonFiniteInput {
                name: "z".to_owned(),
                index: 0,
            })
        );
    }

    #[test]
    fn validate_non_empty_enforces_at_least_one_observation() {
        assert!(validate_non_empty("x", &[1.0]).is_ok());
        assert_eq!(
            validate_non_empty::<f64>("x", &[]),
            Err(SoError::InsufficientObservations {
                context: "x".to_owned(),
                required: 1,
                actual: 0,
            })
        );
    }

    #[test]
    fn validate_positive_enforces_finite_strictly_positive() {
        assert!(validate_positive("sigma", 1e-12).is_ok());
        assert!(validate_positive("sigma", 10.0).is_ok());

        assert!(matches!(
            validate_positive("sigma", 0.0),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_positive("sigma", -0.0),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_positive("sigma", -2.5),
            Err(SoError::InvalidInput(_))
        ));
        assert_eq!(
            validate_positive("sigma", f64::NAN),
            Err(SoError::NonFiniteInput {
                name: "sigma".to_owned(),
                index: 0,
            })
        );
        assert_eq!(
            validate_positive("sigma", f64::INFINITY),
            Err(SoError::NonFiniteInput {
                name: "sigma".to_owned(),
                index: 0,
            })
        );
    }

    #[test]
    fn validate_probability_enforces_closed_unit_interval() {
        assert!(validate_probability("p", 0.0).is_ok());
        assert!(validate_probability("p", 0.5).is_ok());
        assert!(validate_probability("p", 1.0).is_ok());

        assert!(matches!(
            validate_probability("p", -1e-12),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_probability("p", 1.0 + 1e-12),
            Err(SoError::InvalidInput(_))
        ));
        assert_eq!(
            validate_probability("p", f64::NAN),
            Err(SoError::NonFiniteInput {
                name: "p".to_owned(),
                index: 0,
            })
        );
        assert_eq!(
            validate_probability("p", f64::NEG_INFINITY),
            Err(SoError::NonFiniteInput {
                name: "p".to_owned(),
                index: 0,
            })
        );
    }
}
