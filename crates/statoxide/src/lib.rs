//! Pure-Rust umbrella facade for the StatOxide statistical computing workspace.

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

pub use so_core as core;
pub use so_core::{MissingPolicy, SoError, SoResult, VERSION};

/// Return the StatOxide workspace version string.
#[must_use]
pub const fn version() -> &'static str {
    VERSION
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_matches_core_constant() {
        assert_eq!(version(), VERSION);
        assert!(!version().is_empty());
    }

    #[test]
    fn core_reexports_work_through_umbrella() {
        assert_eq!(MissingPolicy::default(), MissingPolicy::Propagate);
        assert!(core::validate_positive("alpha", 0.05).is_ok());
        let err: SoResult<()> = core::validate_probability("p", 1.5);
        assert!(matches!(err, Err(SoError::InvalidInput(_))));
    }
}
