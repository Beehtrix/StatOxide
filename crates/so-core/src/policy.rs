//! Missing-value policies and finite/domain validation helpers.

use serde::{Deserialize, Serialize};

use crate::error::{SoError, SoResult};

/// Policy governing how missing (`NaN` / null) observations are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MissingPolicy {
    /// Propagate missing values into the output (IEEE-754 / `na.pass` default).
    #[default]
    Propagate,
    /// Omit observations containing missing values (listwise / `na.omit`).
    Omit,
    /// Fail immediately with [`SoError::NonFiniteInput`] if any missing value is encountered.
    Raise,
}

/// Validate that every element in `values` is finite (not `NaN`, `+inf`, or `-inf`).
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] pointing to the first non-finite index.
pub fn validate_finite_slice(name: &str, values: &[f64]) -> SoResult<()> {
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: name.to_owned(),
                index,
            });
        }
    }
    Ok(())
}

/// Validate that `values` contains at least one element.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `values` is empty.
pub fn validate_non_empty<T>(name: &str, values: &[T]) -> SoResult<()> {
    if values.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: name.to_owned(),
            required: 1,
            actual: 0,
        });
    }
    Ok(())
}

/// Validate that `value` is finite and strictly positive (`value > 0.0`).
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if `value` is `NaN` or infinite, or
/// [`SoError::InvalidInput`] if `value <= 0.0`.
pub fn validate_positive(name: &str, value: f64) -> SoResult<()> {
    if !value.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    if value <= 0.0 {
        return Err(SoError::InvalidInput(format!(
            "`{name}` must be strictly positive, got {value}"
        )));
    }
    Ok(())
}

/// Validate that `value` is finite and non-negative (`value >= 0.0`).
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if `value` is `NaN` or infinite, or
/// [`SoError::InvalidInput`] if `value < 0.0`.
pub fn validate_non_negative(name: &str, value: f64) -> SoResult<()> {
    if !value.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    if value < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "`{name}` must be non-negative, got {value}"
        )));
    }
    Ok(())
}

/// Validate that `value` is a finite probability within the closed interval `[0.0, 1.0]`.
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if `value` is `NaN` or infinite, or
/// [`SoError::InvalidInput`] if `value` lies outside `[0.0, 1.0]`.
pub fn validate_probability(name: &str, value: f64) -> SoResult<()> {
    if !value.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    if !(0.0..=1.0).contains(&value) {
        return Err(SoError::InvalidInput(format!(
            "`{name}` must lie in [0, 1], got {value}"
        )));
    }
    Ok(())
}
