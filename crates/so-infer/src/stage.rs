//! Multi-stage first-order upstream response protocol ([`StageIdentity`],
//! [`UpstreamPullback`], and [`GeneratedColumn`]).
//!
//! Keeps `so-infer` completely model-agnostic while allowing independent domain crates
//! (such as `so-reg` and `so-stats`, or external Rust consumers) to exchange generated
//! predictions/columns and propagate row-wise downstream sensitivities back to root-aligned
//! upstream unit contributions without materializing $N \times N$ prediction Jacobians.

use std::fmt;
use std::sync::Arc;

use so_core::{SoError, SoResult, validate_finite_slice};
use so_linalg::dd_add_with_err;

use crate::estimate::Estimate;
use crate::sample::Rows;

/// Opaque shared identity handle for an upstream fitted stage.
///
/// Cloning is $O(1)$ and preserves identity so multiple downstream branches sharing one
/// fitted upstream stage deduplicate their upstream provenance in [`crate::Explanation::leaves`]
/// while still accumulating every numerical contribution path and preserving the strictest
/// CR0 restriction across queried directions.
#[derive(Clone)]
pub struct StageIdentity {
    pub(crate) token: Arc<()>,
}

impl Default for StageIdentity {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for StageIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StageIdentity").finish_non_exhaustive()
    }
}

impl StageIdentity {
    /// Allocate a fresh unique upstream stage identity token.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            token: Arc::new(()),
        }
    }

    /// Return `true` if `self` and `other` identify the exact same fitted upstream stage.
    #[inline]
    #[must_use]
    pub fn same_stage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.token, &other.token)
    }
}

/// Model-agnostic reverse-mode pullback capability for a generated column aligned to [`Rows`].
///
/// Any upstream domain estimator (for example, `so-reg`'s full-rank OLS stage, a future
/// canonical GLM, or a third-party estimator) implements this trait to project row-wise
/// downstream sensitivities $\alpha_i = \partial \hat{q} / \partial p_i$ back into a
/// zero-value root-aligned upstream contribution [`Estimate`] carrying the upstream stage's
/// shared [`StageIdentity`], declared support $F$, and any direction-specific CR0 restriction.
pub trait UpstreamPullback: Send + Sync {
    /// Pull back row-wise prediction sensitivities `adjoint` (in the generated column's exact
    /// local row order) into a zero-value upstream contribution [`Estimate`] on the same root.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `adjoint` has invalid dimensions, non-finite entries, or if
    /// projecting along the induced upstream direction overflows or fails numerically.
    fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate>;
}

/// Validated generated numeric column aligned to [`Rows`] with first-order upstream pullback.
///
/// Cloning is $O(1)$ (`Arc` handles). Keeping the numeric predictions and their upstream
/// pullback bound together prevents downstream estimators from silently dropping upstream
/// parameter uncertainty or misaligning local row order.
#[derive(Clone)]
pub struct GeneratedColumn {
    rows: Rows,
    values: Arc<[f64]>,
    values_lo: Option<Arc<[f64]>>,
    err_bound: f64,
    label: Arc<str>,
    pullback: Arc<dyn UpstreamPullback>,
}

impl fmt::Debug for GeneratedColumn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeneratedColumn")
            .field("label", &self.label())
            .field("len", &self.len())
            .field("n_root", &self.rows.n_root())
            .field("has_values_lo", &self.values_lo.is_some())
            .field("err_bound", &self.err_bound)
            .finish()
    }
}

impl GeneratedColumn {
    /// Construct a validated [`GeneratedColumn`] aligned to `rows`.
    ///
    /// Uses the zero-allocation single-limb fast path (`values_lo = None`, `err_bound = 0.0`).
    /// Producers that compute exact shifted or two-part row predictions should use
    /// [`GeneratedColumn::new_two_part`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `values.len() != rows.len()`, or
    /// [`SoError::NonFiniteInput`] if any entry in `values` is non-finite.
    pub fn new(
        rows: Rows,
        values: Vec<f64>,
        label: impl Into<String>,
        pullback: Arc<dyn UpstreamPullback>,
    ) -> SoResult<Self> {
        let expected = rows.len();
        if values.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: "GeneratedColumn::new values".to_owned(),
                expected,
                actual: values.len(),
            });
        }
        validate_finite_slice("GeneratedColumn values", &values)?;
        Ok(Self {
            rows,
            values: Arc::from(values),
            values_lo: None,
            err_bound: 0.0,
            label: Arc::from(label.into()),
            pullback,
        })
    }

    /// Construct a validated [`GeneratedColumn`] carrying optional per-row two-part low limbs
    /// `values_lo` and a non-negative per-row scalar precision bound `err_bound`.
    ///
    /// When `values_lo` is `Some`, each `(values[i], values_lo[i])` pair is normalized via
    /// error-free two-part addition so `values[i]` holds the rounded `f64` prediction and
    /// `values_lo[i]` retains only sub-ULP residual bits; if every normalized low limb is
    /// exact `0.0`, `values_lo` is dropped to `None` with zero retained low-limb storage.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `values` or `values_lo` length differs from
    /// `rows.len()`, [`SoError::NonFiniteInput`] if any value, low limb, or `err_bound` is
    /// non-finite, [`SoError::InvalidInput`] if `err_bound < 0.0`, or
    /// [`SoError::NumericalInstability`] if normalizing any two-part entry overflows.
    pub fn new_two_part(
        rows: Rows,
        mut values: Vec<f64>,
        values_lo: Option<Vec<f64>>,
        err_bound: f64,
        label: impl Into<String>,
        pullback: Arc<dyn UpstreamPullback>,
    ) -> SoResult<Self> {
        let expected = rows.len();
        if values.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: "GeneratedColumn::new_two_part values".to_owned(),
                expected,
                actual: values.len(),
            });
        }
        validate_finite_slice("GeneratedColumn values", &values)?;
        if !err_bound.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "GeneratedColumn err_bound".to_owned(),
                index: 0,
            });
        }
        if err_bound < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "GeneratedColumn::new_two_part: err_bound must be non-negative, got {err_bound}"
            )));
        }

        let mut total_err = err_bound;
        let norm_lo = if let Some(mut lo) = values_lo {
            if lo.len() != expected {
                return Err(SoError::DimensionMismatch {
                    context: "GeneratedColumn::new_two_part values_lo".to_owned(),
                    expected,
                    actual: lo.len(),
                });
            }
            validate_finite_slice("GeneratedColumn values_lo", &lo)?;
            let mut any_nonzero = false;
            let mut max_step_err = 0.0_f64;
            for (v_hi, v_lo) in values.iter_mut().zip(lo.iter_mut()) {
                if *v_lo != 0.0 {
                    let ((nhi, nlo), step_err) = dd_add_with_err(*v_hi, *v_lo, 0.0, 0.0)?;
                    *v_hi = nhi;
                    *v_lo = nlo;
                    if nlo != 0.0 {
                        any_nonzero = true;
                    }
                    max_step_err = max_step_err.max(step_err);
                }
            }
            total_err += max_step_err;
            if !total_err.is_finite() {
                return Err(SoError::NumericalInstability(
                    "GeneratedColumn::new_two_part: error bound overflowed".to_owned(),
                ));
            }
            any_nonzero.then(|| Arc::<[f64]>::from(lo))
        } else {
            None
        };

        Ok(Self {
            rows,
            values: Arc::from(values),
            values_lo: norm_lo,
            err_bound: total_err,
            label: Arc::from(label.into()),
            pullback,
        })
    }

    /// Return the row selection and local ordering handle aligned to [`Self::values`].
    #[inline]
    #[must_use]
    pub fn rows(&self) -> &Rows {
        &self.rows
    }

    /// Return the validated finite generated predictions in local `rows` order.
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Return the optional per-row signed low-order prediction limbs aligned to [`Self::values`],
    /// or `None` when every prediction is exact in a single `f64` limb.
    #[inline]
    #[must_use]
    pub fn values_lo(&self) -> Option<&[f64]> {
        self.values_lo.as_deref()
    }

    /// Return the non-negative upper bound on residual per-row scalar prediction error beyond
    /// `(values[i], values_lo[i])`.
    #[inline]
    #[must_use]
    pub fn err_bound(&self) -> f64 {
        self.err_bound
    }

    /// Return the number of generated entries (`== self.rows().len()`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Return `true` if this generated column has zero entries.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Return the descriptive label for this generated column.
    #[inline]
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Pull back row-wise downstream sensitivities `adjoint` ($\alpha_i = \partial \hat{q}/\partial p_i$,
    /// in local [`Self::rows`] order) into a validated zero-value upstream contribution [`Estimate`].
    ///
    /// Post-validates that the returned [`Estimate`] belongs to the exact same root [`crate::Sample`]
    /// and carries an exact zero point estimate so misbehaving upstream implementations cannot
    /// silently inject cross-root data or alter downstream point estimates.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `adjoint.len() != self.len()`,
    /// [`SoError::NonFiniteInput`] if any entry of `adjoint` is non-finite,
    /// [`SoError::InvalidInput`] if the upstream pullback violates root or zero-value invariants,
    /// or propagates errors from [`UpstreamPullback::pullback`].
    pub fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate> {
        let expected = self.values.len();
        if adjoint.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: "GeneratedColumn::pullback adjoint".to_owned(),
                expected,
                actual: adjoint.len(),
            });
        }
        validate_finite_slice("GeneratedColumn::pullback adjoint", adjoint)?;

        let upstream = self.pullback.pullback(adjoint)?;
        if !upstream.same_root_rows(&self.rows) {
            return Err(SoError::InvalidInput(
                "GeneratedColumn::pullback: upstream contribution does not belong to the same root Sample"
                    .to_owned(),
            ));
        }
        if !upstream.has_exact_zero_point_value() {
            return Err(SoError::InvalidInput(
                "GeneratedColumn::pullback: upstream pullback must carry an exact zero point value"
                    .to_owned(),
            ));
        }
        Ok(upstream.mark_upstream_pullback())
    }
}
