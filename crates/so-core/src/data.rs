//! Lightweight zero-copy columnar view, owned table, and observation weight contracts.
//!
//! StatOxide intentionally does not ship a general-purpose DataFrame engine.
//! Estimators consume borrowed [`TableView`] / [`ColumnView`] slices backed directly by
//! Rust slices, owned [`Table`] values, NumPy buffers, or Arrow PyCapsule arrays.

use std::collections::{BTreeMap, BTreeSet};

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::error::{SoError, SoResult};
use crate::policy::validate_non_empty;

/// Borrowed zero-copy view over a single typed column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ColumnView<'a> {
    /// Contiguous 64-bit floating-point column.
    F64(&'a [f64]),
    /// Contiguous 64-bit signed integer column.
    I64(&'a [i64]),
    /// Contiguous boolean column.
    Bool(&'a [bool]),
    /// Dictionary-encoded categorical column (`codes[i]` indexes into `levels`).
    Categorical {
        /// Integer category codes.
        codes: &'a [i32],
        /// Ordered category level names.
        levels: &'a [String],
    },
}

impl<'a> ColumnView<'a> {
    /// Return the number of rows in the column.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F64(s) => s.len(),
            Self::I64(s) => s.len(),
            Self::Bool(s) => s.len(),
            Self::Categorical { codes, .. } => codes.len(),
        }
    }

    /// Return `true` if the column contains zero rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return a short human-readable type label for diagnostics.
    #[inline]
    pub fn dtype_name(&self) -> &'static str {
        match self {
            Self::F64(_) => "f64",
            Self::I64(_) => "i64",
            Self::Bool(_) => "bool",
            Self::Categorical { .. } => "categorical",
        }
    }

    /// Borrow the underlying `f64` slice if this column has dtype `f64`.
    #[inline]
    pub fn as_f64(&self) -> Option<&'a [f64]> {
        match self {
            Self::F64(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow the underlying `i64` slice if this column has dtype `i64`.
    #[inline]
    pub fn as_i64(&self) -> Option<&'a [i64]> {
        match self {
            Self::I64(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow the underlying `bool` slice if this column has dtype `bool`.
    #[inline]
    pub fn as_bool(&self) -> Option<&'a [bool]> {
        match self {
            Self::Bool(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow `(codes, levels)` if this column is categorical.
    #[inline]
    pub fn as_categorical(&self) -> Option<(&'a [i32], &'a [String])> {
        match self {
            Self::Categorical { codes, levels } => Some((codes, levels)),
            _ => None,
        }
    }
}

/// Owned typed column backing [`Table`] values and serialization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "dtype", content = "data", rename_all = "snake_case")]
pub enum OwnedColumn {
    /// Owned 64-bit floating-point column.
    F64(Vec<f64>),
    /// Owned 64-bit signed integer column.
    I64(Vec<i64>),
    /// Owned boolean column.
    Bool(Vec<bool>),
    /// Owned dictionary-encoded categorical column.
    Categorical {
        /// Integer category codes.
        codes: Vec<i32>,
        /// Ordered category level names.
        levels: Vec<String>,
    },
}

impl OwnedColumn {
    /// Return the number of rows in the column.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Categorical { codes, .. } => codes.len(),
        }
    }

    /// Return `true` if the column contains zero rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return a short human-readable type label for diagnostics.
    #[inline]
    pub fn dtype_name(&self) -> &'static str {
        match self {
            Self::F64(_) => "f64",
            Self::I64(_) => "i64",
            Self::Bool(_) => "bool",
            Self::Categorical { .. } => "categorical",
        }
    }

    /// Borrow this column as a zero-copy [`ColumnView`].
    #[inline]
    pub fn as_view(&self) -> ColumnView<'_> {
        match self {
            Self::F64(v) => ColumnView::F64(v.as_slice()),
            Self::I64(v) => ColumnView::I64(v.as_slice()),
            Self::Bool(v) => ColumnView::Bool(v.as_slice()),
            Self::Categorical { codes, levels } => ColumnView::Categorical {
                codes: codes.as_slice(),
                levels: levels.as_slice(),
            },
        }
    }

    /// Encode a slice of string labels into a deterministic categorical column.
    ///
    /// Distinct levels are sorted lexicographically so category codes are
    /// independent of input order and hash randomization.
    pub fn from_strings(values: &[&str]) -> Self {
        let unique: BTreeSet<&str> = values.iter().copied().collect();
        let levels: Vec<String> = unique.iter().map(|&s| s.to_owned()).collect();
        let code_map: BTreeMap<&str, i32> = unique
            .into_iter()
            .enumerate()
            .map(|(idx, s)| (s, idx as i32))
            .collect();
        let codes: Vec<i32> = values
            .iter()
            .map(|v| code_map.get(v).copied().unwrap_or(-1))
            .collect();
        Self::Categorical { codes, levels }
    }

    /// Construct a validated categorical column, checking that every code indexes `levels`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any code is negative or `>= levels.len()`.
    pub fn categorical(codes: Vec<i32>, levels: Vec<String>) -> SoResult<Self> {
        let n_levels = levels.len();
        for (idx, &code) in codes.iter().enumerate() {
            let valid = usize::try_from(code).is_ok_and(|u| u < n_levels);
            if !valid {
                return Err(SoError::InvalidInput(format!(
                    "categorical code {code} at index {idx} out of bounds for {n_levels} level(s)"
                )));
            }
        }
        Ok(Self::Categorical { codes, levels })
    }
}

impl From<Vec<f64>> for OwnedColumn {
    fn from(values: Vec<f64>) -> Self {
        Self::F64(values)
    }
}

impl From<Vec<i64>> for OwnedColumn {
    fn from(values: Vec<i64>) -> Self {
        Self::I64(values)
    }
}

impl From<Vec<bool>> for OwnedColumn {
    fn from(values: Vec<bool>) -> Self {
        Self::Bool(values)
    }
}

/// Borrowed zero-copy tabular view with insertion-ordered columns of equal length.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TableView<'a> {
    columns: IndexMap<&'a str, ColumnView<'a>>,
}

impl<'a> TableView<'a> {
    /// Create an empty [`TableView`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a named column, validating that its row count matches existing columns.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if the table already has columns with a
    /// different row count.
    pub fn insert(&mut self, name: &'a str, column: ColumnView<'a>) -> SoResult<()> {
        let replacing_only = self.columns.len() == 1 && self.columns.contains_key(name);
        if !self.columns.is_empty() && !replacing_only {
            let expected = self.nrows();
            let actual = column.len();
            if actual != expected {
                return Err(SoError::DimensionMismatch {
                    context: format!("column `{name}`"),
                    expected,
                    actual,
                });
            }
        }
        self.columns.insert(name, column);
        Ok(())
    }

    /// Builder-style helper to append a named column and return `self`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if the column length does not match.
    pub fn with_column(mut self, name: &'a str, column: ColumnView<'a>) -> SoResult<Self> {
        self.insert(name, column)?;
        Ok(self)
    }

    /// Construct a [`TableView`] from an iterator of `(name, ColumnView)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if column lengths differ.
    pub fn from_columns<I>(columns: I) -> SoResult<Self>
    where
        I: IntoIterator<Item = (&'a str, ColumnView<'a>)>,
    {
        let mut view = Self::new();
        for (name, col) in columns {
            view.insert(name, col)?;
        }
        Ok(view)
    }

    /// Return the number of rows (0 when the table has no columns).
    #[inline]
    pub fn nrows(&self) -> usize {
        self.columns.first().map_or(0, |(_, col)| col.len())
    }

    /// Return the number of columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.columns.len()
    }

    /// Return `true` if the table has zero columns.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }

    /// Return `true` if a column named `name` exists.
    #[inline]
    pub fn contains_column(&self, name: &str) -> bool {
        self.columns.contains_key(name)
    }

    /// Retrieve a column view by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if no column named `name` exists.
    pub fn column(&self, name: &str) -> SoResult<ColumnView<'a>> {
        self.columns
            .get(name)
            .copied()
            .ok_or_else(|| SoError::InvalidInput(format!("column `{name}` not found")))
    }

    /// Retrieve an `f64` column slice by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not an `f64` column.
    pub fn f64_column(&self, name: &str) -> SoResult<&'a [f64]> {
        let col = self.column(name)?;
        col.as_f64().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `f64`",
                col.dtype_name()
            ))
        })
    }

    /// Retrieve an `i64` column slice by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not an `i64` column.
    pub fn i64_column(&self, name: &str) -> SoResult<&'a [i64]> {
        let col = self.column(name)?;
        col.as_i64().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `i64`",
                col.dtype_name()
            ))
        })
    }

    /// Retrieve a `bool` column slice by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not a `bool` column.
    pub fn bool_column(&self, name: &str) -> SoResult<&'a [bool]> {
        let col = self.column(name)?;
        col.as_bool().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `bool`",
                col.dtype_name()
            ))
        })
    }

    /// Retrieve `(codes, levels)` for a categorical column by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not categorical.
    pub fn categorical_column(&self, name: &str) -> SoResult<(&'a [i32], &'a [String])> {
        let col = self.column(name)?;
        col.as_categorical().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `categorical`",
                col.dtype_name()
            ))
        })
    }

    /// Return column names in deterministic insertion order.
    pub fn column_names(&self) -> Vec<&'a str> {
        self.columns.keys().copied().collect()
    }

    /// Iterate over `(name, ColumnView)` pairs in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&'a str, ColumnView<'a>)> {
        self.columns.iter().map(|(&name, &col)| (name, col))
    }
}

/// Owned tabular container with insertion-ordered equal-length columns.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Table {
    columns: IndexMap<String, OwnedColumn>,
}

impl Table {
    /// Create an empty [`Table`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a named column, validating that its row count matches existing columns.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if the table already has columns with a
    /// different row count.
    pub fn insert(&mut self, name: impl Into<String>, column: OwnedColumn) -> SoResult<()> {
        let name = name.into();
        let replacing_only = self.columns.len() == 1 && self.columns.contains_key(&name);
        if !self.columns.is_empty() && !replacing_only {
            let expected = self.nrows();
            let actual = column.len();
            if actual != expected {
                return Err(SoError::DimensionMismatch {
                    context: format!("column `{name}`"),
                    expected,
                    actual,
                });
            }
        }
        self.columns.insert(name, column);
        Ok(())
    }

    /// Builder-style helper to append a named column and return `self`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if the column length does not match.
    pub fn with_column(mut self, name: impl Into<String>, column: OwnedColumn) -> SoResult<Self> {
        self.insert(name, column)?;
        Ok(self)
    }

    /// Construct a [`Table`] from an iterator of `(name, OwnedColumn)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if column lengths differ.
    pub fn from_columns<S, I>(columns: I) -> SoResult<Self>
    where
        S: Into<String>,
        I: IntoIterator<Item = (S, OwnedColumn)>,
    {
        let mut table = Self::new();
        for (name, col) in columns {
            table.insert(name, col)?;
        }
        Ok(table)
    }

    /// Verify that all columns have identical row counts (useful after deserialization).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] on the first column whose length differs.
    pub fn validate(&self) -> SoResult<()> {
        let expected = self.nrows();
        for (name, col) in &self.columns {
            if col.len() != expected {
                return Err(SoError::DimensionMismatch {
                    context: format!("column `{name}`"),
                    expected,
                    actual: col.len(),
                });
            }
        }
        Ok(())
    }

    /// Return the number of rows (0 when the table has no columns).
    #[inline]
    pub fn nrows(&self) -> usize {
        self.columns.first().map_or(0, |(_, col)| col.len())
    }

    /// Return the number of columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.columns.len()
    }

    /// Return `true` if the table has zero columns.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }

    /// Return `true` if a column named `name` exists.
    #[inline]
    pub fn contains_column(&self, name: &str) -> bool {
        self.columns.contains_key(name)
    }

    /// Borrow a single column as a [`ColumnView`] by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if no column named `name` exists.
    pub fn column(&self, name: &str) -> SoResult<ColumnView<'_>> {
        self.columns
            .get(name)
            .map(OwnedColumn::as_view)
            .ok_or_else(|| SoError::InvalidInput(format!("column `{name}` not found")))
    }

    /// Borrow an `f64` column slice by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not an `f64` column.
    pub fn f64_column(&self, name: &str) -> SoResult<&[f64]> {
        let col = self.column(name)?;
        col.as_f64().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `f64`",
                col.dtype_name()
            ))
        })
    }

    /// Borrow an `i64` column slice by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not an `i64` column.
    pub fn i64_column(&self, name: &str) -> SoResult<&[i64]> {
        let col = self.column(name)?;
        col.as_i64().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `i64`",
                col.dtype_name()
            ))
        })
    }

    /// Borrow a `bool` column slice by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not a `bool` column.
    pub fn bool_column(&self, name: &str) -> SoResult<&[bool]> {
        let col = self.column(name)?;
        col.as_bool().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `bool`",
                col.dtype_name()
            ))
        })
    }

    /// Borrow `(codes, levels)` for a categorical column by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not categorical.
    pub fn categorical_column(&self, name: &str) -> SoResult<(&[i32], &[String])> {
        let col = self.column(name)?;
        col.as_categorical().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `categorical`",
                col.dtype_name()
            ))
        })
    }

    /// Return column names in deterministic insertion order.
    pub fn column_names(&self) -> Vec<&str> {
        self.columns.keys().map(String::as_str).collect()
    }

    /// Borrow the entire table as a zero-copy [`TableView`].
    pub fn as_view(&self) -> TableView<'_> {
        let columns = self
            .columns
            .iter()
            .map(|(name, col)| (name.as_str(), col.as_view()))
            .collect();
        TableView { columns }
    }
}

/// Validate a non-empty slice of observation weights (finite, non-negative, positive finite sum).
fn validate_weights_slice(values: &[f64]) -> SoResult<()> {
    validate_non_empty("weights", values)?;
    let mut total = 0.0_f64;
    for (index, &w) in values.iter().enumerate() {
        if !w.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "weights".to_owned(),
                index,
            });
        }
        if w < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "weight at index {index} must be non-negative, got {w}"
            )));
        }
        total += w;
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(SoError::InvalidInput(
            "sum of weights must be strictly positive and finite".to_owned(),
        ));
    }
    Ok(())
}

/// Statistical observation weight semantics following Stata / R conventions.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", content = "values", rename_all = "snake_case")]
pub enum Weights {
    /// Equal unit weight (`w_i = 1`) for every observation.
    #[default]
    Uniform,
    /// Frequency / replication weights (`fweight`): effective sample size is `sum(w_i)`.
    Frequency(Vec<f64>),
    /// Analytic / inverse-variance precision weights (`aweight`, `w_i ∝ 1 / sigma_i^2`).
    Analytic(Vec<f64>),
    /// Survey / inverse-probability sampling weights (`pweight`, `w_i = 1 / pi_i`).
    Sampling(Vec<f64>),
}

impl Weights {
    /// Construct validated frequency weights.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`], or
    /// [`SoError::InvalidInput`] if validation fails.
    pub fn frequency(values: Vec<f64>) -> SoResult<Self> {
        validate_weights_slice(&values)?;
        Ok(Self::Frequency(values))
    }

    /// Construct validated analytic (inverse-variance) weights.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`], or
    /// [`SoError::InvalidInput`] if validation fails.
    pub fn analytic(values: Vec<f64>) -> SoResult<Self> {
        validate_weights_slice(&values)?;
        Ok(Self::Analytic(values))
    }

    /// Construct validated survey sampling weights.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`], or
    /// [`SoError::InvalidInput`] if validation fails.
    pub fn sampling(values: Vec<f64>) -> SoResult<Self> {
        validate_weights_slice(&values)?;
        Ok(Self::Sampling(values))
    }

    /// Validate weight values (finite, non-negative, strictly positive finite sum).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`], or
    /// [`SoError::InvalidInput`] if any weight constraint is violated.
    pub fn validate(&self) -> SoResult<()> {
        match self {
            Self::Uniform => Ok(()),
            Self::Frequency(w) | Self::Analytic(w) | Self::Sampling(w) => validate_weights_slice(w),
        }
    }

    /// Validate both weight values and alignment with `expected_len` observations.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if non-uniform weights have length `!= expected_len`,
    /// or any error from [`Self::validate`].
    pub fn validate_len(&self, expected_len: usize) -> SoResult<()> {
        if let Some(w) = self.as_slice()
            && w.len() != expected_len
        {
            return Err(SoError::DimensionMismatch {
                context: "weights".to_owned(),
                expected: expected_len,
                actual: w.len(),
            });
        }
        self.validate()
    }

    /// Borrow the underlying weight slice, or `None` for [`Weights::Uniform`].
    #[inline]
    pub fn as_slice(&self) -> Option<&[f64]> {
        match self {
            Self::Uniform => None,
            Self::Frequency(w) | Self::Analytic(w) | Self::Sampling(w) => Some(w.as_slice()),
        }
    }

    /// Return `true` when weights are [`Weights::Uniform`].
    #[inline]
    pub fn is_uniform(&self) -> bool {
        matches!(self, Self::Uniform)
    }

    /// Return the total weight sum for `n_obs` observations.
    pub fn sum(&self, n_obs: usize) -> f64 {
        match self {
            Self::Uniform => n_obs as f64,
            Self::Frequency(w) | Self::Analytic(w) | Self::Sampling(w) => w.iter().sum(),
        }
    }

    /// Return weights rescaled to sum to `n_obs` (unit average weight).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `n_obs == 0`, or any error
    /// from [`Self::validate_len`].
    pub fn normalized(&self, n_obs: usize) -> SoResult<Vec<f64>> {
        if n_obs == 0 {
            return Err(SoError::InsufficientObservations {
                context: "weights".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        self.validate_len(n_obs)?;
        match self.as_slice() {
            None => Ok(vec![1.0; n_obs]),
            Some(w) => {
                let total: f64 = w.iter().sum();
                let scale = (n_obs as f64) / total;
                Ok(w.iter().map(|&val| val * scale).collect())
            }
        }
    }
}
