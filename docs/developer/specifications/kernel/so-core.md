# `so-core` Crate Specification

- **Tier:** `kernel` (Rank 0, workspace root primitive crate)
- **Status:** Active (`Wave 0` errors/policies + `Wave 1 / Stage 1A` RNG, tabular views, weights, and inference contracts)
- **Source Root:** [crates/so-core/src/lib.rs](../../../../crates/so-core/src/lib.rs)
- **Related Design:** [Architecture Overview](../../architecture/overview.md) &bull; [ADR-001](../../decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [Verification & Oracles](../../architecture/verification-and-oracles.md)

---

## 1. Scope & Non-Goals

`so-core` defines the dependency-free foundational contracts shared by every kernel, modeling domain, and surface crate in StatOxide.

### In Scope
1. **Typed Error Taxonomy (`error`):** Canonical `SoError` enum and `SoResult<T>` alias eliminating panics and silent numerical corruption across the workspace.
2. **Missing-Data & Domain Validation Policies (`policy`):** `MissingPolicy` (`Propagate`, `Omit`, `Raise`) and scalar/slice validation helpers (`validate_finite_slice`, `validate_non_empty`, `validate_positive`, `validate_non_negative`, `validate_probability`).
3. **Deterministic Stream-Splittable PRNG (`rng`):** `SoRng` backed by `rand_chacha::ChaCha8Rng` with SplitMix64 seed expansion, order-independent parallel stream splitting, core continuous variates, and deterministic resampling / K-fold splitting primitives.
4. **Zero-Copy Tabular View & Weight Contracts (`data`):** Lightweight borrowed `ColumnView<'a>` / `TableView<'a>`, serializable owned `OwnedColumn` / `Table`, deterministic lexicographical categorical encoding, and explicit `Weights` semantics (`Uniform`, `Frequency`, `Analytic`, `Sampling`).
5. **Unified Statistical Inference Results (`inference`):** Shared serializable types (`Alternative`, `ConfInt`, `HypothesisTest`, `HacKernel`, `VcovKind`, `CoefficientRow`, `FitDiagnostics`, `SummaryTable`) exposing consistent text (`Display`), Markdown (`to_markdown()`), and Serde JSON representations.

### Explicit Non-Goals
- **No built-in DataFrame / ETL engine:** `so-core` does not implement joins, groupby aggregations, lazy query planners, or expression DSLs. Callers prepare data in Rust slices, Polars, PyArrow, Pandas, or NumPy and pass zero-copy views.
- **No linear algebra or special functions:** Matrix math lives strictly in `so-linalg` (`faer`) and special functions in `so-special` (`libm`).
- **No FFI or Python types:** `pyo3`, `numpy`, and Arrow C Data Interface bindings live exclusively in `so-py`.
- **No `unsafe` code, no `build.rs`, zero workspace dependencies:** Mechanically enforced by [tools/policy.toml](../../../../tools/policy.toml).

### Allowed External Dependencies
Strictly limited to `thiserror`, `serde`, `indexmap` (`serde` feature), `rand`, and `rand_chacha` (with `serde_json` in `[dev-dependencies]` for serialization roundtrip tests).

---

## 2. Public Rust API Contract

### 2.1 Errors & Validation (`error`, `policy`)
- `SoError`: `InvalidInput`, `DimensionMismatch`, `NonFiniteInput`, `SingularMatrix`, `ConvergenceFailure`, `InsufficientObservations`, `NumericalInstability`, `FormulaError`, `UnsupportedOperation`.
- `SoResult<T> = Result<T, SoError>`.
- `MissingPolicy`: `Propagate` (default), `Omit`, `Raise`.
- Validation functions:
  - `validate_finite_slice(name: &str, values: &[f64]) -> SoResult<()>`
  - `validate_non_empty<T>(name: &str, values: &[T]) -> SoResult<()>`
  - `validate_positive(name: &str, value: f64) -> SoResult<()>`
  - `validate_non_negative(name: &str, value: f64) -> SoResult<()>`
  - `validate_probability(name: &str, value: f64) -> SoResult<()>`

### 2.2 Deterministic PRNG (`rng`)
`SoRng` wraps `ChaCha8Rng`, implements `rand::RngCore`, and exposes:
- `SoRng::seed(seed: u64) -> Self` and `seed_value(&self) -> u64`
- `split_stream(&self, stream_id: u64) -> Self` and `split_streams(&self, count: usize) -> Vec<Self>`
- `next_u64(&mut self) -> u64` and `next_f64(&mut self) -> f64` (`[0.0, 1.0)`)
- `uniform(&mut self, low: f64, high: f64) -> SoResult<f64>` (`[low, high)`)
- `standard_normal(&mut self) -> f64` (Marsaglia polar method with cached paired draw)
- `standard_exponential(&mut self) -> f64` (`-(-U).ln_1p()`)
- `shuffle<T>(&mut self, slice: &mut [T])`
- `sample_indices_with_replacement(&mut self, n: usize, k: usize) -> SoResult<Vec<usize>>`
- `sample_indices_without_replacement(&mut self, n: usize, k: usize) -> SoResult<Vec<usize>>`
- `kfold_indices(&mut self, n: usize, k: usize) -> SoResult<Vec<Vec<usize>>>`
- `stratified_kfold_indices<T: Ord>(&mut self, strata: &[T], k: usize) -> SoResult<Vec<Vec<usize>>>`

### 2.3 Columnar Views, Tables & Weights (`data`)
- `ColumnView<'a>` (`Copy`): `F64(&'a [f64])`, `I64(&'a [i64])`, `Bool(&'a [bool])`, `Categorical { codes: &'a [i32], levels: &'a [String] }`. Provides `len`, `is_empty`, `dtype_name`, `as_f64`, `as_i64`, `as_bool`, `as_categorical`.
- `OwnedColumn` (`Serialize`, `Deserialize`): `F64(Vec<f64>)`, `I64(Vec<i64>)`, `Bool(Vec<bool>)`, `Categorical { codes: Vec<i32>, levels: Vec<String> }`. Provides `as_view`, `from_strings(&[&str]) -> Self`, and `categorical(codes, levels) -> SoResult<Self>`.
- `TableView<'a>` and `Table` (`Serialize`, `Deserialize`): backed by `IndexMap` to preserve insertion order. Enforce equal row counts across all columns (`SoError::DimensionMismatch`) and expose `insert`, `with_column`, `from_columns`, `nrows`, `ncols`, `is_empty`, `contains_column`, `column`, `f64_column`, `i64_column`, `bool_column`, `categorical_column`, `column_names`, plus `Table::as_view` and `Table::validate`.
- `Weights` (`Serialize`, `Deserialize`): `Uniform` (default), `Frequency(Vec<f64>)`, `Analytic(Vec<f64>)`, `Sampling(Vec<f64>)`. Validated constructors (`frequency`, `analytic`, `sampling`) and `validate` / `validate_len` / `sum` / `normalized` enforce finiteness, non-negativity, strictly positive finite sum, and alignment with `n_obs`.

### 2.4 Unified Inference Contracts (`inference`)
All structs and enums derive `Debug, Clone, PartialEq, Serialize, Deserialize`:
- `Alternative`: `TwoSided` (default), `Less`, `Greater`.
- `ConfInt`: `{ lower, upper, level }` with validated `ConfInt::new`, `contains(x)`, and `width()`.
- `HypothesisTest`: `{ test_name, statistic, p_value, df, alternative, estimate, null_value, conf_int }` with `rejects_at(alpha)` and `Display`.
- `HacKernel`: `Bartlett` (default), `Parzen`, `QuadraticSpectral`.
- `VcovKind`: `Homoskedastic` (default), `HC0`, `HC1`, `HC2`, `HC3`, `HC4`, `HAC { kernel, lags }`, `Clustered { groups, small_sample_correction }`, `DriscollKraay { lags }`, `Bootstrap { n_boot, seed }`.
- `CoefficientRow`: `{ name, estimate, std_error, statistic, p_value, conf_int }`.
- `FitDiagnostics`: `{ n_obs, df_model, df_resid, log_likelihood, aic, bic, r_squared, adj_r_squared, converged, iterations }`.
- `SummaryTable`: `{ title, metadata, rows, notes }` with aligned plain-text `Display` and GitHub-Flavored Markdown `to_markdown()`.

---

## 3. Mathematical & Numerical Invariants

1. **Cross-Platform Bitwise RNG Reproducibility:**
   - 64-bit seeds expand deterministically via 4 steps of SplitMix64 written in explicit little-endian bytes (`to_le_bytes()`) into a 256-bit `ChaCha8Rng` key.
   - Stream splitting mixes `(base_seed, stream_id)` asymmetrically with two distinct odd constants (`0x9E37_79B9_7F4A_7C15` and `0xD1B5_4A32_D192_ED03`) before finalization. Because `split_stream(&self, id)` is pure and never mutates `self`, child streams are 100% invariant to parent draw history and Rayon thread scheduling.
   - `next_f64()` maps the upper 53 bits of `next_u64()` via exact multiplication by $2^{-53}$, guaranteeing uniform dyadic coverage in $[0, 1)$ without rounding bias.
   - `uniform(low, high)` avoids `high - low` overflow on extreme finite spans via half-scaling and clamps rare IEEE-754 upward rounding via `high.next_down()` so outputs strictly satisfy `low <= x < high`.
   - `standard_normal()` uses the Marsaglia polar transform ($S = U^2 + V^2 \in (0, 1)$), avoiding transcendental `sin`/`cos` libm divergence; `standard_exponential()` evaluates `-(-U).ln_1p()` with positive-zero normalization to prevent cancellation near $U \to 0$.
2. **Deterministic Categorical & Fold Ordering:**
   - `OwnedColumn::from_strings` collects levels via `BTreeSet`, guaranteeing lexicographical level order and stable integer codes independent of hash randomization.
   - `kfold_indices` and `stratified_kfold_indices` produce exact partitions of `0..n` with fold sizes differing by at most 1; stratified splitting groups strata via `BTreeMap` and distributes round-robin so both per-stratum counts and total fold sizes remain balanced. Returned fold indices are sorted ascending for cache-friendly sequential scans.
3. **Strict Zero-Panic & Non-Silent Failure Invariants:**
   - All fallible invariants (`NaN`/`Inf`, empty populations, `k > n`, `k < 2`, `low >= high`, mismatched column lengths, negative or zero-sum weights, invalid CI bounds/levels) return typed `SoError` variants.
   - Production code compiles under `#![forbid(unsafe_code)]` and the workspace strict lint ratchet with zero `unwrap`/`expect`/`panic!` calls and zero stdout/stderr writes.

---

## 4. Surface Exposure Contract

- **Pure-Rust Umbrella (`statoxide`):** Re-exports `so-core` error, policy, RNG, data view, weight, and inference types unconditionally (always available regardless of domain Cargo features).
- **Python Facade (`so-py` / `py-statoxide/`):**
  - Maps `SoError` variants to typed Python exceptions (`ValueError`, `RuntimeError`, etc.) at the PyO3 boundary.
  - Borrows contiguous NumPy arrays and (in Wave 1B+/Wave 2) Arrow PyCapsule columns directly into `ColumnView` / `TableView` without copying before releasing the GIL.
  - Wraps `HypothesisTest`, `ConfInt`, `FitDiagnostics`, and `SummaryTable` as immutable Python result objects supporting `__str__`, `to_markdown()`, and JSON/dict export.

---

## 5. Verification Plan

Because `so-core` provides foundational contracts rather than asymptotic statistical estimators, verification focuses on deterministic invariants, boundary-condition soundness, and serialization compatibility:

1. **RNG Determinism & Distribution Sanity:**
   - Exact bitwise equality across repeated seeds and across `split_stream(k)` vs `split_streams(n)[k]` before/after parent draws.
   - Asymmetric nested splitting (`split(1).split(2) != split(2).split(1)`).
   - Empirical moment checks on `standard_normal()` ($\hat{\mu} \approx 0, \hat{\sigma}^2 \approx 1$) and `standard_exponential()` ($\hat{\mu} \approx 1$), plus strict interval bounds on `next_f64()` and `uniform(low, high)` including extreme finite ranges `[-1e308, 1e308]`.
   - Combinatorial partition invariants on `sample_indices_without_replacement`, `kfold_indices`, and `stratified_kfold_indices`.
2. **Tabular & Weight Contract Tests:**
   - Zero-copy pointer identity between `Table::f64_column` and `Table::as_view().f64_column`.
   - Equal-length enforcement (including 0-row tables), insertion-order stability, deterministic lexicographical `from_strings`, and exhaustive rejection of non-finite, negative, empty, length-mismatched, or zero-sum weights.
3. **Inference & Serde Roundtrips:**
   - Validation of `ConfInt` and `HypothesisTest::rejects_at` boundary cases (`alpha = 0`, `NaN`, `p == alpha`).
   - Plain-text `Display` alignment and Markdown pipe-escaping in `SummaryTable`.
   - Lossless `serde_json` roundtrips for `Table`, `OwnedColumn`, `Weights`, `Alternative`, `ConfInt`, `HypothesisTest`, `HacKernel`, `VcovKind`, `CoefficientRow`, `FitDiagnostics`, and `SummaryTable`.
4. **Policy & Supply-Chain Gates:**
   - Must pass `make check` (`rustfmt`, `clippy --lib -D warnings`, `cargo deny`, `python3 tools/check_policy.py`) and `make test-rust`.

---

[Crate Specifications](../README.md) &bull; [Architecture Overview](../../architecture/overview.md) &bull; [ADR-001](../../decisions/ADR-001-first-principles-statistical-workspace.md)
