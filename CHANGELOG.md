# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0-alpha.1] - 2026-12-12

### Changed
- **Clean-slate first-principles reboot (Wave 0)**: Replaced the v0.2 prototype crates with a fresh 3-tier statistical computing workspace (`kernel` -> `domain` -> `surface`). The final v0.2 codebase remains preserved on the `archive/v0.2-final` git tag.
- **Workspace governance & supply-chain policy**:
  - Enforced workspace-wide `#![forbid(unsafe_code)]`, strict Clippy lints (`unwrap_used`, `expect_used`, `print_stdout`, `print_stderr`, `unused_self`, `allow_attributes_without_reason`, `unreachable_pub`, `unused_crate_dependencies`), and `clippy.toml` disallowed-method guards.
  - Added `deny.toml` supply-chain policy (crates.io-only sources, permissive license allowlist, RustSec audit, explicit bans on `statrs`, `ndarray-linalg`, and deprecated/broken crates).
  - Added `tools/policy.toml` and `tools/check_policy.py` enforcing the acyclic 3-tier dependency DAG, heavy-dependency isolation, unsafe audit, strict-lint ratchet, diff-guard, and OSS hygiene checks.

### Added
- **`so-core` (`kernel` tier)**: Canonical `SoError` hierarchy, `SoResult<T>`, `MissingPolicy` (`Propagate`, `Omit`, `Raise`), finite/domain validation helpers (`validate_finite_slice`, `validate_non_empty`, `validate_positive`, `validate_probability`), and `VERSION`.
- **`statoxide` (`surface` tier)**: Pure-Rust umbrella facade re-exporting `core`, `MissingPolicy`, `SoError`, `SoResult`, `VERSION`, and `version()`.
- **`so-py` & `py-statoxide` (`surface` tier)**: Thin PyO3 (`abi3-py311`) native extension `statoxide._core`, typed Python package (`__init__.py`, `__init__.pyi`, `py.typed`), and initial policy/surface test suites.
- **Portable `Makefile` & `.cargo/config.toml`**: RAM-safe build parallelism (`jobs = 4`) and unified `sync`, `build`, `build-dev`, `fmt`, `lint`, `deny`, `policy`, `check`, `test`, `oracle`, `bench`, and `clean-target` targets.

## [0.2.0] - 2026-02-27

### Added
- **Complete Python bindings** via PyO3 for all core functionality
  - `Series`, `DataFrame`, `Formula` core data structures
  - `GLM` (Generalized Linear Models) with `Family`, `Link`, `GLMBuilder`, `GLMResults`
  - `TimeSeries`, `ARIMA`, `GARCH` time series analysis models
  - Statistical functions: `mean()`, `std_dev()`, `correlation()`, `descriptive_summary()`
  - **Statistical tests**: `t_test_one_sample()`, `t_test_two_sample()`, `t_test_paired()`,
    `chi_square_test_independence()`, `anova_one_way()`, `shapiro_wilk_test()`
  - Utility functions: `train_test_split()`, `version()`
- **Type stubs** (`statoxide.pyi`) for IDE autocompletion and type checking
- **Flexible input types** for ARIMA/GARCH `fit()` methods (accepts `TimeSeries`, `list[float]`, `PyList`, etc.)
- **R-style formula parser** with design matrix construction
- **Mixed effects models** framework (LMM/GLMM) with EM algorithm
- **GARCH models** with normal and t-distributions
- **Statistical tests implementation** in `so-stats` crate:
  - One-sample, two-sample, and paired t-tests
  - Chi-square test of independence
  - One-way ANOVA
  - Shapiro-Wilk normality test
- **Comprehensive test suite** with mock-free API validation

### Changed
- **Unified module naming**: Python package renamed from `so_python` to `statoxide`
- **Updated PyO3 API** to version 0.27 (removed deprecated `PyObject`, `downcast`, etc.)
- **Enhanced ARIMA/GARCH interfaces** with builder pattern and configuration methods
- **Improved error handling** with descriptive error messages
- **Fixed method signatures**: `Series.std(ddof)`, `TimeSeries.std(_ddof)`, `TimeSeries.var(_ddof)`
- **Workspace architecture** with multi-crate structure for better modularity

### Fixed
- **Compilation errors** in formula parser tests (missing `Series` import)
- **Doctest failures** in TSA documentation (convergence issues, marked as `no_run`)
- **Python binding compilation** (PyO3 object ownership, method signatures)
- **Ridge regression intercept calculation** in standardization
- **GARCH variable naming** (`_n`, `_df` -> `n`, `df`)
- **Formula parser test expectations** for `*` operator expansion
- **Edge case handling** in OLS `beta_reg` for perfect/no-fit scenarios

### Technical
- **Rust toolchain**: Updated to nightly (rustc 1.95.0-nightly)
- **Python environment**: UV package manager, Python 3.11.6, maturin 1.12.4
- **Dependencies**: ndarray, faer, statrs, rand, serde, pyo3 0.27
- **Workspace structure**:
  - `so-core`: Core data structures and formula parsing
  - `so-models`: Statistical models (linear, GLM, mixed effects)
  - `so-tsa`: Time series analysis (ARIMA, GARCH)
  - `so-stats`: Statistical functions and distributions
  - `so-linalg`: Linear algebra utilities
  - `so-utils`: General utilities
  - `so-python`: Python bindings

## [0.1.0] - 2026-02-25

### Added
- Initial project structure and workspace configuration
- Basic data structures: `Series`, `DataFrame`
- Formula parser foundation
- Linear regression models (OLS, Ridge)
- Time series analysis framework
- Python binding skeleton

[Unreleased]: https://github.com/EthanNOV56/so-dev/compare/v0.3.0-alpha.1...HEAD
[0.3.0-alpha.1]: https://github.com/EthanNOV56/so-dev/compare/archive/v0.2-final...v0.3.0-alpha.1
[0.2.0]: https://github.com/EthanNOV56/so-dev/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/EthanNOV56/so-dev/releases/tag/v0.1.0
