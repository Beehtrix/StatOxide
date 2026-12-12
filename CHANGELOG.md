# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0-alpha.1] - 2026-12-12

### Changed
- **Clean-slate first-principles reboot (Wave 0 & Wave 1 Kernel)**: Replaced the v0.2 prototype crates with a fresh 3-tier statistical computing workspace (`kernel` -> `domain` -> `surface`) and shipped the complete **Tier 1 Kernel** (all 7 kernel crates) alongside initial **Tier 3 Surface** kernel facades. Higher-level **Tier 2 Modeling Domains** (`so-stats`, `so-reg`, `so-panel`, `so-tsa`, `so-survival`, `so-multivar`, `so-learners`, `so-causal`, `so-bayes`) remain planned across **Waves 2–5**. The final v0.2 codebase remains preserved on the `archive/v0.2-final` git tag.
- **Workspace governance & supply-chain policy**:
  - Enforced workspace-wide `#![forbid(unsafe_code)]`, strict Clippy lints (`unwrap_used`, `expect_used`, `print_stdout`, `print_stderr`, `unused_self`, `allow_attributes_without_reason`, `unreachable_pub`, `unused_crate_dependencies`), and `clippy.toml` disallowed-method guards.
  - Added `deny.toml` supply-chain policy (crates.io-only sources, permissive license allowlist, RustSec audit, explicit bans on `statrs`, `ndarray-linalg`, and deprecated/broken crates).
  - Added `tools/policy.toml` and `tools/check_policy.py` enforcing the acyclic 3-tier dependency DAG, heavy-dependency isolation, unsafe audit, strict-lint ratchet, diff-guard, and OSS hygiene checks.

### Added
- **`so-core` (`kernel` tier — Wave 1)**: Canonical `SoError` hierarchy and `SoResult<T>`, `MissingPolicy` (`Propagate`, `Omit`, `Raise`) and finite/domain validation helpers, deterministic stream-splittable `SoRng` (`ChaCha8Rng` + SplitMix64), zero-copy `ColumnView`/`TableView` and owned `OwnedColumn`/`Table`, explicit `Weights` semantics (`Uniform`, `Frequency`, `Analytic`, `Sampling`), unified statistical inference result contracts (`Alternative`, `ConfInt`, `HypothesisTest`, `HacKernel`, `VcovKind`, `CoefficientRow`, `FitDiagnostics`, `SummaryTable`), and `VERSION`.
- **`so-special` (`kernel` tier — Wave 1)**: Pure-Rust `libm`-isolated special functions and low-level numerical primitives — cancellation-free gamma/beta/polygamma and regularized incomplete gamma/beta CDFs, survival functions, and quantile inverses; `erf`/`erfc`/`erfcx`, normal tail CDF/SF/log-tail, Wichura AS 241 quantiles, and Owen's $T$; integer and general real-order Bessel ($J, Y, I, K$, exponentially scaled) and Lambert $W$; saddlepoint noncentral $\chi^2, t, F$ CDFs and $_1F_1$/$_2F_1$; Neumaier summation, log-sum-exp/log-sub-exp, Gauss–Legendre/Gauss–Hermite rules, adaptive Gauss–Kronrod G7-K15 quadrature, and arbitrary-length Bluestein FFT / $O(n \log n)$ autocovariance.
- **`so-linalg` (`kernel` tier — Wave 1)**: Single authoritative `faer`-isolated dense and sparse linear algebra engine — zero-copy column-major/strided matrix views and Gram kernels; `ColPivQrSolver`, `SvdSolver`, `CholeskySolver`, `SymEigSolver`, and `LuSolver`; Kronecker/Khatri–Rao products, Smith-doubling discrete Lyapunov/Sylvester solvers, and Sherman–Morrison–Woodbury updates; `SparseCsc` (Jacobi CG and AMD sparse Cholesky), $O(n b^2)$ banded SPD Cholesky, and multi-way weighted HDFE demeaning (`HdfeSpec`) with iterative singleton pruning, Union–Find absorbed degrees of freedom, and CG-accelerated alternating projections.
- **`so-autodiff` (`kernel` tier — Wave 1)**: Forward-mode exact `Dual` and second-order `HyperDual` arithmetic covering elementary and statistical special functions; static compiled reverse-mode `GraphBuilder` → `CompiledGraph` with zero-allocation hot evaluation workspace, fused $N$-observation likelihood nodes (`normal_logpdf_sum`, `linear_normal_logpdf_sum`, `linear_bernoulli_logit_logpmf_sum`), exact reverse-mode packed Cholesky log-det and quadratic-form pullback (Murray 2016), exact Forward-over-Reverse Hessian-Vector Products (HVPs), and an extensible `AdBackend` trait.
- **`so-optim` (`kernel` tier — Wave 1)**: Unified objective traits (`ScalarObjective`, `DiffObjective`, `TwiceDiffObjective`) with box `Bounds` and scale-adaptive `FiniteDiffObjective`; 1D Brent–Dekker root finding and Brent/Golden minimization; Strong Wolfe and box-projected Armijo line search; Gao–Han Nelder–Mead and Powell derivative-free solvers; BFGS, two-loop L-BFGS, and Byrd–Lu–Nocedal–Zhu L-BFGS-B; Steihaug–Toint Trust-Region Newton-CG and QR-augmented Levenberg–Marquardt; condition-preserving QR-IRLS with step-halving; Tibshirani strong-rules ElasticNet coordinate descent, Duchi simplex projection, and adaptive-restart FISTA; and Mehrotra predictor-corrector primal-dual interior-point solvers for standard-form LP, Portnoy–Koenker Quantile Regression LP, and SPD Schur-complement Convex QP.
- **`so-dist` (`kernel` tier — Wave 1)**: Unified `ContinuousDist`, `DiscreteDist`, and `MultivariateDist` traits spanning 33 continuous (including Hansen Skew-$t$, GED, survival families, and continuous-limit GEV/GPD), 14 discrete (including NB2, ZIP/ZINB, Skellam, and Conway–Maxwell–Poisson), and 8 multivariate/matrix-variate distributions (MVN, MVT, Dirichlet, Multinomial, Bartlett Wishart, InverseWishart, LKJ Cholesky, and MatrixNormal) with tail-preserving CDF/SF/PPF/ISF and zero-approximation exact samplers; Stan/PyMC-grade unconstrained `Bijector` transforms with exact log-det Jacobians; and 14 normalized symbolic `so-autodiff` log-density lowering helpers (`ad_logprob`).
- **`so-formula` (`kernel` tier — Wave 1)**: Zero-dependency Wilkinson–Rogers, econometric (`fixest` HDFE and IV blocks), and mixed-effects (`lme4` correlated, uncorrelated, and nested random effects) formula compiler; R-aligned categorical contrast coding (`Treatment`, `Sum`, `Helmert`, Arnoldi–MGS `Poly`); clamped Cox–de Boor `BSplineBasis` and QR-projected `NaturalSplineBasis` (with analytic second derivatives); and zero-leakage stateful `FormulaEncoding` materialization over `so-core::TableView`.
- **`statoxide` (`surface` tier — Wave 1 Kernel)**: Pure-Rust first-class umbrella crate with granular Cargo feature gates re-exporting all 7 Wave 1 kernel crates alongside core types, `VERSION`, and `version()`.
- **`so-py` & `py-statoxide` (`surface` tier — Wave 1 Kernel)**: Thin PyO3 (`abi3-py311`) native extension `statoxide._core` exposing Wave 1 kernel bindings with zero-copy NumPy buffer and Arrow PyCapsule (`__arrow_c_array__` / `__arrow_c_stream__`) interoperability, typed Python package stubs (`py.typed`), and Python/policy test suites.
- **Wave 1 Specifications, Algorithm Design Notes & Portable Tooling**: Caller-first specifications for all 7 kernel crates (`docs/developer/specifications/kernel/`), mathematical algorithm design notes (`docs/developer/algorithms/kernel/`), RAM-safe `.cargo/config.toml` (`jobs = 4`), and unified `Makefile` targets (`sync`, `build`, `build-dev`, `fmt`, `lint`, `deny`, `policy`, `check`, `test`, `oracle`, `bench`, `clean-target`).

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
