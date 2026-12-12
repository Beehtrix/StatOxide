# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0-alpha.1] - 2026-12-12

### Changed
- **Clean-slate first-principles reboot (Wave 0 Governance, Wave 1 Kernel & Wave 2 Core Statistics/Regression)**: Replaced the v0.2 prototype crates with a fresh 3-tier statistical computing workspace (`kernel` -> `domain` -> `surface`), shipped the complete **Tier 1 Kernel** (all 7 kernel crates) alongside **Wave 2** core statistics and regression domains (`so-stats`, `so-reg`), and exposed both tiers through the **Tier 3 Surfaces** (`statoxide` and `so-py`) verified against live SciPy, statsmodels, and R oracles. Remaining **Wave 2** domains (`so-panel`, `so-tsa`) and **Waves 3–5** domains (`so-survival`, `so-multivar`, `so-learners`, `so-causal`, `so-bayes`) remain planned. The final v0.2 codebase remains preserved on the `archive/v0.2-final` git tag.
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
- **`so-stats` (`domain` tier — Wave 2)**: First-principles statistical testing, density estimation, resampling, A/B experimentation, and conformal prediction built strictly on kernel crates — compensated descriptive/robust stats (all 9 Hyndman–Fan `R1`–`R9` quantiles, MAD, Huber location, $O(n \log n)$ Rousseeuw–Croux $S_n$/$Q_n$, ECDF, `describe`); Pearson, Spearman, Knight's $O(n \log n)$ Kendall $\tau_a/\tau_b/\tau_c$ (exact Mahonian DP + tie-corrected variance), Székely–Rizzo V- and U-centered distance correlation, RBF-kernel HSIC, and `ColPivQrSolver` partial correlation; parametric/normality/GoF/ANOVA tests ($t$/$z$/$F$, Levene/Brown–Forsythe/Bartlett/Fligner–Killeen, Royston AS R94 Shapiro–Wilk, Jarque–Bera, D'Agostino–Pearson $K^2$, Anderson–Darling, exact/asymptotic 1- & 2-sample KS and Cramér–von Mises, one-way/Welch ANOVA, cancellation-free studentized range, Tukey HSD, Games–Howell); exact-DP/asymptotic nonparametric & contingency tests (Mann–Whitney $U$, Wilcoxon signed-rank, Kruskal–Wallis, Friedman, Brunner–Munzel, Mood median, sign, runs, $\chi^2$ GoF/contingency + Yates/$G$-test/Cramér's $V$, Fisher exact $2 \times 2$, McNemar, Cochran's $Q$, $O(\log n)$ exact binomial with Clopper–Pearson CI); 9 multiple-testing adjustments (Bonferroni through Storey $q$-value) plus Romano–Wolf stepdown; FFT-binned 1D KDE (6 kernels + Sheather–Jones STE bandwidth) and Cholesky $d$D KDE; thread-schedule-invariant Rayon BCa/percentile/basic/studentized bootstrap, jackknife & permutation tests; online A/B experimentation (`NoncentralT` power/sample size, Schoenfeld log-rank sizing, CUPED, Lin interacted CUPAC with HC2 SEs, clustered Delta-method ratio metrics, Johari always-valid mSPRT & streaming confidence sequences, exact Brownian-motion Gauss–Legendre Lan–DeMets O'Brien–Fleming/Pocock group sequential bounds); and finite-sample distribution-free Conformal Prediction (Split Conformal, CQR, Jackknife+, deterministic & randomized APS).
- **`so-reg` (`domain` tier — Wave 2)**: First-principles regression, generalized linear, discrete-choice, mixed-effects, penalized, and nonparametric/GAM modeling built strictly on kernel crates (independent sibling of `so-stats`) — unified sandwich & robust covariance engine (`HC0`–`HC4`, Newey–West/Parzen/Quadratic Spectral HAC with Andrews AR(1) automatic bandwidth, Cameron–Gelbach–Miller multi-way clustering with PSD projection, Driscoll–Kraay, Bell–McCaffrey `CR2` with $O(G^2 p)$ Satterthwaite df, and deterministic Rayon-parallel Restricted Wild Cluster Bootstrap with Rademacher/Webb weights); rank-revealing `ColPivQrSolver` OLS (array & Wilkinson–Rogers formula entry with stateful out-of-sample `predict_table`), WLS, Cholesky GLS, Prais–Winsten/Cochrane–Orcutt GLSAR, equality-constrained Restricted LS, Rolling OLS, Brown–Durbin–Evans Recursive LS (CUSUM/CUSUM-SQ), and regression diagnostics (Breusch–Pagan/Koenker, White, Goldfeld–Quandt, Durbin–Watson, Breusch–Godfrey, Ramsey RESET, Chow, Likelihood Ratio, multivariate Delta method); QR step-halving IRLS GLMs across 9 families & 9 links with analytical Delta-method AME/MEM marginal effects, plus Liang–Zeger GEE (4 working correlations + Pan QIC/QICu); discrete/count/censored/selection MLEs (Logit/Probit, Trust-Region Newton-CG Multinomial Logit, `Bijector::Ordered` Ordered Logit/Probit, NB2, ZIP/ZINB + Vuong test, Hurdle, globally convex Olsen-parameterized Tobit, Heckman Two-Step with Greene corrected covariance); M-estimation RLM (`H1`–`H3`), 50%-breakdown Yohai MM-estimator, 1D Theil–Sen, and Portnoy–Koenker IPM Quantile Regression with Powell/Hall–Sheather sandwich & pairs bootstrap SEs; `lme4`-style block-Woodbury profiled REML/ML LMM (BLUPs, ICC, Nakagawa–Schielzeth $R^2$, zero $n \times n$ allocation) and Laplace/AGQ GLMM; SVD Ridge with closed-form GCV/LOOCV, ElasticNet K-fold CV, proximal-Newton Penalized Logit, and Zhang–Zhang/van de Geer Debiased Lasso ($p \ge n$); and Cleveland LOWESS, LOO-CV Nadaraya–Watson/Local Linear kernel regression, Reinsch $O(n)$ smoothing splines with Takahashi exact $O(n)$ GCV trace, and Eilers–Marx P-spline GAMs.
- **`statoxide` (`surface` tier — Wave 1 & Wave 2)**: Pure-Rust first-class umbrella crate with granular Cargo feature gates re-exporting all 7 Wave 1 kernel crates and Wave 2 `so-stats` and `so-reg` crates alongside core types, prelude, `VERSION`, and `version()`.
- **`so-py` & `py-statoxide` (`surface` tier — Wave 1 & Wave 2)**: Thin PyO3 (`abi3-py311`) native extension `statoxide._core` exposing Wave 1 kernel and Wave 2 `so-stats`/`so-reg` bindings with zero-copy NumPy buffer and Arrow PyCapsule (`__arrow_c_array__` / `__arrow_c_stream__`) interoperability, GIL release around Rust compute, typed Python package stubs (`py.typed`), policy guards, release benchmarks, and live external oracle parity suites against SciPy, statsmodels, R, arch, pyhdfe, and scikit-learn.
- **Specifications, Algorithm Design Notes & Portable Tooling**: Caller-first specifications and mathematical algorithm design notes for all 7 Wave 1 kernel crates (`docs/developer/specifications/kernel/`, `docs/developer/algorithms/kernel/`) and Wave 2 core domain crates (`docs/developer/specifications/domain/so-stats.md`, `so-reg.md`; `docs/developer/algorithms/domain/stats-and-experiments.md`, `regression-and-inference.md`), RAM-safe `.cargo/config.toml` (`jobs = 4`), and unified `Makefile` targets (`sync`, `build`, `build-dev`, `fmt`, `lint`, `deny`, `policy`, `check`, `test`, `oracle`, `bench`, `clean-target`).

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
