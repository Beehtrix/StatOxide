# StatOxide Architecture Overview

StatOxide (`0.3.0-alpha.1`) is a first-principles statistical computing ecosystem built in **Rust as a first-class library**, paired with an ultra-thin zero-copy **Python `abi3-py311`** facade (`so-py`, with its Rust extension crate in `crates/so-py/` and Python packaging in `py-statoxide/`).

This document defines the three-tier 18-crate topology, the zero-copy columnar data and Python interop model, the single-engine numerical and automatic differentiation architecture, and the unified API & surface synchronization contract.

---

## 1. Three-Tier Statistical Computing Architecture

StatOxide enforces a strict acyclic **three-tier** hierarchy:

```text
Kernel (kernel)  ──▶  Modeling Domains (domain)  ──▶  Surfaces (surface)
```

- **Kernel (`kernel`, 7 crates):** Reusable mathematical, numerical, probabilistic, optimization, autodiff, formula, and zero-copy view primitives. Kernel crates never depend on modeling domains or language surfaces.
- **Modeling Domains (`domain`, 9 crates):** Cohesive statistical, econometric, time-series, survival, multivariate, nuisance-learning, causal-inference, and Bayesian PPL domains. Domain crates depend on `kernel` and only explicitly whitelisted peer `domain` edges declared in [tools/policy.toml](../../../tools/policy.toml).
- **Surfaces (`surface`, 2 crates):** Public distribution interfaces—`statoxide` (pure-Rust umbrella crate with granular Cargo features) and `so-py` (`crates/so-py/` + `py-statoxide/`, thin zero-copy PyO3 `abi3-py311` facade). Both are **independent sibling surfaces** binding directly to `kernel` and `domain` crates (neither depends on the other), and neither contains statistical math of its own.

---

## 2. 18-Crate Dependency DAG

The diagram below shows the target 18-crate architecture across all waves (Wave 0 bootstraps the workspace, policy gates, and surface/core skeleton; Waves 1–5 populate each crate vertically).

```mermaid
flowchart TD
    subgraph K["Tier 1: Kernel (kernel)"]
        core["so-core: Views, Errors, RNG, Traits"]
        special["so-special: Audited libm Special Functions"]
        linalg["so-linalg: Native faer Dense/Sparse Linalg"]
        autodiff["so-autodiff: Static Graph AD + HVP"]
        optim["so-optim: L-BFGS-B, TR, IRLS, CD, IPM LP/QP"]
        dist["so-dist: Distributions & Bijector Supports"]
        formula["so-formula: R/Wilkinson Formula & Design Matrix"]

        core --> special
        core --> linalg
        core --> autodiff
        linalg --> optim
        autodiff --> optim
        special --> dist
        linalg --> dist
        core --> formula
        linalg --> formula
    end

    subgraph D["Tier 2: Modeling Domains (domain)"]
        stats["so-stats: Tests, A/B, CUPED, mSPRT, Conformal"]
        reg["so-reg: OLS/GLM/GEE/Discrete/QuantReg/Mixed/GAM"]
        panel["so-panel: HDFE, IV/GMM, Staggered DiD, SDID, RDD"]
        tsa["so-tsa: ARIMA, Kalman, VAR/SVAR, GARCH/MIDAS/DCC"]
        survival["so-survival: KM, Cox PH, AFT, Fine-Gray"]
        multivar["so-multivar: PCA, EFA/CFA, SEM, GMM, Copulas, EVT"]
        learners["so-learners: Pure-Rust RF, GRF, Histogram GBDT"]
        causal["so-causal: SCM/DAG, TMLE, DoubleML, CATE, Policy"]
        bayes["so-bayes: Pure-Rust PPL, NUTS/SMC, ADVI, ArviZ"]

        dist --> stats
        linalg --> stats

        formula --> reg
        optim --> reg
        dist --> reg
        stats --> reg

        formula --> panel
        optim --> panel
        reg --> panel

        linalg --> tsa
        optim --> tsa
        dist --> tsa
        stats --> tsa

        formula --> survival
        optim --> survival
        dist --> survival

        linalg --> multivar
        optim --> multivar
        dist --> multivar

        linalg --> learners
        optim --> learners
        core --> learners

        learners --> causal
        reg --> causal
        stats --> causal
        optim --> causal

        autodiff --> bayes
        dist --> bayes
        optim --> bayes
        stats --> bayes
    end

    subgraph S["Tier 3: Surfaces (surface — independent siblings)"]
        rust_facade["statoxide: Pure-Rust Umbrella Crate"]
        py_facade["so-py: Thin PyO3 abi3-py311 + Arrow/NumPy Facade"]

        stats --> rust_facade
        reg --> rust_facade
        panel --> rust_facade
        tsa --> rust_facade
        survival --> rust_facade
        multivar --> rust_facade
        learners --> rust_facade
        causal --> rust_facade
        bayes --> rust_facade

        stats --> py_facade
        reg --> py_facade
        panel --> py_facade
        tsa --> py_facade
        survival --> py_facade
        multivar --> py_facade
        learners --> py_facade
        causal --> py_facade
        bayes --> py_facade
    end
```

> **Sibling & Isolation Guarantees (enforced by [tools/policy.toml](../../../tools/policy.toml)):** `statoxide` and `so-py` are enforced as `independent_siblings`—`so-py` binds directly to `kernel` and `domain` crates rather than routing through `statoxide`. `so-core` has zero workspace dependencies and no `build.rs`. Heavy dependencies are strictly isolated: `libm` → `so-special`, `faer` → `so-linalg`, and `pyo3`/`numpy` → `so-py`.

### Crate Responsibility Matrix

| Tier | Crate | Primary Responsibilities | Target Wave |
| :--- | :--- | :--- | :---: |
| `kernel` | `so-core` | `SoError`/`SoResult`, zero-copy `ColumnView`/`TableView` & validity masks, deterministic `SoRng`, unified model/result/covariance traits | W0 / W1 |
| `kernel` | `so-special` | Audited pure-Rust `libm`-backed special functions (gamma/beta/polygamma/erf/Bessel/non-central tail CDFs & inverses, stable log-sum-exp); zero `statrs` | W1 |
| `kernel` | `so-linalg` | Single authoritative `faer` dense & sparse linalg backend (pivoted QR, SVD, Cholesky/LDLT, Bunch-Kaufman, eigen, CSC/CSR solvers, sandwich contractions) | W1 |
| `kernel` | `so-optim` | L-BFGS / L-BFGS-B, Trust-Region Newton/Dogleg, IRLS, Active-Set Coordinate Descent, Brent/Nelder-Mead, Mehrotra Interior-Point LP/QP | W1 / W2 |
| `kernel` | `so-dist` | Continuous, discrete & multivariate probability distributions (log-PDF/PMF, CDF/SF/ICDF, entropy, moments, exact sampling, support/bijector metadata) | W1 |
| `kernel` | `so-formula` | R/Wilkinson formula AST, categorical contrasts, spline/polynomial terms, HDFE blocks (`\| fe1 + fe2`), IV blocks (`\| endo ~ inst`), mixed-effects random terms | W1 |
| `kernel` | `so-autodiff` | Pure-Rust static compiled computation graph, forward/reverse AD & Hessian-vector products (HVP), pre-allocated zero-alloc hot buffers, extensible backend trait | W5 |
| `domain` | `so-stats` | Descriptive & robust stats, parametric & nonparametric tests, ANOVA, exact/contingency tests, power analysis, A/B testing (CUPED/CUPAC, mSPRT), multiple testing (Bonferroni/Holm/BH/BY/Romano-Wolf), bootstrap/permutation resampling, Conformal Prediction | W1 |
| `domain` | `so-reg` | OLS/WLS/GLS/GLSAR, GLM/GEE, Discrete Choice (Logit/Probit/MNLogit/Ordered/ZI/Hurdle), Robust M/MM, QuantReg (interior-point LP), MixedLM/GLMM, Penalized + Debiased Lasso, Nonparam/GAM, unified HC0–HC3/HAC/Driscoll-Kraay/multi-way Cluster SEs | W1 |
| `domain` | `so-panel` | Multi-way HDFE (`fixest`-grade, including PPMLHDFE), Panel FE/RE/FD/Between, 2SLS/LIML/Fuller/GMM/CUE, Fama-MacBeth, SUR, Staggered DiD (Callaway-Sant'Anna, Sun-Abraham, Borusyak-Jaravel-Spiess), Synthetic Control & SDID, Sharp/Fuzzy RDD, Event Study | W2 |
| `domain` | `so-tsa` | ARIMA/SARIMAX/Auto-ARIMA, Kalman Filter/Smoother & State-Space MLE, ETS/UCM/DFM/Markov-Switching, VAR/SVAR/VECM/Johansen/Local Projections, STL/MSTL/HP, Unit Root & Cointegration, ARCH/GARCH/EGARCH/GJR/TARCH/APARCH/FIGARCH/MIDAS/DCC-GARCH, Realized Vol, TS Bootstrap & MCS | W2 |
| `domain` | `so-survival` | Kaplan-Meier, Nelson-Aalen, weighted/stratified Log-Rank, Cox PH (Breslow/Efron ties, strata, time-varying covariates, penalized Cox, Schoenfeld/martingale residuals), Parametric AFT, Fine-Gray competing risks | W3 |
| `domain` | `so-multivar` | PCA/PPCA/SparsePCA, EFA/CFA, CCA, Structural Equation Modeling (SEM), GMM/EM, MANOVA, Elliptical/Archimedean/Vine Copulas, Extreme Value Theory (GEV/GPD/POT) | W3 |
| `domain` | `so-learners` | Pure-Rust zero-FFI nuisance learners: CV Penalized Linear, Splines/Basis, CART, Honest RF, GRF Causal/Quantile/IV Forests, Histogram GBDT + extensible `NuisanceLearner` trait | W3 |
| `domain` | `so-causal` | SCM/DAG (`d`-separation, backdoor/frontdoor/IV/`do`-calculus ID, refuters, E-value, Cinelli-Hazlett), Matching/IPW/AIPW/TMLE, DoubleML (PLR/PLIV/IRM/IIVM/DiD/SSM), Heterogeneous CATE (Linear/Sparse/NonParam/CausalForest DML, DR/OrthoForest/Meta-learners), PolicyTree, BLP/GATES | W4 |
| `domain` | `so-bayes` | Pure-Rust first-class PPL DSL, Bijectors, Rayon-parallel NUTS/HMC/Slice/MH/SMC, Mean-Field & Full-Rank ADVI, Pathfinder, Laplace, rank-normalized $\hat{R}$, Bulk/Tail ESS, MCSE, BFMI, PSIS-LOO, WAIC, Posterior Predictive Checks (PPC) | W5 |
| `surface` | `statoxide` | Pure-Rust first-class umbrella crate re-exporting unified APIs with granular Cargo features (`stats`, `reg`, `panel`, `tsa`, `survival`, `multivar`, `learners`, `causal`, `bayes`, `full`) | W0–W5 |
| `surface` | `so-py` | Independent ultra-thin PyO3 `abi3-py311` facade (`crates/so-py/` + `py-statoxide/`) binding directly to kernel/domain crates with zero-copy NumPy buffer & Arrow PyCapsule interop, GIL-free Rust execution, and optional Python `NuisanceLearner` callback adapter | W0–W5 |

Dependency boundaries and forbidden crates are checked automatically by [tools/check_policy.py](../../../tools/check_policy.py) against [tools/policy.toml](../../../tools/policy.toml), while license and advisory rules are gated by [deny.toml](../../../deny.toml).

---

## 3. Data & Zero-Copy Memory Model

### Why There Is No Built-In DataFrame
StatOxide deliberately **does not** ship a toy DataFrame implementation. Both Rust and Python ecosystems already have mature tabular engines (Polars, Arrow, NumPy, Pandas). Duplicating tabular ETL creates maintenance drag and forces expensive data copies at library boundaries.

### Rust Zero-Copy Views (`so-core`)
All statistical estimators consume borrowed columnar or matrix views:
- **`ColumnView<'a, T>`**: Borrowed contiguous slice (`&'a [T]`) plus an optional bit-packed validity mask (`ValidityMask<'a>`) and logical metadata (column name, categorical dictionary/levels).
- **`TableView<'a>`**: Named collection of length-aligned `ColumnView`s consumed directly by `so-formula` and tabular estimators.
- **Matrix views (`so-linalg`)**: Contiguous column-major or row-major `f64` slices wrapped directly as `faer::MatRef<'a, f64>` without copying whenever memory layout permits.
- **Missingness policy**: Missing values (`null` masks, `NaN`, or non-finite inputs) are handled explicitly via configured `MissingPolicy` (`Error`, `DropListwise`, or model-native handling such as Kalman missing observations)—never silently coerced.

### Python Zero-Copy Interop (`so-py` / `py-statoxide/`)
`so-py` targets **`abi3-py311`** for broad wheel compatibility across Python 3.11+ without per-minor-version rebuilds:
1. **NumPy Buffer Protocol**: Contiguous 1D/2D `float64`/`int64`/`bool` NumPy arrays are borrowed zero-copy into Rust views; non-contiguous slices or non-`f64` numeric dtypes perform a single explicit conversion at the boundary.
2. **Arrow PyCapsule Interface (`__arrow_c_array__` / `__arrow_c_stream__`)**: Any Arrow-compatible Python table or series—**Polars, PyArrow, or Arrow-backed Pandas**—transfers column buffers and null bitmaps directly across the C Data Interface with zero copies and **zero Python-side PyArrow runtime dependency**.
3. **GIL Release & Rayon Parallelism**: Immediately after borrowing immutable pointers/slices from Python buffers, `so-py` releases the Python GIL so Rust numerical kernels and Rayon worker pools run with full multi-core concurrency.

---

## 4. Numerical, Optimization & Automatic Differentiation Architecture

### 4.1 Single Authoritative Linear Algebra (`so-linalg`)
- Built natively on **`faer`** for both dense and sparse (CSC/CSR) linear algebra.
- Eliminates `ndarray↔faer` marshaling copies and avoids fragile system BLAS/LAPACK (`openblas-src`/`mkl`) binary dependencies across Linux, macOS, and Windows.
- Standardizes numerically stable factorizations across every domain: column-pivoted QR and SVD for rank-revealing regression, Cholesky/LDLT with fallback diagnostics for symmetric positive-definite matrices, sparse direct/iterative solvers for HDFE and mixed models, and specialized sandwich/cluster matrix contractions.

### 4.2 Audited Pure-Rust Special Functions (`so-special`)
- Pure-Rust implementations backed by `libm` following Cephes/Boost-grade asymptotic expansions, continued fractions, and rational approximations.
- Designed explicitly for statistical tail accuracy (log-space CDF/SF evaluations, extreme-quantile inversions, non-central $t$/$\chi^2$/$F$ distributions, digamma/trigamma/polygamma derivatives for MLE/GLM/Bayes).
- Zero dependency on `statrs`.

### 4.3 Dual-Track Optimization & Automatic Differentiation (`so-optim` + `so-autodiff`)
Different statistical families have fundamentally different computational profiles; StatOxide uses two complementary tracks rather than forcing one suboptimal abstraction onto every model:

| Track | Crates | Target Domains | Mechanism |
| :--- | :--- | :--- | :--- |
| **Track A: Hand-Derived Analytic Optimization** | `so-optim` + `so-linalg` | `so-reg`, `so-panel`, `so-tsa`, `so-survival`, `so-multivar` | Closed-form analytic scores, Fisher information, and Hessians paired with L-BFGS-B, Trust-Region, IRLS, Active-Set Coordinate Descent, and Mehrotra Interior-Point LP/QP. Maximum speed and exact curvature control. |
| **Track B: Compiled Static-Graph AD** | `so-autodiff` + `so-optim` | `so-bayes` (NUTS/HMC/ADVI/Pathfinder/Laplace) & user-defined likelihoods | Pure-Rust static computation graph compiled once before sampling/optimization; supports forward mode, reverse mode, and Hessian-vector products (HVP) executing over pre-allocated zero-allocation hot buffers across Rayon parallel chains. Exposes a clean execution backend trait to enable future SIMD/GPU backends without changing the PPL DSL. |

### 4.4 Dual-Mode Nuisance Learners (`so-learners` + `so-py`)
- **Pure-Rust First-Class Learners (`so-learners`)**: Cross-validated penalized regression, splines/basis expansions, CART, Honest Random Forests, Generalized Random Forests (Causal/Quantile/IV Forests), and Histogram GBDT written in 100% pure Rust (zero C++ FFI).
- **Extensible `NuisanceLearner` Trait**: `so-causal` interacts with nuisance estimators strictly through a trait boundary, allowing pure-Rust speed by default while enabling `so-py` to wrap user-provided Python estimators (e.g., scikit-learn compatible fit/predict callables) via a thin GIL-aware adapter when desired.

---

## 5. Unified API Paradigm & Surface Synchronization

### Unified Estimator Lifecycle (Rust & Python)
Classical, econometric, panel, time-series, survival, and multivariate estimators share a consistent, predictable first-principles lifecycle across both Rust (`statoxide`) and Python (`so-py`):

1. **Immutable Model Specification (`ModelSpec`)**: Configured via builder methods or options structs; supports **dual entry**:
   - **Formula entry**: R/Wilkinson formula string + `TableView` (Rust) or Polars/Pandas/PyArrow table (Python).
   - **Array/Matrix entry**: Direct design matrix $X$, response $y$, optional weights/offsets/clusters/fixed-effects.
2. **Estimation (`.fit(...)`)**: Consumes immutable data views and returns a typed `SoResult<FittedResult>` (never mutating caller buffers).
3. **Uniform Result & Inference Interface**:
   - `.summary()` — Structured summary table (text/markdown/JSON/structured fields) with coefficients, standard errors, test statistics, $p$-values, confidence intervals, and fit criteria.
   - `.predict(...)` — Point predictions, linear predictors, and confidence/prediction intervals on new data.
   - `.conf_int(alpha)` — Exact or asymptotic confidence intervals.
   - `.vcov(VcovKind)` — Post-estimation variance-covariance re-computation without refitting (classical, HC0–HC3, Newey-West/Bartlett/Parzen HAC, Driscoll-Kraay, one-way & multi-way cluster-robust).
   - `.diagnostics()` — Model-specific residuals, influence metrics, conditioning/rank flags, and goodness-of-fit tests.

### Natural Domain DSLs
Where linear tabular specs are unnatural, StatOxide provides first-class domain DSLs rather than contorting models into formula strings:
- **Causal Graph & Identification DSL (`so-causal`)**: Declarative DAG construction, `d`-separation queries, automatic backdoor/frontdoor/IV/`do`-calculus identification, and refutation pipelines.
- **Probabilistic Programming DSL (`so-bayes`)**: Declarative random-variable graph compiled onto `so-autodiff` with automatic support bijectors, prior/posterior predictive sampling, and ArviZ-grade trace diagnostics.

### Surface Synchronization Contract
Every vertical delivery wave (**Waves 1–5**) enforces strict surface parity:
1. Domain crate ships with full Rust API, rustdoc, and offline oracle parity tests.
2. `statoxide` exposes the domain cleanly behind its matching Cargo feature flag.
3. `so-py` exposes the matching thin Python facade over zero-copy NumPy/Arrow inputs and runs end-to-end Python parity & benchmark checks.
4. No statistical algorithm is ever implemented exclusively in `so-py`.

---

## Related Documentation

- [ADR-001: First-Principles Statistical Workspace](../decisions/ADR-001-first-principles-statistical-workspace.md)
- [Verification & Oracle Parity Framework](verification-and-oracles.md)
- [Crate Specifications](../specifications/README.md)
- [Algorithm Design Notes](../algorithms/README.md)
- [Developer Documentation](../README.md)
