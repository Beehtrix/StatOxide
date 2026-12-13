# StatOxide Architecture Overview

StatOxide (`0.4.0`) is a first-principles statistical computing ecosystem built in **Rust as a first-class library**, paired with an ultra-thin zero-copy **Python `abi3-py311`** facade (`so-py`, with its Rust extension crate in `crates/so-py/` and Python packaging in `py-statoxide/`). All **18 crates** across the three-tier topology are shipped in `0.4.0`.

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

The diagram below shows the shipped 18-crate architecture across all three tiers (delivered across Waves 0–5 and shipped in `0.4.0`).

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
        tsa["so-tsa: ARIMA, Kalman, VAR/SVAR, GARCH/DCC"]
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

### Crate Responsibility Matrix (Shipped in `0.4.0`)

| Tier | Crate | Primary Responsibilities | Shipped Wave |
| :--- | :--- | :--- | :---: |
| `kernel` | `so-core` | `SoError`/`SoResult`, zero-copy `ColumnView`/`TableView` & `Weights`, `MissingPolicy`, deterministic stream-splittable `SoRng`, unified inference/covariance/summary contracts | W1 |
| `kernel` | `so-special` | Audited pure-Rust `libm`-backed special functions (gamma/beta/polygamma/erf/Bessel/Lambert $W$/Wright $\omega$/zeta/non-central tail CDFs & inverses, Gauss–Kronrod quadrature, Bluestein FFT); zero `statrs` | W1 |
| `kernel` | `so-linalg` | Single authoritative `faer` dense & sparse linalg backend (pivoted QR, SVD, Cholesky, LU, symmetric eigen, Lyapunov/Sylvester, Woodbury, CSC sparse CG/Cholesky, banded SPD, CG-accelerated weighted HDFE) | W1 |
| `kernel` | `so-autodiff` | Pure-Rust forward-mode `Dual`/`HyperDual` and static compiled reverse-mode `CompiledGraph` with fused likelihood nodes, Cholesky pullback, exact Forward-over-Reverse HVP, zero-alloc `EvalWorkspace`, and `ComputeBackend` trait | W1 |
| `kernel` | `so-optim` | Brent/Golden 1D solvers, Strong Wolfe/Armijo line search, Nelder–Mead/Powell, BFGS/L-BFGS/L-BFGS-B, Steihaug–Toint Trust-Region Newton-CG, QR Levenberg–Marquardt, QR-IRLS, Strong-Rules ElasticNet CD, FISTA, Mehrotra Interior-Point LP/Quantile LP/QP | W1 |
| `kernel` | `so-dist` | 55 probability distributions (33 continuous, 14 discrete, 8 multivariate/matrix-variate) with tail-preserving log-PDF/PMF, CDF/SF/PPF/ISF, moments, entropy, exact samplers, 9 unconstrained `Bijector` transforms, and `so-autodiff` log-density lowering | W1 |
| `kernel` | `so-formula` | R/Wilkinson formula AST, categorical contrasts (`Treatment`/`Sum`/`Helmert`/`Poly`), clamped B-splines & QR-projected natural cubic splines, HDFE blocks (`\| fe1 + fe2`), IV blocks (`\| (endo ~ inst)`), `lme4` mixed-effects random terms, and zero-leakage stateful `FormulaEncoding` | W1 |
| `domain` | `so-stats` | Descriptive & robust stats (`R1`–`R9`, $S_n$/$Q_n$, Huber), Box–Cox/Yeo–Johnson, entropy, correlation (Pearson/Spearman/Kendall/Somers' $D$/Chatterjee $\xi$/dCor/HSIC), parametric/normality/GoF/ANOVA & Tukey/Games–Howell/Dunnett, nonparametric/contingency/proportion/TOST tests, Cohen/Fleiss $\kappa$, meta-analysis, multiple testing (9 methods + Romano–Wolf), FFT-KDE, deterministic resampling, A/B experimentation (CUPED/Lin CUPAC/ratio/mSPRT/Lan–DeMets), Conformal Prediction | W2 |
| `domain` | `so-reg` | OLS/WLS/GLS/GLSAR/RLS/Rolling/Recursive LS, GLM (9 families, AME/MEM), GEE (QIC) & Beta Regression, Discrete/Count/Tobit/Heckman, Robust M/MM, QuantReg (interior-point LP), `lme4`-profiled MixedLM & AGQ GLMM, Ridge/ElasticNet/Debiased Lasso, LOWESS/KernelReg/Reinsch Splines/P-Spline GAM, unified HC0–HC4/HAC/Driscoll–Kraay/CGM multi-way Cluster/CR2/Wild Cluster Bootstrap SEs | W2 |
| `domain` | `so-panel` | Multi-way weighted HDFE Panel OLS/WLS (`fixest`-style formulas & nested-FE cluster DOF), Panel RE/FD/Between/Pooled, Hausman & Pesaran CD, Dynamic Panel GMM (Arellano–Bond/Blundell–Bond + Windmeijer SEs), IV (2SLS/LIML/Fuller/GMM/CUE/JIVE/UJIVE + CD/KP/AR/GMM $C$-statistics), Fama–MacBeth, SUR/3SLS, Staggered DiD (Callaway–Sant'Anna, Sun–Abraham, Borusyak–Jaravel–Spiess + HonestDiD), Synthetic Control/SDID/ASCM, Sharp/Fuzzy CCT RDD & CJM density test, Event Study | W3 |
| `domain` | `so-tsa` | ACF/PACF/CCF, Yule–Walker/Burg, BDS, Unit Root & Cointegration (ADF/KPSS/PP/DF-GLS/ZA/VR/EG/PO + DOLS/FMOLS/CCR), STL/MSTL/HP/BK/CF/Hamilton & Welch PSD, Durbin–Koopman Kalman Filter/Smoother/Simulation Smoother, UCM/DFM, ARIMA/SARIMAX/Auto-ARIMA/ETS/Theta, VAR/SVAR/VECM/Johansen/Local Projections, Markov Switching, ARCH/GARCH/EGARCH/GJR/TARCH/APARCH/FIGARCH/EWMA/DCC-GARCH (QML SEs), Realized Vol/Jump tests, Block/Stationary Bootstraps, SPA & MCS | W3 |
| `domain` | `so-learners` | Pure-Rust zero-FFI nuisance learners: weighted SVD Ridge, ElasticNet CV, Penalized Logit, Spline GAM, CART, Honest RF, GRF Regression/Quantile/Causal/IV Forests (BLB SEs), 256-bin Histogram GBDT + object-safe `Predictor`/`ProbPredictor`/`RegressorFactory`/`ClassifierFactory` traits | W4 |
| `domain` | `so-causal` | SCM/DAG (`CausalGraph` ADMG, $m$-separation, backdoor/frontdoor/IV/complete Shpitser–Pearl `ID` + Hedge certificates, 5 refuters, E-value, Cinelli–Hazlett & DML sensitivity bounds), Matching/IPW/AIPW/TMLE, DoubleML (PLR/PLIV/IRM/IIVM/DiD/DiD-CS/SSM/APO + Multiplier Bootstrap), Heterogeneous CATE (`LinearDml`, `SparseLinearDml`, `NonParamDml`, `CausalForestDml`, `DrLearner`, `RLearner`, S/T/X-Learners), `PolicyTree`, BLP/GATES/Qini/AUTOC | W4 |
| `domain` | `so-survival` | Kaplan–Meier (Greenwood/log-log CI, Brookmeyer–Crowley median, RMST), Nelson–Aalen, Fleming–Harrington, weighted/stratified Log-Rank & Trend test, Cox PH (Breslow/Efron/Exact ties, strata, time-varying Andersen–Gill, penalized Cox, Lin–Wei SEs, Schoenfeld/martingale residuals, `cox_zph_test`), Parametric AFT (6 families) & Royston–Parmar splines, Aalen–Johansen CIF & Fine–Gray competing risks, Fenwick Harrell/Uno $C$-index, IPCW Brier/IBS & time-dependent AUC | W5 |
| `domain` | `so-multivar` | PCA/RandomizedPCA/PPCA/SparsePCA, FastICA, NIPALS PLS, EFA (ML/PAF/MinRes + rotations), regularized CCA, `lavaan`-syntax Structural Equation Modeling (RAM analytic gradients, Satorra–Bentler robust SEs, MIs), Hotelling $T^2$/MANOVA/Box's $M$/Mardia/HZ, LDA/QDA, parallel GMM-EM, Ledoit–Wolf/OAS/Graphical Lasso, Elliptical/Archimedean/Vine Copulas, Extreme Value Theory (GEV/GPD/return levels/MRL/Hill/Pickands) | W5 |
| `domain` | `so-bayes` | Pure-Rust first-class PPL DSL (`ModelBuilder` &rarr; 3-tape `CompiledBayesModel`), Bijectors, Rayon-parallel dynamic multinomial NUTS/HMC/Slice/MH/SMC, Mean-Field & Full-Rank ADVI, multi-path Pathfinder, exact-HVP Laplace, rank-normalized $\hat{R}$, Bulk/Tail ESS, MCSE, HDI/ETI, BFMI, PSIS-LOO, WAIC, Stacking, Bayes Factors & Posterior Predictive Checks (PPC) | W5 |
| `surface` | `statoxide` | Pure-Rust first-class umbrella crate re-exporting all 16 kernel/domain crates & **753** curated `prelude` symbols behind granular Cargo features (`kernel`, `domain`, `full`, and 15 per-crate flags) | W1–W5 |
| `surface` | `so-py` | Independent ultra-thin PyO3 `abi3-py311` facade (`crates/so-py/` + `py-statoxide/`) exposing **535** unique symbols across **14** submodules + `statoxide.bayes_dsl.Model` (`so.bayes_dsl`), zero-copy NumPy buffer & Arrow PyCapsule interop, GIL-free Rust execution, and optional Python `NuisanceLearner` callback adapter | W1–W5 |

Dependency boundaries and forbidden crates are checked automatically by [tools/check_policy.py](../../../tools/check_policy.py) against [tools/policy.toml](../../../tools/policy.toml), while license and advisory rules are gated by [deny.toml](../../../deny.toml).

---

## 3. Data & Zero-Copy Memory Model

### Why There Is No Built-In DataFrame
StatOxide deliberately **does not** ship a toy DataFrame implementation. Both Rust and Python ecosystems already have mature tabular engines (Polars, Arrow, NumPy, Pandas). Duplicating tabular ETL creates maintenance drag and forces expensive data copies at library boundaries.

### Rust Zero-Copy Views (`so-core`)
All statistical estimators consume borrowed columnar or matrix views:
- **`ColumnView<'a>`**: Typed zero-copy borrowed column enum with four variants: `F64(&'a [f64])`, `I64(&'a [i64])`, `Bool(&'a [bool])`, and `Categorical { codes: &'a [i32], levels: &'a [String] }` (paired with serializable owned counterpart `OwnedColumn`).
- **`TableView<'a>`**: Insertion-order-preserving (`IndexMap`) named collection of equal-length `ColumnView<'a>` entries consumed directly by `so-formula` and tabular estimators (paired with owned `Table`).
- **Matrix views (`so-linalg`)**: Contiguous column-major or strided row-major `f64` slices wrapped directly as `faer::MatRef<'a, f64>` without copying whenever memory layout permits.
- **Missingness policy (`MissingPolicy`)**: Missing values (`NaN`, non-finite inputs, or negative categorical sentinel codes) are handled explicitly via `MissingPolicy::{Propagate, Omit, Raise}`—or model-native missing observation masks in Kalman state-space filtering—never silently coerced.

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
- **Extensible Learner Traits (`RegressorFactory` / `ClassifierFactory`):** `so-causal` interacts with nuisance estimators strictly through object-safe `Send + Sync` trait boundaries (`Predictor`, `ProbPredictor`, `RegressorFactory`, `ClassifierFactory`), allowing pure-Rust speed by default while enabling `so-py` to wrap user-provided Python estimators (e.g., scikit-learn compatible fit/predict callables) via a thin GIL-aware callback adapter when desired.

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
   - `.vcov(VcovKind)` — Post-estimation variance-covariance re-computation without refitting (classical, HC0–HC4, Newey-West/Parzen/Quadratic Spectral HAC, Driscoll-Kraay, one-way & multi-way cluster-robust, Bell-McCaffrey CR2, Wild Cluster Bootstrap).
   - `.diagnostics()` — Model-specific residuals, influence metrics, conditioning/rank flags, and goodness-of-fit tests.

### Natural Domain DSLs
Where linear tabular specs are unnatural, StatOxide provides first-class domain DSLs rather than contorting models into formula strings:
- **Causal Graph & Identification DSL (`so-causal`)**: Declarative DAG construction, `d`-separation queries, automatic backdoor/frontdoor/IV/`do`-calculus identification, and refutation pipelines.
- **Probabilistic Programming DSL (`so-bayes`)**: Declarative random-variable graph compiled onto `so-autodiff` with automatic support bijectors, prior/posterior predictive sampling, and ArviZ-grade trace diagnostics.

### Surface Synchronization Contract
All five vertical delivery waves (**Waves 1–5**, shipped in `0.4.0`) enforce strict surface parity:
1. Every kernel and domain crate ships with a first-class Rust API, rustdoc, unit tests, and offline integration/oracle tests.
2. `statoxide` exposes all 16 kernel and domain crates cleanly behind granular Cargo feature flags alongside **753** curated `prelude` symbols.
3. `so-py` exposes **535** unique Python symbols across **14** submodules plus `statoxide.bayes_dsl.Model` (`so.bayes_dsl`) over zero-copy NumPy/Arrow inputs, verified by AST-checked `.pyi` stubs (`py.typed`), **597 live oracle tests (0 xfail)**, and **5** `--release` benchmark scripts.
4. Zero statistical algorithms are implemented exclusively in `so-py`.

---

## Related Documentation

- [ADR-001: First-Principles Statistical Workspace](../decisions/ADR-001-first-principles-statistical-workspace.md)
- [Verification & Oracle Parity Framework](verification-and-oracles.md)
- [Crate Specifications](../specifications/README.md)
- [Algorithm Design Notes](../algorithms/README.md)
- [Developer Documentation](../README.md)
