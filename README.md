<p align="center">
  <img src="assets/logo.png" width="280" alt="StatOxide Logo">
</p>

<h1 align="center">StatOxide</h1>

<p align="center">
  <strong>First-principles statistical computing in Rust, with an ultra-thin zero-copy Python facade.</strong>
</p>

<p align="center">
  <em>MIT OR Apache-2.0 &bull; Rebooting cleanly at <code>0.3.0-alpha.1</code> &bull; Rust First-Class + Python <code>abi3-py311</code></em>
</p>

---

> [!NOTE]
> **Wave 1 — Complete Numerical & Statistical Kernel (`0.3.0-alpha.1`):** StatOxide is undergoing a first-principles architectural reboot with a permanent zero-legacy policy. Legacy `v0.2` is preserved on git tag `archive/v0.2-final`.
>
> **Wave 1** ships the complete **Tier 1 Kernel** (`so-core`, `so-special`, `so-linalg`, `so-autodiff`, `so-optim`, `so-dist`, `so-formula`), the **`statoxide`** pure-Rust kernel facade, and **`so-py`** zero-copy NumPy & Arrow PyCapsule bindings. Higher-level **Tier 2 Modeling Domains** roll out vertically across **Waves 2–5** (see the [Capability Matrix](#capability-matrix--roadmap) below).

---

## Why StatOxide?

Statistical computing today is fragmented across slow scripting loops, brittle C/Fortran BLAS bindings, inconsistent APIs, and ecosystem silos across SciPy, statsmodels, linearmodels, arch, lifelines, DoWhy/DoubleML/EconML, PyMC, and R.

**StatOxide** is designed from first principles around four core pillars:

1. **Rust First-Class + Ultra-Thin Zero-Copy Python Facade**
   - **`statoxide`** is a native, pure-Rust umbrella crate with granular Cargo feature flags—not merely an internal PyO3 backend.
   - **`so-py`** (`crates/so-py/` + `py-statoxide/`) is an independent thin `abi3-py311` Python facade binding directly to kernel/domain crates and supporting **zero-copy NumPy buffers** and the **Arrow PyCapsule Protocol** (`__arrow_c_array__` / `__arrow_c_stream__`) for direct interoperability with **NumPy, Polars, Pandas, and PyArrow**. No toy built-in DataFrame.
2. **Unified First-Principles API Paradigm**
   - Consistent ergonomics across Rust and Python: immutable `ModelSpec` builders, dual **Formula / Array** entry, and typed `FittedResult` objects providing uniform `.summary()`, `.predict()`, `.conf_int()`, `.vcov(kind)` (classical, HC0–HC3, HAC, cluster), and diagnostics.
   - Natural domain DSLs where tabular model specs do not fit: structural Causal DAGs (`so-causal`) and a pure-Rust Bayesian Probabilistic Programming DSL (`so-bayes`).
3. **Single-Engine Pure-Rust Numerical Stack**
   - **Linear Algebra (`so-linalg`):** Single authoritative dense & sparse core built natively on [`faer`](https://github.com/sarah-quinones/faer-rs) — zero `ndarray↔faer` copy loops and zero system BLAS/LAPACK linking headaches.
   - **Special Functions (`so-special`):** Audited pure-Rust `libm`-backed Cephes/Boost-grade implementations (zero `statrs`).
   - **Dual-Track Optimization & AD (`so-optim` + `so-autodiff`):** Hand-derived analytic gradients with pure-Rust solvers (L-BFGS-B, Trust-Region, IRLS, Coordinate Descent, Mehrotra Interior-Point LP/QP) for classical/econometric/TSA/survival models, paired with a compiled static computation graph (forward/reverse AD + HVP, zero-allocation hot buffers, Rayon parallel chains, extensible backend trait) for Bayesian PPL.
   - **Pure-Rust Nuisance Learners (`so-learners`):** Penalized linear/CV, splines/GAM, Honest RF, GRF Causal/Quantile/IV Forests, and Histogram GBDT in 100% pure Rust (zero C++ FFI), plus a `NuisanceLearner` trait supporting optional Python estimator callbacks via `so-py`.
4. **Mature-Ecosystem Oracle Verification**
   - Every statistical domain is benchmarked and numerically validated against authoritative external oracles: **NIST StRD**, **Python** (`scipy`, `statsmodels`, `linearmodels`, `arch`, `lifelines`, `dowhy`, `econml`, `doubleml`, `pymc`, `arviz`), **R** (`stats`, `MASS`, `sandwich`, `lmtest`, `fixest`, `survival`, `nlme`, `mgcv`, `rugarch`, `did`, `grf`, `rdrobust`, `lavaan`), and **Stata** golden vectors.

---

## Architecture Overview

StatOxide organizes **18 orthogonal crates** into a strict acyclic **3-tier** statistical computing hierarchy:

```text
Kernel (kernel)  ──▶  Modeling Domains (domain)  ──▶  Surfaces (surface)
   7 crates                   9 crates                     2 crates
```

See [docs/developer/architecture/overview.md](docs/developer/architecture/overview.md) for the full dependency DAG, zero-copy memory architecture, and surface synchronization contract, and [ADR-001](docs/developer/decisions/ADR-001-first-principles-statistical-workspace.md) for architectural rationale.

---

## Capability Matrix & Roadmap

StatOxide ships in **vertical closed-loop waves (W0 → W5)**: each wave delivers Rust first-class APIs, `statoxide` feature re-exports, `so-py` zero-copy Python bindings, mature-ecosystem oracle parity, and performance benchmarks.

### Tier 1 — Kernel (`kernel`)

| Crate | Scope | Target Wave | Current Status |
| :--- | :--- | :---: | :--- |
| `so-core` | Typed `SoError`/`SoResult`, missing-data & domain validation policies, stream-splittable `SoRng`, zero-copy `ColumnView`/`TableView` & `Weights`, unified inference contracts (`ConfInt`, `HypothesisTest`, `VcovKind`, `FitDiagnostics`, `SummaryTable`) | W1 | **Shipped (Wave 1)** |
| `so-special` | Pure-Rust `libm`-isolated special functions (gamma/beta/polygamma, incomplete gamma/beta & inverses, `erf`/`erfcx`/normal tails/Owen's $T$, Bessel & Lambert $W$, noncentral $\chi^2/t/F$, $_1F_1$/$_2F_1$, quadrature, Bluestein FFT) | W1 | **Shipped (Wave 1)** |
| `so-linalg` | Single authoritative `faer` dense & sparse core (`ColPivQrSolver`, `SvdSolver`, `CholeskySolver`, `SymEigSolver`, `LuSolver`, Kronecker/Khatri–Rao, Lyapunov/Sylvester, Woodbury, CSC sparse CG/Cholesky, banded SPD, multi-way weighted HDFE) | W1 | **Shipped (Wave 1)** |
| `so-autodiff` | Forward-mode `Dual` & second-order `HyperDual`, static compiled reverse-mode `CompiledGraph` with zero-alloc workspace, fused $N$-obs likelihood nodes, reverse Cholesky pullback, exact Forward-over-Reverse HVP, extensible backend trait | W1 | **Shipped (Wave 1)** |
| `so-optim` | Brent/Golden 1D solvers, Strong Wolfe/Armijo line search, Nelder–Mead/Powell, BFGS/L-BFGS/L-BFGS-B, Steihaug–Toint Trust-Region Newton-CG, QR-augmented Levenberg–Marquardt, QR-IRLS, Strong-Rules ElasticNet CD, FISTA, Mehrotra IPM LP/Quantile LP/Convex QP | W1 | **Shipped (Wave 1)** |
| `so-dist` | 33 continuous, 14 discrete & 8 multivariate/matrix distributions (including Hansen Skew-$t$, GED, survival, continuous-limit GEV/GPD, CMP, Wishart/InverseWishart, LKJ Cholesky), exact samplers, unconstrained `Bijector` Jacobians & `so-autodiff` log-density lowering | W1 | **Shipped (Wave 1)** |
| `so-formula` | Zero-dependency Wilkinson–Rogers + `fixest` HDFE/IV + `lme4` random-effects formula compiler, R-matching contrasts (`Treatment`/`Sum`/`Helmert`/`Poly`), B-splines & QR-projected natural cubic splines, zero-leakage stateful `FormulaEncoding` | W1 | **Shipped (Wave 1)** |

### Tier 2 — Modeling Domains (`domain`)

| Crate | Planned Scope | Reference Oracles | Target Wave | Current Status |
| :--- | :--- | :--- | :---: | :--- |
| `so-stats` | Descriptive/robust stats, parametric & nonparametric tests, ANOVA, A/B testing (CUPED, mSPRT), multiple testing, resampling, Conformal Prediction | `scipy.stats`, R `stats`, NIST StRD | W2 | Planned (Wave 2) |
| `so-reg` | OLS/WLS/GLS, GLM/GEE, Discrete Choice, Robust, QuantReg, MixedLM/GLMM, Penalized + Debiased Lasso, Nonparam/GAM, unified HC/HAC/Cluster SEs | `statsmodels`, NIST StRD, R `sandwich`/`lmtest`/`MASS`/`nlme`/`mgcv`, Stata | W2 | Planned (Wave 2) |
| `so-panel` | HDFE (`fixest`-grade), FE/RE/FD, 2SLS/LIML/GMM/CUE, Fama-MacBeth, SUR, Staggered DiD (CS/SA/BJS), Synthetic Control/SDID, Sharp/Fuzzy RDD, Event Study | `linearmodels`, R `fixest`/`did`/`rdrobust`, Stata | W2 | Planned (Wave 2) |
| `so-tsa` | ARIMA/SARIMAX/Auto-ARIMA, Kalman State-Space, ETS/UCM/DFM/Markov-Switching, VAR/SVAR/VECM/Johansen/Local Projections, STL/MSTL/HP, Unit Root, GARCH family/MIDAS/DCC, Realized Vol, MCS | `statsmodels.tsa`, `arch`, R `rugarch` | W2 | Planned (Wave 2) |
| `so-survival` | Kaplan-Meier, Nelson-Aalen, Log-Rank, Cox PH (ties/strata/time-varying/penalized), Parametric AFT, Fine-Gray competing risks | `lifelines`, R `survival`, Stata | W3 | Planned (Wave 3) |
| `so-multivar` | PCA/PPCA/SparsePCA, EFA/CFA, CCA, SEM, GMM/EM, MANOVA, Elliptical/Archimedean/Vine Copulas, EVT (GEV/GPD/POT) | `scipy`, R `lavaan`/`MASS` | W3 | Planned (Wave 3) |
| `so-learners` | Pure-Rust zero-FFI Penalized/CV, Splines, CART, Honest RF, GRF Causal/Quantile/IV Forests, Histogram GBDT + `NuisanceLearner` trait | R `grf`, `glmnet` | W3 | Planned (Wave 3) |
| `so-causal` | SCM/DAG (`do`-calculus ID, refuters, E-value, Cinelli-Hazlett), Matching/IPW/AIPW/TMLE, DoubleML (PLR/PLIV/IRM/IIVM/DiD/SSM), CATE (DML/DR/OrthoForest/Meta), PolicyTree, BLP/GATES | `dowhy`, `doubleml`, `econml`, R `grf` | W4 | Planned (Wave 4) |
| `so-bayes` | Pure-Rust PPL DSL, Bijectors, Rayon-parallel NUTS/HMC/Slice/MH/SMC, Mean-Field & Full-Rank ADVI, Pathfinder, Laplace, Rank-$\hat{R}$, Bulk/Tail ESS, PSIS-LOO, WAIC, PPC | `pymc`, `arviz` | W5 | Planned (Wave 5) |

### Tier 3 — Surfaces (`surface`)

| Crate | Scope | Target Wave | Current Status |
| :--- | :--- | :---: | :--- |
| `statoxide` | Pure-Rust first-class umbrella crate with granular Cargo feature flags exposing all 7 Wave 1 kernel crates | W1–W5 | **Active (Wave 1 Kernel)** |
| `so-py` (`crates/so-py/`, `py-statoxide/`) | Independent ultra-thin PyO3 `abi3-py311` facade exposing Wave 1 kernel bindings with zero-copy NumPy + Arrow PyCapsule interop | W1–W5 | **Active (Wave 1 Kernel)** |

---

## Wave 1 Quickstart (Build & Verification Setup)

> **Wave 1 (`0.3.0-alpha.1`)** ships the complete 7-crate Rust numerical/statistical kernel alongside the `statoxide` kernel facade and `so-py` zero-copy NumPy & Arrow PyCapsule bindings. Higher-level statistical modeling domains (`so-stats`, `so-reg`, `so-panel`, `so-tsa`, and beyond) arrive across **Waves 2–5**.

### Prerequisites

- **Rust** stable toolchain (edition 2024)
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (for `so-py` builds, policy verification, and Python tests)

### Verify the Workspace

```bash
git clone https://github.com/EthanNOV56/so-dev.git
cd so-dev

# Sync Python dev environment (maturin, pytest, ruff)
make sync

# Verify formatting, Clippy + Ruff lints, supply-chain policy, architecture rules, and compile
make check

# Run Rust tests, build the `so-py` abi3-py311 facade, and run Python smoke tests
make test-rust
make build-dev
make test-py
```

All `Makefile` targets default to `CARGO_BUILD_JOBS=4`. See [Makefile](Makefile) for the full target list (`make policy`, `make deny`, `make oracle`, `make bench`) and [AGENTS.md](AGENTS.md) for engineering workflows and build resource limits.

---

## Documentation

- **[Documentation Hub](docs/README.md)** — Central entry point for users and contributors
- **[User Guide](docs/user-guide/README.md)** — Rust first-class guide & Python zero-copy facade guide (expanding across Waves 1–5)
- **[Developer Documentation](docs/developer/README.md)**
  - [Architecture Overview](docs/developer/architecture/overview.md) — 18-crate DAG, zero-copy memory model, numerical & AD architecture
  - [Verification & Oracle Parity Framework](docs/developer/architecture/verification-and-oracles.md) — Authoritative oracles, numerical tolerances, benchmarks, and policy gates
  - [ADR Index](docs/developer/decisions/README.md) & [ADR-001](docs/developer/decisions/ADR-001-first-principles-statistical-workspace.md) — Clean-slate architectural decisions & wave roadmap
  - [Crate Specifications](docs/developer/specifications/README.md) — Caller-first API contracts by tier
  - [Algorithm Design Notes](docs/developer/algorithms/README.md) — Mathematical derivations & stability analyses
- **[Changelog](CHANGELOG.md)** — Version history and reboot milestones
- **[Engineering Guidelines](AGENTS.md)** — Repository standards, lint ratchet, and verification commands

---

## License

StatOxide is dual-licensed under **MIT OR Apache-2.0**. See [LICENSE](LICENSE) for details.
