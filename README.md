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
> **Wave 0 — Clean-Slate Reboot (`0.3.0-alpha.1`):** StatOxide is undergoing a first-principles architectural reboot with a permanent zero-legacy policy. Legacy `v0.2` is preserved on git tag `archive/v0.2-final`.
>
> **Wave 0** establishes the 3-tier workspace layout, architecture & oracle verification specifications, supply-chain and lint gates, and minimal compiling workspace scaffolding. Full statistical modeling domains roll out vertically across **Waves 1–5** (see the [Capability Matrix](#capability-matrix--roadmap) below).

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

| Crate | Planned Scope | Target Wave | Current Status |
| :--- | :--- | :---: | :--- |
| `so-core` | Typed errors (`SoError`), zero-copy `ColumnView`/`TableView` & validity masks, deterministic `SoRng`, unified estimator/result/vcov traits | W0 / W1 | **Wave 0 — Bootstrap** |
| `so-special` | Audited pure-Rust `libm`-backed special functions (gamma/beta/polygamma/erf/Bessel/non-central tail CDFs & inverses, log-sum-exp) | W1 | Planned (Wave 1) |
| `so-linalg` | Single authoritative `faer` dense & sparse linalg core (pivoted QR, SVD, Cholesky/LDLT, eigen, CSC/CSR, sandwich contractions) | W1 | Planned (Wave 1) |
| `so-optim` | L-BFGS-B, Trust-Region, IRLS, Coordinate Descent, Brent/Nelder-Mead, Mehrotra Interior-Point LP/QP | W1 / W2 | Planned (Wave 1–2) |
| `so-dist` | Continuous, discrete & multivariate probability distributions (PDF/PMF/CDF/SF/ICDF/moments/sampling/bijector supports) | W1 | Planned (Wave 1) |
| `so-formula` | R/Wilkinson formula parser & design matrix engine (interactions, contrasts, splines, HDFE `\|`, IV blocks, mixed random terms) | W1 | Planned (Wave 1) |
| `so-autodiff` | Compiled static computation graph, forward/reverse AD & HVP, zero-alloc evaluation buffers, extensible backend trait | W5 | Planned (Wave 5) |

### Tier 2 — Modeling Domains (`domain`)

| Crate | Planned Scope | Reference Oracles | Target Wave | Current Status |
| :--- | :--- | :--- | :---: | :--- |
| `so-stats` | Descriptive/robust stats, parametric & nonparametric tests, ANOVA, A/B testing (CUPED, mSPRT), multiple testing, resampling, Conformal Prediction | `scipy.stats`, R `stats`, NIST StRD | W1 | Planned (Wave 1) |
| `so-reg` | OLS/WLS/GLS, GLM/GEE, Discrete Choice, Robust, QuantReg, MixedLM/GLMM, Penalized + Debiased Lasso, Nonparam/GAM, unified HC/HAC/Cluster SEs | `statsmodels`, NIST StRD, R `sandwich`/`lmtest`/`MASS`/`nlme`/`mgcv`, Stata | W1 | Planned (Wave 1) |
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
| `statoxide` | Pure-Rust first-class umbrella crate with granular Cargo feature flags | W0–W5 | **Wave 0 — Bootstrap** |
| `so-py` (`crates/so-py/`, `py-statoxide/`) | Independent ultra-thin PyO3 `abi3-py311` facade with zero-copy NumPy + Arrow PyCapsule interop | W0–W5 | **Wave 0 — Bootstrap** |

---

## Wave 0 Quickstart (Contributor & Verification Setup)

> Statistical modeling APIs arrive starting in **Wave 1 (`0.3.0-alpha.2`)**. During Wave 0, the commands below verify the workspace bootstrap, policy gates, and lint ratchet.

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
