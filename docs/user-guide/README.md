# StatOxide User Guide

> [!NOTE]
> **Wave 0 Status (`0.3.0-alpha.1`):** StatOxide is currently in its Wave 0 architectural bootstrap. End-user tutorials and runnable API examples are authored vertically alongside each implementation wave (**Waves 1–5**) so that every documented example compiles and passes against the shipped release.

StatOxide serves two peer audiences from a single unified design: **Rust practitioners** consuming the pure-Rust `statoxide` umbrella crate directly, and **Python practitioners** using the ultra-thin zero-copy `so-py` (`abi3-py311`) facade with NumPy, Polars, Pandas, and PyArrow.

---

## Planned User Guide Tracks

### 1. Rust First-Class Guide (`statoxide`)

Planned sections rolling out across Waves 1–5:

- **Getting Started & Feature Selection** *(Wave 1)* — Adding `statoxide` with granular Cargo features (`stats`, `reg`, `panel`, `tsa`, `survival`, `multivar`, `learners`, `causal`, `bayes`, `full`).
- **Zero-Copy Data Views & Formulas** *(Wave 1)* — Passing contiguous slices, `ColumnView`, and `TableView` directly into estimators; using R/Wilkinson formulas (`y ~ x1 * x2 | fe`) or direct design-matrix entry.
- **Unified Modeling & Inference Lifecycle** *(Wave 1)* — Immutable `ModelSpec` → `.fit(&data)` → typed `FittedResult` (`.summary()`, `.predict()`, `.conf_int()`, `.vcov(kind)` for classical/HC0–HC3/HAC/cluster SEs, diagnostics).
- **Panel Econometrics, Quasi-Experiments & Time Series** *(Wave 2)* — HDFE, IV/GMM, Staggered DiD, SDID, RDD, ARIMA/SARIMAX, Kalman State-Space, VAR/SVAR/VECM, and GARCH/MIDAS/DCC.
- **Survival, Multivariate & Pure-Rust Learners** *(Wave 3)* — Cox PH, AFT, Fine-Gray, PCA/SEM/Copulas/EVT, and zero-FFI Honest RF / GRF Causal Forests / Histogram GBDT.
- **Causal Inference & Double/Debiased ML** *(Wave 4)* — SCM/DAG identification DSL, sensitivity analysis, TMLE, DoubleML, CATE estimators, and PolicyTree.
- **Bayesian Probabilistic Programming (PPL)** *(Wave 5)* — Pure-Rust PPL DSL, Bijectors, Rayon-parallel NUTS/HMC/SMC, ADVI/Pathfinder, and ArviZ-grade diagnostics ($\hat{R}$, Bulk/Tail ESS, PSIS-LOO, WAIC, PPC).

### 2. Python Zero-Copy Facade Guide (`so-py`)

Planned sections rolling out across Waves 1–5:

- **Installation & Zero-Copy Interop** *(Wave 1)* — `abi3-py311` wheel install; zero-copy ingestion from NumPy arrays (`__array_interface__` / buffer protocol) and Arrow-compatible tables (Polars, PyArrow, Arrow-backed Pandas) via the Arrow PyCapsule Protocol (`__arrow_c_array__` / `__arrow_c_stream__`).
- **Unified Python API** *(Wave 1–5)* — Mirroring the Rust `ModelSpec` / Formula-or-Array / `FittedResult` lifecycle across all modeling domains with GIL-free multithreaded Rust execution.
- **Custom Python Nuisance Estimators** *(Wave 4)* — Plugging scikit-learn or custom Python estimators into `so-causal` via the `NuisanceLearner` callback adapter when desired, or staying 100% pure Rust for maximum throughput.

---

## Related Reading

- [Project Overview & Wave Roadmap](../../README.md)
- [Architecture Overview](../developer/architecture/overview.md)
- [ADR-001: First-Principles Statistical Workspace](../developer/decisions/ADR-001-first-principles-statistical-workspace.md)
- [Documentation Hub](../README.md)
