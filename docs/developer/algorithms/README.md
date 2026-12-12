# Algorithm Design Notes

Algorithm design notes capture standalone mathematical derivations, numerical stability analyses, algorithmic complexity bounds, and degeneracy handling for non-trivial statistical and numerical routines across StatOxide. They sit alongside [Crate Specifications](../specifications/README.md): specifications define *what* the public API promises; algorithm notes document *how* the math stays accurate, fast, and numerically stable.

---

## Standard Algorithm Note Structure

Every design note follows five core sections:

1. **Problem Statement & Notation** — Formal statistical model, objective function, constraints, and dimension notation.
2. **Mathematical Derivation & Stability Analysis** — Closed-form / iterative derivations, analytic gradients/Hessians, scaling/log-space tricks, pivoting/regularization strategies, and finite-precision error bounds.
3. **Complexity & Memory Profile** — Asymptotic time/space bounds, allocation behavior (including zero-allocation inner loops), and Rayon parallelization granularity.
4. **Edge Cases & Degeneracies** — Rank deficiency, complete/quasi-complete separation, boundary variances, extreme tails, non-convergence diagnostics, and deterministic tie-breaking.
5. **Literature & Oracle References** — Primary papers/textbooks and authoritative reference implementations verified under [Verification & Oracles](../architecture/verification-and-oracles.md).

---

## Algorithm Design Note Registry

> [!NOTE]
> All 6 **Tier 1 Kernel (`kernel/`)** algorithm design notes (**Wave 1**) and the first 4 **Tier 2 Modeling Domain (`domain/`)** algorithm design notes (`so-stats` and `so-reg` in **Wave 2**; `so-panel` and `so-tsa` in **Wave 3**) are authored and implemented. The remaining **Tier 2 Modeling Domain (`domain/`)** notes (**Waves 4–5**) remain planned; planned paths use inline code formatting until authored.

### Kernel (`kernel/`) — Implemented (Wave 1)

| Topic | Crates | Design Note | Target Wave | Status |
| :--- | :--- | :--- | :---: | :--- |
| Special Functions, Tail Asymptotics, Inverses, Quadrature & Bluestein FFT | `so-special` | [kernel/special-functions.md](kernel/special-functions.md) | W1 | **Implemented (Wave 1)** |
| Rank-Revealing Decompositions, Matrix Equations, Banded/Sparse Cholesky & CG-Accelerated HDFE | `so-linalg` | [kernel/hdfe-and-decompositions.md](kernel/hdfe-and-decompositions.md) | W1 | **Implemented (Wave 1)** |
| Dual/Hyper-Dual Arithmetic, Static Compiled Reverse-Mode AD, Cholesky Pullback & Forward-over-Reverse HVP | `so-autodiff` | [kernel/autodiff-graph.md](kernel/autodiff-graph.md) | W1 | **Implemented (Wave 1)** |
| Optimization Solvers: Strong Wolfe, L-BFGS-B, Trust-Region Newton-CG, QR-IRLS, Strong-Rules CD, FISTA & Mehrotra IPM LP/QP | `so-optim` | [kernel/optimization-solvers.md](kernel/optimization-solvers.md) | W1 | **Implemented (Wave 1)** |
| Wilkinson–Rogers Formula Algebra, Orthogonal Contrasts & QR-Projected Natural Cubic Splines | `so-formula` | [kernel/formula-and-splines.md](kernel/formula-and-splines.md) | W1 | **Implemented (Wave 1)** |
| Tail-Accurate Distributions, Exact Samplers, Matrix-Variate Priors & Unconstrained Bijector Jacobians | `so-dist` | [kernel/distributions-and-bijectors.md](kernel/distributions-and-bijectors.md) | W1 | **Implemented (Wave 1)** |

### Modeling Domains (`domain/`) — Waves 2–3 Implemented, Waves 4–5 Planned

| Topic | Crates | Design Note | Target Wave | Status |
| :--- | :--- | :--- | :---: | :--- |
| Statistical Tests, FFT-KDE, Deterministic Resampling, Online A/B Experimentation & Conformal Prediction | `so-stats` | [domain/stats-and-experiments.md](domain/stats-and-experiments.md) | W2 | **Implemented (Wave 2)** |
| Regression, Unified Sandwich/Cluster/CR2 & Wild Bootstrap Inference, Mixed-Effects, Debiased Lasso & Smoothing Splines/GAM | `so-reg` | [domain/regression-and-inference.md](domain/regression-and-inference.md) | W2 | **Implemented (Wave 2)** |
| Panel HDFE/RE/Dynamic GMM, IV (2SLS/LIML/GMM/CUE), SUR/3SLS/Fama–MacBeth, Staggered DiD (CS/SA/BJS)/HonestDiD, SCM/SDID/ASCM & CCT RDD/CJM Density | `so-panel` | [domain/panel-and-quasi-experiments.md](domain/panel-and-quasi-experiments.md) | W3 | **Implemented (Wave 3)** |
| Unit-Root/Cointegration Tests, STL/HP/Spectral, Durbin–Koopman State-Space, SARIMAX/ETS, VAR/SVAR/Johansen VECM/LP, Markov Switching, GARCH/DCC/RV & SPA/MCS | `so-tsa` | [domain/tsa-statespace-and-garch.md](domain/tsa-statespace-and-garch.md) | W3 | **Implemented (Wave 3)** |
| Cox PH Partial Likelihood (Efron/Breslow), Fine-Gray, SEM & Vine Copulas/EVT | `so-survival`, `so-multivar` | `domain/survival-sem-copulas-evt.md` | W4 | Planned |
| Honest Trees, GRF Orthogonal Splitting & Pure-Rust Histogram GBDT | `so-learners` | `domain/grf-and-histogram-gbdt.md` | W4 | Planned |
| `do`-Calculus Identification, Cross-Fitted DML, TMLE & Orthogonal CATE/PolicyTree | `so-causal` | `domain/causal-id-dml-and-cate.md` | W4 | Planned |
| NUTS Dual-Averaging/Mass-Matrix Adaptation, ADVI/Pathfinder & PSIS-LOO | `so-bayes` | `domain/nuts-vi-and-psis-loo.md` | W5 | Planned |

---

[Architecture Overview](../architecture/overview.md) &bull; [Crate Specifications](../specifications/README.md) &bull; [Developer Documentation](../README.md)
