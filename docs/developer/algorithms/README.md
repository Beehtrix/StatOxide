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

## Planned Algorithm Design Notes

> [!NOTE]
> Algorithm notes are authored ahead of each implementation wave (**Waves 1–5**). Target paths below reserve canonical locations.

| Topic | Crates | Planned Path | Target Wave | Status |
| :--- | :--- | :--- | :---: | :--- |
| Special Functions, Tail Asymptotics & Inverses | `so-special`, `so-dist` | `special-functions-and-tails.md` | W1 | Planned |
| Rank-Revealing Least Squares, Sparse Solvers & Sandwich/Cluster Contractions | `so-linalg`, `so-reg` | `linalg-and-sandwich-vcov.md` | W1 | Planned |
| Optimization Suite: L-BFGS-B, Trust-Region, IRLS, Active-Set CD & Mehrotra Interior-Point LP/QP | `so-optim`, `so-reg` | `optimization-and-interior-point.md` | W1–W2 | Planned |
| Penalized Inference, Debiased Lasso, MixedLM REML/Laplace & GAM Smoothing | `so-reg` | `penalized-mixed-and-gam.md` | W1 | Planned |
| Multi-Way HDFE Demeaning (CG / Alternating Projections / PPMLHDFE) & IV/GMM/CUE | `so-panel` | `hdfe-and-iv-gmm.md` | W2 | Planned |
| Modern Quasi-Experiments: Staggered DiD (CS/SA/BJS), SDID & MSE-Optimal RDD | `so-panel` | `quasi-experiments-did-sdid-rdd.md` | W2 | Planned |
| Diffuse Kalman Filtering/Smoothing, State-Space MLE, VAR/SVAR & GARCH/MIDAS/DCC | `so-tsa` | `state-space-and-volatility.md` | W2 | Planned |
| Cox PH Partial Likelihood (Efron/Breslow), Fine-Gray, SEM & Vine Copulas/EVT | `so-survival`, `so-multivar` | `survival-sem-copulas-evt.md` | W3 | Planned |
| Honest Trees, GRF Orthogonal Splitting & Pure-Rust Histogram GBDT | `so-learners` | `grf-and-histogram-gbdt.md` | W3 | Planned |
| `do`-Calculus Identification, Cross-Fitted DML, TMLE & Orthogonal CATE/PolicyTree | `so-causal` | `causal-id-dml-and-cate.md` | W4 | Planned |
| Static Computation Graph Lowering, Forward/Reverse AD & Zero-Alloc HVP | `so-autodiff` | `static-graph-autodiff.md` | W5 | Planned |
| NUTS Dual-Averaging/Mass-Matrix Adaptation, ADVI/Pathfinder & PSIS-LOO | `so-bayes` | `nuts-vi-and-psis-loo.md` | W5 | Planned |

---

[Architecture Overview](../architecture/overview.md) &bull; [Crate Specifications](../specifications/README.md) &bull; [Developer Documentation](../README.md)
