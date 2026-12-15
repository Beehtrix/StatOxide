# Crate Specifications

Before implementing each crate or vertical domain slice across **Waves 1–5**, contributors authored a **Caller-First Specification** under this directory. Each specification locks the public API surface (both Rust first-class types and Python facade mapping), error taxonomy, numerical invariants, and external oracle test cases before implementation.

---

## Standard Specification Structure

Every crate specification (`<tier>/<crate>.md`) follows a uniform outline:

1. **Scope & Non-Goals** — Exact statistical/numerical scope, explicit exclusions, and tier dependency boundaries.
2. **Public Rust API Contract** — `ModelSpec`, builders, Formula/Array entry points, `FittedResult` traits, and `SoError` variants.
3. **Mathematical & Numerical Invariants** — Identifiability conditions, missing-data policy, conditioning/rank handling, deterministic seeding contract.
4. **Surface Exposure Contract** — Feature gate in `statoxide` and zero-copy binding signature in `so-py` (`py-statoxide/`).
5. **Oracle Verification Plan** — Specific reference datasets, oracle packages (NIST StRD / Python / R / Stata), and tolerance budgets per [Verification & Oracles](../architecture/verification-and-oracles.md).

---

## Proposed work

[so-infer](kernel/so-infer.md) defines sample identities, composable estimates and first-order inference for [ADR-003](../decisions/ADR-003-composable-inference.md). The proposed kernel is outside the 0.4.0 workspace.

## Specification Registry by Tier

> [!NOTE]
> **19 Workspace Crates + Companion R Surface:** All **7 Tier 1 Kernel (`kernel/`)** and **9 Tier 2 Modeling Domain (`domain/`)** crates plus `statoxide` and `so-py` are **Shipped (`0.4.0`)** on crates.io &amp; PyPI. In Tier 3 (`surface/`), **`so-r2`** (`crates/so-r2/`, **21/21** tests incl. **10** mature-R 3-way triangulations) is **Implemented &amp; Verified (`0.4.0`, ready for crates.io)**, and companion repository **`EthanNOV56/r-statoxide`** (**14/14** domains, **545/545** `testthat` tests, `R CMD check` `0/0/0`) is **Implemented &amp; Verified** (launching via R-universe &amp; GitHub Releases; `R-multiverse` and future `so-capi` planned). Across the ecosystem, verification totals **300 Rust tests**, **26 Python unit/Arrow/surface tests**, **597 live Python/R oracles (`0` xfail)**, and **545 R `testthat` tests**.

### Tier 1 — Kernel (`kernel/`, 7 Crates)

| Crate | Specification | Wave | Status |
| :--- | :--- | :---: | :--- |
| `so-core` | [kernel/so-core.md](kernel/so-core.md) | W1 | **Shipped (`0.4.0`)** |
| `so-special` | [kernel/so-special.md](kernel/so-special.md) | W1 | **Shipped (`0.4.0`)** |
| `so-linalg` | [kernel/so-linalg.md](kernel/so-linalg.md) | W1 | **Shipped (`0.4.0`)** |
| `so-autodiff` | [kernel/so-autodiff.md](kernel/so-autodiff.md) | W1 | **Shipped (`0.4.0`)** |
| `so-optim` | [kernel/so-optim.md](kernel/so-optim.md) | W1 | **Shipped (`0.4.0`)** |
| `so-dist` | [kernel/so-dist.md](kernel/so-dist.md) | W1 | **Shipped (`0.4.0`)** |
| `so-formula` | [kernel/so-formula.md](kernel/so-formula.md) | W1 | **Shipped (`0.4.0`)** |

### Tier 2 — Modeling Domains (`domain/`, 9 Crates)

| Crate | Specification | Wave | Status |
| :--- | :--- | :---: | :--- |
| `so-stats` | [domain/so-stats.md](domain/so-stats.md) | W2 | **Shipped (`0.4.0`)** |
| `so-reg` | [domain/so-reg.md](domain/so-reg.md) | W2 | **Shipped (`0.4.0`)** |
| `so-panel` | [domain/so-panel.md](domain/so-panel.md) | W3 | **Shipped (`0.4.0`)** |
| `so-tsa` | [domain/so-tsa.md](domain/so-tsa.md) | W3 | **Shipped (`0.4.0`)** |
| `so-learners` | [domain/so-learners.md](domain/so-learners.md) | W4 | **Shipped (`0.4.0`)** |
| `so-causal` | [domain/so-causal.md](domain/so-causal.md) | W4 | **Shipped (`0.4.0`)** |
| `so-survival` | [domain/so-survival.md](domain/so-survival.md) | W5 | **Shipped (`0.4.0`)** |
| `so-multivar` | [domain/so-multivar.md](domain/so-multivar.md) | W5 | **Shipped (`0.4.0`)** |
| `so-bayes` | [domain/so-bayes.md](domain/so-bayes.md) | W5 | **Shipped (`0.4.0`)** |

### Tier 3 — Surfaces (`surface/`, 3 Workspace Crates + Companion R Package)

| Crate / Package | Surface Specification / Contract Reference | Release / Wave | Status |
| :--- | :--- | :---: | :--- |
| `statoxide` | Feature gates &amp; **753**-symbol `prelude` defined across `kernel/*.md`, `domain/*.md`, and [Architecture Overview](../architecture/overview.md) | W1–W5 | **Shipped (`0.4.0`, crates.io)** |
| `so-py` | **535** unique Python exports across **14** zero-copy submodules (`abi3-py311`), Arrow PyCapsule interop, sklearn callback bridge &amp; `statoxide.bayes_dsl.Model` (`so.bayes_dsl`) defined across `kernel/*.md`, `domain/*.md`, and [Architecture Overview](../architecture/overview.md) | W1–W5 | **Shipped (`0.4.0`, PyPI)** |
| `so-r2` | [surface/so-r2.md](surface/so-r2.md) — Tier-3 independent sibling crate (`crates/so-r2`, `#![forbid(unsafe_code)]`, `no_build_rs`, zero C/C++ build deps): pure-Rust R-to-Rust contributor compiler with zero-annotation `Rscript` tracing, Typed Statistical IR, automatic `so-autodiff` (`ReverseGraph` + `ForwardDual` incl. recurrent loops), and R-oracle parity test generation (**21/21** tests incl. **10** mature-R 3-way triangulations) | ADR-002 (`0.4.0`) | **Implemented &amp; Verified (ready for crates.io)** |
| `r-statoxide` | [surface/r-statoxide.md](surface/r-statoxide.md) — Separate companion R package (`EthanNOV56/r-statoxide`, `savvy` + `{nanoarrow}`, zero-copy column-major matrices &amp; NA validation, `so-formula` single truth, S3/`{broom}` + **14/14**-module `so$` namespace, **545/545** `testthat` tests, `R CMD check` `0/0/0`) | ADR-002 | **Implemented &amp; Verified (launching via R-universe &amp; GitHub Releases; R-multiverse planned)** |

---

[Architecture Overview](../architecture/overview.md) &bull; [ADR-001](../decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [ADR-002](../decisions/ADR-002-r-surface-and-so-r2-compiler.md) &bull; [Developer Documentation](../README.md)
