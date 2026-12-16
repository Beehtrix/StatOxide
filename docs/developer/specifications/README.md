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

## Specification Registry by Tier

> [!NOTE]
> **20 Workspace Crates + Companion R Surface:** All **7** shipped Tier-1 `kernel/` crates and **9** Tier-2 `domain/` crates plus `statoxide` and `so-py` are **Shipped (`0.4.0`)** on crates.io &amp; PyPI. In the **`0.5.0`-candidate** workspace, the 8th kernel crate **`so-infer`** (Phases 1–5) and Tier-3 **`so-r2`** (`26/26` tests incl. `--infer-adapter` and 10 mature-R 3-way triangulations) are verified alongside companion **`EthanNOV56/r-statoxide`** (**15/15** domains, **1,218** `testthat` tests, `R CMD check` `0/0/0`). Across the ecosystem, verification totals **439** Rust tests, **46** Python surface tests, **607** live Python/R oracles (`0` xfail), and **1,218** R `testthat` tests.

### Tier 1 — Kernel (`kernel/`, 8 Crates)

| Crate | Specification | Wave / Track | Status |
| :--- | :--- | :---: | :--- |
| `so-core` | [kernel/so-core.md](kernel/so-core.md) | W1 / P4A | **Shipped (`0.4.0`)**; zero-`rand` `SoRng` in `0.5.0`-candidate |
| `so-special` | [kernel/so-special.md](kernel/so-special.md) | W1 | **Shipped (`0.4.0`)** |
| `so-linalg` | [kernel/so-linalg.md](kernel/so-linalg.md) | W1 / P3 | **Shipped (`0.4.0`)**; HDFE &amp; multi-RHS in `0.5.0`-candidate |
| `so-autodiff` | [kernel/so-autodiff.md](kernel/so-autodiff.md) | W1 | **Shipped (`0.4.0`)** |
| `so-optim` | [kernel/so-optim.md](kernel/so-optim.md) | W1 | **Shipped (`0.4.0`)** |
| `so-dist` | [kernel/so-dist.md](kernel/so-dist.md) | W1 | **Shipped (`0.4.0`)** |
| `so-formula` | [kernel/so-formula.md](kernel/so-formula.md) | W1 | **Shipped (`0.4.0`)** |
| `so-infer` | [kernel/so-infer.md](kernel/so-infer.md) | ADR-003 (P1–P5) | **Verified (`0.5.0`-candidate)** |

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
| `statoxide` | Feature gates &amp; **807**-symbol `prelude` (`0.5.0`-candidate; 753 shipped in `0.4.0`) defined across `kernel/*.md`, `domain/*.md`, and [Architecture Overview](../architecture/overview.md) | W1–W5 / P1–P5 | **Shipped (`0.4.0`, crates.io)**; `infer` in `0.5.0`-candidate |
| `so-py` | **552** unique Python exports across **15** zero-copy submodules (`0.5.0`-candidate; 535 across 14 shipped in `0.4.0`), Arrow PyCapsule interop, sklearn callback bridge &amp; `statoxide.bayes_dsl.Model` defined across `kernel/*.md`, `domain/*.md`, and [Architecture Overview](../architecture/overview.md) | W1–W5 / P1–P4C | **Shipped (`0.4.0`, PyPI)**; `infer` in `0.5.0`-candidate |
| `so-r2` | [surface/so-r2.md](surface/so-r2.md) — Tier-3 independent sibling crate (`crates/so-r2`, `#![forbid(unsafe_code)]`, `no_build_rs`, zero C/C++ build deps): pure-Rust R-to-Rust compiler with zero-annotation `Rscript` tracing, Typed Statistical IR, automatic `so-autodiff` (`ReverseGraph` + `ForwardDual`), opt-in `--infer-adapter` bridge, and R-oracle parity tests (**26/26** tests) | ADR-002 / P5A | **Verified (`0.5.0`-candidate, ready for crates.io)** |
| `r-statoxide` | [surface/r-statoxide.md](surface/r-statoxide.md) — Separate companion R package (`EthanNOV56/r-statoxide`, `savvy` + `{nanoarrow}`, zero-copy column-major matrices &amp; NA validation, `so-formula` single truth, S3/`{broom}` + **15/15**-module `so$` namespace, **1,218** `testthat` tests, `R CMD check` `0/0/0`) | ADR-002 / ADR-003 | **Shipped `0.4.0` on R-universe**; `so$infer` in dev |

---

[Architecture Overview](../architecture/overview.md) &bull; [ADR-001](../decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [ADR-002](../decisions/ADR-002-r-surface-and-so-r2-compiler.md) &bull; [Developer Documentation](../README.md)
