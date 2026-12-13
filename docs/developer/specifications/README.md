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
> **All 18 Workspace Crates Shipped (`0.3.0-alpha.1`):** All **7 Tier 1 Kernel (`kernel/`)** specifications and all **9 Tier 2 Modeling Domain (`domain/`)** specifications are authored, implemented, and live-oracle verified. Surface exposure contracts for the **2 Tier 3 Surface** crates (`statoxide` and `so-py`) are specified directly inside each kernel/domain crate specification alongside [Architecture Overview](../architecture/overview.md).

### Tier 1 — Kernel (`kernel/`, 7 Crates)

| Crate | Specification | Wave | Status |
| :--- | :--- | :---: | :--- |
| `so-core` | [kernel/so-core.md](kernel/so-core.md) | W1 | **Shipped (`0.3.0-alpha.1`)** |
| `so-special` | [kernel/so-special.md](kernel/so-special.md) | W1 | **Shipped (`0.3.0-alpha.1`)** |
| `so-linalg` | [kernel/so-linalg.md](kernel/so-linalg.md) | W1 | **Shipped (`0.3.0-alpha.1`)** |
| `so-autodiff` | [kernel/so-autodiff.md](kernel/so-autodiff.md) | W1 | **Shipped (`0.3.0-alpha.1`)** |
| `so-optim` | [kernel/so-optim.md](kernel/so-optim.md) | W1 | **Shipped (`0.3.0-alpha.1`)** |
| `so-dist` | [kernel/so-dist.md](kernel/so-dist.md) | W1 | **Shipped (`0.3.0-alpha.1`)** |
| `so-formula` | [kernel/so-formula.md](kernel/so-formula.md) | W1 | **Shipped (`0.3.0-alpha.1`)** |

### Tier 2 — Modeling Domains (`domain/`, 9 Crates)

| Crate | Specification | Wave | Status |
| :--- | :--- | :---: | :--- |
| `so-stats` | [domain/so-stats.md](domain/so-stats.md) | W2 | **Shipped (`0.3.0-alpha.1`)** |
| `so-reg` | [domain/so-reg.md](domain/so-reg.md) | W2 | **Shipped (`0.3.0-alpha.1`)** |
| `so-panel` | [domain/so-panel.md](domain/so-panel.md) | W3 | **Shipped (`0.3.0-alpha.1`)** |
| `so-tsa` | [domain/so-tsa.md](domain/so-tsa.md) | W3 | **Shipped (`0.3.0-alpha.1`)** |
| `so-learners` | [domain/so-learners.md](domain/so-learners.md) | W4 | **Shipped (`0.3.0-alpha.1`)** |
| `so-causal` | [domain/so-causal.md](domain/so-causal.md) | W4 | **Shipped (`0.3.0-alpha.1`)** |
| `so-survival` | [domain/so-survival.md](domain/so-survival.md) | W5 | **Shipped (`0.3.0-alpha.1`)** |
| `so-multivar` | [domain/so-multivar.md](domain/so-multivar.md) | W5 | **Shipped (`0.3.0-alpha.1`)** |
| `so-bayes` | [domain/so-bayes.md](domain/so-bayes.md) | W5 | **Shipped (`0.3.0-alpha.1`)** |

### Tier 3 — Surfaces (`surface/`, 2 Crates)

| Crate | Surface Contract Reference | Wave | Status |
| :--- | :--- | :---: | :--- |
| `statoxide` | Feature gates & 661-symbol prelude defined across `kernel/*.md`, `domain/*.md`, and [Architecture Overview](../architecture/overview.md) | W1–W5 | **Shipped (`0.3.0-alpha.1`)** |
| `so-py` | 14 zero-copy Python submodules, Arrow PyCapsule interop, sklearn callback bridge & `bayes_dsl.Model` defined across `kernel/*.md`, `domain/*.md`, and [Architecture Overview](../architecture/overview.md) | W1–W5 | **Shipped (`0.3.0-alpha.1`)** |

---

[Architecture Overview](../architecture/overview.md) &bull; [ADR-001](../decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [Developer Documentation](../README.md)
