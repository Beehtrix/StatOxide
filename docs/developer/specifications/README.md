# Crate Specifications

Before implementing a crate or vertical domain slice in **Waves 1–5**, contributors author a **Caller-First Specification** under this directory. Each specification locks the public API surface (both Rust first-class types and Python facade mapping), error taxonomy, numerical invariants, and external oracle test cases before code is written.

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
> All 7 **Tier 1 Kernel (`kernel/`)** specifications (**Wave 1**) and the first 4 **Tier 2 Modeling Domain (`domain/`)** specifications (`so-stats` and `so-reg` in **Wave 2**; `so-panel` and `so-tsa` in **Wave 3**) are authored and implemented. The remaining **Tier 2 Modeling Domain (`domain/`)** crates (`so-survival`, `so-multivar`, `so-learners`, `so-causal`, and `so-bayes` in **Waves 4–5**) and standalone **Tier 3 Surface (`surface/`)** specifications remain planned; current surface exposure is specified inside each crate specification. Planned paths use inline code formatting until authored.

### Kernel (`kernel/`)

| Crate | Specification | Target Wave | Status |
| :--- | :--- | :---: | :--- |
| `so-core` | [kernel/so-core.md](kernel/so-core.md) | W1 | **Implemented (Wave 1)** |
| `so-special` | [kernel/so-special.md](kernel/so-special.md) | W1 | **Implemented (Wave 1)** |
| `so-linalg` | [kernel/so-linalg.md](kernel/so-linalg.md) | W1 | **Implemented (Wave 1)** |
| `so-autodiff` | [kernel/so-autodiff.md](kernel/so-autodiff.md) | W1 | **Implemented (Wave 1)** |
| `so-optim` | [kernel/so-optim.md](kernel/so-optim.md) | W1 | **Implemented (Wave 1)** |
| `so-dist` | [kernel/so-dist.md](kernel/so-dist.md) | W1 | **Implemented (Wave 1)** |
| `so-formula` | [kernel/so-formula.md](kernel/so-formula.md) | W1 | **Implemented (Wave 1)** |

### Modeling Domains (`domain/`)

| Crate | Specification | Target Wave | Status |
| :--- | :--- | :---: | :--- |
| `so-stats` | [domain/so-stats.md](domain/so-stats.md) | W2 | **Implemented (Wave 2)** |
| `so-reg` | [domain/so-reg.md](domain/so-reg.md) | W2 | **Implemented (Wave 2)** |
| `so-panel` | [domain/so-panel.md](domain/so-panel.md) | W3 | **Implemented (Wave 3)** |
| `so-tsa` | [domain/so-tsa.md](domain/so-tsa.md) | W3 | **Implemented (Wave 3)** |
| `so-survival` | `domain/so-survival.md` | W4 | Planned |
| `so-multivar` | `domain/so-multivar.md` | W4 | Planned |
| `so-learners` | `domain/so-learners.md` | W4 | Planned |
| `so-causal` | `domain/so-causal.md` | W4 | Planned |
| `so-bayes` | `domain/so-bayes.md` | W5 | Planned |

### Surfaces (`surface/`)

| Crate | Planned Spec Path | Target Wave | Status |
| :--- | :--- | :---: | :--- |
| `statoxide` | `surface/statoxide.md` | W1–W5 | Planned |
| `so-py` | `surface/so-py.md` | W1–W5 | Planned |

---

[Architecture Overview](../architecture/overview.md) &bull; [ADR-001](../decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [Developer Documentation](../README.md)
