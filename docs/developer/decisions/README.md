# Architecture Decision Records (ADRs)

StatOxide maintains an **append-only** log of Architecture Decision Records documenting significant architectural, numerical, dependency, and API choices.

## Conventions

- **Lifecycle statuses:** `Proposed` → `Accepted` → `Superseded` (or `Rejected`).
- **Immutability:** Once accepted, historical ADRs are never deleted or silently rewritten. Superseding an earlier decision requires adding a new numbered ADR that references and supersedes the prior record.
- **Required sections:** Context, Decision, Alternatives Considered & Rejected, Consequences, and Implementation / Wave Impact.

---

## Index

| ID | Title | Status | Target / Wave | Summary |
| :--- | :--- | :---: | :---: | :--- |
| [ADR-001](ADR-001-first-principles-statistical-workspace.md) | First-Principles Statistical Computing Workspace | Accepted (Shipped `0.4.0`) | Wave 0–5 | Clean-slate reboot; 3-tier 18-crate topology (`kernel` → `domain` → `surface`); Rust first-class + zero-copy `abi3-py311` Python facade; `faer` linalg, `libm` special functions, dual-track optim/AD, pure-Rust nuisance learners, and oracle parity gates. |
| [ADR-002](ADR-002-r-surface-and-so-r2-compiler.md) | Native R Surface (`r-statoxide`) & Pure-Rust R-to-Rust Contributor Compiler (`so-r2`) | Accepted (Active Design) | `0.5.0` track | Polars-style dual-repo R package (`EthanNOV56/r-statoxide`, `savvy` + `{nanoarrow}`, `so-formula` single truth, dual-layer S3 + 14-module `so$` namespace, R-universe/R-multiverse/prebuilt static libs) and Tier-3 `crates/so-r2` pure-Rust R-to-Rust compiler with zero-annotation `Rscript` tracing, Typed Statistical IR, automatic `so-autodiff` gradient lowering, and R-oracle parity tests; reserves post-`0.5.0` `so-capi` (`statoxide.h`). |
| [ADR-003](ADR-003-composable-inference.md) | Composable statistical estimates | Proposed | 0.5.x candidate | A shared sample and signed unit contributions for arithmetic on estimates. [First task](../architecture/autoinference-start.md) · [Implementation plan](../architecture/autoinference-plan.md). |

---

[Architecture Overview](../architecture/overview.md) &bull; [Developer Documentation](../README.md)
