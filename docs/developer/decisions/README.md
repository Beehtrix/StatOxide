# Architecture Decision Records (ADRs)

StatOxide maintains an **append-only** log of Architecture Decision Records documenting significant architectural, numerical, dependency, and API choices.

## Conventions

- **Lifecycle statuses:** `Proposed` → `Accepted` → `Superseded` (or `Rejected`).
- **Immutability:** Once accepted, historical ADRs are never deleted or silently rewritten. Superseding an earlier decision requires adding a new numbered ADR that references and supersedes the prior record.
- **Required sections:** Context, Decision, Alternatives Considered & Rejected, Consequences, and Implementation / Wave Impact.

---

## Index

| ID | Title | Status | Wave | Summary |
| :--- | :--- | :---: | :---: | :--- |
| [ADR-001](ADR-001-first-principles-statistical-workspace.md) | First-Principles Statistical Computing Workspace | Accepted | Wave 0 | Clean-slate `0.3.0-alpha.1` reboot; 3-tier 18-crate topology (`kernel` → `domain` → `surface`); Rust first-class + zero-copy `abi3-py311` Python facade; `faer` linalg, `libm` special functions, dual-track optim/AD, pure-Rust nuisance learners, and oracle parity gates. |

---

[Architecture Overview](../architecture/overview.md) &bull; [Developer Documentation](../README.md)
