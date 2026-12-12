# Developer Documentation

This section holds the authoritative design, verification, architectural decision, specification, and algorithmic documentation for **StatOxide** contributors and maintainers.

---

## Sections

### Architecture & Verification
- **[Architecture Overview](architecture/overview.md)** — Complete 3-tier 18-crate DAG (`kernel` → `domain` → `surface`), zero-copy memory & Arrow PyCapsule interop model, pure-Rust numerical & autodiff engine, and Rust/Python surface synchronization contract.
- **[Verification & Oracle Parity Framework](architecture/verification-and-oracles.md)** — Mature-ecosystem verification oracles (NIST StRD, SciPy, statsmodels, linearmodels, arch, lifelines, DoWhy/DoubleML/EconML, PyMC/ArviZ, R packages, Stata), numerical tolerance matrix, benchmark strategy, and automated policy gates.

### Architecture Decision Records (ADRs)
- **[ADR Index](decisions/README.md)** — Append-only record of structural architectural decisions.
- **[ADR-001: First-Principles Statistical Workspace](decisions/ADR-001-first-principles-statistical-workspace.md)** — Clean-slate `0.3.0-alpha.1` architecture, rejected alternatives, trade-offs, and Wave 0–5 roadmap.

### Specifications & Algorithms
- **[Crate Specifications](specifications/README.md)** — Caller-first public API contracts, error taxonomies, and invariants organized by `kernel/`, `domain/`, and `surface/`.
- **[Algorithm Design Notes](algorithms/README.md)** — Mathematical derivations, numerical stability analyses, complexity bounds, and edge-case specifications.

---

## Repository Tooling & Policy References

- [Makefile](../../Makefile) — Standard build, test, lint, and policy commands
- [Policy Configuration](../../tools/policy.toml) — Declarative 3-tier dependency graph, forbidden crates, and workspace hygiene rules
- [Policy Checker](../../tools/check_policy.py) — Automated verification script enforcing `tools/policy.toml`
- [Supply-Chain Policy](../../deny.toml) — `cargo-deny` license (`MIT OR Apache-2.0`), advisory, and duplicate-dependency rules

---

[Back to Documentation Hub](../README.md)
