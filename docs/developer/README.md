# Developer Documentation

This section holds the authoritative architecture, verification, decision, crate specification, and mathematical algorithm design documentation for **StatOxide (`0.4.0`)** contributors and maintainers. All **18 crates** (`7` kernel, `9` domain, `2` surfaces; **753** Rust `prelude` symbols and **535** unique Python exports), **16 crate specifications**, **15 algorithm design notes**, and **900/900** verified tests (**597 live external oracle tests with 0 xfail**, **277 Rust tests**, and **26 Python tests**) are shipped in `0.4.0`.

---

## Sections

### Architecture & Verification
- **[Architecture Overview](architecture/overview.md)** — Complete 3-tier 18-crate DAG (`kernel` &rarr; `domain` &rarr; `surface`), zero-copy memory & Arrow PyCapsule interop model, pure-Rust numerical & autodiff engine, and Rust/Python surface synchronization contract.
- **[Verification & Oracle Parity Framework](architecture/verification-and-oracles.md)** — Live cross-ecosystem verification oracles (**597 live oracle tests, 0 failed / 0 xfailed / 0 skipped** across 13 suites covering NIST StRD, SciPy, statsmodels, linearmodels, arch, scikit-learn, LightGBM, DoWhy, DoubleML, EconML, lifelines, PyMC, ArviZ, and live R), numerical tolerance matrix, `--release` benchmark suite, and automated policy gates.

### Architecture Decision Records (ADRs)
- **[ADR Index](decisions/README.md)** — Append-only record of structural architectural decisions.
- **[ADR-001: First-Principles Statistical Workspace](decisions/ADR-001-first-principles-statistical-workspace.md)** — Clean-slate architecture, rejected alternatives, trade-offs, and Wave 0–5 vertical delivery blueprint (all 18 crates now shipped in `0.4.0`).

### Specifications & Algorithms
- **[Crate Specifications](specifications/README.md)** — Caller-first public API contracts, error taxonomies, invariants, and surface exposure mappings for all 16 `kernel/` and `domain/` crates (all shipped in `0.4.0`).
- **[Algorithm Design Notes](algorithms/README.md)** — Mathematical derivations, numerical stability analyses, complexity bounds, and edge-case specifications across all 15 `kernel/` and `domain/` design notes (all shipped in `0.4.0`).

---

## Repository Tooling & Policy References

- [Makefile](../../Makefile) — Unified build, test, lint, oracle, and policy commands (`CARGO_BUILD_JOBS=4`)
- [Policy Configuration](../../tools/policy.toml) — Declarative 18-crate 3-tier dependency DAG, forbidden crates, heavy-dependency isolation, and workspace hygiene rules
- [Policy Checker](../../tools/check_policy.py) — Automated verification script enforcing `tools/policy.toml`
- [Supply-Chain Policy](../../deny.toml) — `cargo-deny` license (`MIT OR Apache-2.0`), advisory, and banned-crate rules
- [Engineering Guidelines](../../AGENTS.md) — Engineering red lines, delegation protocol, and verification workflow

---

[Back to Documentation Hub](../README.md)
