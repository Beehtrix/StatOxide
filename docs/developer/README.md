# Developer Documentation

This section holds the authoritative architecture, verification, decision, crate specification, and mathematical algorithm design documentation for **StatOxide (`0.4.0`)** contributors and maintainers. The core **17 crates** on crates.io and the **`statoxide`** PyPI `0.4.0` package (**753** Rust `prelude` symbols and **535** unique Python exports across **14** submodules) are shipped; the 19th workspace crate **`so-r2`** (`crates/so-r2/`, **21/21** tests incl. **10** mature-R 3-way triangulations) is implemented and verified ready for crates.io; and the companion R repository **[`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide)** (**14/14** domains, **545/545** `testthat` tests, `R CMD check` `0/0/0`) is implemented and verified, launching via R-universe and GitHub Releases (`R-multiverse` and `so-capi` remain planned next steps).

---

## Sections

### Proposed work

- **[AutoInference first task](architecture/autoinference-start.md)** — Run two reference calculations, then implement differences of estimates from overlapping samples. [Delivery plan](architecture/autoinference-plan.md) · [ADR-003](decisions/ADR-003-composable-inference.md) · [API contract](specifications/kernel/so-infer.md) · [Mathematical derivation](algorithms/kernel/influence-functions.md). This proposal is outside the shipped 0.4.0 surface.

### Architecture & Verification
- **[Architecture Overview](architecture/overview.md)** — Complete 3-tier **19-crate** workspace DAG (`kernel` &rarr; `domain` &rarr; `surface`) + companion `r-statoxide` repository, zero-copy memory &amp; Arrow PyCapsule / `{nanoarrow}` interop model, pure-Rust numerical &amp; autodiff engine, and multi-surface synchronization contract.
- **[Verification & Oracle Parity Framework](architecture/verification-and-oracles.md)** — Live cross-ecosystem verification oracles (**300 Rust tests** incl. **21** `so-r2` tests / **10** mature-R 3-way triangulations &amp; NIST StRD, **26 Python unit/Arrow/surface tests**, **597 live Python/R ecosystem oracles** with `0` failed / `0` xfailed / `0` skipped, and **545 R `testthat` tests** + `R CMD check` `0/0/0` in `r-statoxide`), numerical tolerance matrix, `--release` benchmark suite, and automated policy gates.

### Architecture Decision Records (ADRs)
- **[ADR Index](decisions/README.md)** — Append-only record of structural architectural decisions.
- **[ADR-001: First-Principles Statistical Workspace](decisions/ADR-001-first-principles-statistical-workspace.md)** — Clean-slate architecture, rejected alternatives, and Wave 0–5 vertical delivery blueprint (core shipped in `0.4.0`).
- **[ADR-002: Native R Surface (`r-statoxide`) &amp; Pure-Rust R-to-Rust Compiler (`so-r2`)](decisions/ADR-002-r-surface-and-so-r2-compiler.md)** — Accepted &amp; Implemented (core deliverables verified): Tier-3 `crates/so-r2` pure-Rust R-to-Rust compiler (`21/21` tests, ready for crates.io) and companion Polars-style R package `EthanNOV56/r-statoxide` (`14/14` domains, `545/545` `testthat` tests, `R CMD check` `0/0/0`, launching via R-universe &amp; GitHub Releases); `R-multiverse` and `so-capi` remain planned next steps.

### Specifications & Algorithms
- **[Crate Specifications](specifications/README.md)** — Caller-first public API contracts, error taxonomies, invariants, and surface exposure mappings for all 16 shipped `kernel/` and `domain/` crates (`0.4.0`), plus implemented &amp; verified surface specifications for [so-r2](specifications/surface/so-r2.md) and [r-statoxide](specifications/surface/r-statoxide.md).
- **[Algorithm Design Notes](algorithms/README.md)** — Mathematical derivations, numerical stability analyses, complexity bounds, and edge-case specifications across all 15 `kernel/` and `domain/` design notes (all shipped in `0.4.0`).

---

## Repository Tooling & Policy References

- [Makefile](../../Makefile) — Unified build, test, lint, oracle, and policy commands (`CARGO_BUILD_JOBS=4`)
- [Policy Configuration](../../tools/policy.toml) — Declarative **19-crate** 3-tier dependency DAG, forbidden crates, heavy-dependency isolation, and workspace hygiene rules
- [Policy Checker](../../tools/check_policy.py) — Automated verification script enforcing `tools/policy.toml`
- [Supply-Chain Policy](../../deny.toml) — `cargo-deny` license (`MIT OR Apache-2.0`), advisory, and banned-crate rules
- [Engineering Guidelines](../../AGENTS.md) — Engineering red lines, delegation protocol, and verification workflow

---

[Back to Documentation Hub](../README.md)
