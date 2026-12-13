# StatOxide Documentation

Welcome to the documentation hub for **StatOxide** (`0.4.0`), a complete **18-crate** first-principles statistical computing ecosystem built natively in Rust (**753** curated `prelude` symbols) and paired with an ultra-thin zero-copy Python (`abi3-py311`) facade (**535** unique exported symbols across **14** submodules + `statoxide.bayes_dsl.Model` / `so.bayes_dsl`).

---

## Documentation Map

### For Users
- **[User Guide](user-guide/README.md)** — Installation (`cargo add statoxide`, `pip install statoxide`, source build), Cargo feature selection, API conventions, zero-copy `TableView` / NumPy / Arrow PyCapsule (Polars, PyArrow, Pandas) interoperability, and practical Rust & Python recipes across the numerical kernel (`special`, `dist`, `linalg`, `formula`, `optim`) and all 9 modeling domains (`stats`, `reg`, `panel`, `tsa`, `learners`, `causal`, `survival`, `multivar`, `bayes`).

### For Contributors & Maintainers
- **[Developer Documentation](developer/README.md)** — Central entry point for architecture, oracle verification, ADRs, crate specifications, and algorithm design notes.
  - [Architecture Overview](developer/architecture/overview.md) — 3-tier 18-crate DAG (`kernel` &rarr; `domain` &rarr; `surface`), zero-copy memory model, numerical & autodiff engine, and surface synchronization contract.
  - [Verification & Oracle Parity Framework](developer/architecture/verification-and-oracles.md) — Live cross-ecosystem oracle verification (**597 live oracle tests, 0 failed / 0 xfailed / 0 skipped**, **277 Rust tests** incl. NIST StRD, and **26 Python tests**), numerical tolerances, benchmarks, and automated policy gates.
  - [ADR Index](developer/decisions/README.md) & [ADR-001: First-Principles Statistical Workspace](developer/decisions/ADR-001-first-principles-statistical-workspace.md) — Foundational architectural choices, rejected alternatives, and Wave 0–5 blueprint (all 18 crates shipped in `0.4.0`).
  - [Crate Specifications](developer/specifications/README.md) — Caller-first API contracts for all 16 `kernel` & `domain` crates (plus surface exposure contracts).
  - [Algorithm Design Notes](developer/algorithms/README.md) — Mathematical derivations, numerical stability analyses, and complexity bounds across all 15 topic notes.

### Project Root
- [Project README](../README.md) — Capability matrix across all 18 crates, live oracle & `--release` benchmark highlights, and Rust/Python quickstarts
- [Changelog](../CHANGELOG.md) — Release notes for `0.4.0` and earlier milestones
- [Engineering Guidelines](../AGENTS.md) — Repository invariants, resource budgets, and verification commands
- **Licenses:** Dual-licensed under [LICENSE-MIT](../LICENSE-MIT) and [LICENSE-APACHE](../LICENSE-APACHE) (`MIT OR Apache-2.0`)
