# StatOxide Documentation

Welcome to the documentation hub for **StatOxide** (`0.3.0-alpha.1`), a complete **18-crate** first-principles statistical computing ecosystem built natively in Rust and paired with an ultra-thin zero-copy Python (`abi3-py311`) facade (**14** submodules + `statoxide.bayes_dsl.Model`).

---

## Documentation Map

### For Users
- **[User Guide](user-guide/README.md)** — Installation, Cargo feature selection, zero-copy `TableView` / NumPy / Arrow PyCapsule (Polars, PyArrow, Pandas) interoperability, and practical Rust & Python recipes across all 9 modeling domains (`stats`, `reg`, `panel`, `tsa`, `learners`, `causal`, `survival`, `multivar`, `bayes`).

### For Contributors & Maintainers
- **[Developer Documentation](developer/README.md)** — Central entry point for architecture, oracle verification, ADRs, crate specifications, and algorithm design notes.
  - [Architecture Overview](developer/architecture/overview.md) — 3-tier 18-crate DAG (`kernel` &rarr; `domain` &rarr; `surface`), zero-copy memory model, numerical & autodiff engine, and surface synchronization contract.
  - [Verification & Oracle Parity Framework](developer/architecture/verification-and-oracles.md) — Live mature-ecosystem oracles (134 live tests, 0 xfail across NIST StRD, Python, and R), numerical tolerances, benchmarks, and automated policy gates.
  - [ADR Index](developer/decisions/README.md) & [ADR-001: First-Principles Statistical Workspace](developer/decisions/ADR-001-first-principles-statistical-workspace.md) — Foundational architectural choices, rejected alternatives, and Wave 0–5 blueprint.
  - [Crate Specifications](developer/specifications/README.md) — Caller-first API contracts for all 16 `kernel` & `domain` crates (plus surface exposure contracts).
  - [Algorithm Design Notes](developer/algorithms/README.md) — Mathematical derivations, numerical stability analyses, and complexity bounds across all 15 topic notes.

### Project Root
- [Project README](../README.md) — Capability matrix across all 18 crates, live oracle & `--release` benchmark highlights, and Rust/Python quickstarts
- [Changelog](../CHANGELOG.md) — Release notes for `0.3.0-alpha.1` and earlier milestones
- [Engineering Guidelines](../AGENTS.md) — Repository invariants, resource budgets, and verification commands
- [License](../LICENSE) — `MIT OR Apache-2.0`
