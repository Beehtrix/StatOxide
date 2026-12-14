# StatOxide Documentation

Welcome to the documentation hub for **StatOxide** (`0.4.0`), a **19-crate** first-principles statistical computing ecosystem built natively in Rust (**753** curated `prelude` symbols), paired with an ultra-thin zero-copy Python (`abi3-py311`) facade (**535** unique exported symbols across **14** submodules + `statoxide.bayes_dsl.Model` / `so.bayes_dsl`), the pure-Rust **`so-r2`** R-to-Rust contributor compiler (**21/21** tests incl. **10** mature-R 3-way triangulations, ready for crates.io), and the companion native R package repository **[`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide)** (**14/14** domains, **545/545** `testthat` tests, `R CMD check` `0/0/0`, launching via R-universe &amp; GitHub Releases).

---

## Documentation Map

### For Users
- **[User Guide](user-guide/README.md)** — Installation (`cargo add statoxide`, `pip install statoxide`, R via `https://ethannov56.r-universe.dev`, `cargo install so-r2`, and source builds), Cargo feature selection, API conventions, zero-copy `TableView` / NumPy / Arrow PyCapsule / `{nanoarrow}` interoperability, and practical Rust, Python, R, and `so-r2` recipes across the numerical kernel (`special`, `dist`, `linalg`, `formula`, `optim`) and all 9 modeling domains (`stats`, `reg`, `panel`, `tsa`, `learners`, `causal`, `survival`, `multivar`, `bayes`).

### For Contributors & Maintainers
- **[Developer Documentation](developer/README.md)** — Central entry point for architecture, oracle verification, ADRs, crate specifications, and algorithm design notes.
  - [Architecture Overview](developer/architecture/overview.md) — 3-tier **19-crate** workspace DAG (`kernel` &rarr; `domain` &rarr; `surface`) + companion `r-statoxide` repository, zero-copy memory model, numerical &amp; autodiff engine, and multi-surface synchronization contract.
  - [Verification & Oracle Parity Framework](developer/architecture/verification-and-oracles.md) — Live cross-ecosystem oracle verification (**300 Rust tests** incl. **21** `so-r2` tests / **10** mature-R 3-way triangulations &amp; NIST StRD, **26 Python tests**, **597 live Python/R ecosystem oracles** with `0` failed / `0` xfailed / `0` skipped, and **545 R `testthat` tests** in `r-statoxide`), numerical tolerances, benchmarks, and automated policy gates.
  - [ADR Index](developer/decisions/README.md) &bull; [ADR-001: First-Principles Statistical Workspace](developer/decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [ADR-002: Native R Surface (`r-statoxide`) &amp; Pure-Rust R-to-Rust Compiler (`so-r2`)](developer/decisions/ADR-002-r-surface-and-so-r2-compiler.md) — Foundational architectural choices, multi-surface R/compiler topology, and planned future milestones (`R-multiverse`, `so-capi`).
  - [Crate Specifications](developer/specifications/README.md) — Caller-first API contracts for all 16 `kernel` &amp; `domain` crates plus surface specifications for [so-r2](developer/specifications/surface/so-r2.md) and [r-statoxide](developer/specifications/surface/r-statoxide.md).
  - [Algorithm Design Notes](developer/algorithms/README.md) — Mathematical derivations, numerical stability analyses, and complexity bounds across all 15 topic notes.

### Project Root
- [Project README](../README.md) — Capability matrix across all 19 workspace crates + companion `r-statoxide`, live oracle &amp; `--release` benchmark highlights, and Rust/Python/R/`so-r2` quickstarts
- [Changelog](../CHANGELOG.md) — Release notes for `0.4.0`, `so-r2`, `r-statoxide`, and earlier milestones
- [Engineering Guidelines](../AGENTS.md) — Repository invariants, resource budgets, and verification commands
- **Licenses:** Dual-licensed under [LICENSE-MIT](../LICENSE-MIT) and [LICENSE-APACHE](../LICENSE-APACHE) (`MIT OR Apache-2.0`)
