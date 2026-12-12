# StatOxide Documentation

Welcome to the documentation hub for **StatOxide** (`0.3.0-alpha.1`), a first-principles statistical computing ecosystem built natively in Rust with an ultra-thin zero-copy Python (`abi3-py311`) facade.

---

## Documentation Map

### For Users
- **[User Guide](user-guide/README.md)** — Guides for the first-class Rust crate (`statoxide`) and the zero-copy Python facade (`so-py`), covering NumPy/Polars/Pandas/PyArrow interoperability and domain workflows as each wave ships.

### For Contributors & Maintainers
- **[Developer Documentation](developer/README.md)** — Central entry point for architecture, verification, decisions, specifications, and algorithm design notes.
  - [Architecture Overview](developer/architecture/overview.md) — 3-tier 18-crate DAG (`kernel` → `domain` → `surface`), zero-copy memory model, numerical engine, and surface synchronization contract.
  - [Verification & Oracle Parity Framework](developer/architecture/verification-and-oracles.md) — Authoritative statistical oracles (NIST StRD, Python, R, Stata), numerical tolerances, benchmarks, and policy enforcement.
  - [ADR-001: First-Principles Statistical Workspace](developer/decisions/ADR-001-first-principles-statistical-workspace.md) — Foundational architectural choices, rejected alternatives, and Wave 0–5 roadmap.

### Project Root
- [Project README](../README.md) — High-level overview, capability matrix, and Wave 0 quickstart
- [Changelog](../CHANGELOG.md) — Release notes and reboot milestones
- [License](../LICENSE) — `MIT OR Apache-2.0`
