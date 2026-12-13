# AGENTS.md — StatOxide Engineering & Agent Guidelines

This document defines the non-negotiable engineering standards, architectural invariants, agent delegation protocol, resource budgets, and verification gates for **StatOxide** (`statoxide`).

> **Scope separation:** This file governs engineering workflow and AI-agent execution. Human-oriented user and developer documentation lives under [docs/](docs/README.md) and must remain free of AI-agent coordination chatter.

---

## 1. Project Identity & Zero-Legacy Policy

- **Identity:** StatOxide is a first-principles statistical computing ecosystem built in **Rust as a first-class library**, paired with an ultra-thin zero-copy **Python `abi3-py311`** facade (`so-py`, with Rust extension crate in `crates/so-py/` and Python packaging/tests in `py-statoxide/`).
- **Reboot baseline:** Version `0.4.0` is the clean-slate rewrite public release baseline (superseding pre-reboot `0.3.0`, archived on `archive/v0.3.0-legacy` / `archive/v0.3-pre-reboot`, and legacy `v0.2`, archived on `archive/v0.2-final`).
- **License:** Dual-licensed under `MIT OR Apache-2.0` (see [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE)).
- **Permanent zero-legacy rule:** Never introduce compatibility shims, deprecated wrappers, or parallel legacy paths. **Replace, don't append.**

---

## 2. Human-in-the-Loop & Honesty Discipline

1. **Design before code:** Non-trivial API, crate, or algorithmic work starts with an ADR ([docs/developer/decisions/](docs/developer/decisions/README.md)), a crate specification ([docs/developer/specifications/](docs/developer/specifications/README.md)), or an algorithm design note ([docs/developer/algorithms/](docs/developer/algorithms/README.md)).
2. **Strict honesty:** Never claim an unbuilt crate, unverified oracle parity, or unexecuted check as complete. Distinguish **Wave 0 active bootstrap** from **Waves 1–5 planned work** in every report, doc, and commit.
3. **OSS-clean red line:** Never commit absolute local home-directory paths, personal email addresses, credentials, machine-specific artifacts, or temporary scratch files.
4. **Link integrity red line:** Every relative markdown link in `README.md`, `AGENTS.md`, and `docs/**` must resolve to an existing tracked file. Use inline code formatting for planned future paths.

---

## 3. Three-Tier Architecture (`kernel` → `domain` → `surface`)

StatOxide uses an 18-crate acyclic three-tier statistical computing topology (see [Architecture Overview](docs/developer/architecture/overview.md) and [ADR-001](docs/developer/decisions/ADR-001-first-principles-statistical-workspace.md)):

| Tier | Crates | Dependency Rule |
| :--- | :--- | :--- |
| **Kernel (`kernel`)** | `so-core`, `so-special`, `so-linalg`, `so-autodiff`, `so-optim`, `so-dist`, `so-formula` | May depend only on lower `kernel` crates; **never** on `domain` or `surface`. |
| **Modeling Domains (`domain`)** | `so-stats`, `so-reg`, `so-panel`, `so-tsa`, `so-survival`, `so-multivar`, `so-learners`, `so-causal`, `so-bayes` | Depend on `kernel` and strictly whitelisted peer `domain` edges declared in [tools/policy.toml](tools/policy.toml). **Never** on `surface`. |
| **Surfaces (`surface`)** | `statoxide` (pure-Rust umbrella crate), `so-py` (PyO3 `abi3-py311` facade: `crates/so-py/` + `py-statoxide/`) | Independent sibling surfaces: both depend directly on `kernel` and `domain`, never on each other (`independent_siblings`). Zero duplicated math. |

### Structural Invariants

- **Clean root kernel (`so-core`):** `so-core` has zero workspace dependencies and no `build.rs` (enforced by [tools/policy.toml](tools/policy.toml)).
- **Independent sibling surfaces:** `so-py` binds directly to `kernel` and `domain` crates rather than depending on `statoxide`, keeping the Rust umbrella and Python extension decoupled.
- **No toy built-in DataFrame:** Operate on zero-copy columnar/table views (`ColumnView`, `TableView`) in `so-core` and exchange data at the Python boundary via zero-copy NumPy buffers and Arrow PyCapsule (`__arrow_c_array__` / `__arrow_c_stream__`).
- **Thin Python facade:** `so-py` (`crates/so-py/` + `py-statoxide/`) must contain **zero statistical algorithms**—only zero-copy marshaling, GIL release around Rust compute, optional Python `NuisanceLearner` callback bridging, and typed result wrappers.
- **Vertical wave synchronization:** Each wave (W1–W5) delivers Rust first-class API + `statoxide` feature re-export + `so-py` binding + mature-ecosystem oracle verification + benchmarks as one closed vertical slice.

---

## 4. Heavy-Dependency Isolation & Supply-Chain Policy

Dependency boundaries are mechanically enforced by [tools/policy.toml](tools/policy.toml), [tools/check_policy.py](tools/check_policy.py), and [deny.toml](deny.toml):

- **Single authoritative linalg core:** `faer` (dense & sparse) is isolated exclusively inside `so-linalg`. Forbidden: `ndarray↔faer` copy loops, system BLAS/LAPACK (`blas-src`, `lapack-src`, `openblas-src`), `nalgebra`.
- **Pure-Rust special functions:** `libm` is isolated inside `so-special`. Forbidden: `statrs`.
- **Pure-Rust nuisance learners:** `so-learners` is 100% pure Rust. Forbidden: C/C++ ML FFI bindings (e.g., LightGBM/XGBoost/GRF C++ wrappers).
- **FFI isolation:** `pyo3`, `numpy`, and Arrow C Data Interface bindings live exclusively inside `so-py`, never in `kernel`, `domain`, or `statoxide`.
- **Licenses & advisories:** All crates must pass `cargo deny check` under `MIT OR Apache-2.0`-compatible licensing rules in [deny.toml](deny.toml).

---

## 5. Numerical & Statistical Red Lines

1. **No silent corruption:** Never silently drop `NaN`/`Inf`, swallow non-convergence, or invert singular/ill-conditioned matrices without explicit diagnostics. Return typed `SoError` variants.
2. **Numerically stable algorithms first:** Prefer column-pivoted QR / SVD over normal equations ($X^\top X$), Welford/Chan moments, log-space likelihoods with log-sum-exp, Cholesky/LDLT positive-definiteness checks, and compensated accumulation where cancellation threatens precision.
3. **Deterministic reproducibility:** Every stochastic routine (resampling, cross-fitting, trees/forests, MCMC, ADVI, SMC) must accept an explicit deterministic seed (`SoRng` / `u64`) and produce bit-reproducible or seed-deterministic results independent of Rayon thread scheduling where specified.
4. **Zero-allocation hot paths:** `so-autodiff` compiled graph evaluation and inner optimizer/MCMC leapfrog loops must operate over pre-allocated buffers without heap allocation per step.
5. **No panics in library code:** `unwrap()`, `expect()`, `panic!()`, `todo!()`, and `unimplemented!()` are forbidden in non-test library code. `unsafe` is forbidden outside audited zero-copy buffer/FFI boundaries and requires an explicit `// SAFETY:` justification.
6. **Authoritative oracle parity:** Every statistical estimator must be validated against mature reference ecosystems (NIST StRD, SciPy, statsmodels, linearmodels, arch, lifelines, DoWhy/DoubleML/EconML, PyMC/ArviZ, R `stats`/`MASS`/`sandwich`/`fixest`/`survival`/`did`/`grf`/`rdrobust`/`lavaan`, Stata) per [Verification & Oracles](docs/developer/architecture/verification-and-oracles.md).

---

## 6. Coordinator–Subagent Delegation Protocol

When executing multi-crate or cross-cutting waves with subagents:

1. **Disjoint ownership:** Assign each subagent an explicit, non-overlapping set of files/crates before spawning. No two concurrent subagents may edit the same file.
2. **Vertical slices:** Decompose work by coherent vertical slices (spec → kernel/domain implementation → surface binding → oracle tests) rather than disconnected horizontal stubs.
3. **Coordinator responsibility:** The coordinator owns architectural integration, cross-crate API coherence, final workspace verification, and pre-commit deduplication audit.
4. **Pre-commit audit checklist:** Before committing any wave or slice:
   - Zero dead code / zero-caller internal helpers.
   - Zero duplicated math across crates (shared primitives belong in `kernel`).
   - Full policy, lint, format, doc-link, and OSS-hygiene pass.
   - `README.md`, `CHANGELOG.md`, and `docs/` accurately reflect shipped vs. planned state.

---

## 7. CPU, RAM & Build Resource Budget

- **Mandatory job cap:** Always run Cargo with `CARGO_BUILD_JOBS=4` to bound RAM spikes during `faer`, Rayon, and PyO3 compilation.
- **No concurrent Cargo builds:** Never launch two `cargo` invocations concurrently against the same workspace `target/` directory (causes lock contention and OOM pressure). Serialize workspace builds and tests.
- **Targeted iteration:** Use `CARGO_BUILD_JOBS=4 cargo test -p <crate>` while iterating on a single crate; run full workspace checks once per completed slice.
- **Thread discipline in tests:** Cap `RAYON_NUM_THREADS=4` during heavy parallel test suites on constrained developer machines.

---

## 8. Lint Ratchet & Policy Gates

- **Zero-warning policy:** All Rust code compiles with `-D warnings` under workspace lint rules, `clippy.toml`, and crate-root strict lint denials enforced by [tools/policy.toml](tools/policy.toml) (`unreachable_pub`, `unused_crate_dependencies`, `clippy::unwrap_used`, `clippy::expect_used`, `clippy::print_stdout`, `clippy::print_stderr`, `clippy::unused_self`, `clippy::allow_attributes_without_reason`, and `#![forbid(unsafe_code)]` outside allowlisted FFI boundary files).
- **Ratchet rule:** Lints and policy rules only tighten over time. Never weaken `clippy.toml`, `deny.toml`, or [tools/policy.toml](tools/policy.toml) to make a failing check pass. Localized `#[allow(...)]` attributes must include an explicit `reason = "..."`.
- **Automated policy gate:** [tools/check_policy.py](tools/check_policy.py) validates workspace tier dependencies, forbidden crates, OSS hygiene, and structural invariants defined in [tools/policy.toml](tools/policy.toml).

---

## 9. Living Documentation Separation

| Path | Audience | Purpose |
| :--- | :--- | :--- |
| [README.md](README.md) | Users & Contributors | Honest project overview, capability matrix by wave status, quickstart |
| [CHANGELOG.md](CHANGELOG.md) | Users & Maintainers | Chronological record of shipped changes per version |
| `AGENTS.md` (this file) | Engineers & AI Agents | Engineering red lines, delegation rules, build budgets, verification commands |
| [docs/user-guide/](docs/user-guide/README.md) | End Users | Rust & Python usage guides (authored strictly for shipped features) |
| [docs/developer/](docs/developer/README.md) | Contributors | Architecture, oracle verification, ADRs, crate specs, algorithm derivations |

---

## 10. Verification Commands

Run all gates sequentially (never concurrently) before completing a slice or opening a PR. Prefer the unified targets in [Makefile](Makefile) (which export `CARGO_BUILD_JOBS ?= 4`):

```bash
# 1. Full static verification (fmt, clippy + ruff lint, cargo-deny, policy, cargo check)
make check

# 2. Individual gates
make policy        # python3 tools/check_policy.py (tier DAG, forbidden deps, OSS hygiene)
make fmt           # cargo fmt --all -- --check
make lint          # cargo clippy --workspace --lib --no-deps -- -D warnings + ruff check
make deny          # cargo deny check advisories bans sources licenses

# 3. Rust & Python test suites (note: Rust tests exclude the PyO3 cdylib `so-py`)
make test-rust     # CARGO_BUILD_JOBS=4 cargo test --workspace --exclude so-py
make build-dev     # build `so-py` extension module via maturin
make test-py       # pytest suite (non-oracle unit/integration tests)
make oracle        # external oracle parity test suite (`pytest -m oracle`)
```
