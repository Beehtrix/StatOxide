# ADR-002: Native R Surface (`r-statoxide`) & Pure-Rust R-to-Rust Contributor Compiler (`so-r2`)

> [!NOTE]
> **Active Design (`0.5.0` Track — Not Yet Shipped):** StatOxide `0.4.0` ships all **18** workspace crates across `kernel` (7), `domain` (9), and `surface` (`statoxide` and `so-py`). Both initiatives defined in this ADR—the companion R package repository `EthanNOV56/r-statoxide` and the Tier-3 contributor compiler crate `crates/so-r2`—are **Planned / Active Design for the `0.5.0` track** and are not yet shipped.

- **Status:** Accepted *(Active Design — `0.5.0` track)*
- **Date:** 2026-12-14
- **Release Target:** `0.5.0`
- **License:** `MIT OR Apache-2.0` (see [LICENSE-MIT](../../../LICENSE-MIT) and [LICENSE-APACHE](../../../LICENSE-APACHE))
- **Specifications:** [r-statoxide Surface Specification](../specifications/surface/r-statoxide.md) &bull; [so-r2 Compiler Specification](../specifications/surface/so-r2.md)

---

## Context

[ADR-001](ADR-001-first-principles-statistical-workspace.md) established StatOxide's three-tier pure-Rust statistical computing architecture (`kernel` → `domain` → `surface`), shipped in `0.4.0` across 18 crates with zero-copy NumPy and Arrow PyCapsule Python bindings (`so-py`) and 597 live cross-ecosystem oracle checks.

Two structural gaps remain on the path toward making StatOxide a durable, cross-language statistical computing foundation:

1. **First-Class Access for the R Statistical Ecosystem:** Academic statistics, econometrics, biostatistics, causal inference, and epidemiology continue to center on R (`stats`, `MASS`, `sandwich`, `fixest`, `survival`, `did`, `grf`, `rdrobust`, `lavaan`). Today, R users cannot invoke StatOxide's pure-Rust numerical core natively without crossing into Python or re-implementing methods in C++/Rcpp/Fortran.
2. **High Friction When Absorbing New Academic Estimators:** Frontier statistical and econometric estimators are overwhelmingly published first as base-R reference scripts or CRAN replication packages. Hand-porting R scripts into panic-free, zero-`unwrap()`, numerically hardened Rust—while replacing finite-difference `optim()` gradients with analytical derivatives and authoring R-oracle parity tests—creates a steep contributor bottleneck.

Addressing both gaps together lets StatOxide close a virtuous cross-ecosystem loop: contributors can translate, auto-differentiate, verify, and absorb new R estimators into pure-Rust `domain` crates with `so-r2`, and immediately deliver those estimators back to Rust (`statoxide`), Python (`so-py`), and R (`r-statoxide`) users at native compiled speed.

---

## Architectural Vision: One Core, Multi-Surface + Shared Statistical IR + Progressive C-ABI

StatOxide extends the three-tier topology of [Architecture Overview](../architecture/overview.md) around four long-term pillars:

1. **Single Pure-Rust Statistical Core Pillar:** All numerical linear algebra (`so-linalg` over `faer`), audited special functions (`so-special` over `libm`), distributions (`so-dist`), optimization (`so-optim`), automatic differentiation (`so-autodiff`), formula compilation (`so-formula`), and all 9 modeling domains live exclusively in the 16 pure-Rust `kernel` and `domain` crates. Zero statistical algorithms are ever duplicated inside language surfaces.
2. **Shared Statistical Computation IR:** `so-formula`, `so-autodiff`, `so-dist`, and `so-optim` progressively serve as a language-neutral Statistical Computation IR shared by handwritten Rust estimators, the Bayesian PPL (`so-bayes`), and the `so-r2` R-to-Rust compiler back-end.
3. **Zero-Copy Columnar & Matrix Interchange Across Languages:** Tabular interchange standardizes on the **Arrow C Data Interface** (`__arrow_c_array__` / `__arrow_c_stream__` in `so-py`; `{nanoarrow}` in `r-statoxide`), paired with direct zero-copy native array borrowing (`faer::MatRef` matches R's native column-major matrix memory layout without copying or transposing).
4. **Progressive C-ABI Horizon (Reserved, Post-`0.5.0`):** A future Tier-3 surface crate (`so-capi`, exposing a versioned C99 header `statoxide.h` + Arrow C Data Interface ABI) is reserved for post-`0.5.0` adoption so Julia (`ccall`), C/C++, WebAssembly (`wasm32`), and DuckDB/database extensions can bind directly to the same Rust core without duplicating FFI logic.

```mermaid
flowchart TD
    subgraph Core["StatOxide Core (16 Pure-Rust Crates — Shipped in 0.4.0)"]
        IR["Shared Statistical IR: so-formula · so-autodiff · so-dist · so-optim"]
        Low["Foundations: so-core · so-special (libm) · so-linalg (faer)"]
        Dom["9 Modeling Domains: so-stats · so-reg · so-panel · so-tsa · so-survival · so-multivar · so-learners · so-causal · so-bayes"]
        Low --> IR
        IR --> Dom
    end

    subgraph Surfaces["Tier 3: Independent Sibling Surfaces & External Bindings"]
        Rust["statoxide (Rust Umbrella — Shipped 0.4.0)"]
        Py["so-py (PyO3 abi3-py311 + Arrow PyCapsule — Shipped 0.4.0)"]
        R2["so-r2 (Pure-Rust R-to-Rust Compiler — Planned 0.5.0)"]
        Rpkg["r-statoxide (Separate Repo: savvy + nanoarrow — Planned 0.5.0)"]
        Capi["so-capi (statoxide.h C-ABI for Julia/WASM/DuckDB — Reserved Post-0.5.0)"]
    end

    Dom --> Rust
    Dom --> Py
    IR --> R2
    Low --> R2
    Dom --> Rpkg
    Dom -.-> Capi
    R2 -. "Reviewed .rs + R Oracle Tests (Absorb)" .-> Dom
```

---

## Decision

StatOxide adopts five locked architectural decisions for the `0.5.0` cycle:

### 1. Polars-Style Dual-Repository Topology

- **Main Workspace (`https://github.com/EthanNOV56/StatOxide`):** Continues to host the 18 existing Rust/Python crates plus the new Tier-3 `surface` crate `crates/so-r2` (19 workspace crates once implemented).
- **Companion R Package Repository (`https://github.com/EthanNOV56/r-statoxide`):** Hosts the R package with `DESCRIPTION` at the repository root, matching standard R tooling (`pak`, `remotes`, R-universe, R-multiverse) without introducing R `configure` scripts, generated `man/*.Rd` files, or binary release tags into the main Rust workspace.
- **Dependency & Local Co-Development Contract:**
  - `r-statoxide`'s `src/rust/Cargo.toml` declares versioned crates.io dependencies on `so-*` crates matching the target StatOxide release series.
  - Contributors developing `StatOxide` and `r-statoxide` side-by-side wire local sibling checkouts (e.g., `../StatOxide/crates/so-core`, etc.) through uncommitted Cargo `[patch.crates-io]` overrides in local `.cargo/config.toml`—never committing absolute filesystem paths or git-URL dependencies.

### 2. `r-statoxide` FFI, Zero-Copy Memory, NA Validation & Dual-Layer R API

Full interface details are specified in [r-statoxide Surface Specification](../specifications/surface/r-statoxide.md). The binding invariants are:

- **FFI & Arrow Stack (`savvy` + `{nanoarrow}`):** `r-statoxide` binds Rust to R's C API through `savvy` (minimal codegen, explicit `Result<T, savvy::Error>` error boundary, safe `ExternalPtr` ownership) and ingests Arrow tables/streams via `{nanoarrow}`'s pure-C Arrow C Data Interface—avoiding any compile-time or runtime dependency on C++ `{arrow}`.
- **Zero-Copy Memory & Column-Major Parity:**
  - R `numeric` (`REALSXP`) vectors borrow directly as `&[f64]`.
  - R `matrix` objects are natively column-major, mapping directly into `so_linalg::mat_ref_col_major` (`faer::MatRef<'_, f64>`) with zero copy and zero transpose.
  - R `data.frame`, `tibble`, `data.table`, and `{nanoarrow}` streams ingest directly into `so_core::TableView` without copying contiguous `numeric` columns.
- **Explicit R Missing-Sentinel Validation:** R encodes missing values using type-specific sentinels (`NA_real_` IEEE-754 payload `1954`, `NA_integer_` = `i32::MIN`, `NA_logical_` = `i32::MIN`, `NA_character_`). Every boundary adapter explicitly inspects these sentinels and translates them into `so_core::MissingPolicy` (`Omit`, `Raise`, or `Propagate`)—preventing silent corruption such as casting `NA_integer_` to `-2147483648` or `NA_logical_` to `TRUE`.
- **Single Formula Truth (`so-formula`) + Matrix Escape Hatch:** `r-statoxide` routes R `formula` objects directly into `so-formula` (via canonical `deparse1()` UTF-8 strings) rather than re-implementing design-matrix expansion in R `stats::model.matrix`. This guarantees identical Wilkinson–Rogers contrasts, splines, multi-part HDFE/IV formulas, and zero-leakage `FormulaEncoding` prediction across Rust, Python, and R. Direct matrix/vector entry points (`*_fit(X, y)`) provide a zero-overhead escape hatch.
- **Dual-Layer R API:**
  - *Layer 1 — Idiomatic Top-Level & S3 Generics:* Ergonomic `so_*()` functions (`so_ols`, `so_glm`, `so_feols`, `so_arima`, `so_cox`, `so_dml`, etc.) returning typed S3 objects (`so_fit` hierarchy) supporting `print`, `summary`, `coef`, `vcov`, `confint`, `predict`, `residuals`, `fitted`, `nobs`, `logLik`, and optional `{broom}` (`tidy`, `glance`) methods.
  - *Layer 2 — Complete 14-Module Namespace:* A locked exported environment `so` exposing `so$<module>$<fn>()` across all 14 StatOxide functional domains (`special`, `dist`, `linalg`, `formula`, `optim`, `stats`, `reg`, `panel`, `tsa`, `learners`, `causal`, `survival`, `multivar`, `bayes`), preserving complete symbol discoverability and 1:1 cross-language parity with `so-py` and `statoxide`.

### 3. Polars-Style Prebuilt R Binary Distribution

- **Distribution Channels:** `r-statoxide` distributes primarily through:
  1. **`https://ethannov56.r-universe.dev`** (continuous and release binary repository for Linux, macOS, and Windows),
  2. **`https://community.r-multiverse.org`** (community-curated release registry), and
  3. **GitHub Releases prebuilt static Rust libraries** (`libstatoxide_r.a`).
- **Prebuilt Cross-Compilation Matrix:** Automated GitHub Actions release builds publish static archives for:
  - Linux: `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`
  - macOS: `x86_64-apple-darwin`, `aarch64-apple-darwin`
  - Windows: `x86_64-pc-windows-gnu` (**MinGW-Rtools ABI**, matching Rtools on Windows; never MSVC).
- **Checksummed Download & Source Fallback:** Release SHA-256 digests are tracked in `tools/lib-sums.tsv`. During `R CMD INSTALL`, `configure` / `configure.win` automatically downloads and SHA-256-verifies the matching static archive whenever `NOT_CRAN=true` or `MY_UNIVERSE` is set, and falls back deterministically to local `cargo build --release` when `LIBSTATOXIDE_BUILD=true` or no prebuilt target matches.
- **CRAN Deferred Intentionally:** CRAN submission is deferred as an optional post-`0.5.0` milestone so StatOxide avoids MSRV downgrades, 5 MB vendored source-tarball restrictions, and offline-only build constraints during active feature development.

### 4. `so-r2`: Pure-Rust R-to-Rust Contributor Compiler & Verification Suite

Full compiler stages and primitive lowering rules are specified in [so-r2 Compiler Specification](../specifications/surface/so-r2.md). The governing decisions are:

- **Tier-3 Independent Surface Crate:** `crates/so-r2` (`publish = true`, `cargo install so-r2`) joins `statoxide` and `so-py` as a third independent sibling in Tier 3 (`surface`). It enforces `#![forbid(unsafe_code)]`, `no_build_rs`, zero C/C++ dependencies (never linking `libR`), and the full workspace strict lint ratchet.
- **Contributor Emit-and-Absorb Workflow (Zero Proc-Macro Pollution):** `so-r2` operates as a contributor toolchain generating readable, formatted, clippy-clean `.rs` modules and companion R-oracle parity tests that engineers review and absorb into `domain` crates. Production `kernel` and `domain` crates never depend on `so-r2` or compile R source via proc-macros. An optional prototype proc-macro crate (`so-r2-macros` / `r_kernel!`) may reuse the same pure-Rust compiler core strictly for standalone prototyping outside `kernel`/`domain`.
- **Zero-Annotation Runtime Tracing + Static AST Inference:** Rather than requiring custom type comments inside R files, `so-r2 trace` executes unmodified `estimator.R` + `example.R` inside an isolated `Rscript --vanilla` subprocess, capturing parameter/return types, dimensions, named `list(...)` schemas, and 17-digit bit-exact golden R outputs into a versioned JSON `TraceArtifact`. Static AST analysis merges with `TraceArtifact` to disambiguate scalars from length-1 vectors, infer local bindings, and synthesize typed Rust result structs (with explicit `--override name=type` support).
- **Automatic `so-autodiff` Gradient Synthesis for `optim()`:** When an R estimator invokes `optim(par, fn)` without an analytical `gr`, `so-r2` checks objective differentiability and automatically lowers `fn` to forward-mode `so-autodiff::Dual` or compiled static reverse-mode `so-autodiff::GraphBuilder` gradients, wiring exact analytical derivatives directly into `so-optim::minimize_lbfgs_b` / `minimize_lbfgs` / `minimize_bfgs`.
- **Idiomatic Panic-Free Codegen & Built-In Oracle Verification:** Emitted Rust code returns `so_core::SoResult<T>`, validates inputs with `validate_finite_slice` / `validate_finite_mat`, converts 1-based R indexing to bounds-checked 0-based Rust indexing, maps R math/stat calls onto `so-linalg`/`so-special`/`so-dist`/`so-optim`, emits zero `unwrap()`/`expect()`/`panic!`, and ships with an auto-generated golden parity test verified against `TraceArtifact` and live `Rscript`.

### 5. Mechanical Governance & Honesty Continuity

- Neither `r-statoxide` nor `so-r2` weakens any existing invariant in [tools/policy.toml](../../../tools/policy.toml), [tools/check_policy.py](../../../tools/check_policy.py), or [deny.toml](../../../deny.toml).
- Documentation, release notes, and status matrices distinguish shipped `0.4.0` capabilities from `0.5.0` planned/in-progress work until each verification gate passes end-to-end.

---

## Alternatives Considered & Rejected

| Alternative | Why Rejected |
| :--- | :--- |
| **Hosting the R package inside a subdirectory of `EthanNOV56/StatOxide`** | R package managers (`pak`, `remotes::install_github`, R-universe, R-multiverse) expect `DESCRIPTION` at repository root. Separating `EthanNOV56/r-statoxide` (the Polars dual-repo model) keeps R packaging, `tools/lib-sums.tsv`, and binary release workflows decoupled from Rust crate publishing. |
| **Using `extendr` instead of `savvy` for R FFI** | `savvy` provides a smaller dependency graph, explicit C/R glue code generation with deterministic drift checking, minimal macro complexity, and clean compatibility with prebuilt static libraries and `{nanoarrow}` C Data Interface bridges. |
| **Using the full R `{arrow}` package instead of `{nanoarrow}`** | R's `{arrow}` package carries a heavy C++ `libarrow` build and runtime footprint. `{nanoarrow}` is a lightweight pure-C implementation of the exact Arrow C Data Interface (`ArrowSchema`/`ArrowArray`/`ArrowArrayStream`) with minimal install overhead. |
| **Delegating R formulas to `stats::model.matrix`** | Splits formula semantics between R and Rust/Python, forfeits `fixest`-style multi-part HDFE/IV formulas, and breaks zero-leakage `FormulaEncoding` serialization and out-of-sample `predict()` parity. `so-formula` remains the single formula truth across all surfaces. |
| **Targeting `x86_64-pc-windows-msvc` for Windows R binaries** | R on Windows is built with MinGW-w64 (Rtools). Linking MSVC static libraries into an Rtools GCC shared library causes CRT/ABI incompatibilities. `x86_64-pc-windows-gnu` matches Rtools natively. |
| **Targeting CRAN immediately in `0.5.0`** | CRAN's 5 MB source tarball ceiling, older Rust MSRV constraints, and restrictions on downloading prebuilt binaries during install would distort core Rust architecture prematurely. R-universe + R-multiverse provide zero-friction binary installation immediately; CRAN remains a clean post-`0.5.0` option. |
| **Linking `libR` inside `so-r2` to evaluate R in-process** | Violates StatOxide's zero-C-build-dep rule, requires local R development headers to compile `so-r2`, breaks `cargo install so-r2` portability, and introduces unsafe FFI into a pure-Rust compiler crate. Isolating `Rscript` as an optional subprocess keeps `so-r2` `#![forbid(unsafe_code)]` with zero C dependencies. |
| **Mandatory manual R type annotations or LLM-only translation for `so-r2`** | Manual type annotations add friction on unmodified academic replication scripts; LLM-only translation is non-deterministic and lacks formal guarantees for 1-to-0 indexing, `so-autodiff` lowering, and oracle provenance. Zero-annotation `Rscript` tracing captures both types and golden oracles deterministically in one pass. |
| **Embedding R proc-macros directly inside `kernel`/`domain` crates** | Hides generated numerical code from review, complicates `clippy`/policy audits, and couples production crates to compiler internals. Absorbing human-reviewed `.rs` source files preserves StatOxide's readability, auditability, and compile-time hygiene. |

---

## Consequences

### Positive
- **True Three-Language Parity (Rust + Python + R):** Users in Rust, Python, and R execute the exact same pure-Rust numerical algorithms, formula compiler, and variance-covariance estimators with zero-copy data exchange.
- **Zero-Copy Column-Major R Matrix Speed:** Because R matrices and `faer` matrices share column-major memory layout, dense econometric and multivariate workflows incur zero transpose or copy overhead at the R boundary.
- **Instant R Binary Installation:** R users install `statoxide` from R-universe or R-multiverse in seconds via checksummed prebuilt static archives—no local Rust toolchain required.
- **Accelerated Statistical Coverage Growth:** Contributors can port academic R estimators with `so-r2` in a deterministic, oracle-verified pipeline that upgrades finite-difference R `optim()` routines into compiled analytical-gradient `so-autodiff` + `so-optim` Rust kernels.
- **Clean Future Multi-Language Path:** Reserving `so-capi` (`statoxide.h`) + Arrow C Data Interface establishes a principled bridge to Julia, C/C++, WebAssembly, and SQL engines without redesigning the core.

### Trade-offs & Mitigations
- **Cross-Repository Version Coordination (`StatOxide` ↔ `r-statoxide`):**
  - *Mitigation:* Pin `r-statoxide` to crates.io `so-*` releases; automate binary builds and `tools/lib-sums.tsv` updates via GitHub Actions on release tags; provide documented relative-path `[patch.crates-io]` instructions for local sibling development.
- **Strict R Subset Boundaries in `so-r2`:**
  - *Mitigation:* `so-r2` targets numerical/statistical R algorithms rather than arbitrary metaprogramming. Unsupported constructs (`eval`, `parse`, NSE, external C-backed CRAN calls) fail fast with precise line/column `SoR2Diagnostic` messages rather than emitting unsound Rust.
- **R Missing-Sentinel Subtlety (`NA_real_` vs `NaN`, `NA_integer_` = `i32::MIN`):**
  - *Mitigation:* Centralize all R sentinel inspection in a single audited `na_bridge.rs` module inside `r-statoxide`, gated by exhaustive `testthat` tests covering every R atomic type and every `MissingPolicy` variant.

---

## Policy & Governance Invariants

When `crates/so-r2` is added to the `StatOxide` workspace, [tools/policy.toml](../../../tools/policy.toml) will be extended monotonically (never weakened) with:

- `[architecture.tiers]`: `so-r2 = "surface"`
- `[architecture] independent_siblings`: `["statoxide", "so-py", "so-r2"]`
- `[architecture] no_build_rs`: append `"so-r2"`
- `[unsafe_audit] forbid_crates`: append `"crates/so-r2/src/lib.rs"`
- `[strict_lint_ratchet] crates`: append `"crates/so-r2/src/lib.rs"`
- `[architecture.heavy_deps]`: unchanged (`libm` stays isolated in `so-special`, `faer` in `so-linalg`, `pyo3`/`numpy` in `so-py`).

In the companion repository `EthanNOV56/r-statoxide`:
- License remains dual `MIT OR Apache-2.0`.
- Any `unsafe` required solely by `{nanoarrow}` C Data Interface pointer import is isolated to a single audited `src/rust/src/arrow_bridge.rs` file with `// SAFETY:` comments, matching `crates/so-py/src/arrow_bridge.rs`.
- CI gates `R CMD check`, `savvy-cli` codegen sync, SHA-256 `tools/lib-sums.tsv` verification, and live `testthat` parity tests against CRAN reference packages.

---

## Phased Execution Plan (`0.5.0` Track)

| Phase | Scope | Key Deliverables & Gates | Status |
| :---: | :--- | :--- | :---: |
| **Phase 0** | **Design & Specifications** | ADR-002 accepted; caller-first specifications for `r-statoxide` and `so-r2` indexed in `docs/developer/`; `python3 tools/check_policy.py` passes 5/5. | **Active** |
| **Phase 1** | **`so-r2` Compiler Core (`crates/so-r2`)** | Workspace & `tools/policy.toml` registration; 5-stage compiler (`tracer`, `parser`, `ir`, `autodiff_pass`, `codegen`); CLI (`trace`, `translate`, `absorb`, `verify`); dogfood translation & live-R parity verification of 2 real academic R estimators. | Planned |
| **Phase 2** | **`r-statoxide` Foundation (`EthanNOV56/r-statoxide`)** | Repository bootstrap (`DESCRIPTION`, `savvy`, `{nanoarrow}`, `na_bridge`, `configure`/`configure.win`); zero-copy numeric/matrix/data.frame/Arrow ingestion; `so-formula` binding; Layer-1 S3 hierarchy (`so_fit`, `summary`, `coef`, `vcov`, `confint`, `predict`, `{broom}`) + core kernel/regression/panel bindings; `R CMD check` & `testthat` parity gates. | Planned |
| **Phase 3** | **Full 14-Module R Namespace & Binary Distribution** | Complete `so$<module>$<fn>()` 14-module namespace parity with `so-py`; 5-target GitHub Actions static-library cross-compilation (including `x86_64-pc-windows-gnu` MinGW-Rtools) + `tools/lib-sums.tsv`; live `ethannov56.r-universe.dev` & `community.r-multiverse.org` onboarding. | Planned |
| **Phase 4** | **`0.5.0` Stabilization & Post-`0.5.0` Horizon** | End-to-end Rust/Python/R cross-surface parity & benchmark verification; user guides for R and `so-r2`; post-`0.5.0` evaluation of `so-capi` (`statoxide.h`) and optional CRAN submission. | Planned |

---

[ADR Index](README.md) &bull; [ADR-001](ADR-001-first-principles-statistical-workspace.md) &bull; [r-statoxide Specification](../specifications/surface/r-statoxide.md) &bull; [so-r2 Specification](../specifications/surface/so-r2.md) &bull; [Architecture Overview](../architecture/overview.md)
