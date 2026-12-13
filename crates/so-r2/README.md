# `so-r2`

Pure-Rust R-to-Rust contributor compiler and golden oracle verification suite for **StatOxide**.

`so-r2` translates unmodified numerical and statistical R scripts paired with runnable usage examples into readable, `#![forbid(unsafe_code)]`, panic-free StatOxide Rust modules (`SoResult<T>`, zero `unwrap()`), automatically lowers unannotated `optim(..., gr = NULL)` objectives into analytical `so-autodiff` gradients (`GraphBuilder` / `Dual`) wired into `so-optim`, and emits standalone R-oracle parity tests.

## Architecture

`so-r2` sits in StatOxide's Tier-3 `surface` layer as an independent sibling of `statoxide` and `so-py` with `#![forbid(unsafe_code)]`, no `build.rs`, and zero C/C++ build dependencies (never linking `libR`).

1. **Stage 1 — Sandboxed Runtime Tracer (`so_r2::tracer`):** Runs `Rscript --vanilla` in an isolated temporary directory using a zero-dependency base-R harness to capture argument/return type profiles, dimensions, named `list(...)` schemas, and 17-digit IEEE-754 golden outputs into a JSON `TraceArtifact`.
2. **Stage 2 — Pure-Rust R Lexer & Parser (`so_r2::lexer`, `so_r2::parser`):** Span-tracked lexer and recursive-descent/Pratt parser covering R's statistical and numerical subset.
3. **Stage 3 — Hybrid Type Resolver & Typed Statistical IR (`so_r2::ir`):** Merges `TraceArtifact` observations with static AST dataflow (disambiguating scalars vs. length-1 vectors, synthesizing named return structs, supporting `--override name=type`), lowers primitives onto `so-linalg`/`so-special`/`so-dist`/`so-optim`, converts 1-based indexing into bounds-checked 0-based indexing, and emits span-located `SoR2Diagnostic` errors (`E001`–`E006`, `W001`–`W002`).
4. **Stage 4 — Automatic Differentiation Lowering Pass (`so_r2::autodiff_pass`):** Audits `optim(par, fn)` objectives lacking analytical `gr` and lowers them to compiled reverse-mode `so_autodiff::GraphBuilder` or forward-mode `so_autodiff::Dual` exact gradients.
5. **Stage 5 — Idiomatic Rust & Oracle Test Codegen (`so_r2::codegen`):** Emits formatted, clippy-clean `.rs` modules and golden parity tests.

## CLI Usage

```bash
# Capture runtime types and 17-digit golden outputs from R
so-r2 trace estimator.R --example example.R -o trace.json

# Translate offline from a saved trace (or inline via --example)
so-r2 translate estimator.R --trace trace.json -o estimator.rs --test-out estimator_oracle_test.rs

# Contributor absorb workflow into a target module
so-r2 absorb estimator.R --example example.R --into path/to/module.rs --test-into path/to/test.rs

# Trace, translate, and report diagnostics/verification summary
so-r2 verify estimator.R --example example.R
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
