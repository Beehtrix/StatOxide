# Crate Specification: `so-r2` (Pure-Rust R-to-Rust Contributor Compiler)

> [!NOTE]
> **Planned / Active Design (`0.5.0` Track — Not Yet Shipped):** This specification defines the architecture, 5-stage compiler pipeline, Typed Statistical IR, automatic `so-autodiff` lowering pass, CLI contract, and dogfood verification gates for `crates/so-r2`.

- **Tier:** `surface` (Rank 2, independent sibling of `statoxide` and `so-py`)
- **Status:** Planned / Active Design (`0.5.0` track)
- **Planned Source Root:** `crates/so-r2/src/lib.rs` (library) &bull; `crates/so-r2/src/main.rs` (`so-r2` CLI binary)
- **Distribution:** `publish = true` on crates.io (`cargo install so-r2`), dual `MIT OR Apache-2.0`
- **Related Design:** [ADR-002](../../decisions/ADR-002-r-surface-and-so-r2-compiler.md) &bull; [ADR-001](../../decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [Architecture Overview](../../architecture/overview.md) &bull; [Verification & Oracles](../../architecture/verification-and-oracles.md)

---

## 1. Scope, Governance & Non-Goals

`so-r2` is a 100% pure-Rust R-to-Rust contributor compiler and oracle verification suite inside the `StatOxide` workspace. It converts unmodified numerical/statistical R reference estimators (`estimator.R`) paired with a runnable usage script (`example.R`) into readable, idiomatic, panic-free StatOxide Rust modules (`SoResult<T>`, zero `unwrap()`) with automatic `so-autodiff` analytical gradients for `optim()` and auto-generated R-oracle parity tests—ready for human review and absorption into StatOxide's `domain` crates.

### In Scope
1. **Zero-Annotation Sandboxed Runtime Tracer (`so_r2::tracer`):** Invokes `Rscript --vanilla` in an isolated temporary directory to capture both runtime parameter/return type profiles (scalars, vectors, matrices, named `list(...)` structs, formulas, dimensions) and 17-digit golden R outputs in a single JSON `TraceArtifact`.
2. **Pure-Rust Span-Tracked R Lexer & Parser (`so_r2::parser`):** Hand-written lexer and Pratt/recursive-descent parser covering R's statistical/numerical subset with exact byte/line/column spans and doc-comment preservation.
3. **Hybrid Type Resolver & Typed Statistical IR (`so_r2::ir`):** Merges `TraceArtifact` profiles with static AST usage inference (disambiguating scalar vs. length-1 vector, synthesizing named return structs, accepting `--override name=type`), lowers R statistical primitives onto `so-linalg`/`so-special`/`so-dist`/`so-optim`, converts 1-based indexing to bounds-checked 0-based indexing, and emits span-located `SoR2Diagnostic` errors for unsupported dynamic R features.
4. **Automatic Differentiation Lowering Pass (`so_r2::autodiff_pass`):** Detects `optim(par, fn)` / `nlm()` / `nlminb()` calls lacking analytical gradients (`gr = NULL`), verifies objective purity, and lowers `fn` to forward-mode `so-autodiff::Dual` or static compiled reverse-mode `so-autodiff::GraphBuilder` exact gradients wired into `so-optim`.
5. **Idiomatic Rust & Golden Parity Test Codegen (`so_r2::codegen`):** Emits formatted, `#![forbid(unsafe_code)]`, clippy-clean `.rs` modules and companion R-oracle golden tests verifying numerical agreement against `TraceArtifact` and live `Rscript`.
6. **Library + `so-r2` CLI (`trace`, `translate`, `absorb`, `verify`):** Exposed both as a composable Rust crate and an installable CLI binary (`cargo install so-r2`).

### Explicit Non-Goals
- **Not a General-Purpose R Runtime or Interpreter:** Dynamic metaprogramming (`eval`, `parse`, `substitute`, `get`/`assign`, super-assignment `<<-`, S4/R6/RefClass dispatch, `rlang` NSE, arbitrary C/Fortran `.Call` internals in external CRAN packages) is rejected explicitly with structured diagnostics rather than silently miscompiled.
- **Zero Proc-Macro Pollution of `kernel` / `domain` Crates:** StatOxide's `kernel` and `domain` crates absorb human-reviewed `.rs` source files produced by `so-r2`; they never depend on `so-r2` or expand R code inside proc-macros.
- **Zero C/C++ Build Dependencies (`no_build_rs`, no `libR`):** `so-r2` never links against `libR` or invokes a C compiler. `Rscript` is an optional runtime subprocess used only by `so-r2 trace` and `so-r2 verify`, while `translate` operates completely offline from a saved `TraceArtifact`.

### Workspace Policy & Governance Boundary

When implemented, `crates/so-r2` will be registered in [tools/policy.toml](../../../../tools/policy.toml) under these strict invariants:

- **Tier:** `surface` (`so-r2 = "surface"`).
- **Independent Sibling:** `independent_siblings = ["statoxide", "so-py", "so-r2"]` — neither `statoxide` nor `so-py` may depend on `so-r2`, nor may `so-r2` depend on them.
- **Safety & Build Rules:** `#![forbid(unsafe_code)]` enforced in `[unsafe_audit] forbid_crates`; `"so-r2"` added to `[architecture] no_build_rs`; `crates/so-r2/src/lib.rs` added to `[strict_lint_ratchet] crates` (with CLI stdout/stderr formatting isolated strictly to `src/main.rs`).
- **Allowed Workspace Dependencies:** `so-core`, `so-special`, `so-linalg`, `so-autodiff`, `so-optim`, `so-dist`, `so-formula` (kernel crates only; no `faer` or `libm` direct dependencies, no `pyo3`/`numpy`).
- **Allowed External Dependencies:** Pure-Rust permissive-license crates passing [deny.toml](../../../../deny.toml) (`thiserror`, `serde`, `serde_json`, `indexmap`, plus `clap` gated behind default feature `cli`).

---

## 2. Five-Stage Compiler Architecture

```mermaid
flowchart TD
    In1["estimator.R (unmodified R estimator)"]
    In2["example.R (runnable call example)"]

    S1["Stage 1: Sandboxed Runtime Tracer (so_r2::tracer)<br/>Rscript --vanilla wrapper -> JSON TraceArtifact"]
    S2["Stage 2: Pure-Rust R Lexer & Parser (so_r2::parser)<br/>Span-tracked R AST + doc comments"]
    S3["Stage 3: Type Resolver & Typed Statistical IR (so_r2::ir)<br/>Trace + Static Inference + Checked 1->0 Indexing + Primitives"]
    S4["Stage 4: Autodiff Lowering Pass (so_r2::autodiff_pass)<br/>optim(gr = NULL) -> so-autodiff Dual / GraphBuilder"]
    S5["Stage 5: Idiomatic Rust & Oracle Codegen (so_r2::codegen)<br/>Zero-unwrap SoResult .rs + Golden Parity Test"]

    Out1["<estimator>.rs (clippy -D warnings clean)"]
    Out2["<estimator>_oracle_test.rs (TraceArtifact + Live R parity)"]

    In1 --> S1
    In2 --> S1
    In1 --> S2
    S1 -- "TraceArtifact (types, shapes, 17-digit golden outputs)" --> S3
    S2 -- "Span AST" --> S3
    S3 -- "Typed Statistical IR" --> S4
    S4 -- "AD-Enriched Statistical IR" --> S5
    S5 --> Out1
    S5 --> Out2
    S1 -- "Golden Inputs & Outputs" --> S5
```

### Stage 1 — Sandboxed Runtime Tracer (`so_r2::tracer`)

- **Isolated Subprocess Execution:** Spawns `Rscript --vanilla --no-restore --no-save` inside a freshly created temporary working directory with a strict configurable wall-clock timeout (default `30s`) and sanitized environment (preventing `.Rprofile` side effects).
- **Zero-Dependency Base-R Instrumentation Harness:** Injects a self-contained base-R wrapper script (requiring **zero** installed CRAN packages—not even `jsonlite`) that:
  1. Sources `estimator.R` into a dedicated clean environment `.__so_r2_env__`.
  2. Wraps every top-level function (or `--fn <name>` subset) with a lightweight entry/exit tracer.
  3. Sources `example.R` inside that environment.
  4. Serializes every observed invocation into a versioned JSON `TraceArtifact` (`schema_version = 1`):
     - **Observed Value & Type Profiles:** `scalar_f64`, `scalar_i64`, `scalar_bool`, `scalar_str`, `vec_f64 { len }`, `vec_i64 { len }`, `vec_bool { len }`, `mat_f64 { nrow, ncol }`, `list_struct { fields: IndexMap<String, TracedValue> }`, `formula { text }`, `null`.
     - **Bit-Exact Golden Inputs & Outputs:** Floats emitted with full IEEE-754 round-trip precision (`sprintf("%.17g", x)`), explicit `"NaN"` / `"Inf"` / `"-Inf"` / `"NA_real_"` / `"NA_integer_"` tags, column-major matrix storage matching R/faer, and named `list(...)` field preservation.
     - **Provenance Metadata:** R version string, platform triple, RNG kind, and elapsed R execution time (baseline for speedup verification).
- **Offline Replayability:** Once generated, `trace.json` is plain UTF-8 JSON; Stages 2–5 and offline Rust parity tests run with **zero** R installation required.

### Stage 2 — Pure-Rust R Lexer & Parser (`so_r2::parser`)

- **Lexer:** Produces span-tracked tokens (`Span { start, end, line, col }`) preserving leading `#'` / `#` comments, raw/double/single-quoted strings, integer literals (`1L`), numeric/scientific literals, booleans (`TRUE`/`FALSE`), `NULL`, `NA`/`NA_real_`/`NA_integer_`, `Inf`, `NaN`, and custom infix operators (`%*%`, `%%`, `%/%`, `%in%`).
- **Parser (Exact R Precedence Table):**
  - Supports `<-`, `=`, `->`, `::`, `$`, `[[...]]`, `[...]`, right-associative `^` (and `**`), unary `+/-`, `:`, `%*%`/`%%`/`%/%`, `*`/`/`, `+`/`-`, relational `< <= > >= == !=`, `!`, `&`/`&&`, `|`/`||`, formula `~`.
  - Supports `function(a, b = default) { ... }`, named arguments, `if`/`else`, `for (i in expr)`, `while (cond)`, `break`, `next`, `return(expr)`, `c(...)`, `list(...)`, `matrix(...)`, and R's implicit last-expression return semantics.
  - Emits explicit `SoR2Diagnostic` errors on super-assignment (`<<-`) or malformed syntax with source line context and caret underlines.

### Stage 3 — Type Resolver & Typed Statistical IR (`so_r2::ir`)

#### Hybrid Type Resolution (Runtime Trace + Static Inference + Overrides)
1. **Trace Unification:** Aggregates all observed calls in `TraceArtifact` per function. Mixed `i64`/`f64` numeric observations widen deterministically to `f64`; `null` + `T` widens to `Option<T>`; multi-call `list(...)` returns unify field types into a deterministic struct schema.
2. **Scalar vs. Length-1 Vector Disambiguation:** In R, scalars are length-1 vectors (`length(x) == 1`). Static AST dataflow checks whether a length-1 traced variable is ever indexed (`x[i]`), passed to a vector operation (`sum`, `mean`, `length`, `crossprod`), or concatenated into a matrix; if used solely as a scalar, it resolves cleanly to `ScalarF64` / `ScalarI64` / `ScalarBool` instead of `VecF64`.
3. **Struct Synthesis for Named `list(...)` Returns:** Named list literals returned from top-level estimators automatically synthesize public Rust structs deriving `Debug, Clone, PartialEq, Serialize, Deserialize` (e.g., `pub struct EstimatorResult { pub beta: Vec<f64>, pub vcov: Mat<f64>, pub log_likelihood: f64, pub converged: bool }`).
4. **Explicit Overrides:** Callers may pass `--override param=vec_f64` or `--override ret=CustomResult` to widen a single-call trace (e.g., forcing a length-1 vector observed in a toy example to remain `&[f64]`).

#### Typed Statistical IR Nodes
- **`IrType`:** `ScalarF64`, `ScalarI64`, `ScalarBool`, `ScalarStr`, `VecF64`, `VecI64`, `VecBool`, `MatF64`, `Struct(StructId)`, `Formula`, `Option(Box<IrType>)`, `Unit`.
- **Canonical IR Operations:**
  - `LinAlgOp`: `MatMul`, `MatVecMul`, `Crossprod`, `Tcrossprod`, `Transpose`, `Solve`, `Inverse`, `Cholesky`, `QrSolve`, `Svd`, `SymEig`, `DiagVecToMat`, `DiagMatToVec`, `Outer`, `Det`, `LogAbsDet`, `Trace`, `Dot`, `L2Norm`.
  - `SpecialOp`: `Lgamma`, `Tgamma`, `Digamma`, `Trigamma`, `Polygamma`, `Beta`, `Lbeta`, `LnFactorial`, `LnBinomial`, `Erf`, `Erfc`, `Bessel`, `Expit`, `Logit`, `Softplus`, `LogSumExp`, `QuadAdaptive`.
  - `DistOp`: Normalized `(DistFamily, EvalKind::{Pdf, LogPdf, Cdf, Sf, LogCdf, LogSf, Ppf, Isf, Sample}, params)` handling R's `log = TRUE`, `lower.tail = FALSE`, `log.p = TRUE`, and named parameterizations (`rate` vs. `scale`, `prob` vs. `mu`).
  - `OptimOp`: `{ method, par_init, lower, upper, maximize, objective_fn, grad_mode }` where `control = list(fnscale = -1)` sets `maximize = true` and flips objective/gradient signs cleanly.
  - `CheckedIndex1To0`: Every R index expression `x[i]` or `X[i, j]` lowers to an explicit checked conversion (`i >= 1` and `(i - 1) < len`), returning `SoError::InvalidInput` / `SoError::DimensionMismatch` on out-of-bounds access rather than panicking.
  - `ControlFlow`: `If`, `ForRange`, `While`, `Break`, `Continue`, `Return`.

#### Structured Unsupported-Construct Diagnostics (`SoR2Diagnostic`)

| Code | Trigger | Diagnostic Behavior |
| :--- | :--- | :--- |
| `E001` | Dynamic code execution (`eval`, `parse`, `source` inside function, `get`, `assign`) | Hard error with exact `Span` and explanation |
| `E002` | Non-standard evaluation (`substitute`, `deparse(substitute(...))`, `rlang::enquo`) | Hard error suggesting explicit column-name or `so-formula` argument |
| `E003` | Mutable lexical escape (`<<-`, environment mutation) | Hard error requiring explicit return state |
| `E004` | Unmapped external CRAN package call (`pkg::fn`) or `.Call`/`.C`/`.Fortran` | Hard error listing supported `so-*` equivalents |
| `E005` | Ambiguous vector recycling (binary op on two vectors of unequal non-unit length) | Hard error enforcing explicit dimension alignment |
| `E006` | Untyped or un-traced parameter with insufficient static constraints | Hard error advising `so-r2 trace` or `--override name=type` |
| `W001` | Non-differentiable branch inside `optim()` objective when `gr = NULL` | Warning falling back to `so_optim::FiniteDiffObjective` (upgraded to `E007` under `--require-ad`) |
| `W002` | Reverse-range `1:n` loop where `n == 0` in R iterates `c(1, 0)` | Warning suggesting `seq_len(n)` and emitting explicit empty-guard comment |

### Stage 4 — Automatic Differentiation Lowering Pass (`so_r2::autodiff_pass`)

When `OptimOp` has `gr = NULL` (the standard R pattern `optim(par, nll, method = "BFGS")`):

1. **Objective Purity & Differentiability Audit:** Walks the IR body of `fn(par, ...)` (and any static helper functions called by `fn`), verifying that all operations depending on `par` have exact derivatives in [so-autodiff](../kernel/so-autodiff.md) (`+`, `-`, `*`, `/`, unary `-`, `square`, `sqrt`, `pow`, `exp`, `ln`, `ln_1p`, `sin`/`cos`/`tanh`, `abs`, `softplus`, `expit`, `logit`, `lgamma`, `digamma`, `norm_cdf`, `log_ndtr`, `log_norm_sf`, `sum`, `logsumexp`, `dot`, linear combinations, and SPD Cholesky `sym_cholesky_logdet` / `cholesky_logdet_and_quad`).
2. **Automatic Mode Selection (`--ad-mode=auto`):**
   - **Forward-Mode `Dual` (`--ad-mode=forward`, default for $p \le 16$ or loop-rich scalar objectives):** Synthesizes an internal `fn <obj>_dual(par: &[Dual], ...) -> SoResult<Dual>` and wraps it with `so_autodiff::forward_grad` inside a `so_optim::DiffObjective` impl. Exact to machine precision ($\approx 10^{-15}$) with minimal generated code size.
   - **Compiled Static Reverse-Mode Graph (`--ad-mode=reverse`, default for $p > 16$ vector/matrix MLEs with data-independent control flow):** Synthesizes a graph builder lowering the objective into `so_autodiff::GraphBuilder`, calls `compile()` once before optimization, allocates a single `EvalWorkspace`, and evaluates zero-allocation `eval_value_and_grad` inside `so_optim::minimize_lbfgs_b` / `minimize_lbfgs` / `minimize_bfgs`.
   - **Graceful Fallback (`--ad-mode=fd` or non-differentiable objective):** Wraps `so_optim::ScalarObjective` with `so_optim::FiniteDiffObjective` and emits `W001` unless `--require-ad` is active.
3. **Maximization & Bounds Normalization:** Handles R's `control = list(fnscale = -1)` by negating both value and analytical gradient cleanly, and translates `lower`/`upper` (including `-Inf`/`Inf`) directly into `so_optim::Bounds`.

### Stage 5 — Idiomatic Rust & R-Oracle Parity Codegen (`so_r2::codegen`)

- **Generated Production Module (`<estimator>.rs`):**
  - Clean module docstring documenting source R filename, traced R version, and generated AD mode.
  - Strictly satisfies StatOxide's workspace lint ratchet: zero `unsafe`, zero `.unwrap()`, zero `.expect()`, zero `panic!`, zero `println!`, zero dead code.
  - Emits up-front `so_core::validate_finite_slice` / `so_linalg::validate_finite_mat` and dimension checks returning typed `SoError` variants.
  - Uses explicit `&mut SoRng` parameters whenever the R script invokes stochastic draws (`rnorm`, `runif`, `sample`)—never hidden global RNG state.
  - Formats cleanly via deterministic pretty-printer (plus optional `rustfmt` invocation if on `PATH`).
- **Generated Golden Oracle Test (`<estimator>_oracle_test.rs`):**
  - Embeds the exact traced inputs and 17-digit golden R outputs from `TraceArtifact`.
  - Generates deterministic assertions per output field (scalars, vectors, matrices, struct fields) using relative/absolute tolerance budgets aligned with [Verification & Oracles](../../architecture/verification-and-oracles.md): default `rtol = 1e-10` for analytic/linear-algebra estimators, `rtol = 1e-7` for iterative MLE/`optim()` estimators (configurable via `--rtol` / `--atol`).
  - Runs 100% offline under `cargo test` once absorbed into the target crate!

---

## 3. Complete R → StatOxide Primitive Lowering Table

### 3.1 Linear Algebra (`so-linalg`)

| R Expression | Lowered StatOxide API | Notes |
| :--- | :--- | :--- |
| `A %*% B` / `A %*% x` | `a * b` (`faer` `MatRef` product) / `a * x` | Dimension check `a.ncols() == b.nrows()` up front |
| `crossprod(X)` | `so_linalg::gram_xtx(x)` | Exact bitwise symmetric $X^\top X$ |
| `crossprod(X, Y)` | `x.transpose() * y` | Zero-copy transpose view |
| `tcrossprod(X, Y)` | `x * y.transpose()` | Zero-copy transpose view |
| `t(X)` | `x.transpose()` | Borrowed view when non-escaping |
| `solve(A, b)` / `solve(A)` | `LuSolver::factor(a)?.solve(b)` / `.inverse()` | Rejects singular matrices with `SoError::SingularMatrix` |
| `chol(A)` | `CholeskySolver::factor(a)?` | Note R `chol()` returns upper $U$ ($U^\top U = A$); lowered to $L^\top$ consistently |
| `qr.solve(X, y)` | `ColPivQrSolver::factor(x, None)?.solve_ls(y)?` | Matches R LINPACK `dqrdc2` pivoted rank-deficient LS |
| `svd(X)` | `SvdSolver::factor(x)?` | Exposes `u`, `s`, `vt` |
| `eigen(A, symmetric = TRUE)` | `SymEigSolver::factor(a)?` | Note R returns descending eigenvalues; lowered with explicit reversal when indexed |
| `diag(v)` / `diag(A)` | Diagonal `Mat` constructor / diagonal slice extraction | Disambiguated statically by argument `IrType` |
| `outer(x, y)` | `so_linalg::outer_product(x, y)` | Exact $x y^\top$ |
| `det(A)` / `determinant(A, logarithm = TRUE)` | `LuSolver::factor(a)?.determinant()` / `.log_abs_det()` | Overflow-safe `(sign, modulus)` |
| `sum(diag(A))` | `so_linalg::trace(a)` | Direct $O(n)$ reduction |
| `sum(x * y)` / `sqrt(sum(x^2))` | `so_linalg::dot(x, y)` / `so_linalg::l2_norm(x)` | Scaled SIMD reduction |

### 3.2 Special Functions & Stable Numerics (`so-special`)

| R Expression | Lowered StatOxide API | Notes |
| :--- | :--- | :--- |
| `lgamma(x)`, `gamma(x)` | `so_special::lgamma(x)`, `so_special::tgamma(x)` | Pure-Rust `libm`-backed |
| `digamma(x)`, `trigamma(x)`, `psigamma(x, n)` | `so_special::digamma`, `trigamma`, `polygamma(n, x)` | Exact polygamma derivatives |
| `beta(a, b)`, `lbeta(a, b)` | `so_special::beta(a, b)`, `so_special::lbeta(a, b)` | Log-space prefactor |
| `lfactorial(n)`, `lchoose(n, k)` | `so_special::ln_factorial`, `so_special::ln_binomial` | Overflow-safe |
| `besselJ`/`Y`/`I`/`K(x, nu, expon.scaled = ...)` | `so_special::bessel_{jn,yn,iv,ive,kv,kve}` | Maps `expon.scaled = TRUE` to `*_e` variants |
| `plogis(x)` / `qlogis(p)` | `so_special::expit(x)` / `so_special::logit(p)` | Tail-accurate |
| `log1p(x)`, `expm1(x)` | `f64::ln_1p`, `f64::exp_m1` | Cancellation-free |
| `log(1 + exp(x))` / `log(sum(exp(x)))` | `so_special::softplus(x)` / `so_special::logsumexp(x)` | Pattern-matched overflow-safe fusion |
| `integrate(f, a, b)` | `so_special::quad_adaptive(f, a, b, ...)` | Gauss–Kronrod G7-K15 adaptive quadrature |

### 3.3 Probability Distributions (`so-dist`)

| R Family (`d`/`p`/`q`/`r`) | Lowered StatOxide Distribution | Key Argument Normalization |
| :--- | :--- | :--- |
| `norm(mean, sd)` | `so_dist::Normal::new(mean, sd)?` | `log = TRUE` → `log_pdf`; `lower.tail = FALSE` → `sf`/`isf`; `log.p = TRUE` → `log_cdf`/`log_sf` |
| `t(df, ncp)` | `StudentT` / `NoncentralT` | Selects central vs. noncentral cleanly |
| `chisq(df, ncp)` | `ChiSquared` / `NoncentralChiSquared` | Direct tail-preserving `sf` |
| `f(df1, df2, ncp)` | `FisherF` / `NoncentralF` | Direct tail-preserving `sf` |
| `gamma(shape, rate, scale)` | `Gamma::new(shape, rate)?` / `Gamma::from_shape_scale(shape, scale)?` | Preserves R's exact `rate` vs. `scale` semantics |
| `beta(shape1, shape2)` | `Beta::new(a, b)?` | Regularized incomplete beta tails |
| `exp(rate)` | `Exponential::new(rate)?` | Rate parameterization matches R |
| `lnorm(meanlog, sdlog)` | `LogNormal::new(meanlog, sdlog)?` | Direct match |
| `weibull(shape, scale)` | `Weibull::new(shape, scale)?` | Direct match |
| `unif(min, max)` | `Uniform::new(min, max)?` | Direct match |
| `cauchy(location, scale)` | `Cauchy::new(loc, scale)?` | Direct match |
| `pois(lambda)` | `Poisson::new(lambda)?` | `log = TRUE` → `log_pmf` |
| `binom(size, prob)` | `Binomial::new(size, prob)?` | Exact `u64` trial validation |
| `nbinom(size, prob, mu)` | `NegativeBinomial::new(size, prob)?` / `from_mean_dispersion(mu, 1.0 / size)?` | Explicit `mu` vs. `prob` dispatch |
| `geom(prob)` | `NegativeBinomial::new(1.0, prob)?` | Note R `dgeom` is 0-based failures (`k >= 0`), whereas `so_dist::Geometric` is 1-based trials (`k >= 1`)! |

### 3.4 Optimization & Autodiff (`so-optim` + `so-autodiff`)

| R Call | Lowered StatOxide API | Autodiff / Handling |
| :--- | :--- | :--- |
| `optim(par, fn, gr = NULL, method = "BFGS")` | `so_optim::minimize_bfgs` | Stage 4 synthesizes exact `Dual` or `CompiledGraph` gradient |
| `optim(par, fn, gr = NULL, method = "L-BFGS-B", lower, upper)` | `so_optim::minimize_lbfgs_b` + `Bounds` | Stage 4 synthesizes exact gradient + box bounds |
| `optim(par, fn, gr = my_gr, ...)` | `so_optim::minimize_bfgs` / `minimize_lbfgs_b` | Uses translated user analytical `gr` directly |
| `optim(par, fn, method = "Nelder-Mead")` | `so_optim::nelder_mead` | Derivative-free Gao–Han simplex |
| `optimize(f, interval)` / `optim(..., method = "Brent")` | `so_optim::brent_min` | Exact bracketed 1D minimization |
| `uniroot(f, interval)` | `so_optim::brent_root` | Exact Brent–Dekker bracketed root finding |
| `control = list(fnscale = -1)` | Objective & gradient sign flip inside wrapper | Preserves maximization return sign in result |

### 3.5 Control Flow, Indexing, Vectorization & RNG

| R Construct | Lowered Rust Construct | Safety Invariant |
| :--- | :--- | :--- |
| `x[i]` (1-based) | Checked `i >= 1`, `x.get(idx).ok_or_else(...)` | Zero out-of-bounds panics |
| `X[i, j]`, `X[, j]`, `X[i, ]` | Checked 0-based `MatRef` element / column / row view | Explicit `DimensionMismatch` / `InvalidInput` on invalid index |
| `for (i in seq_len(n))` / `seq_along(x)` | `for i in 0..n` (adjusting body indexing cleanly) | Exact zero-iteration behavior when `n == 0` |
| `for (i in a:b)` | Forward or reverse range with explicit `W002` check when `a == 1 && b == 0` | Never silently reverses loop direction on empty input |
| `ifelse(cond, a, b)` | Pre-allocated loop validating equal lengths (or scalar broadcast) | Rejects ragged recycling with `E005` |
| `sum(x)` / `mean(x)` / `var(x)` / `sd(x)` | `NeumaierSum` / Welford single-pass moments | Avoids catastrophic cancellation on shifted inputs |
| `set.seed(s)` + `rnorm`/`runif`/`sample` | Injects `rng: &mut SoRng` parameter (or `SoRng::seed(seed)`) | Deterministic, thread-safe, zero global RNG state |
| `is.na(x)` / `is.finite(x)` | `x.is_nan()` / `x.is_finite()` + explicit `MissingPolicy` | Explicit missingness handling |

---

## 4. Public Rust Library API, CLI & Optional Proc-Macro Helper

### 4.1 Library API (`so_r2`)

```rust
pub struct TracerConfig {
    pub rscript_bin: PathBuf,
    pub timeout_secs: u64,
    pub target_functions: Vec<String>,
}

pub enum AutodiffMode {
    Auto,
    ForwardDual,
    ReverseGraph,
    FiniteDiff,
}

pub struct CodegenConfig {
    pub module_name: String,
    pub ad_mode: AutodiffMode,
    pub require_ad: bool,
    pub overrides: TypeOverrides,
    pub rtol: f64,
    pub atol: f64,
    pub run_rustfmt: bool,
}

pub struct GeneratedArtifact {
    pub rust_source: String,
    pub oracle_test_source: String,
    pub diagnostics: Vec<SoR2Diagnostic>,
    pub ad_strategy_used: Option<AutodiffMode>,
}

pub fn trace_r_script(
    estimator_path: &Path,
    example_path: &Path,
    cfg: &TracerConfig,
) -> Result<TraceArtifact, SoR2Error>;

pub fn parse_r_source(source: &str, filename: &str) -> Result<RModule, Vec<SoR2Diagnostic>>;

pub fn compile_r_to_rust(
    source: &str,
    filename: &str,
    trace: &TraceArtifact,
    cfg: &CodegenConfig,
) -> Result<GeneratedArtifact, Vec<SoR2Diagnostic>>;
```

### 4.2 CLI Contract (`so-r2` Binary)

| Subcommand | Arguments | Behavior |
| :--- | :--- | :--- |
| `so-r2 trace` | `<estimator.R> --example <example.R> --out <trace.json> [--fn <name>] [--timeout-secs 30]` | Runs sandboxed `Rscript --vanilla` tracer; writes versioned JSON `TraceArtifact`. |
| `so-r2 translate` | `<estimator.R> --trace <trace.json> --out <estimator.rs> [--test-out <oracle_test.rs>] [--ad-mode auto\|forward\|reverse\|fd] [--require-ad] [--override name=type] [--rtol 1e-10]` | Runs Stages 2–5 completely offline; emits formatted Rust module + golden parity test + diagnostics summary. |
| `so-r2 absorb` | `<estimator.R> --example <example.R> --target-crate <so-reg\|so-panel\|...> --module <name> [--dry-run]` | End-to-end contributor workflow: traces, translates, places `<name>.rs` and `<name>_oracle_test.rs` into the target crate layout for human review, and prints exact `cargo test -p <crate>` & `make check` verification steps. Never auto-commits. |
| `so-r2 verify` | `<estimator.rs> --trace <trace.json> [--r-script <estimator.R>] [--rtol 1e-10] [--atol 1e-12]` | Compiles and executes the generated oracle parity test against `TraceArtifact` (and optional live `Rscript` randomized differential inputs). |

### 4.3 Optional Prototype Proc-Macro Helper (`so-r2-macros` / `r_kernel!`)

- **Purpose:** For standalone user experiments or rapid prototyping outside the `StatOxide` core crates, an optional companion proc-macro helper (`r_kernel!(file = "estimator.R", trace = "estimator.trace.json")`) may invoke the exact same pure-Rust Stage 2–5 `so_r2` compiler core at macro-expansion time (completely offline, zero `Rscript` invocation during `cargo build`).
- **Strict Boundary:** `r_kernel!` is strictly forbidden inside StatOxide's `kernel`, `domain`, `statoxide`, and `so-py` crates. Production estimators in StatOxide always absorb plain, human-reviewed `.rs` source files via `so-r2 absorb`.

---

## 5. Verification & End-to-End Dogfood Plan

### 5.1 Compiler Unit & Diagnostic Test Suite
- **Lexer/Parser Tests:** Full operator precedence (right-associative `^`, `%*%`, `~`, `$`, slicing), nested functions, comment preservation, and span-accurate syntax diagnostics.
- **Type Resolver & IR Tests:** Multi-call trace unification, scalar vs. length-1 vector disambiguation, named `list(...)` struct synthesis, `--override` precedence, 1-to-0 checked indexing, and exhaustive rejection tests for `E001`–`E006` (`eval`, `parse`, NSE, `<<-`, external CRAN calls, ragged recycling).
- **Autodiff Pass Tests:** Verify forward-mode `Dual` and reverse-mode `CompiledGraph` gradients generated from R `optim()` objectives match 4-point central finite differences to $\le 10^{-10}$, including `fnscale = -1` maximization and active box bounds in `L-BFGS-B`.
- **Codegen Hygiene Tests:** Verify every generated module compiles cleanly under `#![forbid(unsafe_code)]` and StatOxide's full `clippy -D warnings` lint ratchet (`unwrap_used`, `expect_used`, `panic`, `print_stdout`, `unreachable_pub`).

### 5.2 End-to-End Dogfood Verification (2 Real Academic R Estimators)

Before `so-r2` is marked ready for `0.5.0`, it must translate, auto-differentiate, and verify **two non-trivial academic R estimators end-to-end** with zero hand-edits to the input R scripts:

1. **Dogfood Estimator 1 — Nonlinear MLE with Unannotated `optim(..., gr = NULL)`** *(e.g., Heteroskedastic Probit / Weibull AFT or NB2 Profile MLE)*:
   - Input: Natural base-R script using `X %*% beta`, `pnorm(..., log.p = TRUE)` or `lgamma`, and `optim(par, nll, method = "BFGS")` with zero manual gradient and zero type annotations.
   - Required Outcomes:
     - `so-r2 trace` captures parameter/matrix shapes and 17-digit golden outputs cleanly.
     - Stage 4 automatically lowers `nll` to analytical gradients in both `Dual` and `CompiledGraph` modes (0 finite-difference fallbacks).
     - Emitted `.rs` passes `cargo clippy -- -D warnings` and matches live R parameter estimates & log-likelihood to $\le 10^{-8}$ (and Hessian/SEs to $\le 10^{-6}$), while demonstrating measurable wall-clock speedup over R's finite-difference `optim()`.
2. **Dogfood Estimator 2 — Matrix & Robust-Covariance Econometric Estimator** *(e.g., Iteratively Reweighted Huber-White / Two-Stage GLS or Ridge-CV + Clustered Sandwich Estimator)*:
   - Input: Natural base-R script using `crossprod`, `solve`, `chol`, `qr.solve`, `for` loops, 1-based matrix slicing, and a named `list(coef = ..., vcov = ..., residuals = ..., converged = ...)` return value.
   - Required Outcomes:
     - Hybrid inference cleanly disambiguates scalar tuning parameters from vectors/matrices and synthesizes a typed `Serialize`/`Deserialize` result struct.
     - Emitted `.rs` passes `cargo clippy -- -D warnings` with zero `unwrap()`/`unsafe` and matches live R coefficients, residuals, and robust covariance matrix to $\le 10^{-11}$.

### 5.3 Workspace Policy Gates
Once implemented in `crates/so-r2`, `make check` (`fmt`, `lint`, `deny`, `policy`) and `make test-rust` must pass with 0 violations across the entire workspace.

---

[Crate Specifications](../README.md) &bull; [ADR-002](../../decisions/ADR-002-r-surface-and-so-r2-compiler.md) &bull; [r-statoxide Specification](r-statoxide.md) &bull; [Architecture Overview](../../architecture/overview.md) &bull; [Verification & Oracles](../../architecture/verification-and-oracles.md)
