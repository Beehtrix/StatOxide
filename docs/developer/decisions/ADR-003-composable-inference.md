# ADR-003 — Composable statistical estimates

**Accepted (Development State, Unreleased) · 2026-12-14 · Updated 2026-12-16 for Phase 2 Multi-Stage Propagation · Candidate for the 0.5 series**

[First task](../architecture/autoinference-start.md) · [Implementation plan](../architecture/autoinference-plan.md) · [Proposed API](../specifications/kernel/so-infer.md) · [Derivation and reference data](../algorithms/kernel/influence-functions.md)

## Context

Two regressions on the same people yield two coefficient estimates and two standard errors. The uncertainty of their difference also depends on the covariance between them. A pair of summary tables discards the information needed to recover it. A denominator estimated from a subgroup introduces another covariance term.

The existing [regression sandwich](../../../crates/so-reg/src/vcov.rs) has per-row scores and a sensitivity matrix. [DiD](../../../crates/so-panel/src/did.rs) stores unit-level influence functions. [DML](../../../crates/so-causal/src/doubleml.rs) stores orthogonal scores and repetition summaries. These have different signs, scales and sampling units. [so-autodiff](../../../crates/so-autodiff/src/graph.rs) can differentiate a scalar expression given its inputs. Each statistical procedure still has to justify the sampling variation of those inputs.

## Decision

Adopt **Estimate** as the composable result of a supported statistical procedure. A scalar estimate contains a value, a sampling context, a description of the fitted rows and its signed, already scaled contribution per unit. Preserve these through arithmetic. Choose the variance design at `infer()`. Provide `explain()` to inspect the calculation and its assumptions.

Fit eagerly and propagate one contribution vector directly through each arithmetic operation. The caller can write `(b - a) / m` without assembling a joint covariance matrix or differentiating the ratio. Keep the support and denominator checks needed by subsequent inference. Reject unrelated sources. Defer graph compilation until profiling shows that repeated vector operations justify it.

Propose a kernel crate `so-infer`. The arrows below mean “depends on”.

```text
statoxide / so-py / companion R  →  so-stats, so-reg, so-infer
so-stats                         →  so-infer
so-reg                           →  so-infer
so-infer                         →  so-core, so-linalg, so-special
```

These are the relevant edges only. Each domain owns its estimators. Move shared raw one-way cluster aggregation into a kernel primitive and use it from both inference and regression. Keep model-specific degrees of freedom, leverages and corrections in their existing domains. Keep `so-core` free of workspace dependencies. Preserve the independence of `so-stats` and `so-reg` required by [policy](../../../tools/policy.toml).

The simplest current solution is to export per-fit inputs and compute a sandwich in user code. That duplicates normalization, alignment and interval handling across callers. The two immediate consumers are the mean and OLS producers. A small shared kernel adds one package to maintain. The first implementation spends approximately eight bytes per root row per live numeric contribution vector, plus metadata and temporary storage. This is a storage estimate. Measure actual retained and peak memory before optimizing. Exercise the public contract with the [exact and shuffled tests](../architecture/autoinference-start.md) and keep the storage private so a streamed implementation can replace it.

`so-infer` is now implemented and verified in development state as the eighth kernel crate and twentieth workspace member (while shipped `0.4.0` releases on crates.io and PyPI remain the 17 crates.io crates + PyPI `0.4.0`, without `so-infer`). This extends [ADR-001](ADR-001-first-principles-statistical-workspace.md) and [ADR-002](ADR-002-r-surface-and-so-r2-compiler.md). A future compiler may emit calls to this protocol. The runtime has no dependency on the contributor compiler or its internal IR.

## Alternatives considered and rejected

| Choice | Reason |
| --- | --- |
| Carry a value and a variance only | Distinct joint distributions can have identical marginals. Pairwise subtraction would be ambiguous. |
| Require a dense covariance matrix for every pair of fitted parameters | Enforces quadratic storage even for a scalar query. It also fixes the variance design too early. |
| Differentiate the optimizer's iterations | A parameter gradient alone cannot encode the sampling unit, omitted rows or dependence structure. A model-specific linearization can reuse the fitted factorization. |
| Put the protocol in regression or the umbrella crate | This would force a forbidden sibling edge or duplicate inference in the language bindings. |
| Start with a universal model compiler | First establish that the same protocol works for a mean, a regression and a third-party estimator. This gives an optimizer observable semantics to preserve. |

## Consequences

- Existing `fit_*` results continue to serve model summaries and diagnostics. The new path shares their fit kernels. A summary with no unit information cannot be promoted to an estimate by guessing.
- Retaining one contribution vector per selected scalar costs memory. The first release exposes this cost and sets a benchmark baseline. Later producers can stream projected contributions under the same normalization contract.
- Sample identity is local to one analysis. Equal IDs and row counts cannot establish a relationship between independent contexts. Exported summaries cannot be reattached by position.
- A first-order normal interval requires a regular target and a suitable sampling design. Model selection, weak identification, dependence beyond the specified design and posterior simulation require separate methods. The runtime reports what it assumed and which checks failed.

## Implementation / wave impact

Follow the [delivery gates](../architecture/autoinference-plan.md). Phase 1 (committed in development state; unreleased) covers means, OLS, scalar arithmetic, HC0 and CR0 across Rust, Python (`statoxide.infer`), and companion R (`so$infer`). Revisit this decision if an external estimator needs a private field, a model-specific branch in the kernel, or new statistical code in a binding.

---

## Phase 2 Amendment — Multi-Stage Pullback & Generated Columns (2026-12-16, Rust-First Dev Experiment)

Phase 2 extends composable first-order inference from separate single-stage fits to **multi-stage pipelines** where predictions or residuals from a fitted Stage-1 model enter Stage-2 evaluations (residual means, prediction means, and generated-regressor OLS) on overlapping or disjoint subsets of one shared root sample, without introducing a new crate, general DAG executor, or language bindings yet.

### Engineering Decision Record (`AGENTS.md` 7 Questions)

| # | Question | Decision |
| :---: | :--- | :--- |
| 1 | **Concrete difficulty today** | Treating Stage-1 predictions or residuals as fixed inputs in Stage 2 preserves point estimates while producing wrong HC0/CR0 standard errors (missing cross-stage upstream variance and shared-upstream covariances across downstream branches). |
| 2 | **Simplest solution** | Add a minimal, model-agnostic pullback seam in `so-infer` (`StageIdentity`, `UpstreamPullback`, `GeneratedColumn`, `Rows::same_selection`, `Estimate::from_upstream_pullback`, `Estimate::try_add_upstream`) so `so-reg` (`OlsStage`, `DesignColumn`, `OlsModel::estimate_columns`) and `so-stats` (`mean_generated`, `residual_mean_estimate`, `residual_mean_table`) compose without adding any edge between `so-stats` and `so-reg`. |
| 3 | **Caller work eliminated** | Callers fit Stage 1 once, generate columns on arbitrary same-root selections, pass them to downstream means or regressions, and compose ratios/differences with zero hand-derived cross-stage Jacobians, zero stacked asymmetric bread solves, and zero $N \times N$ matrices. |
| 4 | **Immediate consumers** | `so-reg` (Stage-1 OLS producer and Stage-2 generated-regressor OLS consumer), `so-stats` (Stage-2 prediction-mean and residual-mean consumers), and external Rust consumers implementing `UpstreamPullback` (plus upcoming canonical Bernoulli logit average predictions). |
| 5 | **Time, memory & maintenance cost** | Estimate before measurement: each upstream pullback projects a single $p_1$-vector through the retained Stage-1 factorization in $O(\|F\| p_1)$ flops (no refitting, no $N \times N$ matrix); retained `Estimate` memory after dropping stages remains $8N + 8\lceil N/64\rceil$ bytes per live vector (plus denominators). Measured timings, retained memory, workspace, and peak RSS are recorded separately once Phase 2B benchmarks execute. |
| 6 | **CI references, invariants & failures** | Phase 2A exact rational 8-row residual-mean fixture (exact `Degenerate` full-sample, `[18,9,70,41]` subset, frozen-upstream negative control, 1-fit counter); Phase 2B 96-unit/12-cluster 3-branch generated-regressor fixture vs stacked 10×10 reference and 192 independent weighted refits, exact 3-fit counter, and `UnstableDenominator` precedence on `r - r`. |
| 7 | **Evolution without migration** | Keep `OlsStage` factorization storage, `EstimateInner`, and `GeneratedColumn` fields strictly private so future batch projection, streaming, or multi-stage chaining can evolve internals without changing callers. |

### Scope & Explicit Non-Goals (Phase 2 First Slice)

- **In scope:** Shared root sample, fixed row selections, fixed cluster labels and row ordering, full-column-rank unpenalized OLS in Stage 1 and Stage 2, HC0 and raw one-way CR0, provenance deduplication by `StageIdentity` without dropping numerical paths, and conservative lattice merging of CR0 restrictions across shared upstream branches.
- **Explicitly unsupported (must not be inferred or claimed):** Post-selection inference, weak instruments, causal or IV identification claims from generated-regressor fixtures, different time axes, repeated cross-fitting, independent training sets, and automatic guarantee that a scalar leave-one-cluster-out check covers every arbitrary upstream contrast direction without explicit direction-wise verification.
