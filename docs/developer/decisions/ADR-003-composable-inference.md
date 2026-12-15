# ADR-003 — Composable statistical estimates

**Proposed · 2026-12-14 · Candidate for the 0.5 series**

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

The proposed crate would be the eighth kernel and twentieth workspace member. The current workspace still has 19 members. This extends [ADR-001](ADR-001-first-principles-statistical-workspace.md) and [ADR-002](ADR-002-r-surface-and-so-r2-compiler.md). A future compiler may emit calls to this protocol. The runtime has no dependency on the contributor compiler or its internal IR.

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

Follow the [delivery gates](../architecture/autoinference-plan.md). The first slice covers means, OLS, scalar arithmetic, HC0 and CR0. Verify the eight-unit example, distinct-design model comparisons, three-language parity, a public Rust integration test and measured resource use. Revisit this decision if an external estimator needs a private field, a model-specific branch in the kernel, or new statistical code in a binding.
