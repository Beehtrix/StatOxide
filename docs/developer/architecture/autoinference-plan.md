# AutoInference implementation plan

**Proposed · baseline 0.4.0 · first candidate 0.5.x · 2026-12-14**

**[Start with the first Rust task and its runnable references](autoinference-start.md).** The first review covers subtraction on overlapping samples. The first usable release combines two regressions and a subgroup mean, then changes the variance calculation from independent units to one-way clustering without refitting.

[Architecture decision](../decisions/ADR-003-composable-inference.md) · [Rust, Python and R contract](../specifications/kernel/so-infer.md) · [Derivations and reference answers](../algorithms/kernel/influence-functions.md)

## First deliverable

```python
# Target API. Prepare late = y30 - y7 and control = (t == 0) in the input table.
s = so.infer.sample(df, unit="id", cluster="site")
a = s.ols("y7 ~ t", term="t")
b = s.ols("y30 ~ t", term="t")
m = s.mean("late", where="control")
lift = (b - a) / m
lift.infer(vcov="hc0")
lift.infer(vcov="cr0")
lift.explain(vcov="cr0")
```

Use the [eight-row fixture](../algorithms/kernel/influence-functions.md) before the larger demo. The lift is $1/2$ under both designs. The **variance** must change from $1/8$ to $13/128$. The control group has four units. The second fixture deliberately changes the adjustment set and uses only four common IDs between two six-unit fits. These are regression contrasts. They do not establish treatment identification.

**Scope for this implementation.** Store signed contributions for selected scalars. Apply the arithmetic rules eagerly. Choose HC0 or CR0 at inference. Keep means and OLS as the only built-in producers until the example passes on all three surfaces. Defer a compiler, additional model families, automatic differentiation of estimators, rolling optimization and binary interchange.

### Reference checks already completed

During design, the existing SO 0.4.0 OLS and SVD routines plus external arithmetic reproduced the two fixture tables, including a permutation of the second subset. R 4.5.2 with `sandwich` 3.1-3 independently reproduced the tabulated contrast variances and cross-model covariance. Statsmodels 0.15.0 case-weight perturbations gave a maximum absolute derivative discrepancy below $5\times10^{-10}$ across the six checked quantities. The reference answers have been checked. Implementation and CI integration remain open.

## Work sequence

Steps 0–1 form the first review. Steps 2–5 complete the first vertical slice. A version label is a planning hypothesis, independent of the R and compiler release schedule.

| Step | Dependencies | Work and primary locations | Exit evidence |
| --- | --- | --- | --- |
| 0. Freeze the reference | None | Run the [two reference programs](autoinference-start.md). Save their conventions and deterministic generators with the offline Rust fixtures in step 1. | Reproduce the exact fractions and the signed vectors for the shuffled case. Record reference versions. |
| 1. Sampling and reduction | 0 | Add `so-infer`, sample and selection handles, checked scalar contributions, subtraction, HC0 and CR0. Extract the raw one-way group sums from [vcov.rs](../../../crates/so-reg/src/vcov.rs) into `so-linalg` for shared use. | Reorder, subset, repeated-cluster and invalid-source tests pass. Existing regression results including corrected one-way and multi-way covariance are unchanged. |
| 2. Compose and infer | 1 | Implement remaining [scalar arithmetic](../algorithms/kernel/influence-functions.md), denominator checks, pointwise interval, test and explanation. Use [so-special](../../../crates/so-special/src/erf.rs) for tails. | Construct estimates directly from signed contributions. Both ratio variances, repeated-leaf cancellation and failure statuses pass without fitting a model. |
| 3. Connect real estimators | 1, 2 | Implement [mean](../../../crates/so-stats/src/descriptive.rs) and [OLS](../../../crates/so-reg/src/linear.rs) producers, array and formula paths, and umbrella feature exports. | Replace every hand-supplied leaf in the demo. Both fixtures pass with shuffled input and a different design. A public-only Rust consumer composes its own estimator with OLS. |
| 4. Expose the same program | 3 | Add the native [Python extension](../../../crates/so-py/src/lib.rs), [package registration](../../../py-statoxide/statoxide/__init__.py), stubs, and companion R module. | Rust, Python and R agree on estimates, SEs, intervals, tests, active counts, selections and failures. Dropping source objects leaves valid estimates. |
| 5. Verify the slice | 4 | Automate R and statsmodels comparisons under `py-statoxide/tests/oracles/`. Run stress cases, benchmarks and repository gates. Document the implemented surface and limitations. | Attach test logs, versioned reference outputs and a release-build benchmark table. No release claim while a required surface is pending. |

### Implementation details that affect correctness

1. **Workspace.** Register the member and workspace dependency in [Cargo.toml](../../../Cargo.toml) and regenerate the lockfile. Add the kernel tier, `no_build_rs`, forbidden-unsafe and strict-lint entries in [policy.toml](../../../tools/policy.toml). Update workspace counts and structural tests when the crate exists. Add the `infer` feature to [statoxide](../../../crates/statoxide/Cargo.toml). A binding depends directly on the kernel and domain crates.
2. **Identity.** Intern the root IDs once, derive child row maps, and keep explicit support separate from numerical zero. Reject unrelated roots even if their keys look identical. Exercise the different-design fixture after reordering the second subset. Never select cluster labels by the compressed row ordinal.
3. **Fit reuse.** Materialize the formula once through [so-formula](../../../crates/so-formula/src/matrix.rs). Capture `kept_rows` before the fit discards row metadata. Extract the requested OLS direction in `so-reg` using the same fit's residuals and validated factorization. The existing guarded Cholesky path and pivoted QR fallback both require tests. Avoid a second fit and avoid a public constructor pairing arbitrary residuals with a same-shaped design.
4. **Extension test.** In a consumer outside the kernel, implement the ratio of two sample means $\bar x/\bar y$ with contributions $(x_i-\hat r y_i)/(N\bar y)$ on a well-separated denominator. Use `Estimate::from_contributions`. Subtract an SO regression coefficient and compare with the expression built from two native mean leaves. Test both designs. No private access, dependency on a binding or new kernel dispatch arm is allowed.
5. **Companion R.** Use the separate `r-statoxide` repository. Coordinate `src/rust/Cargo.toml`, native modules, `R/namespace.R`, S3 registration, generated bindings, help pages and `tests/testthat/`. Test the development versions together using an isolated local Cargo override for the entire affected dependency closure. Check for two compiled copies of `so-infer` or `so-core`. Keep path overrides out of tracked release manifests. Force a local source build with `LIBSTATOXIDE_BUILD=true` so a prebuilt 0.4 library cannot mask changes.

## Acceptance matrix

Follow [project tolerances](verification-and-oracles.md). Compare raw numeric outputs before formatting. For near-zero expected values use absolute tolerances. Save failure details by estimator, term, design and oracle version.

| Test | Required comparison |
| --- | --- |
| Exact fixtures | On the eight rows, check all signed columns, both joint covariance matrices and the different-design contrast. Absolute error at most $10^{-12}$ on these small well-conditioned inputs. |
| Identities | $a-a$ gives zero SE and a degenerate status. $a+a$ doubles SE. A negative scalar flips contributions. Singleton clusters reproduce HC0. Pure relabeling preserves CR0. Disjoint groups sharing clusters recover covariance $1/8$. |
| Independent estimators | Check OLS and subgroup mean against R `lm` plus `sandwich`, statsmodels and the direct difference fit. Check a stacked sandwich on different designs. Relative error at most $10^{-10}$ for well-conditioned OLS parameters and SEs, absolute $10^{-12}$ near zero. |
| Derivatives | Compare the direct arithmetic rules to the analytic vectors within $10^{-12}$ on these fixtures. Central case-weight perturbation with step $10^{-5}$ must agree within $10^{-7}$ absolute on both small examples. A deliberately flipped sign must fail the joint check. |
| Adversarial cases | Duplicate or unknown ID, mismatched roots of equal length, missing input, rank loss, one active cluster, unsupported variance, zero denominator, denominator interval crossing zero, nonfinite transform and a stationary transform. Check [typed outcomes](../specifications/kernel/so-infer.md) on all surfaces. |
| Information preservation | Fit an intercept and slope on $x=(-2,-1,0,0,1,2)$ with outcomes $(-2,-1,0,0,3,6)$ and $(-3,0,0,0,4,5)$. Both augmented Gram matrices match. HC0 slope variances must be $0.08$ and $0.02$. A compressed fit that drops this distinction fails. |
| Reuse and memory | Instrument fit counts. Two OLS leaves and a mean require two OLS fits total across both requests and explanation. No new dense joint parameter covariance for a scalar query. Measure retained bytes, peak RSS and elapsed time separately for fit, extraction and repeated inference at $N=10^4,10^5,10^6$ with fixed $p=8$ and $k=3$. Compare to explicit dense contributions and existing fits. Record hardware, thread count and medians. |

### Reproduce the larger demonstration

This deterministic input is a second check. It is unsuitable for calibrating coverage. Use NumPy 2.5.5 and preserve generator call order.

```python
import numpy as np

rng = np.random.default_rng(42)
n = 10_000
t = rng.permutation(np.repeat([0.0, 1.0], n // 2))
y7 = rng.lognormal(3, 0.8, n) + t
y30 = y7 + rng.lognormal(2, 0.6, n) + 0.5 * t
late = y30 - y7
control = t == 0
```

Use unique row IDs and HC0. Each model has an intercept and `t`. These reference values come from the existing SO 0.4 OLS solver with external arithmetic on the selected direction. A direct fit of `late` on two group indicators provides the ratio cross-check.

| Quantity | Reference |
| --- | ---: |
| $a$, $b$ | 0.82184611391254, 1.44514416855496 |
| $b-a$ | 0.62329805464242 |
| SE of $b-a$ | 0.11843328239848 |
| Incorrect SE if independence is imposed | 0.76051940547895 |
| Control mean of `late` | 8.99817853185798 |
| Lift and its SE | 0.06926935850802, 0.01361312252075 |

### Verification commands for implementation

Run from the Rust workspace after the corresponding members exist. Serialize Cargo invocations. Keep implementation checks separate from a documentation-only review.

```sh
export CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4
cargo test -p so-infer
cargo test -p so-stats
cargo test -p so-reg
cargo check -p statoxide --no-default-features --features infer
cargo check -p statoxide --no-default-features --features infer,stats,reg
just check
just test-rust
just build-dev
just test-py
just oracle
```

Run the new benchmark on a release build. In the companion repository run the package's `testthat` suite and `R CMD check` on the built source package. Include an explicit check for stub coverage and locked module registration. Report blocked checks and pending publication separately. No registry publication is part of this plan.

## Follow-up decisions outside the first release

| Next need | Evidence to collect before expanding the implementation |
| --- | --- |
| GLM coefficients | Begin with canonical Bernoulli logit and Poisson log in [glm.rs](../../../crates/so-reg/src/glm.rs). Require final sensitivity, rank and convergence. Compare scores and mixed-model contrasts to R and statsmodels under matched conventions. Reject separation. |
| Multi-stage estimation | Compare a stacked, nonsymmetric Jacobian to case-weight refits. On the same sample, mean residuals of an intercept OLS fit must have zero total derivative when the fit and average share weights. |
| Rolling and panel performance | Profile [RollingOls](../../../crates/so-reg/src/linear.rs) against a direct reference. Test promoted precision, outlier expiry, rank changes and identical row policies before sharing moment states. |
| More complex queries | Use measured memory pressure or repeated fits to justify streaming, shared factorizations or a graph. Require the same identities, diagnostics and numerical answers after optimization. |
| New inference designs | Establish sampling order, dependency structure, finite-sample convention and a targeted coverage experiment before adding HAC, simultaneous tests or bootstrap methods. |

### Mathematical review before expanding scope

- **DML.** [DmlResult](../../../crates/so-causal/src/doubleml.rs) can summarize coefficients across repetitions while returning one representative score array. A median across repeated splits requires its own joint theory. A single array cannot be silently paired with the aggregate estimate.
- **DiD.** [CallawaySantAnnaFit](../../../crates/so-panel/src/did.rs) indexes the influence matrix by unit. Preserve the original unique keys and the effect of estimated cohort weights. A panel row count is the wrong denominator.
- **Distribution-dependent targets.** Include the empirical distribution term in average predictions and marginal effects. Review identification, nuisance rates, fold structure and coverage before advertising automatic debiasing. Bayesian draws require a separate dependence contract.
- **Weak and nonregular targets.** Treat weak denominators, near-singular moments, data-driven selection and non-smooth transforms as distinct mathematical problems. Document a valid method and reference test before enabling each case.
