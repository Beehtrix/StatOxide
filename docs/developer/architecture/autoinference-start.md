# Start here — a difference of estimates on the same sample

**First implementation task · proposed · baseline 0.4.0**

A caller has two estimates from overlapping observations and needs the standard error of their difference. The first Rust test must get the answer right when the rows are shuffled and the clustering changes. There is no public AutoInference API in 0.4.0.

[Delivery plan](autoinference-plan.md) · [Public contract](../specifications/kernel/so-infer.md) · [Reference data](../algorithms/kernel/influence-functions.md) · [ADR-003](../decisions/ADR-003-composable-inference.md)

## 1. Run the reference before changing Rust

Run from the workspace root. This uses Python's standard library and exact fractions. For a binary regressor with an intercept, the OLS slope is the difference of two sample means. Use this identity to generate offline expected values independently of the regression implementation.

```sh
python3 - <<'PY'
from fractions import Fraction as F

ids = [41, 9, 70, 18, 23, 88, 4, 55]
site = [8, 8, 2, 2, 7, 7, 3, 3]
t = [0, 1] * 4
y7 = [4, 5, 8, 9, 6, 10, 10, 12]
late = [2, 4, 6, 5, 4, 9, 4, 6]
y30 = [a + b for a, b in zip(y7, late, strict=True)]

def mean(y, group):
    selected = [v for v, g in zip(y, t, strict=True) if g == group]
    m = F(sum(selected), len(selected))
    return m, [(v - m) / len(selected) if g == group else F(0)
               for v, g in zip(y, t, strict=True)]

def diff(x, y):
    return x[0] - y[0], [a - b for a, b in zip(x[1], y[1], strict=True)]

def cov(a, b, keys):
    return sum(x * y for i, x in enumerate(a) for j, y in enumerate(b)
               if keys[i] == keys[j])

a, ca = diff(mean(y7, 1), mean(y7, 0))
b, cb = diff(mean(y30, 1), mean(y30, 0))
m, cm = mean(late, 0)
d, cd = diff((b, cb), (a, ca))
lift = d / m
cl = [(u - lift * v) / m for u, v in zip(cd, cm, strict=True)]
assert (a, b, m, d, lift) == (2, 4, 4, 2, F(1, 2))
assert cd == diff(mean(late, 1), mean(late, 0))[1]
for row in zip(ids, ca, cb, cm, cd, cl, strict=True):
    print(*row)
for name, keys, expected in [
    ("HC0", ids, (F(65, 16), F(11, 8), F(1, 8))),
    ("CR0", site, (F(15, 16), F(9, 8), F(13, 128))),
]:
    got = cov(ca, cb, keys), cov(cd, cd, keys), cov(cl, cl, keys)
    if got != expected:
        raise ValueError((name, got, expected))
    print(name, *got)
PY
```

The first eight lines give **ID, contribution to a, b, control mean, difference and lift**. The final lines give **covariance of a and b, variance of the difference, variance of the lift**.

```text
HC0 65/16 11/8 1/8
CR0 15/16 9/8 13/128
```

Keep this quadratic reference on eight rows. Production should sum contributions once per group. Freeze the answers as Rust fixtures with the generator and convention documented. Never normalize by the root count a second time.

## 2. First change to implement

| Order | Change | Evidence |
| --- | --- | --- |
| 1 | Register `crates/so-infer` in [Cargo.toml](../../../Cargo.toml) and [policy.toml](../../../tools/policy.toml). Mirror the kernel lint and unsafe rules. Create `crates/so-infer/tests/shared_sample.rs` for the reference data. | A focused integration test exercises a real public operation. Add dependencies only when used. |
| 2 | Implement `Sample::new`, `rows`, `select` and `Estimate::from_contributions`. Own one root ID index, reject duplicate and unknown keys, scatter the signed contributions into root order and retain the declared support. | Select the four control IDs in reverse order with their contributions reversed. Only their four positions carry the control support, including two with zero contribution. |
| 3 | Implement `try_sub` and raw HC0 and one-way CR0 reductions. Share the group-sum primitive with [regression](../../../crates/so-reg/src/vcov.rs). Leave its existing correction factors in place. | Use public `infer` when ready. Until then use internal unit tests for the raw reductions. Avoid publishing a temporary covariance API. |
| 4 | Add the negative tests below and the different-design fixture from the [math note](../algorithms/kernel/influence-functions.md). | Show both a positive result and a rejected computation in the first review. Keep the tests offline. |

### Test names and expected outcomes

- `shared_sample_difference`. Use the first two contribution columns. Require point value 2, HC0 variance $11/8$ and CR0 variance $9/8$. An implementation that adds marginal variances would return $19/2$ for HC0. Reject that result.
- `partial_overlap_permuted`. Use the first six and last six rows. Present the second fit in ID order `[88, 55, 70, 4, 18, 23]` with the corresponding values. Require HC0 variance $97087895/28149336$ and CR0 variance $42723359/28149336$ for the difference. Use the independent R check below to generate the inputs.
- `same_keys_different_roots`. Two independently constructed samples with identical keys must fail subtraction with `SoError::InvalidInput`. Cloning a sample preserves its identity.
- `invalid_sample`. Duplicate units, unknown selections and missing CR0 labels fail explicitly. One active cluster fails with `InsufficientObservations`. Singleton clusters reproduce HC0.
- `cancellation`. Subtract an estimate from itself. Require exact zero contributions. At the interval step require `Degenerate` with zero SE and absent interval and test.

Use absolute tolerance $10^{-12}$ for these fixture values and exact equality for keys, support and error categories. Test the ratio at step 2 of the [delivery plan](autoinference-plan.md). This first change needs no general graph, solver, new model family or language wrapper.

## 3. Independently verify the partial overlap case

Run with R and `sandwich`. This program uses a different design in the second fit. It prints the original IDs and both signed input columns in root order. Both regression formulas include an intercept.

```sh
Rscript --vanilla - <<'RS'
library(sandwich)
d <- data.frame(id = c(41,9,70,18,23,88,4,55), site = rep(c(8,2,7,3), each=2),
                t = rep(0:1,4), y7 = c(4,5,8,9,6,10,10,12), late = c(2,4,6,5,4,9,4,6))
d$y30 <- d$y7 + d$late
i <- 1:6
j <- c(6,8,3,7,4,5)
u <- lm(y7 ~ t, data=d[i,])
v <- lm(y30 ~ t + y7, data=d[j,])
signed <- function(fit, rows) {
  z <- numeric(nrow(d))
  z[rows] <- (estfun(fit) %*% bread(fit))[, "t"] / nobs(fit)
  z
}
a <- signed(u, i)
b <- signed(v, j)
print(data.frame(id=d$id, u=a, v=b), digits=17)
check <- function(actual, expected) stopifnot(max(abs(actual - expected)) < 1e-12)
check(c(coef(u)["t"], coef(v)["t"]), c(2,221/114))
check(c(sum(a*b), sum((b-a)^2)), c(11653/19494,97087895/28149336))
g <- rowsum(cbind(a,b), d$site)
check(c(sum(g[,1]*g[,2]), sum((g[,2]-g[,1])^2)), c(20761/19494,42723359/28149336))
print(packageVersion("sandwich"))
cat("Partial overlap passed\n")
RS
```

## 4. Check the change

Run after the crate is registered. Keep Cargo invocations sequential.

```sh
export CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4
cargo test -p so-infer
cargo test -p so-reg
make policy
git diff --check
```

The first review covers identity, subtraction, raw variance and rejection behavior. Continue to scalar arithmetic, real mean and OLS producers, then surface parity and the full verification cycle in the [delivery plan](autoinference-plan.md). The focused checks above cover only this first change.
