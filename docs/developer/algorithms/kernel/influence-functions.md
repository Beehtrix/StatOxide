# First-order joint inference from unit contributions

**Proposed mathematics for [ADR-003](../../decisions/ADR-003-composable-inference.md).** This note specifies targets and reference calculations for [so-infer](../../specifications/kernel/so-infer.md). It describes no released API.

## 1. Problem statement and notation

Let the root sample have $N$ unique units. Initially each unit has one row. Leaf $j$ uses a declared set $S_j$ of $m_j$ units. Its estimator is regular and asymptotically linear under the stated sampling law. Selections are fixed or defined by a predeclared row predicate, with limiting sample fractions bounded away from zero. Estimating a threshold or selecting a model on these data adds uncertainty outside this contract.

The interface stores a **signed contribution** $c_{ij}$, in the units of the estimate. For a leaf with a conventional mean-zero influence function $\hat\phi_j$ on its own sample,

$$
c_{ij} = \mathbf{1}\{i \in S_j\}\,\hat\phi_j(Z_i)/m_j .
$$

Here the function is evaluated only on the selected rows. Outside that support the contribution is zero. For more general estimators the producer derives the contribution directly. In particular, some libraries already return scaled contributions. **The reducer never divides by a sample size.** A unit's contribution estimates the first-order response to increasing its case weight from 1 to $1+\epsilon$, divided by $\epsilon$, for the smooth estimating equations below.

Use independent units with finite second moments for HC0. For CR0 assume many independent clusters, no dominant cluster and a suitable cluster central limit theorem. Within-cluster dependence is allowed. A count of two clusters suffices for the arithmetic check only. The eight-row example below checks algebra and makes no claim about small-sample coverage.

## 2. Derivation and numerical stability

### From estimating equations to signed contributions

For a just-identified solution of $\sum_{i\in S}w_i\psi_i(\hat\theta)=0$, differentiate in the direction of a single weight at $w_i=1$. With column scores and $A=-\sum_{i\in S}\partial\psi_i/\partial\theta^\top$,

$$
-A\,\frac{\partial\hat\theta}{\partial w_i}+\psi_i=0,
\qquad
c_i=A^{-1}\psi_i .
$$

If a producer uses the mean Jacobian $\bar J=m^{-1}\sum_i \partial\psi_i/\partial\theta^\top$, the equivalent expression is $-\bar J^{-1}\psi_i/m$. A sign error can pass every single-model variance test and still reverse a cross-model covariance. For a scalar contrast with gradient $v$, solve $A^\top u=v$ once and emit $u^\top\psi_i$. This transpose matters for nonsymmetric estimating equations. The inverse is notation for a solve.

| Leaf | Estimating equation or sensitivity | Scalar contribution on selected rows |
| --- | --- | --- |
| Mean $M$ | $\psi_i=y_i-M$ | $(y_i-M)/m$ |
| Full-rank OLS contrast $v^\top\hat\beta$ | $A=X^\top X$, $\psi_i=x_i e_i$ | $e_i x_i^\top A^{-1}v$ |
| Canonical Bernoulli logit or Poisson log contrast, later gate | $A=X^\top W X$, $\psi_i=x_i(y_i-\mu_i)$ | $(y_i-\mu_i)x_i^\top A^{-1}v$ |

For a subgroup mean, differentiate $\sum I_i w_i y_i / \sum I_i w_i$. The random denominator gives $I_i(y_i-M)/m$. Renormalizing by $N$ after scattering would attenuate every covariance involving the subgroup.

For OLS, with $X\Pi=QR$ and thin $Q$, solve $R^\top h=\Pi^\top v$. Compute $c=e\odot(Qh)$. Verify the permutation on a forced-pivot fixture. An adapter may reuse the validated inverse Gram already computed by [the linear fit](../../../../crates/so-reg/src/linear.rs) through guarded equilibrated Cholesky or QR. Never rebuild the Gram matrix or invert it in the adapter.

For the two canonical GLMs, $W_{ii}=\mu_i(1-\mu_i)$ or $\mu_i$ respectively. Use the final converged fit's unscaled sensitivity and matching score. Reject singular curvature, separation, missing sensitivity or a failed fit. No multiplication by a residual dispersion estimate.

### From leaves to derived targets

For selected scalars $\hat t\in\mathbb R^k$ and contributions $C\in\mathbb R^{N\times k}$, let $h$ be differentiable at the target and $J$ its Jacobian at $\hat t$. The multivariate delta method gives

$$
D=CJ^\top,\qquad
\widehat V_{\mathrm{HC0}}=D^\top D,\qquad
\widehat V_{\mathrm{CR0}}=\sum_g D_gD_g^\top,\quad
D_g=\sum_{i\in g} D_{i,:}^\top.
$$

For one output, $d_i=\sum_j c_{ij}\partial_j h$. Evaluate the following rules eagerly on root-aligned scalar contributions $u_i$ for $a$ and $v_i$ for $b$. A constant contributes zero. Every row in the table is a first-order rule.

| Output | Signed contribution at unit $i$ |
| --- | --- |
| $-a$ | $-u_i$ |
| $a+b$ | $u_i+v_i$ |
| $a-b$ | $u_i-v_i$ |
| $ab$ | $b u_i + a v_i$ |
| $r=a/b$ | $(u_i-r v_i)/b$ for $b\ne 0$ |

Combine contributions **before** squaring. This preserves cancellation, including $a-a$, and avoids subtracting nearly equal variances. Use deterministic compensated summation for mixed signs and scaled sums of squares for norms. Check finite intermediates. An ordinary contribution vector is enough for this operation set.

With $a,b$ from two fits, $m$ a subgroup mean, $\Delta=b-a$ and $L=\Delta/m$,

$$
d_i^\Delta=c_{ib}-c_{ia},\qquad
d_i^L=(d_i^\Delta-Lc_{im})/m .
$$

Thus $\operatorname{Var}(\Delta)$ includes $-2\operatorname{Cov}(a,b)$. Two disjoint subsets have zero cross-product for HC0. They can have a nonzero cross-product after grouping by a shared cluster.

### Inference

For $0<\alpha<1$, use $z=-\Phi^{-1}(\alpha/2)$ and $\hat h\pm z\Vert d\Vert_2$ with unit or cluster sums as appropriate. Use the lower-tail quantile to avoid cancellation. For a two-sided point null $h_0$, use $2\,\mathrm{SF}(|\hat h-h_0|/\mathrm{SE})$. These are pointwise first-order normal approximations. Report the reference law and the lack of finite-sample correction. A standard error matching a model's HC0 does not imply equality to its Student-$t$ interval.

## 3. Complexity and memory

Each arithmetic operation takes $O(N)$ numeric work and produces one root-aligned vector. With $k$ simultaneously live vectors, including any retained for denominator checks, numeric storage costs $O(Nk)$ plus support maps, metadata and any retained fit state. Share immutable buffers and release temporaries promptly. With pre-indexed clusters, a reduction costs $O(N+G)$ work and $O(G)$ scratch for $G$ clusters. A deterministic ordered map can instead cost $O(N\log G)$ to prepare. A confidence check on each of $q$ distinct random denominators adds at most $q$ scalar passes. Reuse scratch across passes.

A scalar query needs no joint $k\times k$ variance matrix. Existing model fits may already allocate $p\times p$ matrices for $p$ coefficients. Account for those separately in benchmarks. A future block producer can compute $C v$ without storing all columns. Verify that path against this reference before using it by default.

## 4. Edge cases and degeneracies

- Check the estimating-equation residual and numerical rank in the producer. Check contribution centering as a diagnostic. Never silently subtract a mean to repair a wrong score or a failed solve.
- A zero contribution vector can arise from exact cancellation, constant data or a zero derivative at a nonregular target. Return a degenerate status, zero SE and no normal interval or test. A zero first derivative alone cannot certify a deterministic parameter.
- Division by zero fails. For a random denominator whose pointwise normal interval includes zero under the requested design, withhold the ratio interval and test. This is a conservative diagnostic policy. Passing the check gives no guarantee of regular identification or coverage. Fieller confidence sets would require a separate method.
- An observation with unknown identity is an alignment error. Only a verified selection permits zero contributions outside its support. A missing outcome never implies a zero outcome.
- A fixed-parameter transformation is covered by the ordinary chain rule. An empirical average of predictions on the fitting sample also has a direct distribution term. For $T=P f_{\theta(P)}$, the plug-in contribution is $(f_{\hat\theta}(Z_i)-\hat T)/N + (P_N\nabla_\theta f_{\hat\theta})^\top c_i^\theta$ on a common sample. This is a separate gate for future marginal effects and standardization.

## 5. Exact fixture and independent oracles

The [first task](../../architecture/autoinference-start.md) contains runnable Python and R reference programs. They work before the proposed Rust crate exists.

### Eight units, four clusters

Use the input order below. Set `y30 = y7 + late` and `control = (t == 0)`. Fit `y7 ~ t` and `y30 ~ t` with intercepts. Let $a,b$ denote their respective slopes and $m$ the control mean of `late`. The last four columns are **integer multiples** of the expected signed contributions.

| id | site | t | y7 | late | $4c_a$ | $4c_b$ | $4c_m$ | $16d^L$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | 8 | 0 | 4 | 2 | 3 | 5 | -2 | 3 |
| 9  | 8 | 1 | 5 | 4 | -4 | -6 | 0 | -2 |
| 70 | 2 | 0 | 8 | 6 | -1 | -3 | 2 | -3 |
| 18 | 2 | 1 | 9 | 5 | 0 | -1 | 0 | -1 |
| 23 | 7 | 0 | 6 | 4 | 1 | 1 | 0 | 0 |
| 88 | 7 | 1 | 10 | 9 | 1 | 4 | 0 | 3 |
| 4  | 3 | 0 | 10 | 4 | -3 | -3 | 0 | 0 |
| 55 | 3 | 1 | 12 | 6 | 3 | 3 | 0 | 0 |

The point estimates are $(a,b,m,\Delta,L)=(2,4,4,2,1/2)$. In order $(a,b,m)$ the expected covariance matrices are

$$
V_{\mathrm{HC0}}=\frac1{16}
\begin{pmatrix}46&65&-8\\65&106&-16\\-8&-16&8\end{pmatrix},
\qquad
V_{\mathrm{CR0}}=\frac1{16}
\begin{pmatrix}6&15&0\\15&42&-6\\0&-6&8\end{pmatrix}.
$$

| Quantity | HC0 | CR0 |
| --- | ---: | ---: |
| $\operatorname{Var}(\Delta)$ | $11/8$ | $9/8$ |
| $\operatorname{Var}(L)$ | $1/8$ | $13/128$ |
| Covariance of disjoint control and treated `late` means | $0$ | $1/8$ |

Only selected scalar estimates need to be public in the first iteration. Test joint entries internally or recover them using $2\operatorname{Cov}(A,B)=\operatorname{Var}(A+B)-\operatorname{Var}(A)-\operatorname{Var}(B)$ on this well-conditioned fixture.

### Partial overlap with different designs

Keep the root and its clusters. Fit `y7 ~ t` on the first six rows and `y30 ~ t + y7` on the last six, with intercepts. Select the coefficient of `t` in both. Denote them by $u=2$ and $v=221/114$. Shuffle the second subset with its IDs and require identical results. These contrasts compare regression coefficients under different adjustments. No causal interpretation is assumed.

| Quantity | HC0 | CR0 |
| --- | ---: | ---: |
| $\operatorname{Var}(u)$ | $22/9$ | $2/3$ |
| $\operatorname{Var}(v)$ | $61932271/28149336$ | $83914903/28149336$ |
| $\operatorname{Cov}(u,v)$ | $11653/19494$ | $20761/19494$ |
| $\operatorname{Var}(v-u)$ | $97087895/28149336$ | $42723359/28149336$ |

To reproduce these fractions, residualize `t` against the other columns in each fit. Multiply that residual by the outcome residual of the full fit and divide by the residualized treatment's sum of squares. Scatter each vector onto the eight IDs, then take the indicated inner products.

### Independent checks

1. Fit `late ~ t` directly. Its slope and variance must equal those of $\Delta$ when the rows and design are identical. This shortcut fails for different designs, which need a separate stacked-score check.
2. Fit `late ~ 0 + factor(t)`. The two means are $(4,6)$, so the gradient of $\mu_1/\mu_0-1$ in that order is $(-3/8,1/4)$. Contract with this fit's covariance to verify both ratio variances independently.
3. For different designs and overlapping rows, form a block-diagonal sensitivity matrix with each fit's **summed** sensitivity. Stack their scores by root ID with verified zeros outside each support, sum within clusters if requested and form the sandwich. Compare every off-diagonal block. For a sign check perturb one unit's weight by $\pm 10^{-5}$ in **all** affected fits and means, refit and compare the central derivative to its signed contribution.
4. Use [R sandwich](https://cran.r-project.org/web/packages/sandwich/sandwich.pdf) with `vcovHC(fit, type="HC0")` and `vcovCL(fit, cluster=site, type="HC0", cadjust=FALSE)`. In statsmodels use `cov_type="HC0"` or `cov_type="cluster"` with `groups=site` and `use_correction=False` in `cov_kwds`. The SO regression comparison uses `small_sample_correction=false`. Compare variances separately from interval conventions.

### Literature

[Holst's influence-function examples](https://cran.r-project.org/web/packages/lava/vignettes/influencefunction.html) cover common IDs, subgroups and transformations. [Stata's suest manual](https://www.stata.com/manuals/rsuest.pdf) describes joint score-based covariance across fitted equations. [Luedtke's work on automatic debiasing](https://arxiv.org/abs/2405.08675) motivates a later research track for deriving efficient influence functions. The first implementation takes a justified linearization from each producer.
