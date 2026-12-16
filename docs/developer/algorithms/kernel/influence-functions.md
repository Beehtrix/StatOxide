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

---

## 6. Multi-stage first-order propagation (Phase 2A & 2B)

This section specifies the mathematical derivation, adjoint projection algorithm, numerical tolerances, and failure rules for two-stage estimation on a shared root sample with fixed row selections, fixed cluster codes, and full-column-rank unpenalized OLS.

### 6.1 Reverse-mode pullback for generated columns

Let Stage 1 fit $\hat\theta \in \mathbb{R}^{p_1}$ on root subset $F$ with case-weight derivative $u_i = \partial\hat\theta/\partial w_i \in \mathbb{R}^{p_1}$ ($\mathbf{1}\{i\in F\}(X_F^\top X_F)^{-1}x_i r_i$ for full-rank OLS with residuals $r_i = d_i - x_i^\top \hat\beta$). On any same-root evaluation subset $E$ (allowing $E \not\subseteq F$, $E \cap F \ne \emptyset$, and arbitrary row order), Stage 1 emits generated predictions $p_i(\hat\theta)$ with row Jacobian $G_{i,:} = \partial p_i/\partial \hat\theta^\top$ ($G = X_E$ for OLS).

Consider any smooth Stage-2 scalar target $\hat q$ evaluated on $E$ that depends on case weights both directly on $E$ (holding $p$ fixed, giving local contributions $c_i^{\text{local}}$) and indirectly through $p(\hat\theta)$ with row-wise sensitivity (adjoint) $\alpha_i = \partial \hat q / \partial p_i$:

$$
c_i(\hat q) = c_i^{\text{local}} + g^\top u_i, \qquad g = G^\top \alpha = \sum_{j \in E} \alpha_j \frac{\partial p_j}{\partial \hat\theta} \in \mathbb{R}^{p_1}.
$$

For OLS Stage 1, computing $g^\top u_i = \mathbf{1}\{i \in F\}\bigl(X_F (X_F^\top X_F)^{-1} g\bigr)_i r_i$ evaluates **one contrast projection** through the existing Stage-1 factorization (analytical intercept/binary-treatment solve, equilibrated Cholesky $(X_F^\top X_F)^{-1} g$, or `ColPivQrSolver::solve_x_xtx_inv_contrast(&g)`) in $O(|F| p_1)$ flops—never refitting Stage 1 and never forming an $N \times N$ prediction Jacobian. Total support is recorded as $F \cup E$ even when contributions cancel identically.

### 6.2 Phase 2A — Mean of fitted residuals on $E$

For Stage-1 OLS $y_i = x_i^\top \hat\beta + r_i$ on $F$ and Stage-2 residual mean $q = |E|^{-1}\sum_{i \in E}(y_i - p_i)$ on $E$:

- Local direct contribution: $c_i^{\text{local}} = \mathbf{1}\{i \in E\}(r_i - q)/|E|$ via the exact-shifted TwoSum mean kernel (`mean_estimate_parts`).
- Row-wise prediction adjoint: $\alpha_i = -1/|E|$ for $i \in E$, giving $g = -\bar x_E$.
- Combined contribution:

$$
c_i(q) = \frac{\mathbf{1}\{i \in E\}}{|E|}(r_i - q) - \bar x_E^\top u_i, \qquad u_i = \mathbf{1}\{i \in F\}(X_F^\top X_F)^{-1} x_i r_i.
$$

**Exact full-sample degeneracy without thresholds.** When $X_F$ contains an intercept column and $E = F$ with identical unit weights, the weighted normal equations enforce $\sum_{i \in F} w_i r_i(w) \equiv 0$ for all positive case weights $w$, so $q \equiv 0$ and $c_i(q) \equiv 0$ identically. On the 8-row binary-treatment fixture (`y ~ 1 + t`), the analytical two-arm OLS solver produces exact dyadic cancellation (`0.0` at every row) and returns `InferenceStatus::Degenerate` without introducing any global zeroing threshold.

### 6.3 Phase 2B — Generated-regressor OLS and shared upstream branches

In Stage 2 on subset $A$, fit full-rank OLS $y_A \sim W_A$ where column $k$ of $W_A \in \mathbb{R}^{|A| \times p_2}$ is the generated column $p_A(\hat\theta)$, yielding coefficients $\hat\gamma$ and residuals $e = y_A - W_A \hat\gamma$. Differentiating the Stage-2 normal equations $W_A(\hat\theta)^\top (y_A - W_A(\hat\theta)\hat\gamma) = 0$ with respect to $\hat\theta$ gives the non-symmetric stacked cross-derivative:

$$
(W_A^\top W_A)\, J = e_k (e^\top G_A) - \hat\gamma_k W_A^\top G_A, \qquad J = \frac{\partial \hat\gamma}{\partial \hat\theta^\top} \in \mathbb{R}^{p_2 \times p_1}.
$$

For any scalar target coefficient $\hat\gamma_j = e_j^\top \hat\gamma$ (in Phase 2B, $j = k$), let $h = (W_A^\top W_A)^{-1} e_j$ and $z_W = W_A h$ (already computed for local contributions $c_i^{\text{local}} = z_{W,i} e_i$). By symmetry of $W_A^\top W_A$:

$$
e_j^\top J = h^\top \bigl(e_k (e^\top G_A) - \hat\gamma_k W_A^\top G_A\bigr) = \bigl(h_k e - \hat\gamma_k z_W\bigr)^\top G_A.
$$

Thus the exact row-wise prediction adjoint for generated column $k$ is simply

$$
\alpha_i = h_k e_i - \hat\gamma_k z_{W, i}, \qquad h_k = e_k^\top (W_A^\top W_A)^{-1} e_j,
$$

where $h_k$ is read directly from the existing Stage-2 Cholesky inverse, analytical two-arm formula, or QR bilinear solve $(R^{-\top}\Pi^\top e_k)^\top (R^{-\top}\Pi^\top e_j)$ (`ColPivQrSolver::solve_xtx_inv_bilinear`) without forming $W_A^\top W_A$ or solving a stacked non-symmetric system. For the prediction-mean branch $m = |M|^{-1}\sum_{i\in M} p_i$, $c_i^{\text{local}} = \mathbf{1}\{i\in M\}(p_i - m)/|M|$ and $\alpha_i = +1/|M|$ ($g = +\bar x_M$).

When multiple downstream branches ($a$, $b$, $m$) share one Stage-1 fit and combine into $\delta = b - a$ and $\mathrm{lift} = \delta / m$, scalar arithmetic sums **all** numerical upstream contribution paths while `StageIdentity` deduplicates the shared Stage-1 audit leaf (retaining the strictest CR0 restriction via the restriction lattice).

### 6.4 Tolerances, failure semantics & unsupported designs

| Check | Tolerance / Expected Outcome |
| :--- | :--- |
| 2A 8-row exact fixture (full-sample `Degenerate`, `[18,9,70,41]` subset, frozen control) | Point, all 8 signed contributions, HC0 & CR0 variances within $\le 10^{-12}$ absolute; permutation-invariant |
| 2B 96-unit / 12-cluster fixture (`a`, `b`, `m`, `delta`, `lift`) | Point, HC0 SE & CR0 SE within $\le 10^{-10}$ relative ($\le 10^{-12}$ abs near zero); all 480 signed components within $\le 10^{-10}$ absolute |
| 2B independent 192-refit central finite differences ($w_i = 1 \pm 10^{-4}$) | All 480 signed components within $\le 2 \times 10^{-9}$ absolute; omitting upstream pullback must fail |
| Fit reuse (`#[cfg(test)]` counters only, excluded from public ABI) | 2A: 1 Stage-1 fit; 2B: 3 fits total (1 Stage-1 + 2 Stage-2 OLS); 0 new fits on infer, recompose, or explain |
| Failure cases | Cross-root or misaligned `Rows` → `InvalidInput`; rank-deficient Stage 1 or Stage 2 → `SingularMatrix`; non-representable nonzero bilinear/adjoint product underflow or large-offset Stage-2 predictor quantization ($\sum_k \eta_k > 10^{-3}$) → `NumericalInstability`; missing predictor or response columns checked at their respective use sites (`InvalidInput`/`UnsupportedOperation`/`NonFiniteInput`); single active cluster in any leaf restricts CR0 only (`InsufficientObservations`), leaving HC0 valid; `r = delta / (m - 3)` makes `r - r` report `UnstableDenominator` first under both HC0 and CR0 at 95% while preserving denominator identity and upstream provenance |

**Unsupported designs (explicitly out of scope for Phase 2 first slice):** random/data-dependent sample selection, post-selection inference, weak instruments, causal or IV identification claims on generated-regressor pipelines, differing time axes, repeated cross-fitting, and independent training samples. Direction-wise leave-one-cluster-out CR0 checks verify each queried contrast $g \in \operatorname{row}(X_{-c})$ against candidate high-leverage clusters using the certified threshold $\ell_c \ge 1 - 10^{-6}$ on well-conditioned branches and a condition-adjusted dynamic margin $\tau(\tilde{X}) = \max(0, 1 - \max(10^{-6}, 4 m p (\mathrm{tol}_{\mathrm{hi}}/\sigma_{\min}(\tilde{X}))^2))$ on `ColPivQrSolver` fallbacks, while general finite-sample CR0 coverage for arbitrary multi-stage contrasts remains a separate statistical validation gate.
