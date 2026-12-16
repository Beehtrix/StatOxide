# Adversarial Numerical Boundaries &amp; Failure Contracts (V1–V10)

Standard happy-path unit tests rarely catch catastrophic cancellation, dynamic-range squaring, BCa pole crossing, false lag adjacency, or silent assumption drift. This document details ten concrete mathematical and numerical hazards (**V1–V10**), verified counterexamples, and the exact runtime contract and CI test target enforcing each boundary in StatOxide.

---

## V1 — Multi-Stage Nonlinear Pullback &amp; Frozen-Stage-1 SE Collapse

- **Crates:** `so-infer`, `so-reg`, `so-stats`, `statoxide`
- **Mathematical hazard:** In two-stage pipelines—such as fitting a Stage-1 OLS, Bernoulli Logit, or Poisson QMLE model $\hat\beta$ and evaluating subsample averages, counterfactual risk/incidence differences $\mathbb{E}[\hat\mu(1, Z) - \hat\mu(0, Z)]$, counterfactual ratios $\mathbb{E}[\hat\mu(1, Z)] / \mathbb{E}[\hat\mu(0, Z)]$, or Stage-2 generated-regressor OLS—treating $\hat\beta$ as known omits the Stage-1 score pullback $H_{21} H_{11}^{-1} s_{1,i}$.
- **Verified counterexample:** On the deterministic 60-unit, 12-cluster Poisson QMLE fixture (`phase5_external_plugin.rs`):
  - Counterfactual IRD (`1.163874716717185`): exact `HC0` SE is `0.131940`, whereas freezing Stage-1 $\hat\beta$ reports `0.039841` (**3.31× too small**).
  - Counterfactual IRR (`1.669351316019390`): exact `HC0` SE is `0.096588`, whereas freezing Stage-1 $\hat\beta$ reports `0.017638` (**5.48× too small**).
  - Stage-2 generated-regressor OLS slope (`0.687752223296916`): exact `HC0` SE is `0.032757`, whereas freezing Stage-1 $\hat\beta$ reports `0.067196` (**2.05× too large**).
- **StatOxide contract:** Weighted-QR `UpstreamPullback` matches asymmetric stacked M-estimation LU to `< 1e-12` and central case-weight FD refits to `< 1e-9`, satisfies the exact training-sample score identity (`max |c_total - c_mean_y| < 1e-13`), and rejects non-finite, singular, or separated Stage-1 fits with typed `SoError`.
- **CI targets:** [`crates/statoxide/tests/phase2_multistage.rs`](../../crates/statoxide/tests/phase2_multistage.rs), [`crates/statoxide/tests/phase2c_logit_and_coverage.rs`](../../crates/statoxide/tests/phase2c_logit_and_coverage.rs), [`crates/statoxide/tests/phase5_external_plugin.rs`](../../crates/statoxide/tests/phase5_external_plugin.rs).

---

## V2 — Multi-Contrast Streaming vs. Squared-Meat Underflow/Overflow

- **Crates:** `so-reg`, `so-infer`, `so-linalg`
- **Mathematical hazard:** Compressing $K$ contrast variance queries through a $p \times p$ squared meat matrix $\Omega = S^\top S$ squares floating-point exponents: scores of magnitude $10^{-170}$ underflow to `0.0` (falsely triggering `InferenceStatus::Degenerate`), scores of magnitude $10^{170}$ overflow to `Inf`, and nearly canceling contrasts lose up to half their mantissa bits.
- **Verified counterexample:** Scaling responses or contrasts to `1e-170` or `1e170`, or contrasting sub-ULP shifted offsets, breaks naive $c^\top \hat V c$ quadratic forms while remaining well within normal binary64 range for Euclidean norms $\|c\|_2$.
- **StatOxide contract:** `OlsStage::{infer_contrasts, infer_coefs}` and `LogitStage::{infer_contrasts, infer_coefs}` stream row-tiled multi-RHS projections (`solve_x_xtx_inv_contrasts`) directly into `OnlineScaledHypot` (`dlassq`) HC0 and `Cr0TileAccumulator` (Neumaier + exact 2176-bit sparse superaccumulator fallback) CR0 reducers, sharing `finish_inference_from_se` for bit-exact / `< 1e-14` parity with `Estimate::infer` across extreme exponents and zero-contrast degeneracies.
- **CI target:** [`crates/statoxide/tests/phase3a_multi_query.rs`](../../crates/statoxide/tests/phase3a_multi_query.rs) (`f1`–`f6` &amp; `cholesky_cr0_exact_resum_matches_tiled_fma_addends_and_caller_prefix`).

---

## V3 — HDFE Shared Demeaning Preconditions &amp; Gram Inflation

- **Crates:** `so-linalg`, `so-panel`
- **Mathematical hazard:** When fitting multiple outcomes $Y_1, \dots, Y_M$ against common fixed effects and covariates $X$, demeaning $X$ once on the full sample before dropping outcome-specific `NaN` rows or cascading singletons yields a positive-semidefinite Gram inflation $\Delta_m = \tilde X_{S_m}^\top \tilde X_{S_m} - \tilde X_{S_m}^{\text{exact}\,\top} \tilde X_{S_m}^{\text{exact}} \succeq 0$ and wrong absorbed degrees of freedom. Additionally, unnormalized extreme observation weights ($10^{-200}$, $10^{200}$, or subnormal `1e-315`) can silently underflow reciprocals or distort CG stopping tolerances.
- **Verified counterexample:** On the canonical 11-row two-way panel (`phase3b_hdfe_and_rolling.rs`), introducing a single `NaN` in outcome $Y_2$ at row 7 cascades into 4 dropped singletons (`n_obs: 11 -> 6`, `absorbed_dof -> 3`). Reusing full-sample demeaned $X$ silently attenuates the slope and biases clustered SEs.
- **StatOxide contract:** `PreparedFeOls` (`FeOlsModel::prepare`) shares demeaned graph/workspace state strictly under identical `(rows, weights, FE levels, singleton mask)`, rejecting any outcome `NaN` with `SoError::NonFiniteInput { index }`, while `FeOlsModel::fit_multi(..., MissingPolicy::Omit)` reconciles the joint active mask before singleton pruning. Power-of-two internal weight scaling preserves 0-ULP scale equivariance across $[10^{-200}, 10^{200}]$, and subnormal weights like `1e-315` fail loudly with `SoError::NumericalInstability`.
- **CI targets:** [`crates/statoxide/tests/phase3b_hdfe_and_rolling.rs`](../../crates/statoxide/tests/phase3b_hdfe_and_rolling.rs), [`crates/so-linalg/src/hdfe.rs`](../../crates/so-linalg/src/hdfe.rs), [`crates/so-panel/src/panel.rs`](../../crates/so-panel/src/panel.rs).

---

## V4 — Anchored Two-Stack Rolling QR &amp; Causal Recursive LS

- **Crates:** `so-reg`
- **Mathematical hazard:**
  1. Sliding-window OLS via downdated normal equations $X_t^\top X_t - x_{t-W} x_{t-W}^\top$ suffers permanent catastrophic loss of all mantissa digits after a transient `1e300` outlier exits the window.
  2. Column-scaling `OlsModel` or `RecursiveLs` globally over the full sample $1 \dots T$ leaks future shocks at $t = T$ backward into historical estimates for $t < T$ (violating $\mathcal{F}_t$-causality), and naive Sherman–Morrison inverse-Gram updates lose positive definiteness on ill-conditioned spikes (`1e9`).
- **StatOxide contract:**
  - `OlsModel::fit` uses exact power-of-two column-equilibrated pivoted QR (`Bug R1`), recovering exact slopes on `1e16`-scaled regressors.
  - `RollingOls` uses a calibrated hybrid `DirectLeanQr` / subtraction-free Anchored `TwoStackQr` (`O(T p^3)` amortized, `W*(p) = max(20, 2p)`), recovering `< 1e-12` accuracy immediately after a `1e300` spike exits the window while achieving **6.4×–112.3×** speedups at $W = 250 \dots 5000$.
  - `RecursiveLs` uses strictly $\mathcal{F}_t$-causal $O(p^2)$/step column-equilibrated Givens-QR, achieving **0-ULP `to_bits()` causal prefix invariance** when terminal `1e300` shocks are appended to the series.
- **CI targets:** [`crates/statoxide/tests/phase3b_hdfe_and_rolling.rs`](../../crates/statoxide/tests/phase3b_hdfe_and_rolling.rs), [`crates/so-reg/src/tests.rs`](../../crates/so-reg/src/tests.rs).

---

## V5 — BCa Acceleration Bound &amp; Monotone Pole Crossing

- **Crates:** `so-core`, `so-infer`, `so-stats`
- **Mathematical hazard:** The bias-corrected and accelerated (BCa) quantile transformation is
  $$\alpha_j = \Phi\!\left(\hat z_0 + \frac{\hat z_0 + z_{\alpha_j^0}}{1 - \hat a(\hat z_0 + z_{\alpha_j^0})}\right).$$
  For $n = 60$ observations with one heavy outlier, the jackknife acceleration approaches the algebraic bound $\hat a \to \frac{n - 2}{6\sqrt{n(n-1)}} < \frac{1}{6}$ while $\hat z_0$ becomes large and positive. Even when $\hat z_0$ is finite ($0 < p_0 < 1$), the denominator $1 - \hat a(\hat z_0 + z_{0.975})$ can cross zero and turn negative—causing the BCa map to jump discontinuously across the pole and silently invert or collapse confidence intervals in implementations that omit the denominator sign guard or clamp $p_0 \in \{0, 1\}$ to $0.5/B$.
- **StatOxide contract:**
  - All bootstrap draws come from bit-frozen, zero-external-dep pure-Rust RFC-8439 ChaCha8 `SoRng` (`replicate_stream` 1-vs-4 thread bit-exactness, pinned SHA-256 4 KiB vector).
  - `so_infer::bca_ci_endpoints` (shared with `so_stats::resampling`) computes exact mid-rank $p_0$, explicitly returns `Err(SoError::NumericalInstability)` whenever $p_0 \le 0$ or $p_0 \ge 1$ (zero silent clamping), and explicitly returns `Err(SoError::NumericalInstability)` whenever $1 - \hat a(\hat z_0 + z) \le 0$.
- **CI targets:** [`crates/so-core/src/rng.rs`](../../crates/so-core/src/rng.rs), [`crates/so-stats/src/resampling.rs`](../../crates/so-stats/src/resampling.rs) (`bca_rejects_n60_pole_crossing_with_finite_z0`, `bca_rejects_outside_hull_estimate_and_zero_jackknife_variance`), [`crates/statoxide/tests/phase4a_paired_bootstrap.rs`](../../crates/statoxide/tests/phase4a_paired_bootstrap.rs).

---

## V6 — $O(m)$-Scratch Paired `ResamplingPlan` &amp; Large-Offset `jackknife_deltas`

- **Crates:** `so-infer`, `so-stats`, `so-reg`, `so-tsa`
- **Mathematical hazards:**
  1. Materializing a $B \times m$ `usize` index matrix at $m = 10{,}000, B = 2{,}000$ consumes `156.4 MiB` of RAM before computing a single statistic.
  2. Storing raw leave-one-out jackknife values $\hat\theta_{(-u)} = \hat\theta + \delta_u$ for data with a large constant location offset (`1e13 + Exp(1)`) swallows $O(m^{-1})$ jackknife perturbations below `0.5 * ULP(1e13) ≈ 9.77e-4`, collapsing $\hat a$ to `0` or `NaN`.
  3. Resampling unbalanced clusters by truncating/padding to fixed sample size $m$ violates location-shift equivariance ($\mathrm{SE}(y + c) \ne \mathrm{SE}(y)$).
- **StatOxide contract:**
  - Nominal `Arc::ptr_eq` `ResamplingPlan` replays counter-keyed `SoRng::replicate_stream` worlds with $O(m)$ per-thread scratch (`624 KiB` measured $\Delta\mathrm{VmHWM}$ at $m = 10{,}000, B = 2{,}000$ — **250.7× lower peak RAM** than materialized schedules).
  - Producers store centered `jackknife_deltas` $\delta_u = \hat\theta_{(-u)} - \hat\theta$ computed via compensated two-part sums (`1e13` and near-`f64::MAX` `2^{1022}` safe).
  - Unbalanced `OneWayCluster` OLS uses variable-$M^{*(b)}$ frequency-multiplicity WLS QR (`SE(y + 100) == SE(y)`).
  - Duplicate plans with identical `seed = 42` are rejected on pairing (`SoError::InvalidInput`) because identity is nominal, not coincidental.
- **CI target:** [`crates/statoxide/tests/phase4a_paired_bootstrap.rs`](../../crates/statoxide/tests/phase4a_paired_bootstrap.rs) (`f1`–`f8`).

---

## V7 — Asymmetric Cross-Equation HAC, Subgroup Zero-Padding &amp; `QuadraticSpectral` PSD/Taylor

- **Crates:** `so-infer`, `so-reg`
- **Mathematical hazards:**
  1. Compacting a `where` subgroup before applying a HAC kernel closes calendar gaps and fabricates false lag-1 adjacency (corrupting SEs by `> 10%`).
  2. Truncating the `QuadraticSpectral` kernel at lag $\ell = L$ violates Bochner positive-semidefiniteness (allowing negative variance estimates).
  3. Evaluating the `QuadraticSpectral` kernel $w(z) = \frac{3}{z^2}\left(\frac{\sin z}{z} - \cos z\right)$ directly near $z = 0$ suffers catastrophic cancellation (`w > 1` at `bw = 1e6`, `w = 0` at `bw = 1e10`).
- **StatOxide contract:**
  - `InferenceVcov::Hac` evaluates bilinear scalarized influence scores over full calendar grids with exact `0.0` zero-padding on excluded subgroup dates, matching $2 \times 2$ asymmetric stacked HAC to `< 1e-14` with 0-ULP row-permutation invariance.
  - Both `so-infer` and `so-reg` share `so_infer::hac_kernel_weight`, summing `QuadraticSpectral` over all `1..=T-1` lags and switching to a 4-term Horner Taylor series for $z \le 0.05$ (`< 0.15 ULP` error) with subnormal/overflow bandwidth guards and power-of-two scale-invariant `andrews_ar1_bandwidth`.
- **CI target:** [`crates/statoxide/tests/phase4b_hac_posterior_evidence.rs`](../../crates/statoxide/tests/phase4b_hac_posterior_evidence.rs) (`h1`–`h5`).

---

## V8 — Joint Posterior Pairing, Stuck-Chain FFT ESS &amp; Cauchy Ratio Guard

- **Crates:** `so-infer`, `so-bayes`
- **Mathematical hazards:**
  1. Pairing posterior draws from two independent MCMC runs (even with identical `seed = 42`) scrambles joint posterior dependence.
  2. For a constant stuck chain of non-power-of-two length $D$, computing FFT autocovariance can leave a 1-ULP rounding residual `(n * v) / n != v` that inflates Bulk ESS from `1.0` to `~8.51`.
  3. Taking the ratio $a / b$ of two posterior parameters whose denominator straddles zero induces Cauchy-like heavy tails with undefined mean and variance.
- **StatOxide contract:**
  - `PosteriorDrawPlan` enforces nominal `Arc::ptr_eq` run identity across `PosteriorEstimate` arithmetic.
  - Constant half-chains short-circuit explicitly in `so-infer`'s shared diagnostic engine (`ess_bulk == 1.0`, `mcse_mean == sd`), with power-of-two equilibration across $[10^{-200}, 10^{200}]$.
  - Exact-zero denominator draws return `Err(SoError::InvalidInput)` naming `(chain, draw)`; zero-straddling denominators return `PosteriorStatus::UnstableDenominator`, withholding mean/SD/MCSE/intervals while keeping `draws()` and `median()` accessible.
- **CI target:** [`crates/statoxide/tests/phase4b_hac_posterior_evidence.rs`](../../crates/statoxide/tests/phase4b_hac_posterior_evidence.rs) (`p1_*`).

---

## V9 — Structured `EvidenceReport` Epistemic Split &amp; Zero-Leak Audit

- **Crates:** `so-infer`, `statoxide`
- **Mathematical / audit hazard:** Mixing runtime-verified numerical properties (full rank, centering residual, non-zero denominator, convergence) with untestable statistical assumptions (i.i.d. sampling, no unmeasured confounding, correct model specification) misleads downstream automation, while dumping raw unit IDs, timestamps, or individual contributions into diagnostic JSON risks privacy and payload blow-up.
- **StatOxide contract:** `EvidenceReport` (`EVIDENCE_SCHEMA_VERSION = 1`) serializes via `serde_json` across all three paradigms (`FirstOrderAsymptotic`, `ResamplingBootstrap`, `BayesianPosterior`) with strictly disjoint `verified_checks` and `unverified_assumptions` arrays, finite JSON floats only, and zero raw unit IDs, timestamps, contributions, replicates, or posterior draws.
- **CI targets:** [`crates/statoxide/tests/phase4b_hac_posterior_evidence.rs`](../../crates/statoxide/tests/phase4b_hac_posterior_evidence.rs) (`e1_*`), [`crates/statoxide/tests/phase5_external_plugin.rs`](../../crates/statoxide/tests/phase5_external_plugin.rs).

---

## V10 — `so-r2` Automatic AD Lowering, `--infer-adapter` &amp; Kernel-Only Plugin Decoupling

- **Crates:** `so-r2`, `so-infer`, `statoxide`
- **Mathematical / systems hazard:** Hand-porting R scripts introduces 1-based indexing errors, distribution parameterization mismatches, and noisy finite-difference gradients for `optim(..., gr = NULL)`. Meanwhile, emitting "black-box" influence functions by finite-differencing arbitrary estimators fabricates invalid scaling and covariance assumptions.
- **StatOxide contract:**
  - `so-r2` automatically audits and lowers unannotated R `optim(..., gr = NULL)` objectives onto exact `so-autodiff` `ReverseGraph` or `ForwardDual` gradients, verified across 10 mature-R 3-way triangulations (`< 1e-6` to `< 1e-12`).
  - Opt-in `--infer-adapter` (`CodegenConfig::emit_infer_adapter`) emits Path A first-order `Estimate` adapters **only** when the R estimator returns explicit observation-level `contributions`, emits Path B paired `ResamplingPlan` bootstrap adapters (with centered LOO/LOCO `jackknife_deltas`) for row-indexable estimators, and fails loudly with `SoR2Diagnostic` if neither applies.
  - The two-crate external plugin harness (`phase5_external_plugin.rs`) proves via `rustc --crate-type rlib` linked strictly to `{so_core, so_linalg, so_special, so_infer}` that external crates plug into `so-stats` and `so-reg` with zero edits to any domain crate.
- **CI targets:** [`crates/so-r2/tests/ecosystem_triangulation.rs`](../../crates/so-r2/tests/ecosystem_triangulation.rs), [`crates/so-r2/tests/dogfood_e2e.rs`](../../crates/so-r2/tests/dogfood_e2e.rs), [`crates/statoxide/tests/phase5_external_plugin.rs`](../../crates/statoxide/tests/phase5_external_plugin.rs).

---

[Back to Verification Corpus](README.md) &bull; [Composable Inference &amp; Resampling](composable-inference-and-resampling.md) &bull; [Reproducibility Manifest](reproducibility-manifest.md)
