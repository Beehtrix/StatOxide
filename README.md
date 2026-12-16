<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/statoxide-dark.svg">
    <img src="assets/brand/statoxide.svg" width="420" alt="StatOxide">
  </picture>
</h1>

<p align="center">
  <strong>So we know more. So we know sooner.</strong><br>
  First-principles statistical computing in pure Rust, with zero-copy Python &amp; R surfaces and an R-to-Rust compiler.
</p>

<p align="center">
  <em>MIT OR Apache-2.0 &bull; <code>0.4.0</code> Shipped Core + <code>0.5.0</code>-Candidate Workspace &bull; 20 Crates (137 External Deps, Zero <code>rand</code>) &bull; 15 Python &amp; R Submodules &bull; 439 Rust Tests &bull; 46 Python Surface Tests &bull; 607 Live Oracles (0 xfail) &bull; 1,218 R Tests</em>
</p>

<p align="center">
  <a href="https://statoxide.ethannov56.dev">Documentation Site</a> &bull;
  <a href="docs/verification/README.md">Verification Corpus (V1–V10)</a> &bull;
  <a href="crates/so-autodiff/README.md">Standalone <code>so-autodiff</code></a> &bull;
  <a href="crates/so-r2/README.md"><code>so-r2</code> Compiler</a> &bull;
  <a href="https://github.com/EthanNOV56/r-statoxide">Companion R Package</a>
</p>

---

> [!NOTE]
> **Release Status — Shipped `0.4.0` Artifacts vs. Verified `0.5.0`-Candidate Workspace:**
> - **Shipped (`0.4.0`):** **17 core crates** on crates.io (7 `kernel` + 9 `domain` + the pure-Rust **`statoxide`** umbrella crate with **753** curated `prelude` symbols), the **`statoxide`** `abi3-py311` Python package on PyPI (5 cross-platform wheels + sdist; **535** unique symbols across **14** submodules + `statoxide.bayes_dsl.Model`), and the companion R package [`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide) (`14/14` shipped domains via [`https://ethannov56.r-universe.dev`](https://ethannov56.r-universe.dev)).
> - **Implemented &amp; Verified (`0.5.0`-Candidate Workspace, Pending Release Publication):**
>   - **`so-infer` (8th `kernel` crate, 20th workspace member; [ADR-003](docs/developer/decisions/ADR-003-composable-inference.md)):** Complete 3-paradigm composable inference kernel across Rust (`statoxide::infer`, **807** total `prelude` symbols) and Python (`statoxide.infer`, **552** unique symbols across **15** submodules) — single- and multi-stage `UpstreamPullback` propagation (`OlsStage`, `LogitStage`, plus compiler-verified kernel-only external plugins), streaming multi-contrast `infer_contrasts` / `infer_coefs`, composable `HC0`/`CR0`/`HAC`/`DriscollKraay`, $O(m)$-scratch paired `ResamplingPlan` BCa bootstrap, nominal `PosteriorDrawPlan`/`PosteriorEstimate` pairing, and `serde`-serializable `EvidenceReport` (`schema_version = 1`).
>   - **Pure-Rust Bit-Frozen `SoRng` &amp; Dependency Hygiene:** Replaced external `rand`/`rand_chacha` across the workspace with a self-owned `#![forbid(unsafe_code)]` RFC-8439 ChaCha8 generator (`137` total external Cargo dependencies; **0** `rand` / `rand_chacha` / `rand_core` / `ppv-lite86` crates).
>   - **Hardened Econometrics &amp; Panel Kernels:** Shared-precondition `PreparedFeOls` (`5.1×–6.0×` multi-outcome HDFE reuse), hybrid `DirectLeanQr` / Anchored `TwoStackQr` `RollingOls` (`6.4×–112.3×` speedup, `< 1e-12` post-`1e300` spike recovery), and strictly $\mathcal{F}_t$-causal Givens-QR `RecursiveLs` (`0-ULP` prefix invariance).
>   - **`so-r2` Compiler (`crates/so-r2/`, `cargo install so-r2`):** `#![forbid(unsafe_code)]`, zero-C-dependency pure-Rust R-to-Rust compiler with automatic `so-autodiff` gradient synthesis (`ReverseGraph` + `ForwardDual`) and opt-in `--infer-adapter` / `--infer-obs-param` bridge to `so-infer`, passing **26/26** tests including a **10-estimator mature-R 3-way triangulation suite** and live-R Poisson QMLE + `sandwich` dogfood verification.
>   - **Companion R Surface (`r-statoxide`):** Passing **1,218** `testthat` tests across **15/15** locked domains (14 shipped in `0.4.0` + unreleased `so$infer` Phases 1–2) and clean `R CMD check` (`0/0/0`).

---

## Why StatOxide?

Statistical computing is often split across slow scripting loops, fragile C/Fortran BLAS bindings, and incompatible ecosystems across SciPy, statsmodels, linearmodels, arch, lifelines, DoWhy/DoubleML/EconML, PyMC, and R.

**StatOxide** consolidates classical statistics, econometrics, time series, survival analysis, multivariate modeling, causal inference, pure-Rust ML learners, Bayesian probabilistic programming, and composable multi-paradigm inference onto one pure-Rust numerical stack:

1. **Rust First-Class + Ultra-Thin Zero-Copy Python &amp; R Surfaces + `so-r2` Compiler**
   - **`statoxide`** is a pure-Rust umbrella crate with granular Cargo feature flags (`full`, `kernel`, `domain`, or individual crate flags) — usable directly from Rust without FFI.
   - **`so-py`** (`crates/so-py/` + `py-statoxide/`) is a thin `abi3-py311` Python facade containing **zero statistical algorithms**: borrowed NumPy buffers, **Arrow PyCapsule** (`__arrow_c_array__` / `__arrow_c_stream__`) ingestion for **Polars, PyArrow, and Pandas**, GIL release (`py.detach`), and optional Python `NuisanceLearner` callbacks for scikit-learn estimators.
   - **[`r-statoxide`](https://github.com/EthanNOV56/r-statoxide)** is the companion native R package (`savvy` + `{nanoarrow}`) providing zero-copy column-major R matrix borrowing (`faer::MatRef`), explicit R `NA` sentinel checks, `so-formula` single truth, S3/`{broom}` generics, and the locked `so$<module>$<fn>()` namespace.
   - **`so-r2`** (`crates/so-r2/`) translates unmodified R estimators via sandboxed `Rscript`, synthesizes exact `so-autodiff` analytical gradients for `optim(..., gr = NULL)`, optionally emits `so-infer` `Estimate` / `ResamplingPlan` adapters (`--infer-adapter`), and generates panic-free Rust modules with offline R-oracle parity tests.
2. **Composable Three-Paradigm Inference (`so-infer`)**
   - Unifies **first-order influence-function propagation** (`HC0`, `CR0`, `HAC`, `DriscollKraay`, single- and multi-stage `UpstreamPullback`), **$O(m)$-scratch paired nonparametric bootstrap** (`ResamplingPlan`, exact centered `jackknife_deltas`, pole-guarded BCa), and **joint Bayesian posterior pairing** (`PosteriorDrawPlan`, `PosteriorEstimate`) behind one structured `EvidenceReport` (`schema_version = 1`) separating `verified_checks` from `unverified_assumptions`.
   - External third-party Rust crates can implement `UpstreamPullback`, `ResamplingPlan`, and `PosteriorEstimate` depending only on kernel crates (`{so_core, so_linalg, so_special, so_infer}`) with **zero edits** to any domain crate.
3. **Single-Engine Pure-Rust Numerical Stack (`#![forbid(unsafe_code)]` across 19 of 20 crates)**
   - **Linear Algebra (`so-linalg`):** Single dense &amp; sparse engine on [`faer`](https://github.com/sarah-quinones/faer-rs) — zero `ndarray`&harr;`faer` copies and zero system BLAS/LAPACK linking failures.
   - **Special Functions (`so-special`) &amp; Bit-Frozen RNG (`so-core`):** Audited pure-Rust `libm`-isolated special functions (zero `statrs`) and self-owned RFC-8439 ChaCha8 `SoRng` (zero `rand` ecosystem crates).
   - **Standalone Pure-Rust AD (`so-autodiff`) &amp; Optimizers (`so-optim`):** Hand-derived analytic solvers (L-BFGS-B, Trust-Region Newton-CG, QR-IRLS, Strong-Rules ElasticNet CD, Mehrotra IPM LP/QP) paired with standalone [`so-autodiff`](crates/so-autodiff/README.md) (`Dual`, `HyperDual`, zero-alloc static reverse `CompiledGraph`, reverse Cholesky pullback, exact Forward-over-Reverse HVP).
   - **Pure-Rust Nuisance Learners (`so-learners`):** Honest Random Forests, Generalized Random Forests (Causal / Quantile / IV), and 256-bin Histogram GBDT with zero C/C++ ML FFI.
4. **Reproducible Verification Corpus &amp; Live Ecosystem Oracles**
   - **439 Rust tests**, **46 Python surface/Arrow/stub tests**, **607 live Python/R ecosystem oracles** (`0` failed, `0` xfailed, `0` skipped), and **1,218 R `testthat` tests**, documented in the **[Public Verification Corpus (V1–V10)](docs/verification/README.md)**.

---

## Architecture Overview

StatOxide enforces an acyclic **3-tier** hierarchy across **20 workspace crates** via [`tools/policy.toml`](tools/policy.toml) + [`tools/check_policy.py`](tools/check_policy.py) (`#![forbid(unsafe_code)]` on 19 of 20 crates; 1 audited PyO3 Arrow C-ABI file in `so-py`), paired with companion **[`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide)**:

```text
Kernel (kernel)  ──▶  Modeling Domains (domain)  ──▶  Surfaces (surface)
   8 crates                   9 crates                  3 workspace crates (statoxide, so-py, so-r2)
                                                      + companion R repo (EthanNOV56/r-statoxide)
```

See [Architecture Overview](docs/developer/architecture/overview.md), [ADR-001](docs/developer/decisions/ADR-001-first-principles-statistical-workspace.md), [ADR-002](docs/developer/decisions/ADR-002-r-surface-and-so-r2-compiler.md), and [ADR-003](docs/developer/decisions/ADR-003-composable-inference.md).

---

## Capability Matrix (20 Workspace Crates + Companion R Surface)

### Tier 1 — Kernel (`kernel`, 8 Crates)

| Crate | Scope | Wave / Track | Status |
| :--- | :--- | :---: | :--- |
| `so-core` | Typed `SoError`/`SoResult`, `MissingPolicy`, pure-Rust zero-dependency bit-frozen RFC-8439 ChaCha8 `SoRng` (`replicate_stream`, `next_f64_open01`, Lemire `gen_range_u64`), zero-copy `ColumnView`/`TableView` &amp; `Weights`, unified inference contracts (`ConfInt`, `HypothesisTest`, `VcovKind`, `FitDiagnostics`, `SummaryTable`) | W1 / P4A | **Shipped (`0.4.0`)**; zero-`rand` `SoRng` in **`0.5.0`-candidate** |
| `so-special` | Pure-Rust `libm`-isolated special functions (gamma/beta/polygamma, incomplete gamma/beta &amp; inverses, `erf`/`erfcx`/normal tails/Wichura AS 241/`ndtri_exp`/Owen's $T$, Bessel, Lambert $W$ &amp; Wright $\omega$, $E_1$/$\operatorname{Ei}$/$\zeta$/Hurwitz $\zeta$/Spence, `xlogy`/`xlog1py`/`log1mexp`/`boxcox`, noncentral $\chi^2/t/F$, $_1F_1$/$_2F_1$, Gauss–Kronrod quadrature, Bluestein FFT) | W1 | **Shipped (`0.4.0`)** |
| `so-linalg` | Single authoritative `faer` dense &amp; sparse core (`ColPivQrSolver`, `SvdSolver`, `CholeskySolver`, `SymEigSolver`, `LuSolver`, Kronecker/Khatri–Rao, Lyapunov/Sylvester, Woodbury, CSC sparse CG/Cholesky, banded SPD, scale-invariant weighted HDFE with singleton pruning &amp; CG, Ogita–Rump–Oishi group summation) | W1 / P3 | **Shipped (`0.4.0`)**; HDFE &amp; multi-RHS upgrades in **`0.5.0`-candidate** |
| [`so-autodiff`](crates/so-autodiff/README.md) | Standalone pure-Rust AD: forward `Dual` &amp; second-order `HyperDual`, static compiled reverse `CompiledGraph` with zero-alloc `EvalWorkspace`, fused $N$-obs likelihood nodes, reverse Cholesky pullback, exact $O(\|G\|)$ Forward-over-Reverse HVP, `ComputeBackend` trait | W1 | **Shipped (`0.4.0`)** |
| `so-optim` | Brent/Golden 1D solvers, Strong Wolfe/Armijo line search, Nelder–Mead/Powell, BFGS/L-BFGS/L-BFGS-B, Steihaug–Toint Trust-Region Newton-CG, QR-augmented Levenberg–Marquardt, QR-IRLS, Strong-Rules ElasticNet CD, FISTA, Mehrotra IPM LP/Quantile LP/Convex QP | W1 | **Shipped (`0.4.0`)** |
| `so-dist` | 55 distributions — 33 continuous, 14 discrete &amp; 8 multivariate/matrix (Hansen Skew-$t$, GED, survival, continuous-limit GEV/GPD, CMP, Wishart/InverseWishart, LKJ Cholesky), exact samplers, 9 unconstrained `Bijector` Jacobians &amp; `so-autodiff` log-density lowering | W1 | **Shipped (`0.4.0`)** |
| `so-formula` | Zero-dependency Wilkinson–Rogers + `fixest` HDFE/IV + `lme4` random-effects formula compiler, R-matching contrasts (`Treatment`/`Sum`/`Helmert`/`Poly`), clamped B-splines &amp; QR-projected natural cubic splines, zero-leakage stateful `FormulaEncoding` | W1 | **Shipped (`0.4.0`)** |
| `so-infer` | Composable 3-paradigm inference kernel (`Sample`, `Rows`, `Rows::validate_regular_time_axis`, `Estimate`, `UpstreamPullback`, `GeneratedColumn`, `HC0`/`CR0`/`HAC`/`DriscollKraay`, $O(m)$-scratch paired `ResamplingPlan`/`BootstrapEstimate`, nominal `PosteriorDrawPlan`/`PosteriorEstimate`, single-source MCMC diagnostics, `EvidenceReport` `schema_version = 1`) | ADR-003 (P1–P5) | **Verified (`0.5.0`-candidate, pending release)** |

### Tier 2 — Modeling Domains (`domain`, 9 Crates)

| Crate | Scope | Mature Ecosystem Equivalents | Wave / Track | Status |
| :--- | :--- | :--- | :---: | :--- |
| `so-stats` | Descriptive/robust stats (`R1`–`R9` quantiles, $S_n$/$Q_n$, Huber), Box–Cox &amp; Yeo–Johnson, entropy, correlation (Pearson/Spearman/Kendall/Somers' $D$/Chatterjee $\xi$/dCor/HSIC), parametric/normality/GoF/ANOVA &amp; Tukey/Games–Howell/Dunnett, nonparametric/contingency/proportion/TOST tests, Cohen &amp; Fleiss $\kappa$, meta-analysis (DL/PM/REML), 9 multiple-testing + Romano–Wolf, FFT-KDE (Sheather–Jones), pole-guarded BCa bootstrap &amp; `ResamplingPlan` producers, A/B experimentation (CUPED/Lin CUPAC/ratio/mSPRT/Lan–DeMets), Conformal Prediction | `SciPy.stats`, `statsmodels`, R `stats`/`boot`, NIST StRD | W2 / P2–P4 | **Shipped (`0.4.0`)**; `so-infer` &amp; BCa guards in **`0.5.0`-candidate** |
| `so-reg` | Equilibrated `ColPivQR` OLS/WLS/GLS/GLSAR/RLS, Hybrid `DirectLeanQr`/`TwoStackQr` `RollingOls`, strictly causal Givens-QR `RecursiveLs`, unified HC0–HC4/HAC (full-lag Bochner PSD `QuadraticSpectral`)/CGM multi-way cluster/CR2/Wild Cluster Bootstrap, `OlsStage`/`LogitStage` multi-stage pullbacks &amp; tiled `infer_contrasts`, paired `OlsModel::bootstrap_*_with_plan`, GLM (9 families, AME/MEM), GEE, Beta Regression, Discrete/Count/Tobit/Heckman, RLM/MM, IPM QuantReg, `lme4` MixedLM &amp; GLMM, Ridge/ElasticNet/Debiased Lasso, LOWESS/KernelReg/Reinsch Splines/P-Spline GAM | `statsmodels`, `sandwich`, `lme4`, `glmnet`, R `MASS`/`mgcv`, NIST StRD | W2 / P2–P4 | **Shipped (`0.4.0`)**; stages, rolling/RLS &amp; HAC upgrades in **`0.5.0`-candidate** |
| `so-panel` | Multi-way weighted HDFE Panel OLS/WLS (`FeOlsModel`, shared-precondition `PreparedFeOls`, `fit_multi`, `fixest` formulas &amp; nested-FE cluster DOF), RE/FD/Between/Pooled, Hausman &amp; Pesaran CD, Dynamic Panel GMM (AB/BB + Windmeijer SEs), IV (2SLS/LIML/Fuller/GMM/CUE/JIVE/UJIVE + CD/KP $rk$/AR CI/$C$-stats), SUR/3SLS, Fama–MacBeth, Staggered DiD (CS/SA/BJS + HonestDiD), SCM/SDID/ASCM, Sharp/Fuzzy CCT RDD &amp; CJM density test | `linearmodels`, `fixest`, R `did`/`rdrobust`/`plm` | W3 / P3B | **Shipped (`0.4.0`)**; `PreparedFeOls` in **`0.5.0`-candidate** |
| `so-tsa` | FFT ACF/CCF, PACF, Yule–Walker/Burg, BDS, ADF/KPSS/PP/DF-GLS/ZA/VR/EG/PO &amp; DOLS/FMOLS/CCR + Andrews HAC, STL/MSTL, $O(n)$ HP/BK/CF/Hamilton &amp; Welch PSD, Durbin–Koopman Kalman filter/smoother/simulation smoother (`NaN`-native), UC/DFM, ARIMA/SARIMAX/Auto-ARIMA/ETS/Theta, VAR/SVAR/Johansen VECM/Local Projections, Markov Switching, GARCH family (QML SEs)/DCC-GARCH/RV/BV/BNS/RK, Block/Stationary Bootstraps + `bootstrap_ts_with_plan`, Hansen SPA &amp; MCS | `statsmodels.tsa`, `arch`, `scipy.signal`, R `forecast`/`vars`/`rugarch` | W3 / P4A | **Shipped (`0.4.0`)**; `TimeBlock` pairing in **`0.5.0`-candidate** |
| `so-learners` | 100% pure-Rust zero-FFI `Predictor`/`ProbPredictor`/`RegressorFactory`/`ClassifierFactory` traits &amp; `LearnerSpec`; weighted SVD Ridge, ElasticNet CV, Penalized Logit, Spline GAM; CART; Breiman &amp; Honest RF with sparse kernel weights; GRF (`GrfRegressionForest`, `GrfQuantileForest`, `GrfCausalForest`, `GrfIvForest` + BLB SEs); 256-bin Histogram GBDT (monotone constraints, early stopping) | `LightGBM`, R `grf`, `scikit-learn`, `glmnet` | W4 | **Shipped (`0.4.0`)** |
| `so-causal` | `CausalGraph` ADMG, DOT parser, Bayes-Ball $m$-separation, complete Shpitser–Pearl `ID` + Hedge certificates, 5 Rayon-parallel refuters, E-Value, Cinelli–Hazlett &amp; DML sensitivity bounds; Matching/IPW/AIPW/TMLE &amp; Crump overlap; DoubleML (PLR/PLIV/IRM/IIVM/DiD/DiD-CS/SSM/APO + Multiplier Bootstrap); EconML CATE (`LinearDml`, `SparseLinearDml`, `NonParamDml`, `CausalForestDml`, `DrLearner`, `RLearner`, S/T/X-Learners); BLP/GATES/Qini/AUTOC &amp; exact depth-2 `PolicyTree` | `DoWhy`, `DoubleML`, `EconML`, R `grf`/`sensemakr`/`policytree` | W4 | **Shipped (`0.4.0`)** |
| `so-survival` | Log-space Kaplan–Meier (Greenwood SE, log-log CI, Brookmeyer–Crowley median CI, exact RMST variance), Nelson–Aalen, Fleming–Harrington, stratified $K$-sample weighted Log-Rank ($G^{\rho,\gamma}$) &amp; Trend test; Cox PH (Breslow, Efron, Exact DP ties, strata, penalized, Lin–Wei cluster SEs, `cox_zph_test`) &amp; Andersen–Gill `CoxTimeVarying`; right/left/interval-censored AFT (6 families) &amp; Royston–Parmar splines; Aalen–Johansen CIF &amp; Fine–Gray competing risks; $O(n\log n)$ Fenwick Harrell C-index, Uno C-index, IPCW Brier/IBS &amp; time-dependent AUC | `lifelines`, R `survival`/`flexsurv`/`cmprsk` | W5 | **Shipped (`0.4.0`)** |
| `so-multivar` | Exact SVD PCA, Randomized PCA, PPCA, Sparse PCA, FastICA, NIPALS PLS1/PLS2, ML/MinRes EFA (rotations), regularized CCA; `lavaan`-syntax SEM with RAM analytic gradients/Jacobians (ML/GLS/ULS/DWLS), Satorra–Bentler robust SEs &amp; Modification Indices; Hotelling $T^2$, MANOVA, Box's $M$, Mardia &amp; Henze–Zirkler, LDA/QDA, parallel GMM-EM, Ledoit–Wolf/OAS &amp; Graphical Lasso; Elliptical/Archimedean/Vine Copulas; EVT (GEV/GPD/return levels/MRL/Hill/Pickands) | `lavaan`, `scikit-learn`, `scipy`, R `MASS`/`VineCopula` | W5 | **Shipped (`0.4.0`)** |
| `so-bayes` | Pure-Rust PPL `ModelBuilder` &rarr; 3-tape `CompiledBayesModel` with automatic `Bijector` Jacobians &amp; fused likelihood nodes; non-recursive Rayon-parallel dynamic multinomial NUTS, HMC, Slice, adaptive MH &amp; adaptive-tempering SMC ($\ln Z$); ADVI, Pathfinder, HVP-exact Laplace; `InferenceData::posterior_estimate` (`PosteriorDrawPlan`) &amp; shared ArviZ-grade diagnostics (rank-$\hat R$, Bulk/Tail ESS, MCSE, HDI/ETI, BFMI, PSIS-LOO, WAIC, Stacking, Bayes Factors, PPC) | `PyMC`, `ArviZ`, Stan | W5 / P4B | **Shipped (`0.4.0`)**; `PosteriorEstimate` pairing in **`0.5.0`-candidate** |

### Tier 3 — Surfaces (`surface`, 3 Workspace Crates + Companion R Repository)

| Crate / Surface | Scope | Wave / Track | Status |
| :--- | :--- | :---: | :--- |
| [`statoxide`](crates/statoxide/README.md) | Pure-Rust umbrella crate with granular Cargo features (`full`, `kernel`, `domain`, and per-crate flags) exposing all 17 kernel &amp; domain crates (**807** curated `prelude` symbols in `0.5.0`-candidate; 16 crates / 753 symbols in shipped `0.4.0`) | W1–W5 / P1–P5 | **Shipped (`0.4.0`, crates.io)**; `infer` &amp; Phase 2–5 in **`0.5.0`-candidate** |
| [`so-py`](py-statoxide/README.md) (`crates/so-py/`, `py-statoxide/`) | Independent thin PyO3 `abi3-py311` facade exposing **15** native submodules (**552** unique symbols in `0.5.0`-candidate; 14 submodules / 535 symbols in shipped `0.4.0`) + `statoxide.bayes_dsl.Model`, borrowed NumPy &amp; Arrow PyCapsule interop, Python `NuisanceLearner` callback bridge, and AST-verified `.pyi` stubs (`py.typed`) | W1–W5 / P1–P4C | **Shipped (`0.4.0`, PyPI)**; `infer` (Phases 1–4C) in **`0.5.0`-candidate** |
| [`so-r2`](crates/so-r2/README.md) (`crates/so-r2/`) | Independent `#![forbid(unsafe_code)]`, zero-C-dep (`no_build_rs`) pure-Rust R-to-Rust compiler (`cargo install so-r2`): sandboxed `Rscript` tracing, Typed Statistical IR, automatic `so-autodiff` gradient synthesis (`ReverseGraph` + `ForwardDual`), opt-in `--infer-adapter` / `--infer-obs-param` bridge, panic-free Rust codegen &amp; R-oracle parity tests (**26/26** tests) | ADR-002 / P5A | **Verified (`0.5.0`-candidate, ready for crates.io)** |
| [`r-statoxide`](https://github.com/EthanNOV56/r-statoxide) | Companion native R package (`savvy` + `{nanoarrow}`, zero-copy column-major matrices &amp; explicit `NA` validation, `so-formula` single truth, S3/`{broom}` generics + locked **15/15**-domain `so$` namespace; **1,218** `testthat` tests, `R CMD check` `0/0/0`) | ADR-002 / ADR-003 | **Shipped `0.4.0` (`14/14`) on R-universe**; `so$infer` in dev tree |

---

## Public Verification Corpus (`docs/verification/`) &amp; Benchmark Highlights

StatOxide maintains an executable, reproducible **[Public Verification Corpus](docs/verification/README.md)** covering cross-ecosystem parity (**439** Rust tests, **46** Python surface tests, **607** live Python/R ecosystem oracles with `0` xfail, **1,218** R `testthat` tests) and ten canonical adversarial numerical boundary proofs (**V1–V10**):

- **[Cross-Ecosystem Parity](docs/verification/cross-ecosystem-parity.md):** NIST StRD, SciPy, statsmodels, linearmodels, arch, scikit-learn, LightGBM, DoWhy, DoubleML, EconML, lifelines, PyMC, ArviZ, live R (`stats`, `MASS`, `sandwich`, `lmtest`, `survival`), and 10-estimator `so-r2` 3-way triangulation.
- **[Composable Inference &amp; Resampling](docs/verification/composable-inference-and-resampling.md):** Multi-stage `OlsStage`/`LogitStage`/external `PoissonStage` pullbacks (`< 1e-12` vs. stacked LU, `< 1e-9` vs. weighted FD refits), MC CR0 coverage, 0-ULP paired `ResamplingPlan` BCa (`624 KiB` $\Delta\mathrm{VmHWM}$ vs. `156.4 MiB` materialized = **250.7× lower peak RAM**), asymmetric 2-stage HAC, `DriscollKraay`, joint `PosteriorEstimate`, and `EvidenceReport` (`schema_version = 1`).
- **[Adversarial Numerical Boundaries (V1–V10)](docs/verification/adversarial-numerical-boundaries.md):** Frozen-Stage-1 SE collapse (`2×–5.5×`), squared-meat underflow/overflow, HDFE Gram inflation, `1e300`-spike rolling QR &amp; $\mathcal{F}_t$-causal RLS, $n=60$ BCa pole crossing, `1e13`-offset `jackknife_deltas`, subgroup HAC zero-padding &amp; `QuadraticSpectral` Bochner PSD/Taylor, stuck-chain FFT ESS &amp; Cauchy ratio guards, `EvidenceReport` epistemic split, and kernel-only external plugin decoupling.
- **[Reproducibility Manifest](docs/verification/reproducibility-manifest.md):** Exact `just` / `cargo test` / `pytest` / `Rscript` reproduction commands and verified `--release` benchmark tables.

Headline verified `--release` speedups measured under a fair 4-thread budget (`RAYON_NUM_THREADS=4`, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`; reproducible via `py-statoxide/benches/bench_wave*.py` and Phase 3–5 Rust harnesses):

| Domain | Benchmark Workload | Live Reference / Baseline | Verified Result |
| :--- | :--- | :--- | ---: |
| `so-reg` | Rolling OLS ($T=100\text{k}, p=8, W=250\dots 5000$) | Direct per-window QR refit | **6.4×–112.3×** speedup |
| `so-infer` | Paired Cross-Domain Bootstrap ($m=10\text{k}, B=2\text{k}$) | Materialized $B \times m$ schedule (`156.4 MiB`) | **250.7×** lower peak RAM (`624 KiB`) |
| `so-stats` | 1D FFT-Binned KDE ($N=100\text{k}, M=512$) | `scipy.stats.gaussian_kde` | **94×** speedup |
| `so-bayes` | Non-Centered Eight Schools NUTS (4 chains × 1k+1k) | `pymc.sample` (PyTensor C) | **65×** wall / **35×** sampling |
| `so-survival` | Exact Tied Harrell C-Index ($N=50\text{k}$, Fenwick Tree) | `lifelines.concordance_index` | **51×** speedup |
| `so-reg` | Profiled REML Linear Mixed Model ($N=10\text{k}$, 200 groups) | `statsmodels.MixedLM` | **23×** speedup |
| `so-reg` | Quantile Regression Interior-Point LP | `statsmodels.QuantReg` | **21×** speedup |
| `so-survival` | Cox PH Efron Partial Likelihood ($N=20\text{k}, p=10$) | `lifelines.CoxPHFitter` | **21×** speedup |
| `so-bayes` | Bayesian Linear Regression NUTS ($N=500, p=5$, 4 chains) | `pymc.sample` (PyTensor C) | **20×** wall |
| `so-causal` | `CausalForestDML` with GBDT Nuisance ($N=2\text{k}, p=10, 100\text{t}$) | `econml.CausalForestDML` (LGBM) | **7.0×** speedup |
| `so-panel` | Multi-Outcome 2-Way HDFE Panel OLS (`PreparedFeOls`) | Re-demeaning $X$ per outcome | **5.1×–6.0×** speedup |
| `so-learners` | Honest Random Forest Regressor ($N=5\text{k}, p=15, 100\text{t}$) | `sklearn.RandomForestRegressor` | **5.7×** speedup |
| `so-tsa` | Cleveland STL Decomposition ($T=10\text{k}$, period=12) | `statsmodels.STL` | **5.5×** speedup |
| `so-tsa` | ARMA(2,1) Exact State-Space Kalman MLE ($T=2\text{k}$) | `statsmodels.SARIMAX` | **3.4×** speedup |

---

## Multi-Surface Quickstarts (Rust, Python, R &amp; `so-r2`)

### 1. Pure-Rust Quickstart (`statoxide`)

Install from crates.io (`cargo add statoxide`), or pick granular Cargo features (`statoxide = { version = "0.4.0", default-features = false, features = ["reg", "causal", "bayes"] }`):

```bash
cargo add statoxide
```

```rust
use statoxide::prelude::*;

fn main() -> SoResult<()> {
    let mut rng = SoRng::seed(42);
    let n = 120usize;
    let x1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let d: Vec<f64> = (0..n).map(|i| 0.7 * x1[i] - 0.5 * x2[i] + rng.standard_normal()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.5 + 2.0 * d[i] + 1.2 * x1[i] - 0.8 * x2[i] + 0.4 * rng.standard_normal())
        .collect();

    // 1. Formula OLS on zero-copy TableView
    let table = Table::from_columns([
        ("y", OwnedColumn::F64(y.clone())),
        ("d", OwnedColumn::F64(d.clone())),
        ("x1", OwnedColumn::F64(x1.clone())),
        ("x2", OwnedColumn::F64(x2.clone())),
    ])?;
    let ols = OlsModel::fit_formula("y ~ d + x1 + x2", &table.as_view(), MissingPolicy::Raise)?;
    println!("{}", ols.summary().to_markdown());

    // 2. Causal DAG Identification + DoubleML Partially Linear Regression
    let graph = CausalGraph::from_dot("digraph { X -> D; X -> Y; D -> Y; }")?;
    let _id = graph.identify_causal_effect("D", "Y")?;

    let x_mat = Mat::from_fn(n, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });
    let learner = RidgeLearner { lambda: Some(0.05), ..RidgeLearner::default() };
    let dml = DmlPlr::fit_single(
        &y, &d, x_mat.as_ref(), &learner, &learner, PlrScore::PartiallingOut,
        &DmlConfig { n_folds: 5, seed: 42, ..DmlConfig::default() },
    )?;
    println!("DML ATE = {:.4} (SE = {:.4})", dml.estimate(), dml.se());

    // 3. Pure-Rust Bayesian PPL + Rayon-Parallel NUTS + PSIS-LOO
    let mut mb = ModelBuilder::new();
    let mu = mb.normal("mu", 0.0, 10.0)?;
    mb.observe_normal("y", mu, 1.5, &y)?;
    let model = mb.compile()?;
    let idata = sample_nuts(&model, &NutsConfig { n_chains: 4, n_warmup: 500, n_draws: 500, seed: 7, ..NutsConfig::default() })?;
    let summary = summarize(&idata, 0.94)?;
    let loo = psis_loo(idata.log_likelihood.as_ref().ok_or_else(|| SoError::InvalidInput("missing ll".into()))?)?;
    if let Some(mu_row) = summary.get("mu") {
        println!(
            "Posterior mu = {:.3} (R-hat = {:.3}), elpd_loo = {:.2}",
            mu_row.mean, mu_row.r_hat, loo.elpd_loo
        );
    }
    Ok(())
}
```

### 2. Python Quickstart (`statoxide` + Arrow PyCapsule + `bayes_dsl`)

Install the pre-built `abi3-py311` wheel from PyPI (Python 3.11+, zero mandatory runtime dependencies):

```bash
pip install statoxide
```

```python
import numpy as np
import polars as pl
from sklearn.linear_model import Ridge

import statoxide as so
from statoxide.bayes_dsl import Model

rng = np.random.default_rng(42)
n = 300
x1, x2 = rng.normal(size=n), rng.normal(size=n)
firm, year = np.repeat(np.arange(30), 10), np.tile(np.arange(10), 30)
d = 0.6 * x1 - 0.4 * x2 + rng.normal(size=n)
y = 1.5 + 2.0 * d + 0.5 * firm + 0.2 * year + 1.1 * x1 + rng.normal(scale=0.5, size=n)

# 1. Zero-copy Polars Arrow PyCapsule Formula OLS (HC3) & 2-Way FE Panel OLS
df = pl.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2, "firm": firm, "year": year})
ols = so.reg.fit_ols_formula("y ~ d + x1 + x2", df, vcov_kind="hc3")
fe = so.panel.fit_fe_ols_formula("y ~ d + x1 | firm + year", df, vcov="clustered", clusters="firm")

# 2. DoubleML PLR: 100% pure-Rust HistGBDT OR scikit-learn callback bridge
X = np.column_stack([x1, x2])
dml_rust = so.causal.fit_dml_plr(y, d, X, ml_l="gbdt", ml_m="gbdt", n_folds=5, seed=42)
dml_sk = so.causal.fit_dml_plr(y, d, X, ml_l=Ridge(alpha=1.0), ml_m=Ridge(alpha=1.0), n_folds=5, seed=42)

# 3. Survival Analysis: Cox PH (Efron ties + Lin-Wei robust SEs)
time = rng.exponential(scale=np.exp(-0.5 * x1))
event = (rng.uniform(size=n) < 0.8).astype(float)
cox = so.survival.fit_cox_ph(time, event, X, ties="efron", robust=True)

# 4. Pure-Rust Compiled Bayesian PPL via `with Model() as m:` + NUTS + PSIS-LOO
y_obs = rng.normal(loc=3.0, scale=1.2, size=80)
with Model() as m:
    mu = m.normal("mu", 0.0, 10.0)
    sigma = m.half_normal("sigma", 5.0)
    m.observe_normal("y", mu, sigma, y_obs)
    idata = m.sample_nuts(n_draws=1000, n_warmup=1000, n_chains=4, seed=42)

print(idata.summary())
print(idata.psis_loo())
```

### 3. R Quickstart ([`r-statoxide`](https://github.com/EthanNOV56/r-statoxide) via R-universe)

Install prebuilt binaries from StatOxide's R-universe repository (no local Rust toolchain required; source fallback builds with Cargo when `LIBSTATOXIDE_BUILD=true`):

```r
install.packages(
  "statoxide",
  repos = c("https://ethannov56.r-universe.dev", "https://cloud.r-project.org")
)
```

```r
library(statoxide)

set.seed(42)
n <- 300L
x1 <- rnorm(n); x2 <- rnorm(n)
firm <- rep(seq_len(30L), each = 10L)
year <- rep(seq_len(10L), times = 30L)
d <- 0.6 * x1 - 0.4 * x2 + rnorm(n)
y <- 1.5 + 2.0 * d + 0.5 * firm + 0.2 * year + 1.1 * x1 + rnorm(n, sd = 0.5)
df <- data.frame(y = y, d = d, x1 = x1, x2 = x2, firm = firm, year = year)

# 1. Single-truth so-formula OLS (HC3) & 2-way HDFE panel OLS with base S3 generics
ols <- so_ols(y ~ d + x1 + x2, data = df, vcov = "HC3")
fe  <- so_feols(y ~ d + x1 | firm + year, data = df, vcov = "Cluster", cluster = "firm")
summary(ols); coef(fe); confint(fe)

# 2. Pure-Rust DoubleML PLR + structured `so$` namespace (zero-copy column-major matrix)
X <- cbind(x1, x2)
dml <- so_dml_plr(y, d, X, ml_l = "gbdt", ml_m = "gbdt", n_folds = 5L, seed = 42L)
qr  <- so$linalg$col_piv_qr_ls(cbind(1, X), y)

# 3. Native Rust Bayesian PPL (`so_bayes_model`) + Rayon-parallel NUTS + PSIS-LOO
m <- so_bayes_model()$
  normal("mu", 0, 10)$
  half_normal("sigma", 5)$
  observe_normal("y", "mu", "sigma", rnorm(80L, mean = 3.0, sd = 1.2))
idata <- so_sample_nuts(m, n_chains = 4L, n_warmup = 500L, n_draws = 500L, compute_log_lik = TRUE, seed = 42L)
summary(idata); so_psis_loo(idata)
```

### 4. `so-r2` Quickstart (Pure-Rust R-to-Rust Compiler + `so-autodiff` + `--infer-adapter`)

Install the standalone pure-Rust compiler CLI (zero C dependencies, never links `libR`):

```bash
cargo install so-r2
```

Translate an unmodified R estimator (including `optim(..., gr = NULL)` models) into `#![forbid(unsafe_code)]`, panic-free StatOxide Rust with exact analytical `so-autodiff` gradients (`ReverseGraph` or `ForwardDual`), optional `so-infer` `Estimate` / `ResamplingPlan` adapters, and standalone R-oracle parity tests:

```bash
# 1. Capture runtime types, dimensions & 17-digit golden outputs via sandboxed Rscript
so-r2 trace estimator.R --example example.R -o trace.json

# 2. Compile offline into idiomatic StatOxide Rust + so-infer adapters + golden parity test
so-r2 translate estimator.R --trace trace.json \
  -o estimator.rs --test-out estimator_oracle_test.rs \
  --ad-mode auto --require-ad --infer-adapter

# 3. Contributor absorb workflow or end-to-end hygiene & parity check
so-r2 absorb estimator.R --example example.R --target-crate so-reg --module my_estimator --infer-adapter
so-r2 verify estimator.R --example example.R --require-ad --infer-adapter
```

---

## Build &amp; Verify Workspace

### Prerequisites

- **Rust** stable toolchain (edition 2024)
- **[`just`](https://github.com/casey/just)** (`cargo install just`) — cross-platform task runner (Linux, macOS, Windows)
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (for `so-py` builds, policy verification, static docs site generation, and Python/oracle test suites)
- **R** (`Rscript`, optional — used by `so-r2` live-R triangulation/tracing tests and live R oracle checks)

### Local Build &amp; Verification Gates

```bash
git clone https://github.com/EthanNOV56/StatOxide.git
cd StatOxide

# Sync Python dev environment (maturin, pytest, ruff)
just sync

# Run all static checks (fmt, clippy + ruff, cargo-deny, 3-tier architecture policy, cargo check)
just check
just doc-check
just docs-site

# Run Rust workspace tests, build `--release` `so-py`, and run Python + live oracle tests
just test-rust
just build
just test-py
just oracle
```

All recipes in [justfile](justfile) default to `CARGO_BUILD_JOBS=4` and `RAYON_NUM_THREADS=4`. Run `just --list` for the full recipe list (`just policy`, `just deny`, `just doc-check`, `just docs-site`, `just test-crate <name>`, `just bench`) and see [AGENTS.md](AGENTS.md) for engineering invariants and resource budgets.

---

## Documentation

- **[Documentation Site](https://statoxide.ethannov56.dev)** &bull; **[Documentation Hub](docs/README.md)** — Central entry point for users and contributors
- **[Public Verification Corpus (V1–V10)](docs/verification/README.md)** — Cross-ecosystem parity, composable inference &amp; resampling proofs, adversarial numerical boundaries, and reproducibility manifest
- **[User Guide](docs/user-guide/README.md)** — Practical Rust, Python, R (`r-statoxide`), and `so-r2` recipes across the kernel (including `so-infer`) and all 9 modeling domains, Cargo features, API conventions, and Arrow PyCapsule / NumPy / `{nanoarrow}` zero-copy interop
- **[Standalone `so-autodiff` Guide](crates/so-autodiff/README.md)** — Pure-Rust `Dual`/`HyperDual`, static compiled `CompiledGraph`, reverse Cholesky pullback, and Forward-over-Reverse HVP
- **[Developer Documentation](docs/developer/README.md)**
  - [Architecture Overview](docs/developer/architecture/overview.md) — 3-tier 20-crate DAG + companion `r-statoxide` repo, columnar memory model, numerical &amp; AD architecture
  - [Verification &amp; Oracle Parity Framework](docs/developer/architecture/verification-and-oracles.md) — Authoritative oracles, 3-way `so-r2` R triangulation, tolerances, benchmarks, and policy gates
  - [ADR Index](docs/developer/decisions/README.md) &bull; [ADR-001](docs/developer/decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [ADR-002](docs/developer/decisions/ADR-002-r-surface-and-so-r2-compiler.md) &bull; [ADR-003](docs/developer/decisions/ADR-003-composable-inference.md) — Clean-slate workspace architecture, native R surface (`r-statoxide`), `so-r2` compiler, and composable inference (`so-infer`)
  - [Crate Specifications](docs/developer/specifications/README.md) — Caller-first API contracts for all kernel &amp; domain crates (including [so-infer](docs/developer/specifications/kernel/so-infer.md)) plus [so-r2](docs/developer/specifications/surface/so-r2.md) and [r-statoxide](docs/developer/specifications/surface/r-statoxide.md) surface specs
  - [Algorithm Design Notes](docs/developer/algorithms/README.md) — Mathematical derivations &amp; numerical stability analyses across all kernel and domain topic notes
- **[Changelog](CHANGELOG.md)** — Release notes and `0.5.0`-candidate milestones
- **[Engineering Guidelines](AGENTS.md)** — Repository red lines, lint ratchet, and verification commands

---

## License

StatOxide is dual-licensed under **MIT OR Apache-2.0**. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE) for details.
