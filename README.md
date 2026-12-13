<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/statoxide-dark.svg">
    <img src="assets/brand/statoxide.svg" width="420" alt="StatOxide">
  </picture>
</h1>

<p align="center">
  <strong>So we know more. So we know sooner.</strong><br>
  First-principles statistical computing in Rust, with an ultra-thin zero-copy Python facade.
</p>

<p align="center">
  <em>MIT OR Apache-2.0 &bull; <code>0.4.0</code> &bull; 18 Crates &bull; 14 Python Submodules &bull; 597 Live Oracles (0 xfail) &bull; 277 Rust Tests</em>
</p>

---

> [!NOTE]
> **`0.4.0` Ships the Complete Clean-Slate Reboot (Waves 0–5) with Full Cross-Ecosystem Oracle Parity:** All **18 crates** across the 3-tier acyclic workspace (`kernel` &rarr; `domain` &rarr; `surface`; 17 published on crates.io + the `so-py` Python extension) are implemented, wired into the pure-Rust **`statoxide`** umbrella crate (**753** curated `prelude` symbols across granular Cargo feature gates) and the thin **`so-py`** `abi3-py311` Python facade (**535** unique exported symbols across **14** submodules + `statoxide.bayes_dsl.Model` / `so.bayes_dsl` + zero-copy NumPy & Arrow PyCapsule ingestion), and verified across **900/900** tests: **597 live external oracle tests (0 failed, 0 xfailed, 0 skipped)** across 13 suites, **277 Rust tests** (221 unit + 56 offline integration tests across 15 `ecosystem_*.rs` suites including NIST StRD), and **26 Python unit/integration tests**. `0.4.0` supersedes pre-reboot `0.3.0` (`archive/v0.3.0-legacy` / `archive/v0.3-pre-reboot`) and legacy `v0.2` (`archive/v0.2-final`).

---

## Why StatOxide?

Statistical computing today is fragmented across slow scripting loops, brittle C/Fortran BLAS bindings, inconsistent APIs, and ecosystem silos across SciPy, statsmodels, linearmodels, arch, lifelines, DoWhy/DoubleML/EconML, PyMC, and R.

**StatOxide** unifies classical statistics, econometrics, time series, survival analysis, multivariate modeling, causal inference, pure-Rust ML learners, and Bayesian probabilistic programming on a single first-principles Rust numerical stack:

1. **Rust First-Class + Ultra-Thin Zero-Copy Python Facade**
   - **`statoxide`** is a native, pure-Rust umbrella crate with granular Cargo feature flags (`kernel`, `domain`, `full`, or individual domain flags) — not merely an internal PyO3 backend.
   - **`so-py`** (`crates/so-py/` + `py-statoxide/`) is an independent thin `abi3-py311` Python facade containing **zero statistical algorithms**: only zero-copy NumPy buffers, **Arrow PyCapsule** (`__arrow_c_array__` / `__arrow_c_stream__`) ingestion for **Polars, PyArrow, and Pandas**, GIL release (`py.detach`) around native Rust compute, and optional Python `NuisanceLearner` callback bridging for scikit-learn/custom estimators. No toy built-in DataFrame.
2. **Unified First-Principles API Paradigm**
   - Consistent ergonomics across Rust and Python: dual **Formula / Array** entry (`y ~ x1 * x2`, `fixest`-style `y ~ x | firm + year`, `lme4` mixed formulas, `lavaan` SEM syntax), unified robust covariance (`HC0`–`HC4`, HAC, multi-way cluster, `CR2`, Wild Cluster Bootstrap), and deterministic seed-reproducible parallelism (`SoRng` + Rayon).
   - Natural domain DSLs where tabular specs do not fit: structural Causal ADMGs (`so-causal`) and a pure-Rust Bayesian Probabilistic Programming DSL (`so-bayes` / `statoxide.bayes_dsl.Model`).
3. **Single-Engine Pure-Rust Numerical Stack**
   - **Linear Algebra (`so-linalg`):** Single authoritative dense & sparse core built natively on [`faer`](https://github.com/sarah-quinones/faer-rs) — zero `ndarray`&harr;`faer` copy loops and zero system BLAS/LAPACK linking headaches.
   - **Special Functions (`so-special`):** Audited pure-Rust `libm`-isolated implementations (zero `statrs`).
   - **Dual-Track Optimization & AD (`so-optim` + `so-autodiff`):** Hand-derived analytic gradients with pure-Rust solvers (L-BFGS-B, Trust-Region Newton-CG, QR-IRLS, Strong-Rules ElasticNet CD, Mehrotra IPM LP/QP) for classical/econometric/TSA/survival/SEM models, paired with a compiled static reverse-mode computation graph (fused $N$-obs likelihood nodes, exact Forward-over-Reverse HVP, zero-allocation hot workspaces) for Bayesian PPL.
   - **Pure-Rust Nuisance Learners (`so-learners`):** 100% pure Rust Honest Random Forests, Generalized Random Forests (Causal / Quantile / IV), and 256-bin Histogram GBDT with zero C/C++ ML FFI.
4. **Live Mature-Ecosystem Oracle Verification**
   - **597 live oracle tests (0 xfail)**, **277 Rust tests** (221 unit + 56 offline integration across 15 `ecosystem_*.rs` suites including NIST StRD), and **26 Python non-oracle tests** validated against **NIST StRD**, **SciPy**, **statsmodels**, **linearmodels**, **arch**, **scikit-learn**, **LightGBM**, **DoWhy**, **DoubleML**, **EconML**, **lifelines**, **PyMC**, **ArviZ**, and live **R** (`stats`, `MASS`, `sandwich`, `survival`).

---

## Architecture Overview

StatOxide organizes **18 orthogonal crates** into a mechanically enforced acyclic **3-tier** hierarchy (`tools/policy.toml` + `tools/check_policy.py`, `#![forbid(unsafe_code)]` across 17 of 18 crates):

```text
Kernel (kernel)  ──▶  Modeling Domains (domain)  ──▶  Surfaces (surface)
   7 crates                   9 crates                     2 crates
```

See [Architecture Overview](docs/developer/architecture/overview.md) for the complete dependency DAG and zero-copy memory model, and [ADR-001](docs/developer/decisions/ADR-001-first-principles-statistical-workspace.md) for foundational design decisions.

---

## Capability Matrix (All 18 Crates — Shipped in `0.4.0`)

### Tier 1 — Kernel (`kernel`, 7 Crates)

| Crate | Scope | Wave | Status |
| :--- | :--- | :---: | :--- |
| `so-core` | Typed `SoError`/`SoResult`, `MissingPolicy`, stream-splittable `SoRng` (`ChaCha8Rng`), zero-copy `ColumnView`/`TableView` & `Weights`, unified inference contracts (`ConfInt`, `HypothesisTest`, `VcovKind`, `FitDiagnostics`, `SummaryTable`) | W1 | **Shipped (`0.4.0`)** |
| `so-special` | Pure-Rust `libm`-isolated special functions (gamma/beta/polygamma, incomplete gamma/beta & inverses, `erf`/`erfcx`/normal tails/Wichura AS 241/`ndtri_exp`/Owen's $T$, Bessel, Lambert $W$ & Wright $\omega$, $E_1$/$\operatorname{Ei}$/$\zeta$/Hurwitz $\zeta$/Spence, `xlogy`/`xlog1py`/`log1mexp`/`boxcox`, noncentral $\chi^2/t/F$, $_1F_1$/$_2F_1$, Gauss–Kronrod quadrature, Bluestein FFT) | W1 | **Shipped (`0.4.0`)** |
| `so-linalg` | Single authoritative `faer` dense & sparse core (`ColPivQrSolver`, `SvdSolver`, `CholeskySolver`, `SymEigSolver`, `LuSolver`, Kronecker/Khatri–Rao, Lyapunov/Sylvester, Woodbury, CSC sparse CG/Cholesky, banded SPD, multi-way weighted HDFE with singleton pruning & CG acceleration) | W1 | **Shipped (`0.4.0`)** |
| `so-autodiff` | Forward-mode `Dual` & second-order `HyperDual`, static compiled reverse-mode `CompiledGraph` with zero-alloc workspace, fused $N$-obs likelihood nodes, reverse Cholesky pullback, exact Forward-over-Reverse HVP, extensible `ComputeBackend` trait | W1 | **Shipped (`0.4.0`)** |
| `so-optim` | Brent/Golden 1D solvers, Strong Wolfe/Armijo line search, Nelder–Mead/Powell, BFGS/L-BFGS/L-BFGS-B, Steihaug–Toint Trust-Region Newton-CG, QR-augmented Levenberg–Marquardt, QR-IRLS, Strong-Rules ElasticNet CD, FISTA, Mehrotra IPM LP/Quantile LP/Convex QP | W1 | **Shipped (`0.4.0`)** |
| `so-dist` | 55 distributions — 33 continuous, 14 discrete & 8 multivariate/matrix (Hansen Skew-$t$, GED, survival, continuous-limit GEV/GPD, CMP, Wishart/InverseWishart, LKJ Cholesky), exact samplers, 9 unconstrained `Bijector` Jacobians & `so-autodiff` log-density lowering | W1 | **Shipped (`0.4.0`)** |
| `so-formula` | Zero-dependency Wilkinson–Rogers + `fixest` HDFE/IV + `lme4` random-effects formula compiler, R-matching contrasts (`Treatment`/`Sum`/`Helmert`/`Poly`), clamped B-splines & QR-projected natural cubic splines, zero-leakage stateful `FormulaEncoding` | W1 | **Shipped (`0.4.0`)** |

### Tier 2 — Modeling Domains (`domain`, 9 Crates)

| Crate | Scope | Mature Ecosystem Equivalents | Wave | Status |
| :--- | :--- | :--- | :---: | :--- |
| `so-stats` | Descriptive/robust stats (`R1`–`R9` quantiles, $S_n$/$Q_n$, Huber), Box–Cox & Yeo–Johnson, Shannon & differential entropy, Pearson/Spearman/Knight Kendall $\tau$/Somers' $D$/Chatterjee $\xi$/dCor/HSIC, parametric/normality/GoF/ANOVA & Tukey/Games–Howell/Dunnett (multi-dist AD, $k$-sample AD, Lilliefors, Epps–Singleton, BWS), exact nonparametric/scale/contingency/proportion/TOST tests, Cohen & Fleiss $\kappa$, fixed/random-effects meta-analysis (DL/PM/REML), 9 multiple-testing + Romano–Wolf, FFT-KDE (Sheather–Jones), deterministic BCa bootstrap/permutation, A/B experimentation (CUPED/Lin CUPAC/ratio Delta/mSPRT/Lan–DeMets), Conformal Prediction (Split/CQR/Jackknife+/APS) | `SciPy.stats`, `statsmodels`, R `stats`, NIST StRD | W2 | **Shipped (`0.4.0`)** |
| `so-reg` | `ColPivQR` OLS/WLS/GLS/GLSAR/RLS/Rolling/Recursive LS (confidence/prediction intervals, nested `anova_lm`, `dfbetas`/`covratio`/studentized residuals), unified HC0–HC4/HAC/CGM multi-way cluster/CR2/Wild Cluster Bootstrap SEs, diagnostics, GLM (9 families, AME/MEM), GEE (QIC) & Ferrari–Cribari-Neto Beta Regression, Discrete/Count/Tobit/Heckman MLE, RLM/MM & IPM QuantReg, `lme4`-profiled MixedLM & AGQ GLMM, Ridge GCV/ElasticNet CV/Debiased Lasso, LOWESS/KernelReg/Reinsch $O(n)$ Splines/P-Spline GAM | `statsmodels`, `sandwich`, `lme4`, `glmnet`, R `MASS`/`mgcv`, NIST StRD | W2 | **Shipped (`0.4.0`)** |
| `so-panel` | Multi-way weighted HDFE Panel OLS/WLS (`fixest` formulas & nested-FE cluster DOF), Random Effects (Swamy–Arora/Wallace–Hussain/Nerlove), FD/Between/Pooled OLS, Hausman & Pesaran CD, Dynamic Panel GMM (Arellano–Bond/Blundell–Bond + Windmeijer SEs), IV (2SLS/LIML/Fuller/GMM/CUE/JIVE/UJIVE + CD/KP $rk$/1D AR CI + GMM endogeneity/orthogonality $C$-statistics), SUR/3SLS, Fama–MacBeth (HAC/Shanken/GRS), Staggered DiD (CS/SA/BJS + HonestDiD LP), SCM/SDID/Ridge-ASCM, Sharp/Fuzzy CCT RDD & CJM density test | `linearmodels`, `fixest`, R `did`/`rdrobust`/`plm` | W3 | **Shipped (`0.4.0`)** |
| `so-tsa` | FFT ACF/CCF & Levinson–Durbin PACF, Yule–Walker/Burg, BDS nonlinearity, ADF (MacKinnon response surfaces)/KPSS/PP/DF-GLS/Zivot–Andrews/VR/Engle–Granger/Phillips–Ouliaris & DOLS/FMOLS/CCR cointegrating regressions + Andrews HAC bandwidth, Classical/STL/MSTL, $O(n)$ HP/BK/CF/Hamilton & Welch PSD, Durbin–Koopman Kalman filter/smoother/simulation smoother (`NaN`-native), UC/EM DFM, Harvey–Gardner ARIMA/SARIMAX, Auto-ARIMA/ETS/Theta, VAR/SVAR (Blanchard–Quah)/Johansen VECM/Local Projections, Hamilton–Kim Markov Switching, GARCH family (QML SEs)/DCC-GARCH/RV/BV/BNS/RK, Block/Stationary Bootstraps, Hansen SPA & MCS | `statsmodels.tsa`, `arch`, `scipy.signal`, R `forecast`/`vars`/`rugarch` | W3 | **Shipped (`0.4.0`)** |
| `so-learners` | 100% pure-Rust zero-FFI `Predictor`/`ProbPredictor`/`RegressorFactory`/`ClassifierFactory` traits & `LearnerSpec`; weighted SVD Ridge, ElasticNet CV, Penalized Logit, adaptive Spline GAM; cache-friendly flat CART; Breiman & Athey–Imbens Honest RF with sparse kernel weights; Generalized Random Forests (`GrfRegressionForest`, `GrfQuantileForest`, `GrfCausalForest`, `GrfIvForest` + BLB SEs); 256-bin Histogram GBDT (`HistGbdtRegressor`/`Classifier`, monotone constraints, early stopping) | `LightGBM`, R `grf`, `scikit-learn`, `glmnet` | W4 | **Shipped (`0.4.0`)** |
| `so-causal` | Structural Causal Models (`CausalGraph` ADMG, DOT parser, $O(\|V\|+\|E\|)$ Bayes-Ball $m$-separation, complete 7-line Shpitser–Pearl `ID` + Hedge certificates), 5 Rayon-parallel refuters, E-Value, Cinelli–Hazlett & Chernozhukov et al. DML sensitivity bounds; Matching/IPW/AIPW/TMLE & Crump overlap; full DoubleML (PLR/PLIV/IRM/IIVM/DiD/DiD-CS/SSM/APO + Multiplier Bootstrap); EconML CATE (`LinearDml`, `SparseLinearDml`, `NonParamDml`, `CausalForestDml`, `DrLearner`, `RLearner`, S/T/X-Learners); BLP/GATES/Qini/AUTOC & exact depth-2 `PolicyTree` | `DoWhy`, `DoubleML`, `EconML`, R `grf`/`sensemakr`/`policytree` | W4 | **Shipped (`0.4.0`)** |
| `so-survival` | Log-space Kaplan–Meier (Greenwood SE, log-log CI, Brookmeyer–Crowley median CI, exact RMST variance), Nelson–Aalen, Fleming–Harrington, stratified $K$-sample weighted Log-Rank ($G^{\rho,\gamma}$) & Log-Rank Trend test; Cox PH (Breslow, cancellation-free Efron, log-space mixture-DP Exact ties, strata, proximal-Newton L1/L2, Lin–Wei cluster SEs, Grambsch–Therneau `cox_zph_test`) & Andersen–Gill `CoxTimeVarying`; right/left/interval-censored AFT (6 families incl. Prentice Generalized Gamma) & Royston–Parmar splines; Aalen–Johansen CIF & Fine–Gray competing risks; $O(n\log n)$ Fenwick Harrell C-index, Uno C-index, IPCW Brier/IBS & time-dependent AUC | `lifelines`, R `survival`/`flexsurv`/`cmprsk` | W5 | **Shipped (`0.4.0`)** |
| `so-multivar` | Exact SVD PCA, Halko–Martinsson–Tropp Randomized PCA, Probabilistic PCA, Sparse PCA, FastICA (Parallel/Deflation), NIPALS PLS Regression (PLS1/PLS2), Jöreskog ML/MinRes EFA (Varimax/Quartimax/Promax/Oblimin), regularized CCA (Wilks' $\Lambda$ Rao $F$); `lavaan`-syntax SEM with RAM analytic gradients/Jacobians (ML/GLS/ULS/DWLS), Satorra–Bentler scaled $\chi^2$/robust SEs & Modification Indices; Hotelling $T^2$, Cholesky-whitened MANOVA, Box's $M$, Mardia & Henze–Zirkler tests, LDA/QDA, parallel GMM-EM (BIC/ICL), Ledoit–Wolf/OAS shrinkage & Graphical Lasso; Elliptical/Archimedean/Dißmann Vine Copulas; EVT (GEV/GPD/return levels/MRL/Hill/Pickands) | `lavaan`, `scikit-learn`, `scipy`, R `MASS`/`VineCopula` | W5 | **Shipped (`0.4.0`)** |
| `so-bayes` | Pure-Rust PPL `ModelBuilder` &rarr; 3-tape `CompiledBayesModel` (joint/prior/likelihood) with automatic `Bijector` Jacobians & fused likelihood nodes; zero-alloc non-recursive Rayon-parallel dynamic multinomial NUTS (Betancourt U-turn + Stan windowed Welford mass matrix), static HMC, Slice, adaptive MH & adaptive-tempering SMC ($\ln Z$); Mean-Field & Full-Rank ADVI, multi-path Pathfinder (PSIS), HVP-exact Laplace; `ArviZ`-grade diagnostics (rank-$\hat{R}$, Bulk/Tail ESS, MCSE, HDI/ETI, BFMI, Zhang–Stephens PSIS-LOO, WAIC, Stacking, Bayes Factors, PPC) | `PyMC`, `ArviZ`, Stan | W5 | **Shipped (`0.4.0`)** |

### Tier 3 — Surfaces (`surface`, 2 Crates)

| Crate | Scope | Wave | Status |
| :--- | :--- | :---: | :--- |
| `statoxide` | Pure-Rust first-class umbrella crate with granular Cargo features (`full`, `kernel`, `domain`, and 15 per-crate flags) exposing all 16 kernel & domain crates and **753** curated `prelude` symbols | W1–W5 | **Shipped (`0.4.0`)** |
| `so-py` (`crates/so-py/`, `py-statoxide/`) | Independent ultra-thin PyO3 `abi3-py311` facade exposing **535** unique symbols across **14** Python submodules (`special`, `dist`, `linalg`, `formula`, `optim`, `stats`, `reg`, `panel`, `tsa`, `learners`, `causal`, `survival`, `multivar`, `bayes`) + `statoxide.bayes_dsl.Model` (`so.bayes_dsl`), zero-copy NumPy & Arrow PyCapsule interop, Python `NuisanceLearner` callback bridge, and AST-verified `.pyi` stubs (`py.typed`) | W1–W5 | **Shipped (`0.4.0`)** |

---

## Verified Live-Oracle Parity & `--release` Benchmark Highlights

Every domain is verified in CI/local runs against live installed reference ecosystems — **597 live oracle tests passing with 0 `xfail` and 0 skipped**, paired with **277 Rust tests** (221 unit + 56 offline integration tests across 15 `ecosystem_*.rs` suites including NIST StRD) and **26 Python non-oracle tests**, covering `SciPy`, `statsmodels`, `linearmodels`, `arch`, `scikit-learn`, `lightgbm`, `doubleml`, `econml`, `dowhy`, `lifelines`, `pymc`, `arviz`, live `R` (`stats`, `MASS`, `sandwich`, `survival`), and NIST StRD.

Headline verified `--release` speedups measured under a fair 4-thread budget (`RAYON_NUM_THREADS=4`, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`; reproducible via `py-statoxide/benches/bench_wave*.py`):

| Domain | Benchmark Workload | Live Reference Oracle | Verified Speedup |
| :--- | :--- | :--- | ---: |
| `so-stats` | 1D FFT-Binned KDE ($N=100\text{k}, M=512$) | `scipy.stats.gaussian_kde` | **94&times;** |
| `so-bayes` | Non-Centered Eight Schools NUTS (4 chains &times; 1k+1k) | `pymc.sample` (PyTensor C) | **65&times;** wall / **35&times;** sampling |
| `so-survival` | Exact Tied Harrell C-Index ($N=50\text{k}$, Fenwick Tree) | `lifelines.concordance_index` | **51&times;** |
| `so-reg` | Profiled REML Linear Mixed Model ($N=10\text{k}$, 200 groups) | `statsmodels.MixedLM` | **23&times;** |
| `so-reg` | Quantile Regression Interior-Point LP | `statsmodels.QuantReg` | **21&times;** |
| `so-survival` | Cox PH Efron Partial Likelihood ($N=20\text{k}, p=10$) | `lifelines.CoxPHFitter` | **21&times;** |
| `so-bayes` | Bayesian Linear Regression NUTS ($N=500, p=5$, 4 chains) | `pymc.sample` (PyTensor C) | **20&times;** wall |
| `so-causal` | `CausalForestDML` with GBDT Nuisance ($N=2\text{k}, p=10, 100\text{t}$) | `econml.CausalForestDML` (LGBM) | **7.0&times;** |
| `so-learners` | Honest Random Forest Regressor ($N=5\text{k}, p=15, 100\text{t}$) | `sklearn.RandomForestRegressor` | **5.7&times;** |
| `so-tsa` | Cleveland STL Decomposition ($T=10\text{k}$, period=12) | `statsmodels.STL` | **5.5&times;** |
| `so-reg` | Exact LOWESS Smoothing ($N=5\text{k}$, `delta=0`) | `statsmodels.lowess` | **4.7&times;** |
| `so-tsa` | ARMA(2,1) Exact State-Space Kalman MLE ($T=2\text{k}$) | `statsmodels.SARIMAX` | **3.4&times;** |
| `so-panel` | 2-Way HDFE Panel OLS + 2-Way Cluster SEs ($N=50\text{k}, p=10$) | `linearmodels.PanelOLS` | **3.3&times;** |
| `so-causal` | DoubleML PLR with GBDT Nuisance ($N=5\text{k}, p=20$, 5-fold) | `doubleml.DoubleMLPLR` (LGBM) | **2.8&times;** |

---

## Dual First-Class Quickstarts

### 1. Pure-Rust Quickstart (`statoxide`)

Install from crates.io (`cargo add statoxide`), or pick granular Cargo features in `Cargo.toml` (`statoxide = { version = "0.4.0", default-features = false, features = ["reg", "causal", "bayes"] }`):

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

Install the pre-built `abi3-py311` wheel from PyPI (compatible with Python 3.11+ with zero mandatory runtime dependencies):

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

---

## Build & Verify Workspace

### Prerequisites

- **Rust** stable toolchain (edition 2024)
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (for `so-py` builds, policy verification, and Python/oracle test suites)

### Local Build & Verification Gates

```bash
git clone https://github.com/EthanNOV56/StatOxide.git
cd StatOxide

# Sync Python dev environment (maturin, pytest, ruff)
make sync

# Run all static checks (fmt, clippy + ruff, cargo-deny, 3-tier architecture policy, cargo check)
make check

# Run 277 Rust workspace tests, build `--release` `so-py` extension, and run 26 Python + 597 live oracle tests
make test-rust
make build
make test-py
make oracle
```

All `Makefile` targets default to `CARGO_BUILD_JOBS=4`. See [Makefile](Makefile) for the full target list (`make policy`, `make deny`, `make oracle`, `make bench`) and [AGENTS.md](AGENTS.md) for engineering invariants and resource budgets.

---

## Documentation

- **[Documentation Hub](docs/README.md)** — Central entry point for users and contributors
- **[User Guide](docs/user-guide/README.md)** — Practical Rust & Python recipes across the kernel and all 9 modeling domains, Cargo features, API conventions, and Arrow PyCapsule / NumPy zero-copy interop
- **[Developer Documentation](docs/developer/README.md)**
  - [Architecture Overview](docs/developer/architecture/overview.md) — 18-crate 3-tier DAG, zero-copy memory model, numerical & AD architecture
  - [Verification & Oracle Parity Framework](docs/developer/architecture/verification-and-oracles.md) — Authoritative oracles, tolerances, benchmarks, and policy gates
  - [ADR Index](docs/developer/decisions/README.md) & [ADR-001](docs/developer/decisions/ADR-001-first-principles-statistical-workspace.md) — Clean-slate architectural decisions & wave blueprint
  - [Crate Specifications](docs/developer/specifications/README.md) — Caller-first API contracts for all 16 kernel & domain crates
  - [Algorithm Design Notes](docs/developer/algorithms/README.md) — Mathematical derivations & numerical stability analyses across all 15 topic notes
- **[Changelog](CHANGELOG.md)** — Release notes and reboot milestones
- **[Engineering Guidelines](AGENTS.md)** — Repository red lines, lint ratchet, and verification commands

---

## License

StatOxide is dual-licensed under **MIT OR Apache-2.0**. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE) for details.
