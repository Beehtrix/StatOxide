# StatOxide User Guide

Welcome to the **StatOxide (`0.3.0-alpha.1`) User Guide**. StatOxide serves two peer audiences from a single pure-Rust numerical stack:

- **Rust practitioners** consuming the pure-Rust `statoxide` umbrella crate directly with granular Cargo feature selection.
- **Python practitioners** consuming the ultra-thin `abi3-py311` facade (`import statoxide as so`) with zero-copy NumPy buffers, Arrow PyCapsule ingestion (Polars, PyArrow, Pandas), GIL-free multithreaded Rust execution, and optional scikit-learn nuisance estimator callbacks.

---

## 1. Installation & Feature Selection

### Rust (`statoxide`)

Add `statoxide` to your `Cargo.toml` (once published on crates.io, `cargo add statoxide`; from this repository, use a path or git dependency):

```toml
# Default: enables `full` (all 7 kernel crates + all 9 domain crates)
statoxide = { git = "https://github.com/EthanNOV56/so-dev.git" }

# Or compile only the domains you need (`so-core` is always included):
statoxide = { git = "https://github.com/EthanNOV56/so-dev.git", default-features = false, features = ["reg", "panel", "causal"] }
```

Available Cargo features in `crates/statoxide/Cargo.toml`:

| Feature Group | Feature Flags | Re-exported Modules |
| :--- | :--- | :--- |
| **Umbrella** | `full` *(default)*, `kernel`, `domain` | All 16 kernel & domain crates + 661 curated `statoxide::prelude::*` symbols |
| **Kernel** | `special`, `linalg`, `autodiff`, `optim`, `dist`, `formula` | `statoxide::{core, special, linalg, autodiff, optim, dist, formula}` |
| **Domains** | `stats`, `reg`, `panel`, `tsa`, `learners`, `causal`, `survival`, `multivar`, `bayes` | `statoxide::{stats, reg, panel, tsa, learners, causal, survival, multivar, bayes}` |

### Python (`so-py` / `py-statoxide`)

`statoxide` has **zero mandatory Python runtime dependencies** and builds a single `abi3-py311` native extension (`statoxide._core`) compatible with Python 3.11+:

```bash
# From the repository root (uses `uv` + `maturin develop --release`)
make sync
make build

# Or directly inside `py-statoxide/`
cd py-statoxide
uv sync --extra dev
uv run --no-sync maturin develop --release
```

Optional extras in `py-statoxide/pyproject.toml` (for data-frame interop and live oracle verification):
- `--extra oracles` (`numpy`, `scipy`, `statsmodels`, `linearmodels`, `arch`, `lifelines`, `pandas`, `polars`, `pyarrow`, `scikit-learn`)
- `--extra causal-oracles` (`doubleml`, `econml`, `dowhy`)
- `--extra bayes-oracles` (`pymc`, `arviz`)

All **14** native submodules are re-exported on `import statoxide as so`:
`special`, `dist`, `linalg`, `formula`, `optim`, `stats`, `reg`, `panel`, `tsa`, `learners`, `causal`, `survival`, `multivar`, `bayes` — plus the pure-Python context manager `from statoxide.bayes_dsl import Model`.

---

## 2. Zero-Copy Data Interoperability

StatOxide deliberately avoids shipping a toy DataFrame.

### Rust (`ColumnView` / `TableView` / `Mat`)
Construct lightweight zero-copy views (`ColumnView`, `TableView`) over slices or owned columnar `Table` structs, or pass dense `faer`-backed `Mat` / `MatRef` matrices directly:

```rust
use statoxide::prelude::*;

let table = Table::from_columns([
    ("y", OwnedColumn::F64(vec![1.2, 2.5, 3.8, 5.1, 6.4])),
    ("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0])),
    ("grp", OwnedColumn::from_strings(&["a", "b", "a", "b", "a"])),
])?;
let dm = Formula::parse("y ~ x + grp")?.materialize(&table.as_view(), MissingPolicy::Raise)?;
```

### Python (NumPy + Arrow PyCapsule: Polars, PyArrow, Pandas)
Every formula-aware entry point (`so.formula.materialize_formula`, `so.reg.fit_ols_formula`, `so.reg.fit_glm_formula`, `so.panel.fit_fe_ols_formula`, `so.panel.fit_iv_formula`, `so.survival.fit_cox_ph_formula`) and `so.ingest_table_summary` accepts any of the following **without converting through Pandas**:

- **Polars** `DataFrame` / `LazyFrame` (via `__arrow_c_stream__`)
- **PyArrow** `Table` / `RecordBatch` (including multi-chunk arrays, slices, and `string_view`)
- **Pandas** `DataFrame` (including `Categorical` and nullable Arrow/NumPy columns)
- **`dict[str, array]`** mapping column names to 1D NumPy arrays or Python lists

```python
import polars as pl
import pyarrow as pa
import statoxide as so

pl_df = pl.DataFrame({"y": [2.1, 4.0, 5.9, 8.2], "x": [1.0, 2.0, 3.0, 4.0], "g": ["a", "b", "a", "b"]})
pa_tbl = pa.table(pl_df.to_dict(as_series=False))

# Identical zero-copy Arrow PyCapsule ingestion
fit_pl = so.reg.fit_ols_formula("y ~ x + g", pl_df, vcov_kind="hc3")
fit_pa = so.reg.fit_ols_formula("y ~ x + g", pa_tbl, vcov_kind="hc3")
```

---

## 3. Domain Recipes (Rust & Python)

### 3.1 Core Statistics, A/B Experimentation & Conformal Prediction (`stats`)

**Rust:**
```rust
use statoxide::prelude::*;

let x = [1.2, 1.5, 1.8, 2.1, 2.4, 2.7];
let y = [2.0, 2.4, 2.8, 3.1, 3.5, 3.9];
let tt = t_test_ind(&x, &y, false, Alternative::TwoSided)?;
let adj = adjust_pvalues(&[0.001, 0.02, 0.04, 0.5], 0.05, MultipleTestingMethod::BenjaminiHochberg)?;
let ci = split_conformal_regression(&[1.0, 2.0, 3.0, 4.0], &[1.1, 1.9, 3.2, 3.8], &[2.5, 4.5], 0.1)?;
```

**Python:**
```python
import numpy as np
import statoxide as so

rng = np.random.default_rng(42)
x_ctrl, x_trt = rng.normal(size=500), rng.normal(size=500)
y_ctrl = 2.0 * x_ctrl + rng.normal(scale=0.5, size=500)
y_trt = 0.25 + 2.0 * x_trt + rng.normal(scale=0.5, size=500)

desc = so.stats.describe(y_trt)
mw = so.stats.mann_whitney_u(y_ctrl, y_trt)
cuped = so.stats.cuped_ab_test(y_ctrl, x_ctrl, y_trt, x_trt, alpha=0.05)
density = so.stats.kde1d_eval(y_trt, bw="sheather_jones", method="fft", n_grid=256)
```

---

### 3.2 Regression, GLMs, Mixed Effects, Quantile & Penalized Models (`reg`)

**Rust:**
```rust
use statoxide::prelude::*;

let ols = OlsModel::fit_formula("y ~ x1 + x2", &table.as_view(), MissingPolicy::Raise)?;
let ols_hc3 = ols.with_vcov(x_mat.as_ref(), &VcovRequest::new(VcovKind::HC3, ols.df_resid))?;
let glm = GlmModel::fit(x_mat.as_ref(), &y_counts, &GlmConfig::new(GlmFamily::Poisson), None)?;
let ame = glm.average_marginal_effects(x_mat.as_ref())?;
let qr = QuantRegModel::fit(x_mat.as_ref(), &y, 0.5, &QuantRegConfig::default(), None)?;
let lmm = LmmModel::fit(x_mat.as_ref(), &y, z_mat.as_ref(), &groups, &LmmConfig::default(), None)?;
```

**Python:**
```python
ols = so.reg.fit_ols_formula("y ~ x1 + x2", df, vcov_kind="hc3")
glm = so.reg.fit_glm(X, y_bin, family="binomial", link="logit", compute_ame=True)
qr = so.reg.fit_quantreg(X, y, tau=0.5)
lmm = so.reg.fit_lmm(X, y, np.ones((len(y), 1)), groups, reml=True)
wcb = so.reg.wild_cluster_bootstrap(X, y, clusters=groups, coef_idx=1, n_boot=999, seed=42)
```

---

### 3.3 Panel Econometrics, IV, Staggered DiD, SDID & RDD (`panel`)

**Rust:**
```rust
use statoxide::prelude::*;

let fe_cfg = FeOlsConfig {
    vcov: PanelVcovSpec::OneWayCluster { clusters: entity.clone(), small_sample_correction: true },
    ..FeOlsConfig::default()
};
let fe = FeOlsModel::fit(&y, x_mat.as_ref(), &[&entity, &time], &fe_cfg)?;

let iv_cfg = IvConfig { estimator: IvEstimator::TwoSls, fe_groups: Some(vec![entity, time]), ..IvConfig::default() };
let iv = IvModel::fit(&y, None, x_endog.as_ref(), z_inst.as_ref(), &iv_cfg)?;

let rdd = RddModel::fit(&y_rdd, &running_var, None, 0.0, &RddConfig::default())?;
```

**Python:**
```python
# Fixest-style multi-way HDFE with nested-FE cluster DOF
fe = so.panel.fit_fe_ols_formula("y ~ x | firm + year", panel_df, vcov="clustered", clusters="firm")

# Instrumental Variables (2SLS / LIML / Fuller / GMM / CUE) with optional HDFE
iv = so.panel.fit_iv(y, x_endog, z_inst, fe_groups=[firm, year], estimator="2sls")

# Sharp / Fuzzy CCT Robust Bias-Corrected RDD + CJM Manipulation Density Test
rdd = so.panel.fit_rdd(y_rdd, running_var, cutoff=0.0)
dens = so.panel.rdd_density_test(running_var, cutoff=0.0)
```

---

### 3.4 Time Series, State-Space Kalman, VAR/VECM & GARCH (`tsa`)

**Rust:**
```rust
use statoxide::prelude::*;

let adf = adf_test(&series, AdfTrend::Const, LagSelection::Aic(None))?;
let hp = hp_filter(&series, 1600.0)?;
let arima = ArimaModel::fit(&series, ArimaOrder::new(1, 0, 1), SeasonalOrder::none(), None, &ArimaConfig::default())?;
let fc = arima.forecast(12, None, 0.05)?;
let var_fit = VarModel::fit(y_var.as_ref(), 2, VarTrend::Const)?;
let garch = GarchModel::fit(&returns, &GarchConfig::default())?;
```

**Python:**
```python
adf = so.tsa.adf_test(series, trend="c", lag_rule="aic")
stl = so.tsa.stl_decompose(series, period=12, robust=True)
arima = so.tsa.fit_arima(series, order=(1, 1, 1), forecast_steps=12)
var = so.tsa.fit_var(y_var, lags=2, irf_steps=12, fevd_steps=12, granger_pairs=[([1], [0])])
garch = so.tsa.fit_garch(returns, vol="gjr", p=1, o=1, q=1, dist="student_t", forecast_steps=5)
```

---

### 3.5 Pure-Rust ML, Honest RF, GRF Forests & Histogram GBDT (`learners`)

**Rust:**
```rust
use statoxide::prelude::*;

let gbdt = HistGbdtRegressor::fit(x_tr.as_ref(), &y_tr, None, &GbdtConfig { n_estimators: 100, seed: 42, ..GbdtConfig::default() })?;
let preds = gbdt.predict(x_te.as_ref())?;

let cf = GrfCausalForest::fit(x_cf.as_ref(), &y_cf, &w_cf, &GrfConfig { n_trees: 200, seed: 42, ..GrfConfig::default() })?;
let cate = cf.predict_with_se(x_q.as_ref(), 0.05)?;
```

**Python:**
```python
gbdt = so.learners.fit_hist_gbdt_regressor(X_tr, y_tr, n_estimators=100, monotone_cst=[1, 0, -1], seed=42)
rf = so.learners.fit_random_forest_regressor(X_tr, y_tr, n_trees=200, honesty=True, seed=42)
cf = so.learners.fit_grf_causal_forest(X_tr, y_tr, w_tr, n_trees=200, seed=42)
cate_inf = cf.predict(X_te, alpha=0.05)  # returns predictions, std_errors, ci_lower, ci_upper
```

---

### 3.6 Causal Inference: SCM/DAG, DoubleML, EconML & Sklearn Callbacks (`causal`)

**Rust:**
```rust
use statoxide::prelude::*;

// Complete Shpitser-Pearl ID (including Napkin & Bow-arc Hedge detection)
let graph = CausalGraph::from_dot("digraph { Z -> D; Z -> Y; D -> Y; }")?;
let ident = graph.identify_causal_effect("D", "Y")?;

// DoubleML PLR with pure-Rust nuisance learners
let learner = RidgeLearner { lambda: Some(0.05), ..RidgeLearner::default() };
let plr = DmlPlr::fit_single(
    &y, &d, x.as_ref(), &learner, &learner, PlrScore::PartiallingOut,
    &DmlConfig { n_folds: 5, n_rep: 2, seed: 42, ..DmlConfig::default() },
)?;
```

**Python (Pure-Rust Nuisance OR scikit-learn Callback Bridge):**
```python
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

# 1. Structural Causal Graph Identification (DoWhy-style + Shpitser-Pearl ID)
g = so.causal.CausalGraph.from_edges([("W", "Z"), ("Z", "D"), ("D", "Y")], bidirected=[("W", "D"), ("W", "Y")])
ident = g.identify("D", "Y")  # identified=True, method="general_id" (Napkin graph!)

# 2. DoubleML PLR: zero-GIL pure-Rust GBDT ("ridge", "lasso", "rf", "honest_rf", "gbdt", ...)
plr_rust = so.causal.fit_dml_plr(y, d, X, ml_l="gbdt", ml_m="gbdt", n_folds=5, seed=42)

# 3. Seamless scikit-learn / custom Python estimator callback bridge
plr_sk = so.causal.fit_dml_plr(y, d, X, ml_l=Ridge(alpha=1.0), ml_m=GradientBoostingRegressor(), n_folds=5, seed=42)

# 4. Heterogeneous CATE (CausalForestDML) & Exact Optimal PolicyTree
cf_dml = so.causal.fit_causal_forest_dml(y, d, X, ml_y="gbdt", ml_t="gbdt", n_trees=100, seed=42)
cate = cf_dml.effect_inference(X_new, alpha=0.05)
```

---

### 3.7 Survival Analysis, Cox PH, Parametric AFT & Competing Risks (`survival`)

**Rust:**
```rust
use statoxide::prelude::*;

let km = KaplanMeier::fit(&durations, &events, None, 0.05)?;
let rmst = km.rmst(10.0)?;
let cox = CoxPhModel::fit(x.as_ref(), &durations, &events, &CoxConfig::default().with_tie_method(SurvTieMethod::Efron))?;
```

**Python:**
```python
km = so.survival.kaplan_meier(time, event, ci_method="loglog", rmst_tau=10.0)
lr = so.survival.logrank_test(time, event, groups, weight="logrank")
cox = so.survival.fit_cox_ph(time, event, X, ties="efron", robust=True)
zph = so.survival.cox_zph_test(time, event, X, transform="km")
aft = so.survival.fit_aft(time, event, X, family="weibull")
fg = so.survival.fit_fine_gray(time, event_code, X, event_of_interest=1)  # competing risks
c_idx = so.survival.concordance_index(time, event, -(X @ cox["coef"]))
```

---

### 3.8 Multivariate Analysis, Lavaan SEM, Vine Copulas & EVT (`multivar`)

**Rust:**
```rust
use statoxide::prelude::*;

let pca = Pca::fit(x.as_ref(), 3, false)?;
let spec = SemModelSpec::parse("f1 =~ x1 + x2 + x3\nf2 =~ x4 + x5 + x6")?;
let sem = SemModel::fit(&spec, data.as_ref(), &["x1", "x2", "x3", "x4", "x5", "x6"], &SemConfig::default())?;
let gev = GevFit::fit(&block_maxima, EvtMethod::Mle)?;
let rl50 = gev.return_level(50.0, 0.05)?;
```

**Python:**
```python
pca = so.multivar.fit_pca(X, n_components=3)
sem = so.multivar.fit_sem("f1 =~ x1 + x2 + x3\nf2 =~ x4 + x5 + x6", data=data, var_names=["x1","x2","x3","x4","x5","x6"], se="robust")
lw = so.multivar.ledoit_wolf_cov(X)
vine = so.multivar.fit_vine_copula(so.multivar.pseudo_observations(X), structure="r_vine", criterion="aic")
gev = so.multivar.fit_gev(block_maxima, method="mle", return_periods=[10.0, 50.0, 100.0])
```

---

### 3.9 Bayesian Probabilistic Programming (PPL), NUTS, VI & PSIS-LOO (`bayes` / `bayes_dsl`)

**Rust:**
```rust
use statoxide::prelude::*;

let mut mb = ModelBuilder::new();
let mu = mb.normal("mu", 0.0, 10.0)?;
let sigma = mb.half_normal("sigma", 5.0)?;
mb.observe_normal("y", mu, sigma, &y)?;
let model = mb.compile()?;

let idata = sample_nuts(&model, &NutsConfig { n_chains: 4, n_warmup: 1000, n_draws: 1000, seed: 42, ..NutsConfig::default() })?;
let summary = summarize(&idata, 0.94)?;
let loo = psis_loo(idata.log_likelihood.as_ref().ok_or_else(|| SoError::InvalidInput("missing ll".into()))?)?;
```

**Python (`statoxide.bayes_dsl.Model`):**
```python
from statoxide.bayes_dsl import Model

with Model() as m:
    alpha = m.normal("alpha", 0.0, 5.0)
    beta = m.normal_vec("beta", X.shape[1], 0.0, 2.5)
    sigma = m.half_normal("sigma", 2.0)
    m.observe_linear_normal("y", X, beta, sigma, y, intercept=alpha)

    # Full NUTS (Rayon-parallel chains, zero-alloc reverse AD)
    idata = m.sample_nuts(n_draws=1000, n_warmup=1000, n_chains=4, target_accept=0.85, seed=42)

    # Or fast approximate inference / marginal likelihood
    advi = m.fit_advi(mode="full_rank", n_iter=3000, seed=42)
    pf = m.fit_pathfinder(n_paths=4, n_draws=1000, seed=42)
    smc = m.sample_smc(n_particles=1000, n_chains=2, seed=42)

summary = idata.summary(hdi_prob=0.94)  # r_hat, ess_bulk, ess_tail, mcse_mean, hdi_low/high
loo = idata.psis_loo()                  # elpd_loo, p_loo, looic, pareto_k
waic = idata.waic()
```

---

## 4. Determinism, Thread Budgets & Error Handling

- **Deterministic reproducibility:** Every stochastic routine (bootstrap, permutation, RF/GRF/GBDT, DoubleML cross-fitting, refuters, GMM-EM, NUTS/HMC/Slice/MH/SMC/ADVI/Pathfinder) takes an explicit `seed: u64` (Rust `SoRng` / Python `seed=...`) and produces deterministic outputs independent of Rayon thread count.
- **Thread budgeting:** Set `RAYON_NUM_THREADS=4` to cap parallel worker threads on shared or memory-constrained hosts.
- **Typed errors (no silent corruption):** Rust functions return `SoResult<T>` (`SoError` variants for invalid inputs, non-finite values, singular matrices, non-convergence, or non-identifiable models); Python raises `statoxide.StatOxideError` with the full Rust diagnostic message.

---

## Related Reading

- [Project Overview, Capability Matrix & Benchmarks](../../README.md)
- [Documentation Hub](../README.md)
- [Architecture Overview](../developer/architecture/overview.md)
- [Crate Specifications](../developer/specifications/README.md)
- [Algorithm Design Notes](../developer/algorithms/README.md)
