<p align="center">
  <img src="https://raw.githubusercontent.com/EthanNOV56/StatOxide/main/assets/brand/statoxide.svg" alt="StatOxide" width="420" />
</p>

<p align="center">
  <strong>First-principles statistical computing in pure Rust, exposed through a zero-copy Python <code>abi3</code> surface.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/statoxide/"><img src="https://img.shields.io/pypi/v/statoxide.svg" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/statoxide/"><img src="https://img.shields.io/pypi/pyversions/statoxide.svg" alt="Python versions" /></a>
  <a href="https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg" alt="License: MIT OR Apache-2.0" /></a>
</p>

---

**StatOxide** (`statoxide`) brings a unified, oracle-verified statistical computing stack implemented from first principles in Rust to Python via a thin, typed `cp311-abi3` PyO3 extension:

- **Zero mandatory runtime dependencies** — ships self-contained native `abi3` wheels for Python 3.11–3.14 on Linux (`x86_64`, `aarch64`), macOS (`x86_64`, `aarch64`), and Windows (`x64`).
- **Zero-copy data interchange** — borrows NumPy buffers directly and ingests **Polars**, **PyArrow**, and **Pandas** tables through the **Arrow PyCapsule** (`__arrow_c_array__` / `__arrow_c_stream__`) protocol.
- **GIL-released parallel Rust kernels** — heavy numerical routines release Python's GIL and parallelize deterministically via Rayon with explicit seed reproducibility.
- **Full `.pyi` type stubs** (`py.typed`) across all 14 native submodules plus the Pythonic `statoxide.bayes_dsl` context manager.

## Installation

```bash
pip install statoxide
```

Or with [`uv`](https://docs.astral.sh/uv/):

```bash
uv add statoxide
```

## Submodules

| Submodule | Scope |
| :--- | :--- |
| `statoxide.special` | 81 pure-Rust special functions, tail-accurate inverses, quadrature, and FFT |
| `statoxide.dist` | 26+ continuous, 12+ discrete, and 5 multivariate probability distributions |
| `statoxide.linalg` | Column-pivoted QR, SVD, Cholesky, eigensolvers, Lyapunov/Sylvester, HDFE projection |
| `statoxide.formula` | Wilkinson-Rogers formula compiler, categorical contrasts, B-spline & natural spline bases |
| `statoxide.optim` | LP, quantile LP, convex QP, ElasticNet coordinate descent, and numerical optimizers |
| `statoxide.stats` | Descriptive stats, hypothesis & GoF tests, multiple testing, FFT KDE, resampling, A/B, conformal |
| `statoxide.reg` | OLS/WLS/GLS, HC0–HC4/HAC/CR2/wild bootstrap, GLM/GEE, discrete choice, QuantReg, LMM/GLMM, GAM |
| `statoxide.panel` | HDFE FE/RE/Dynamic GMM, 2SLS/LIML/GMM/CUE IV, SUR/3SLS, staggered DiD, SDID, RDD |
| `statoxide.tsa` | Kalman state-space, ARIMA/SARIMAX/ETS, VAR/SVAR/VECM, Markov-Switching, GARCH/DCC, block bootstrap |
| `statoxide.learners` | Pure-Rust CART, Honest RF, Generalized Random Forests (Causal/Quantile/IV), Histogram GBDT |
| `statoxide.causal` | ADMG/SCM Shpitser-Pearl ID, DoWhy refuters, sensitivity, IPW/AIPW/TMLE, DoubleML, CATE, PolicyTree |
| `statoxide.survival` | Kaplan-Meier, Nelson-Aalen, weighted log-rank, Cox PH & time-varying, AFT, Royston-Parmar, Fine-Gray |
| `statoxide.multivar` | PCA/PPCA/SparsePCA, EFA, CCA, lavaan-style SEM, MANOVA, LDA/QDA, GMM, glasso, copulas, GEV/GPD |
| `statoxide.bayes` | Native Rust PPL (`ModelBuilder`, `CompiledModel`), NUTS/HMC/Slice/MH, ADVI, Pathfinder, Laplace, SMC, ArviZ diagnostics |
| `statoxide.bayes_dsl` | Ergonomic Python `with Model() as m:` context manager directly over `statoxide.bayes` |

## Quickstart

### Formula Regression with Zero-Copy Arrow Tables

```python
import polars as pl
import statoxide as so

df = pl.DataFrame({
    "y": [3.1, 4.9, 7.2, 8.8, 11.1, 13.0],
    "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    "g": ["a", "b", "a", "b", "a", "b"],
})

fit = so.reg.fit_ols_formula("y ~ x + g", df, vcov_kind="hc3")
print(fit["coefficients"])
print(fit["summary"])
```

### High-Dimensional Fixed Effects & Causal DoubleML

```python
import numpy as np
import statoxide as so

rng = np.random.default_rng(42)
n = 300
X = rng.normal(size=(n, 5))
D = 0.6 * X[:, 0] + rng.normal(size=n)
Y = 2.0 * D + 1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(scale=0.5, size=n)

# Pure-Rust cross-fitted DoubleML (also accepts any scikit-learn estimator!)
dml = so.causal.fit_dml_plr(Y, D, X, ml_l="gbdt", ml_m="gbdt", n_folds=5, seed=42)
print(f"ATE = {dml['coef'][0]:.3f} (SE = {dml['se'][0]:.3f})")
```

### Bayesian Modeling with Native Rust NUTS & PSIS-LOO

```python
import numpy as np
import statoxide as so

rng = np.random.default_rng(42)
y = rng.normal(loc=3.0, scale=1.0, size=60)

with so.bayes_dsl.Model() as m:
    mu = m.normal("mu", 0.0, 10.0)
    sigma = m.half_normal("sigma", 5.0)
    m.observe_normal("y", mu, sigma, y)
    idata = m.sample_nuts(n_draws=500, n_warmup=500, n_chains=4, seed=42)

for row in idata.summary():
    print(row["name"], round(row["mean"], 3), "R-hat:", round(row["r_hat"], 3))
print("PSIS-LOO ELPD:", round(idata.psis_loo()["elpd_loo"], 2))
```

## Links & Documentation

- **GitHub Repository:** <https://github.com/EthanNOV56/StatOxide>
- **User & Developer Guides:** <https://github.com/EthanNOV56/StatOxide/tree/main/docs>
- **Changelog:** <https://github.com/EthanNOV56/StatOxide/blob/main/CHANGELOG.md>
- **Rust Crate (`crates.io`):** <https://crates.io/crates/statoxide>
- **Rust API Docs (`docs.rs`):** <https://docs.rs/statoxide>
- **Issue Tracker:** <https://github.com/EthanNOV56/StatOxide/issues>

## License

Dual-licensed under either:

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE))
- MIT License ([LICENSE-MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT))

at your option.
