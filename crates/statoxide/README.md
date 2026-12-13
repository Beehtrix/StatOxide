# statoxide

[![Crates.io](https://img.shields.io/crates/v/statoxide.svg)](https://crates.io/crates/statoxide)
[![docs.rs](https://docs.rs/statoxide/badge.svg)](https://docs.rs/statoxide)
[![License](https://img.shields.io/crates/l/statoxide.svg)](https://github.com/EthanNOV56/StatOxide#license)

**StatOxide** is a first-principles pure-Rust statistical computing ecosystem covering foundational numerical kernels, classical & modern econometrics, time series, pure-Rust nuisance learners, causal inference, survival analysis, multivariate modeling, and full-featured Bayesian probabilistic programming.

`statoxide` is the pure-Rust umbrella crate re-exporting all 16 `kernel` and `domain` workspace crates behind granular Cargo feature flags together with a curated `statoxide::prelude`.

## Quickstart

Add `statoxide` to your `Cargo.toml`:

```toml
[dependencies]
statoxide = "0.4.0"
```

Or select only the domains you need:

```toml
[dependencies]
statoxide = { version = "0.4.0", default-features = false, features = ["reg", "stats"] }
```

### Formula OLS & Descriptive Inference

```rust
use statoxide::prelude::*;

fn main() -> SoResult<()> {
    let table = Table::from_columns([
        ("y", OwnedColumn::F64(vec![3.1, 4.9, 7.2, 8.8, 11.1, 13.0])),
        ("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
    ])?;

    let fit = OlsModel::fit_formula("y ~ x", &table.as_view(), MissingPolicy::Raise)?;
    println!("{}", fit.summary());
    Ok(())
}
```

## Feature Flags

| Feature | Default | Crate / Scope | Capabilities |
| :--- | :---: | :--- | :--- |
| `full` | Yes | `kernel` + `domain` | Enables all 16 kernel and domain crates |
| `kernel` | via `full` | 7 kernel crates | `so-core` (always on), `special`, `linalg`, `autodiff`, `optim`, `dist`, `formula` |
| `domain` | via `full` | 9 domain crates | `stats`, `reg`, `panel`, `tsa`, `learners`, `causal`, `survival`, `multivar`, `bayes` |
| `special` | via `kernel` | [`so-special`](https://docs.rs/so-special) | Pure-Rust special functions, tail-accurate inverses, quadrature, FFT |
| `linalg` | via `kernel` | [`so-linalg`](https://docs.rs/so-linalg) | Dense/sparse/banded linear algebra (`faer`), Lyapunov/Sylvester, HDFE demeaning |
| `autodiff` | via `kernel` | [`so-autodiff`](https://docs.rs/so-autodiff) | Forward dual/hyper-dual numbers & compiled static reverse-mode autodiff graph |
| `optim` | via `kernel` | [`so-optim`](https://docs.rs/so-optim) | 1D root/min, L-BFGS-B, Newton-CG, LM, IRLS, ElasticNet CD, FISTA, IPM LP/QP |
| `dist` | via `kernel` | [`so-dist`](https://docs.rs/so-dist) | Continuous, discrete, multivariate distributions, bijectors, AD log-densities |
| `formula` | via `kernel` | [`so-formula`](https://docs.rs/so-formula) | Wilkinson-Rogers formula parser, contrasts, B-spline/natural spline bases |
| `stats` | via `domain` | [`so-stats`](https://docs.rs/so-stats) | Descriptive stats, hypothesis tests, multiple testing, FFT KDE, resampling, conformal |
| `reg` | via `domain` | [`so-reg`](https://docs.rs/so-reg) | OLS/WLS/GLS, HC0-HC4/HAC/CR2, GLM/GEE, discrete choice, QuantReg, LMM/GLMM, GAM |
| `panel` | via `domain` | [`so-panel`](https://docs.rs/so-panel) | HDFE FE/RE/Dynamic GMM, 2SLS/LIML/GMM/CUE IV, SUR/3SLS, staggered DiD, SDID, RDD |
| `tsa` | via `domain` | [`so-tsa`](https://docs.rs/so-tsa) | Kalman state-space, ARIMA/SARIMAX/ETS, VAR/SVAR/VECM, Markov-Switching, GARCH/DCC |
| `learners` | via `domain` | [`so-learners`](https://docs.rs/so-learners) | Pure-Rust CART, Honest RF, GRF (Causal/Quantile/IV), 256-bin Histogram GBDT |
| `causal` | via `domain` | [`so-causal`](https://docs.rs/so-causal) | SCM/ADMG Shpitser-Pearl ID, DoWhy refuters, IPW/AIPW/TMLE, DoubleML, CATE, PolicyTree |
| `survival` | via `domain` | [`so-survival`](https://docs.rs/so-survival) | Kaplan-Meier, Nelson-Aalen, Cox PH & time-varying, AFT, Royston-Parmar, Fine-Gray |
| `multivar` | via `domain` | [`so-multivar`](https://docs.rs/so-multivar) | PCA/PPCA/SparsePCA, EFA, CCA, lavaan-style SEM, MANOVA, GMM, glasso, copulas, EVT |
| `bayes` | via `domain` | [`so-bayes`](https://docs.rs/so-bayes) | PPL, NUTS/HMC/Slice/MH, ADVI, Pathfinder, Laplace, SMC, ArviZ diagnostics & PSIS-LOO |

## Documentation & Links

- **API Documentation:** <https://docs.rs/statoxide>
- **Repository & User Guides:** <https://github.com/EthanNOV56/StatOxide>
- **Changelog:** <https://github.com/EthanNOV56/StatOxide/blob/main/CHANGELOG.md>
- **Python Bindings (`pip install statoxide`):** <https://pypi.org/project/statoxide/>

## License

Dual-licensed under either:

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE))
- MIT License ([LICENSE-MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT))

at your option.
