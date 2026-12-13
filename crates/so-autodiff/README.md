# so-autodiff

[![Crates.io](https://img.shields.io/crates/v/so-autodiff.svg)](https://crates.io/crates/so-autodiff)
[![docs.rs](https://docs.rs/so-autodiff/badge.svg)](https://docs.rs/so-autodiff)

First-principles forward-mode dual/hyper-dual numbers and compiled static reverse-mode automatic differentiation graph for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Capabilities

- **Forward-mode AD (`Dual`, `HyperDual`):** exact first- and second-order directional derivatives for scalar and multivariate objectives.
- **Static compiled reverse-mode graph (`GraphBuilder`, `CompiledGraph`, `EvalWorkspace`):** build once, compile to a flat tape, and evaluate exact values and reverse-mode gradients with zero heap allocation per leapfrog or optimizer step.
- **Statistical primitives:** differentiable `exp`, `ln`, `ln_1p`, `lgamma`, `expit`, `softplus`, `logit`, `logsumexp`, fused linear-algebra and log-density nodes.

## Usage

```toml
[dependencies]
so-autodiff = "0.4.0"
```

## Documentation

- API docs: <https://docs.rs/so-autodiff>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
