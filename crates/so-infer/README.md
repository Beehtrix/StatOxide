# so-infer

Composable first-order statistical inference kernel for [StatOxide](https://github.com/EthanNOV56/StatOxide).

> **Development status:** Pre-release kernel implementation (AutoInference Steps 1–2: sample identity, row selections, signed scalar contributions, full scalar arithmetic, random-denominator stability checks, and HC0/CR0 pointwise normal inference and audit explanations). Not yet published to crates.io.

## Scope (Current Slice)

- **Root sample identity (`Sample`, `Rows`):** unique integer unit keys, optional one-way cluster coding, explicit selection/reordering (`Sample::select`) and composable masking (`Rows::filter`), with private allocation identity (`Clone` preserves identity; distinct `Sample::new` calls never share identity).
- **Signed scalar contributions (`Estimate`, `LeafInfo`, `Cr0Restriction`):** validated leaf construction (`Estimate::from_contributions`) with $O(1)$ shared immutable cloning, bounded composite labels, explicit declared support separate from numerical zeros, exact/compensated centering residuals, and deferred producer CR0 restrictions.
- **Eager first-order scalar arithmetic:** unary negation, addition, subtraction, multiplication, division, and mixed finite-constant operations (`try_add_const`, `try_sub_const`, `try_rsub_const`, `try_mul_const`, `try_div_const`, `try_rdiv_const`) preserving shared sample identity, support unions, and object-identity-deduplicated random denominators.
- **Pointwise normal inference & audit trail (`Estimate::infer`, `Estimate::explain`):** raw HC0 and one-way CR0 reductions with catastrophic-cancellation protection, inclusive random-denominator stability gating (`UnstableDenominator`), confirmed exact-zero degeneracy (`Degenerate`), extreme-tail `so-special` quantile/survival handling, and structured explanations without raw IDs or outcome data.

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
