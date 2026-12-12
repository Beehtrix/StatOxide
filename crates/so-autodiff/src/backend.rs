//! Extensible compute backend abstraction for evaluating [`CompiledGraph`]
//! values, reverse-mode gradients, and Forward-over-Reverse HVPs.
//!
//! [`CpuBackend`] provides a zero-overhead default CPU implementation while
//! preserving a clean seam for optional future SIMD/GPU accelerator backends
//! without introducing extra dependencies into `so-autodiff`.

use so_core::SoResult;

use crate::graph::{CompiledGraph, EvalWorkspace};

/// Execution backend for compiled automatic differentiation graphs.
pub trait ComputeBackend: Send + Sync {
    /// Human-readable backend name (e.g., `"cpu"`).
    fn name(&self) -> &'static str;

    /// Evaluate the scalar objective value $f(x)$.
    ///
    /// # Errors
    ///
    /// Propagates validation, domain, or numerical stability errors from graph evaluation.
    fn eval_value(
        &self,
        graph: &CompiledGraph,
        params: &[f64],
        ws: &mut EvalWorkspace,
    ) -> SoResult<f64>;

    /// Evaluate the scalar objective value and exact gradient $\bigl(f(x), \nabla f(x)\bigr)$.
    ///
    /// # Errors
    ///
    /// Propagates validation, domain, or numerical stability errors from graph evaluation.
    fn eval_value_and_grad<'a>(
        &self,
        graph: &CompiledGraph,
        params: &[f64],
        ws: &'a mut EvalWorkspace,
    ) -> SoResult<(f64, &'a [f64])>;

    /// Evaluate objective value, gradient, and exact Hessian-Vector Product
    /// $\bigl(f(x), \nabla f(x), \nabla^2 f(x)\, v\bigr)$.
    ///
    /// # Errors
    ///
    /// Propagates validation, domain, or numerical stability errors from graph evaluation.
    fn eval_hvp<'a>(
        &self,
        graph: &CompiledGraph,
        params: &[f64],
        tangent: &[f64],
        ws: &'a mut EvalWorkspace,
    ) -> SoResult<(f64, &'a [f64], &'a [f64])>;
}

/// Zero-overhead default CPU compute backend delegating directly to [`CompiledGraph`].
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuBackend;

impl CpuBackend {
    /// Construct a new zero-overhead CPU compute backend.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ComputeBackend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn eval_value(
        &self,
        graph: &CompiledGraph,
        params: &[f64],
        ws: &mut EvalWorkspace,
    ) -> SoResult<f64> {
        graph.eval_value(params, ws)
    }

    fn eval_value_and_grad<'a>(
        &self,
        graph: &CompiledGraph,
        params: &[f64],
        ws: &'a mut EvalWorkspace,
    ) -> SoResult<(f64, &'a [f64])> {
        graph.eval_value_and_grad(params, ws)
    }

    fn eval_hvp<'a>(
        &self,
        graph: &CompiledGraph,
        params: &[f64],
        tangent: &[f64],
        ws: &'a mut EvalWorkspace,
    ) -> SoResult<(f64, &'a [f64], &'a [f64])> {
        graph.eval_hvp(params, tangent, ws)
    }
}
