//! Pure-Rust R-to-Rust statistical compiler and golden oracle verification suite
//! for **StatOxide**.
//!
//! `so-r2` translates unmodified numerical and statistical R reference estimators
//! paired with a runnable usage script into readable, `#![forbid(unsafe_code)]`,
//! panic-free StatOxide Rust modules (`SoResult<T>`, zero `unwrap()`), lowers
//! unannotated `optim(..., gr = NULL)` objectives into analytical `so-autodiff`
//! gradients (`GraphBuilder` / `Dual`) wired into `so-optim`, and generates
//! standalone R-oracle parity tests.
//!
//! # Five-Stage Pipeline
//!
//! 1. [`tracer`]: Zero-annotation sandboxed `Rscript --vanilla` runtime tracer capturing
//!    types, dimensions, named `list(...)` schemas, and 17-digit IEEE-754 golden outputs.
//! 2. [`lexer`] & [`parser`]: Pure-Rust span-tracked R lexer and Pratt/recursive-descent parser.
//! 3. [`ir`]: Hybrid runtime-trace + static-AST type resolver and typed statistical IR.
//! 4. [`autodiff_pass`]: Differentiability audit and `so-autodiff` lowering pass.
//! 5. [`codegen`]: Idiomatic Rust module and golden parity test generator.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

use std::io::Write as _;
use std::process::{Command, Stdio};

pub mod autodiff_pass;
pub mod codegen;
pub mod error;
pub mod ir;
pub mod lexer;
pub mod parser;
pub mod tracer;

pub use autodiff_pass::{AutodiffMode, AutodiffPassReport, run_autodiff_pass};
pub use codegen::{CodegenConfig, GeneratedArtifact, emit_rust_module, format_f64_lit};
pub use error::{DiagnosticCode, DiagnosticSeverity, SoR2Diagnostic, SoR2Error, Span};
pub use ir::{
    AdLoweringPlan, BinaryMathOp, DistEvalKind, DistFamily, IrBinOp, IrClosure, IrExpr, IrExprKind,
    IrFunction, IrModule, IrParam, IrStmt, IrStruct, IrType, LinAlgOp, OptimMethod, OptimOp,
    ReduceOp, TypeOverrides, UnaryMathOp, lower_to_ir, to_pascal_case, to_rust_ident,
};
pub use lexer::{Token, TokenKind, lex_r};
pub use parser::{
    RArg, RBinOp, RExpr, RIndexArg, RModule, RParam, RStmt, RUnaryOp, parse_r_source,
};
pub use tracer::{
    TRACE_SCHEMA_VERSION, TraceArtifact, TraceMetadata, TracedCall, TracedFloat, TracedValue,
    TracerConfig, trace_r_script, trace_r_sources,
};

/// Run Stages 2–5 completely offline to compile R estimator `source` against a captured
/// [`TraceArtifact`] into a [`GeneratedArtifact`].
///
/// # Errors
///
/// Returns `Vec<SoR2Diagnostic>` if parsing (`E006`), IR lowering (`E001`–`E005`),
/// or required AD lowering (`E004`) encounters any hard diagnostic error.
pub fn compile_r_to_rust(
    source: &str,
    filename: &str,
    trace: &TraceArtifact,
    cfg: &CodegenConfig,
) -> Result<GeneratedArtifact, Vec<SoR2Diagnostic>> {
    let ast = parse_r_source(source, filename)?;
    let mut ir_mod = lower_to_ir(&ast, source, trace, &cfg.overrides)?;
    let ad_report = run_autodiff_pass(&mut ir_mod, source, cfg.ad_mode, cfg.require_ad)?;
    ir_mod.warnings.extend(ad_report.warnings);
    if cfg.emit_infer_adapter {
        codegen::validate_infer_adapters(&ir_mod, source, trace, cfg)?;
    }

    let mut artifact = emit_rust_module(&ir_mod, trace, cfg, ad_report.strategy_used);
    if cfg.run_rustfmt {
        if let Some(formatted) = try_rustfmt(&artifact.rust_source) {
            artifact.rust_source = formatted;
        }
        if let Some(formatted) = try_rustfmt(&artifact.oracle_test_source) {
            artifact.oracle_test_source = formatted;
        }
    }
    Ok(artifact)
}

/// Format Rust source code through `rustfmt` if available on `PATH`, returning `None` on failure.
fn try_rustfmt(code: &str) -> Option<String> {
    let mut child = Command::new("rustfmt")
        .arg("--edition")
        .arg("2024")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(code.as_bytes()).ok()?;
    }
    let output = child.wait_with_output().ok()?;
    if output.status.success() {
        String::from_utf8(output.stdout).ok()
    } else {
        None
    }
}
