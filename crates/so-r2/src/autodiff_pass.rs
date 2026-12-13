//! Stage 4: Automatic Differentiation Lowering Pass for `optim(..., gr = NULL)`.
//!
//! Audits every optimization objective lacking a user-supplied analytical gradient,
//! verifies objective purity and differentiability against StatOxide's `so-autodiff`
//! operators, and assigns either compiled static reverse-mode `so_autodiff::GraphBuilder`
//! (`AdLoweringPlan::ReverseGraph`), forward-mode `so_autodiff::Dual`
//! (`AdLoweringPlan::ForwardDual`), or `so_optim::FiniteDiffObjective` fallback
//! (`AdLoweringPlan::FiniteDiffFallback` + `W001`, or hard `E004` when `require_ad` is set).

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::error::{DiagnosticCode, SoR2Diagnostic, Span};
use crate::ir::{
    AdLoweringPlan, BinaryMathOp, DistEvalKind, DistFamily, IrClosure, IrExpr, IrExprKind,
    IrModule, IrStmt, LinAlgOp, OptimOp, ReduceOp, UnaryMathOp,
};

/// Requested automatic differentiation strategy for `optim(..., gr = NULL)` calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AutodiffMode {
    /// Automatically choose compiled reverse-mode `GraphBuilder` for static/vectorized
    /// objectives and forward-mode `Dual` for piecewise-smooth branching objectives.
    #[default]
    Auto,
    /// Force forward-mode `so_autodiff::Dual` (`forward_grad`).
    ForwardDual,
    /// Force static compiled reverse-mode `so_autodiff::GraphBuilder` (`CompiledGraph`).
    ReverseGraph,
    /// Disable analytical AD and wrap with `so_optim::FiniteDiffObjective`.
    FiniteDiff,
}

impl AutodiffMode {
    /// Parse a CLI `--ad-mode` flag value.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "forward" | "dual" | "forward_dual" => Some(Self::ForwardDual),
            "reverse" | "graph" | "reverse_graph" => Some(Self::ReverseGraph),
            "fd" | "finite_diff" | "finitediff" => Some(Self::FiniteDiff),
            _ => None,
        }
    }
}

/// Summary returned by [`run_autodiff_pass`].
#[derive(Debug, Clone, Default)]
pub struct AutodiffPassReport {
    /// Primary analytical/FD strategy selected across `optim()` calls, if any existed.
    pub strategy_used: Option<AutodiffMode>,
    /// Non-fatal warnings (e.g. `W001` on finite-difference fallback).
    pub warnings: Vec<SoR2Diagnostic>,
}

/// Audit result for a single objective closure.
#[derive(Debug, Clone)]
struct DiffAudit {
    reverse_ok: bool,
    forward_ok: bool,
    reverse_blocker: Option<(Span, String)>,
    forward_blocker: Option<(Span, String)>,
}

impl DiffAudit {
    const fn new() -> Self {
        Self {
            reverse_ok: true,
            forward_ok: true,
            reverse_blocker: None,
            forward_blocker: None,
        }
    }

    fn block_reverse(&mut self, span: Span, reason: impl Into<String>) {
        if self.reverse_ok {
            self.reverse_ok = false;
            self.reverse_blocker = Some((span, reason.into()));
        }
    }

    fn block_both(&mut self, span: Span, reason: impl Into<String>) {
        let msg = reason.into();
        if self.reverse_ok {
            self.reverse_ok = false;
            self.reverse_blocker = Some((span, msg.clone()));
        }
        if self.forward_ok {
            self.forward_ok = false;
            self.forward_blocker = Some((span, msg));
        }
    }
}

/// Run Stage 4 autodiff analysis and lowering assignment across `module`.
///
/// # Errors
///
/// Returns `Vec<SoR2Diagnostic>` (`E004`) if `require_ad` is `true` and an `optim()`
/// objective contains a non-differentiable construct.
pub fn run_autodiff_pass(
    module: &mut IrModule,
    source: &str,
    mode: AutodiffMode,
    require_ad: bool,
) -> Result<AutodiffPassReport, Vec<SoR2Diagnostic>> {
    let filename = module.filename.clone();
    let mut ctx = AdPassCtx {
        source,
        filename: &filename,
        mode,
        require_ad,
        strategy_used: None,
        warnings: Vec::new(),
        errors: Vec::new(),
    };

    for func in &mut module.functions {
        ctx.visit_stmts(&mut func.body);
        if let Some(ret) = &mut func.return_expr {
            ctx.visit_expr(ret);
        }
    }

    if ctx.errors.is_empty() {
        Ok(AutodiffPassReport {
            strategy_used: ctx.strategy_used,
            warnings: ctx.warnings,
        })
    } else {
        Err(ctx.errors)
    }
}

struct AdPassCtx<'a> {
    source: &'a str,
    filename: &'a str,
    mode: AutodiffMode,
    require_ad: bool,
    strategy_used: Option<AutodiffMode>,
    warnings: Vec<SoR2Diagnostic>,
    errors: Vec<SoR2Diagnostic>,
}

impl AdPassCtx<'_> {
    fn visit_stmts(&mut self, stmts: &mut [IrStmt]) {
        for stmt in stmts {
            match stmt {
                IrStmt::Let { value, .. } | IrStmt::Assign { value, .. } | IrStmt::Expr(value) => {
                    self.visit_expr(value);
                }
                IrStmt::AssignVecElem1To0 { index, value, .. } => {
                    self.visit_expr(index);
                    self.visit_expr(value);
                }
                IrStmt::AssignMatElem1To0 {
                    row, col, value, ..
                } => {
                    self.visit_expr(row);
                    self.visit_expr(col);
                    self.visit_expr(value);
                }
                IrStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.visit_expr(cond);
                    self.visit_stmts(then_body);
                    self.visit_stmts(else_body);
                }
                IrStmt::ForRange {
                    start, end, body, ..
                } => {
                    self.visit_expr(start);
                    self.visit_expr(end);
                    self.visit_stmts(body);
                }
                IrStmt::While { cond, body } => {
                    self.visit_expr(cond);
                    self.visit_stmts(body);
                }
                IrStmt::Return(Some(e)) => self.visit_expr(e),
                IrStmt::Return(None) | IrStmt::Break | IrStmt::Continue => {}
            }
        }
    }

    fn visit_expr(&mut self, expr: &mut IrExpr) {
        match &mut expr.kind {
            IrExprKind::Optim(opt) => {
                self.visit_expr(&mut opt.par_init);
                if let Some(lo) = &mut opt.lower {
                    self.visit_expr(lo);
                }
                if let Some(hi) = &mut opt.upper {
                    self.visit_expr(hi);
                }
                self.lower_optim_ad(opt);
            }
            IrExprKind::Neg(a)
            | IrExprKind::Not(a)
            | IrExprKind::CastF64(a)
            | IrExprKind::AsVecF64(a)
            | IrExprKind::UnaryMath { arg: a, .. }
            | IrExprKind::Reduce { arg: a, .. }
            | IrExprKind::ZerosVec(a)
            | IrExprKind::FieldAccess { target: a, .. } => self.visit_expr(a),
            IrExprKind::Binary { lhs, rhs, .. }
            | IrExprKind::BinaryMath { lhs, rhs, .. }
            | IrExprKind::Rep {
                value: lhs,
                times: rhs,
            }
            | IrExprKind::IndexVec1To0 {
                target: lhs,
                index: rhs,
            }
            | IrExprKind::IndexMatCol1To0 {
                target: lhs,
                col: rhs,
            }
            | IrExprKind::IndexMatRow1To0 {
                target: lhs,
                row: rhs,
            } => {
                self.visit_expr(lhs);
                self.visit_expr(rhs);
            }
            IrExprKind::IndexMatElem1To0 { target, row, col } => {
                self.visit_expr(target);
                self.visit_expr(row);
                self.visit_expr(col);
            }
            IrExprKind::IfElse { cond, yes, no } => {
                self.visit_expr(cond);
                self.visit_expr(yes);
                self.visit_expr(no);
            }
            IrExprKind::IfExpr {
                cond,
                then_expr,
                else_expr,
            } => {
                self.visit_expr(cond);
                self.visit_expr(then_expr);
                self.visit_expr(else_expr);
            }
            IrExprKind::VecConcat(items) | IrExprKind::UserCall { args: items, .. } => {
                for it in items {
                    self.visit_expr(it);
                }
            }
            IrExprKind::StructInit { fields, .. } => {
                for (_, v) in fields {
                    self.visit_expr(v);
                }
            }
            IrExprKind::Dist { x, .. } => self.visit_expr(x),
            IrExprKind::LinAlg(la) => self.visit_linalg(la),
            IrExprKind::Uniroot { lower, upper, .. }
            | IrExprKind::Optimize1d { lower, upper, .. } => {
                self.visit_expr(lower);
                self.visit_expr(upper);
            }
            IrExprKind::Float(_)
            | IrExprKind::Int(_)
            | IrExprKind::Bool(_)
            | IrExprKind::Str(_)
            | IrExprKind::Var(_) => {}
        }
    }

    fn visit_linalg(&mut self, la: &mut LinAlgOp) {
        match la {
            LinAlgOp::MatMul(a, b)
            | LinAlgOp::MatVecMul(a, b)
            | LinAlgOp::Dot(a, b)
            | LinAlgOp::CrossprodMatVec(a, b)
            | LinAlgOp::CrossprodMatMat(a, b)
            | LinAlgOp::TcrossprodMatMat(a, b)
            | LinAlgOp::SolveVec(a, b)
            | LinAlgOp::SolveMat(a, b)
            | LinAlgOp::QrSolve(a, b)
            | LinAlgOp::QrObjSolve(a, b)
            | LinAlgOp::DiagScaledIdentity(a, b)
            | LinAlgOp::Outer(a, b) => {
                self.visit_expr(a);
                self.visit_expr(b);
            }
            LinAlgOp::Transpose(a)
            | LinAlgOp::CrossprodSelf(a)
            | LinAlgOp::TcrossprodSelf(a)
            | LinAlgOp::Inverse(a)
            | LinAlgOp::CholUpper(a)
            | LinAlgOp::QrFactor(a)
            | LinAlgOp::Svd(a)
            | LinAlgOp::DiagIdentity(a)
            | LinAlgOp::DiagFromVec(a)
            | LinAlgOp::DiagExtract(a)
            | LinAlgOp::Nrow(a)
            | LinAlgOp::Ncol(a)
            | LinAlgOp::Length(a)
            | LinAlgOp::RowSums(a)
            | LinAlgOp::ColSums(a)
            | LinAlgOp::RowMeans(a)
            | LinAlgOp::ColMeans(a)
            | LinAlgOp::Det(a)
            | LinAlgOp::LogAbsDet(a)
            | LinAlgOp::Trace(a)
            | LinAlgOp::L2Norm(a) => self.visit_expr(a),
            LinAlgOp::MatrixCtor {
                data, nrow, ncol, ..
            } => {
                self.visit_expr(data);
                self.visit_expr(nrow);
                self.visit_expr(ncol);
            }
        }
    }

    fn lower_optim_ad(&mut self, opt: &mut OptimOp) {
        if opt.ad_plan != AdLoweringPlan::Pending {
            return;
        }

        let audit = audit_closure(&opt.objective);

        match self.mode {
            AutodiffMode::FiniteDiff => {
                if self.require_ad {
                    self.errors.push(SoR2Diagnostic::new(
                        DiagnosticCode::E004,
                        "`--require-ad` conflicts with `--ad-mode=fd`",
                        self.filename,
                        opt.span,
                        self.source,
                        Some("select `--ad-mode=auto`, `reverse`, or `forward`".to_owned()),
                    ));
                    return;
                }
                opt.ad_plan = AdLoweringPlan::FiniteDiffFallback;
                self.strategy_used = Some(AutodiffMode::FiniteDiff);
            }
            AutodiffMode::ReverseGraph => {
                if audit.reverse_ok {
                    opt.ad_plan = AdLoweringPlan::ReverseGraph;
                    self.strategy_used = Some(AutodiffMode::ReverseGraph);
                } else {
                    let (sp, reason) = audit.reverse_blocker.unwrap_or((
                        opt.span,
                        "objective is not compatible with static reverse-mode graph".to_owned(),
                    ));
                    if self.require_ad {
                        self.errors.push(SoR2Diagnostic::new(
                            DiagnosticCode::E004,
                            format!("cannot lower `optim()` objective to reverse-mode AD graph: {reason}"),
                            self.filename,
                            sp,
                            self.source,
                            Some("rewrite using smooth differentiable primitives or use `--ad-mode=forward`".to_owned()),
                        ));
                    } else {
                        self.warnings.push(SoR2Diagnostic::new(
                            DiagnosticCode::W001,
                            format!("reverse-mode AD unavailable ({reason}); falling back to finite differences"),
                            self.filename,
                            sp,
                            self.source,
                            Some("pass `--ad-mode=forward` if the objective is piecewise smooth".to_owned()),
                        ));
                        opt.ad_plan = AdLoweringPlan::FiniteDiffFallback;
                        self.strategy_used = Some(AutodiffMode::FiniteDiff);
                    }
                }
            }
            AutodiffMode::ForwardDual => {
                if audit.forward_ok {
                    opt.ad_plan = AdLoweringPlan::ForwardDual;
                    self.strategy_used = Some(AutodiffMode::ForwardDual);
                } else {
                    let (sp, reason) = audit.forward_blocker.unwrap_or((
                        opt.span,
                        "objective contains non-differentiable construct".to_owned(),
                    ));
                    if self.require_ad {
                        self.errors.push(SoR2Diagnostic::new(
                            DiagnosticCode::E004,
                            format!("cannot lower `optim()` objective to forward-mode Dual AD: {reason}"),
                            self.filename,
                            sp,
                            self.source,
                            Some("remove discrete/non-differentiable calls from the objective or supply `gr`".to_owned()),
                        ));
                    } else {
                        self.warnings.push(SoR2Diagnostic::new(
                            DiagnosticCode::W001,
                            format!("analytical AD unavailable ({reason}); falling back to finite differences"),
                            self.filename,
                            sp,
                            self.source,
                            None,
                        ));
                        opt.ad_plan = AdLoweringPlan::FiniteDiffFallback;
                        self.strategy_used = Some(AutodiffMode::FiniteDiff);
                    }
                }
            }
            AutodiffMode::Auto => {
                if audit.reverse_ok {
                    opt.ad_plan = AdLoweringPlan::ReverseGraph;
                    self.strategy_used = Some(AutodiffMode::ReverseGraph);
                } else if audit.forward_ok {
                    opt.ad_plan = AdLoweringPlan::ForwardDual;
                    self.strategy_used = Some(AutodiffMode::ForwardDual);
                } else {
                    let (sp, reason) = audit.forward_blocker.or(audit.reverse_blocker).unwrap_or((
                        opt.span,
                        "non-differentiable operation in objective".to_owned(),
                    ));
                    if self.require_ad {
                        self.errors.push(SoR2Diagnostic::new(
                            DiagnosticCode::E004,
                            format!("non-differentiable construct in `optim()` objective: {reason}"),
                            self.filename,
                            sp,
                            self.source,
                            Some("replace non-differentiable calls with smooth equivalents or supply an explicit `gr` function".to_owned()),
                        ));
                    } else {
                        self.warnings.push(SoR2Diagnostic::new(
                            DiagnosticCode::W001,
                            format!("objective contains non-differentiable construct ({reason}); falling back to `FiniteDiffObjective`"),
                            self.filename,
                            sp,
                            self.source,
                            Some("rewrite with smooth operations to unlock exact analytical `so-autodiff` gradients".to_owned()),
                        ));
                        opt.ad_plan = AdLoweringPlan::FiniteDiffFallback;
                        self.strategy_used = Some(AutodiffMode::FiniteDiff);
                    }
                }
            }
        }
    }
}

/// Audit a closure body and return expression for reverse-mode (`GraphBuilder`) and
/// forward-mode (`Dual`) differentiability.
fn audit_closure(closure: &IrClosure) -> DiffAudit {
    let mut audit = DiffAudit::new();
    let mut active: HashSet<String> = HashSet::new();
    active.insert(closure.param_name.clone());

    audit_stmts(&closure.body, &mut active, &mut audit);
    let _ = audit_expr(&closure.return_expr, &active, &mut audit);
    audit
}

fn audit_stmts(stmts: &[IrStmt], active: &mut HashSet<String>, audit: &mut DiffAudit) {
    for stmt in stmts {
        match stmt {
            IrStmt::Let { name, value, .. } | IrStmt::Assign { name, value } => {
                let is_act = audit_expr(value, active, audit);
                if is_act {
                    active.insert(name.clone());
                }
            }
            IrStmt::AssignVecElem1To0 {
                target,
                index,
                value,
            } => {
                if audit_expr(index, active, audit) {
                    audit.block_both(
                        index.span,
                        "parameter-dependent vector index is not differentiable",
                    );
                }
                if audit_expr(value, active, audit) {
                    active.insert(target.clone());
                }
            }
            IrStmt::AssignMatElem1To0 {
                target,
                row,
                col,
                value,
            } => {
                if audit_expr(row, active, audit) || audit_expr(col, active, audit) {
                    audit.block_both(
                        row.span,
                        "parameter-dependent matrix index is not differentiable",
                    );
                }
                if audit_expr(value, active, audit) {
                    active.insert(target.clone());
                }
            }
            IrStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_act = audit_expr(cond, active, audit);
                if cond_act {
                    audit.block_reverse(
                        cond.span,
                        "parameter-dependent `if` branch requires forward-mode `Dual` AD",
                    );
                }
                audit_stmts(then_body, active, audit);
                audit_stmts(else_body, active, audit);
            }
            IrStmt::ForRange {
                start, end, body, ..
            } => {
                if audit_expr(start, active, audit) || audit_expr(end, active, audit) {
                    audit.block_both(
                        start.span,
                        "parameter-dependent loop bounds are not differentiable",
                    );
                }
                audit_stmts(body, active, audit);
            }
            IrStmt::While { cond, body } => {
                if audit_expr(cond, active, audit) {
                    audit.block_reverse(
                        cond.span,
                        "parameter-dependent `while` loop requires forward-mode `Dual` AD",
                    );
                }
                audit_stmts(body, active, audit);
            }
            IrStmt::Return(Some(e)) | IrStmt::Expr(e) => {
                let _ = audit_expr(e, active, audit);
            }
            IrStmt::Return(None) | IrStmt::Break | IrStmt::Continue => {}
        }
    }
}

/// Inspect `expr`, update `audit` if any non-differentiable active op is found,
/// and return `true` if `expr` depends on the optimization parameter vector.
fn audit_expr(expr: &IrExpr, active: &HashSet<String>, audit: &mut DiffAudit) -> bool {
    match &expr.kind {
        IrExprKind::Float(_) | IrExprKind::Int(_) | IrExprKind::Bool(_) | IrExprKind::Str(_) => {
            false
        }
        IrExprKind::Var(name) => active.contains(name),
        IrExprKind::Neg(a) | IrExprKind::CastF64(a) | IrExprKind::AsVecF64(a) => {
            audit_expr(a, active, audit)
        }
        IrExprKind::Not(a) => {
            let act = audit_expr(a, active, audit);
            if act {
                audit.block_both(
                    expr.span,
                    "boolean negation of parameter-dependent expression",
                );
            }
            act
        }
        IrExprKind::Binary { op, lhs, rhs } => {
            let la = audit_expr(lhs, active, audit);
            let ra = audit_expr(rhs, active, audit);
            if la || ra {
                use crate::ir::IrBinOp;
                match op {
                    IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul | IrBinOp::Div | IrBinOp::Pow => {}
                    IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
                        audit.block_reverse(
                            expr.span,
                            "parameter-dependent inequality comparison requires forward-mode `Dual` AD",
                        );
                    }
                    IrBinOp::Mod | IrBinOp::Eq | IrBinOp::Ne | IrBinOp::And | IrBinOp::Or => {
                        audit.block_both(
                            expr.span,
                            format!("operator `{op:?}` is not differentiable with respect to optimization parameters"),
                        );
                    }
                }
            }
            la || ra
        }
        IrExprKind::UnaryMath { op, arg } => {
            let act = audit_expr(arg, active, audit);
            if act {
                match op {
                    UnaryMathOp::Abs
                    | UnaryMathOp::Sqrt
                    | UnaryMathOp::Exp
                    | UnaryMathOp::Ln
                    | UnaryMathOp::Ln1p
                    | UnaryMathOp::Expm1
                    | UnaryMathOp::Sin
                    | UnaryMathOp::Cos
                    | UnaryMathOp::Tanh
                    | UnaryMathOp::Expit
                    | UnaryMathOp::Logit
                    | UnaryMathOp::Softplus
                    | UnaryMathOp::Lgamma => {}
                    UnaryMathOp::Tan | UnaryMathOp::Digamma => {
                        audit.block_reverse(
                            expr.span,
                            format!("`{op:?}` is supported in forward-mode `Dual` AD"),
                        );
                    }
                    UnaryMathOp::Tgamma
                    | UnaryMathOp::Trigamma
                    | UnaryMathOp::Floor
                    | UnaryMathOp::Ceil
                    | UnaryMathOp::Round
                    | UnaryMathOp::Sign => {
                        audit.block_both(
                            expr.span,
                            format!("`{op:?}` is not differentiable in `so-autodiff`"),
                        );
                    }
                }
            }
            act
        }
        IrExprKind::BinaryMath { op, lhs, rhs } => {
            let la = audit_expr(lhs, active, audit);
            let ra = audit_expr(rhs, active, audit);
            if la || ra {
                match op {
                    BinaryMathOp::Pmax | BinaryMathOp::Pmin => {
                        audit.block_reverse(
                            expr.span,
                            format!(
                                "`{op:?}` on active parameters requires forward-mode `Dual` AD"
                            ),
                        );
                    }
                    BinaryMathOp::Beta | BinaryMathOp::Lbeta | BinaryMathOp::Polygamma => {
                        audit.block_both(
                            expr.span,
                            format!("`{op:?}` is not differentiable in `so-autodiff`"),
                        );
                    }
                }
            }
            la || ra
        }
        IrExprKind::Reduce { op, arg } => {
            let act = audit_expr(arg, active, audit);
            if act {
                match op {
                    ReduceOp::Sum | ReduceOp::Mean | ReduceOp::LogSumExp => {}
                    ReduceOp::Var | ReduceOp::Sd | ReduceOp::Prod => {
                        audit.block_reverse(
                            expr.span,
                            format!("reduction `{op:?}` requires forward-mode `Dual` AD"),
                        );
                    }
                    ReduceOp::Min | ReduceOp::Max => {
                        audit.block_both(
                            expr.span,
                            format!("non-smooth reduction `{op:?}` is not differentiable"),
                        );
                    }
                }
            }
            act
        }
        IrExprKind::LinAlg(la) => audit_linalg(la, expr.span, active, audit),
        IrExprKind::Dist {
            family, eval, x, ..
        } => {
            let xa = audit_expr(x, active, audit);
            match family {
                DistFamily::Normal { mean, sd } => {
                    let ma = audit_expr(mean, active, audit);
                    let sa = audit_expr(sd, active, audit);
                    let any = xa || ma || sa;
                    if any {
                        match eval {
                            DistEvalKind::LogPdf
                            | DistEvalKind::LogCdf
                            | DistEvalKind::LogSf
                            | DistEvalKind::Cdf
                            | DistEvalKind::Sf => {}
                            DistEvalKind::Pdf => {}
                            DistEvalKind::Ppf | DistEvalKind::Isf => {
                                audit.block_both(
                                    expr.span,
                                    "quantile function `qnorm` is not differentiable in `so-autodiff`",
                                );
                            }
                        }
                    }
                    any
                }
                _ => {
                    if xa {
                        audit.block_both(
                            expr.span,
                            "non-Normal distribution density/CDF inside AD objective is not yet lowered to `so-autodiff`",
                        );
                    }
                    xa
                }
            }
        }
        IrExprKind::IfElse { cond, yes, no } => {
            let ca = audit_expr(cond, active, audit);
            let ya = audit_expr(yes, active, audit);
            let na = audit_expr(no, active, audit);
            if ca {
                audit.block_reverse(
                    expr.span,
                    "`ifelse(...)` with parameter-dependent condition requires forward-mode `Dual` AD",
                );
            }
            ca || ya || na
        }
        IrExprKind::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            let ca = audit_expr(cond, active, audit);
            let ta = audit_expr(then_expr, active, audit);
            let ea = audit_expr(else_expr, active, audit);
            if ca {
                audit.block_reverse(
                    expr.span,
                    "parameter-dependent `if/else` expression requires forward-mode `Dual` AD",
                );
            }
            ca || ta || ea
        }
        IrExprKind::IndexVec1To0 { target, index } => {
            let ta = audit_expr(target, active, audit);
            let ia = audit_expr(index, active, audit);
            if ia {
                audit.block_both(
                    index.span,
                    "parameter-dependent vector index is not differentiable",
                );
            }
            ta
        }
        IrExprKind::IndexMatElem1To0 { target, row, col } => {
            let ta = audit_expr(target, active, audit);
            let ra = audit_expr(row, active, audit);
            let ca = audit_expr(col, active, audit);
            if ra || ca {
                audit.block_both(
                    expr.span,
                    "parameter-dependent matrix index is not differentiable",
                );
            }
            ta
        }
        IrExprKind::IndexMatCol1To0 { target, col } => {
            let ta = audit_expr(target, active, audit);
            if audit_expr(col, active, audit) {
                audit.block_both(
                    col.span,
                    "parameter-dependent column index is not differentiable",
                );
            }
            ta
        }
        IrExprKind::IndexMatRow1To0 { target, row } => {
            let ta = audit_expr(target, active, audit);
            if audit_expr(row, active, audit) {
                audit.block_both(
                    row.span,
                    "parameter-dependent row index is not differentiable",
                );
            }
            ta
        }
        IrExprKind::VecConcat(items) => items.iter().any(|it| audit_expr(it, active, audit)),
        IrExprKind::Rep { value, times } => {
            let va = audit_expr(value, active, audit);
            if audit_expr(times, active, audit) {
                audit.block_both(
                    times.span,
                    "parameter-dependent `rep` length is not differentiable",
                );
            }
            va
        }
        IrExprKind::ZerosVec(n) => {
            if audit_expr(n, active, audit) {
                audit.block_both(
                    n.span,
                    "parameter-dependent vector allocation length is not differentiable",
                );
            }
            false
        }
        IrExprKind::FieldAccess { target, .. } => audit_expr(target, active, audit),
        IrExprKind::StructInit { fields, .. } => {
            fields.iter().any(|(_, e)| audit_expr(e, active, audit))
        }
        IrExprKind::UserCall { args, .. } => {
            let any = args.iter().any(|a| audit_expr(a, active, audit));
            if any {
                audit.block_both(
                    expr.span,
                    "calling external helper function on active parameters inside `optim()` is not inlined for AD",
                );
            }
            any
        }
        IrExprKind::Optim(_) | IrExprKind::Uniroot { .. } | IrExprKind::Optimize1d { .. } => {
            audit.block_both(
                expr.span,
                "nested optimization inside AD objective is not differentiable",
            );
            true
        }
    }
}

fn audit_linalg(
    la: &LinAlgOp,
    span: Span,
    active: &HashSet<String>,
    audit: &mut DiffAudit,
) -> bool {
    match la {
        LinAlgOp::MatVecMul(m, v) | LinAlgOp::CrossprodMatVec(m, v) => {
            let ma = audit_expr(m, active, audit);
            let va = audit_expr(v, active, audit);
            if ma {
                audit.block_both(
                    span,
                    "active matrix factor in matrix-vector product is not lowered to AD",
                );
            }
            ma || va
        }
        LinAlgOp::Dot(a, b) => {
            let aa = audit_expr(a, active, audit);
            let ba = audit_expr(b, active, audit);
            aa || ba
        }
        LinAlgOp::Nrow(a) | LinAlgOp::Ncol(a) | LinAlgOp::Length(a) => {
            let _ = audit_expr(a, active, audit);
            false
        }
        LinAlgOp::L2Norm(a) => audit_expr(a, active, audit),
        other => {
            // Check whether any sub-expression is active; constant linear algebra is fine!
            let any = linalg_has_active(other, active, audit);
            if any {
                audit.block_both(
                    span,
                    "matrix decomposition/product on active parameters is not supported in scalar AD lowering",
                );
            }
            any
        }
    }
}

fn linalg_has_active(la: &LinAlgOp, active: &HashSet<String>, audit: &mut DiffAudit) -> bool {
    match la {
        LinAlgOp::MatMul(a, b)
        | LinAlgOp::MatVecMul(a, b)
        | LinAlgOp::Dot(a, b)
        | LinAlgOp::CrossprodMatVec(a, b)
        | LinAlgOp::CrossprodMatMat(a, b)
        | LinAlgOp::TcrossprodMatMat(a, b)
        | LinAlgOp::SolveVec(a, b)
        | LinAlgOp::SolveMat(a, b)
        | LinAlgOp::QrSolve(a, b)
        | LinAlgOp::QrObjSolve(a, b)
        | LinAlgOp::DiagScaledIdentity(a, b)
        | LinAlgOp::Outer(a, b) => audit_expr(a, active, audit) || audit_expr(b, active, audit),
        LinAlgOp::Transpose(a)
        | LinAlgOp::CrossprodSelf(a)
        | LinAlgOp::TcrossprodSelf(a)
        | LinAlgOp::Inverse(a)
        | LinAlgOp::CholUpper(a)
        | LinAlgOp::QrFactor(a)
        | LinAlgOp::Svd(a)
        | LinAlgOp::DiagIdentity(a)
        | LinAlgOp::DiagFromVec(a)
        | LinAlgOp::DiagExtract(a)
        | LinAlgOp::Nrow(a)
        | LinAlgOp::Ncol(a)
        | LinAlgOp::Length(a)
        | LinAlgOp::RowSums(a)
        | LinAlgOp::ColSums(a)
        | LinAlgOp::RowMeans(a)
        | LinAlgOp::ColMeans(a)
        | LinAlgOp::Det(a)
        | LinAlgOp::LogAbsDet(a)
        | LinAlgOp::Trace(a)
        | LinAlgOp::L2Norm(a) => audit_expr(a, active, audit),
        LinAlgOp::MatrixCtor {
            data, nrow, ncol, ..
        } => {
            audit_expr(data, active, audit)
                || audit_expr(nrow, active, audit)
                || audit_expr(ncol, active, audit)
        }
    }
}
