//! Stage 2b: Pure-Rust recursive-descent and Pratt parser for R statistical scripts.
//!
//! Implements R's exact operator precedence (including right-associative `^`
//! binding tighter than unary `-`, `%*%`, `:`, `$`, `::`, `~`, and `<-`/`=`),
//! preserves leading doc comments on top-level items, and attaches exact source
//! [`Span`] coordinates to every AST node.

use crate::error::{DiagnosticCode, SoR2Diagnostic, Span};
use crate::lexer::{Token, TokenKind, lex_r};

/// Top-level parsed R file consisting of ordered statements/expressions.
#[derive(Debug, Clone, PartialEq)]
pub struct RModule {
    /// Source filename used for diagnostics.
    pub filename: String,
    /// Top-level statements in source order.
    pub stmts: Vec<RStmt>,
}

/// A single R statement with optional leading comments and source span.
#[derive(Debug, Clone, PartialEq)]
pub struct RStmt {
    /// Leading `#` or `#'` comments attached to this statement.
    pub doc_comments: Vec<String>,
    /// Underlying expression (in R, assignments, `if`, `for`, `while`, `return` are all expressions).
    pub expr: RExpr,
    /// Full span of the statement.
    pub span: Span,
}

/// Formal parameter of an R `function(...)` definition.
#[derive(Debug, Clone, PartialEq)]
pub struct RParam {
    /// Parameter name.
    pub name: String,
    /// Optional default expression (`b = 1.0`).
    pub default: Option<RExpr>,
    /// Parameter span.
    pub span: Span,
}

/// Positional or named argument passed to an R function call.
#[derive(Debug, Clone, PartialEq)]
pub enum RArg {
    /// Positional argument (`expr`).
    Positional(RExpr),
    /// Named argument (`name = expr`).
    Named {
        /// Argument name.
        name: String,
        /// Argument value expression.
        value: RExpr,
        /// Full `name = expr` span.
        span: Span,
    },
}

/// Single slot inside `[...]` indexing (supports empty slices like `X[, j]` and `X[i, ]`).
#[derive(Debug, Clone, PartialEq)]
pub enum RIndexArg {
    /// Concrete index expression.
    Expr(RExpr),
    /// Omitted index slot (all rows or all columns).
    Empty(Span),
}

/// Binary operators in the R AST.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RBinOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `^` or `**`
    Pow,
    /// `%*%`
    MatMul,
    /// `%%`
    Mod,
    /// `%/%`
    IntDiv,
    /// `:`
    Seq,
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `&` (elementwise logical AND)
    BitAnd,
    /// `&&` (short-circuit scalar logical AND)
    LogAnd,
    /// `|` (elementwise logical OR)
    BitOr,
    /// `||` (short-circuit scalar logical OR)
    LogOr,
    /// `~` (formula operator)
    Formula,
    /// Custom `%...%` infix operator.
    CustomInfix(String),
}

/// Unary prefix operators in the R AST.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RUnaryOp {
    /// Unary `-`
    Neg,
    /// Unary `+`
    Pos,
    /// Unary `!`
    Not,
    /// Unary `~` (one-sided formula)
    Formula,
}

/// R AST expression node.
#[derive(Debug, Clone, PartialEq)]
pub enum RExpr {
    /// Numeric double literal.
    Float(f64, Span),
    /// Explicit integer literal (`1L`).
    Int(i64, Span),
    /// Boolean literal (`TRUE`/`FALSE`).
    Bool(bool, Span),
    /// String literal.
    Str(String, Span),
    /// `NULL` literal.
    Null(Span),
    /// `NA` literal.
    Na(Span),
    /// Identifier reference.
    Ident(String, Span),
    /// Parenthesized grouping `(expr)`.
    Group(Box<RExpr>, Span),
    /// Block `{ stmt1; stmt2; ... }`.
    Block(Vec<RStmt>, Span),
    /// Variable or target assignment (`<-` or `=`).
    Assign {
        /// Left-hand side target (`Ident`, `Index`, or `Field`).
        target: Box<RExpr>,
        /// Right-hand side expression.
        value: Box<RExpr>,
        /// Whether super-assignment `<<-` was used (rejected in Stage 3 with `E001`).
        is_super: bool,
        /// Full assignment span.
        span: Span,
    },
    /// Function definition `function(params) body`.
    Function {
        /// Formal parameters.
        params: Vec<RParam>,
        /// Function body expression (typically a `Block`).
        body: Box<RExpr>,
        /// Full span.
        span: Span,
    },
    /// Function call `callee(arg1, name = arg2, ...)`.
    Call {
        /// Invoked function expression (`Ident`, `Namespace`, `Field`, etc.).
        callee: Box<RExpr>,
        /// Positional and named arguments.
        args: Vec<RArg>,
        /// Full span.
        span: Span,
    },
    /// Indexing `target[i]`, `target[i, j]`, `target[, j]`, or `target[[i]]`.
    Index {
        /// Indexed object.
        target: Box<RExpr>,
        /// Index arguments.
        indices: Vec<RIndexArg>,
        /// `true` for `[[...]]`, `false` for `[...]`.
        double_bracket: bool,
        /// Full span.
        span: Span,
    },
    /// Field extraction `target$field`.
    Field {
        /// Base object expression.
        target: Box<RExpr>,
        /// Field name.
        field: String,
        /// Full span.
        span: Span,
    },
    /// Namespace access `pkg::name` or `pkg:::name`.
    Namespace {
        /// Package identifier.
        package: String,
        /// Symbol identifier.
        name: String,
        /// `true` for `:::`.
        internal: bool,
        /// Full span.
        span: Span,
    },
    /// Unary prefix operation.
    Unary {
        /// Unary operator.
        op: RUnaryOp,
        /// Operand.
        expr: Box<RExpr>,
        /// Full span.
        span: Span,
    },
    /// Binary infix operation.
    Binary {
        /// Binary operator.
        op: RBinOp,
        /// Left operand.
        lhs: Box<RExpr>,
        /// Right operand.
        rhs: Box<RExpr>,
        /// Full span.
        span: Span,
    },
    /// `if (cond) then_branch [else else_branch]`.
    If {
        /// Condition expression.
        cond: Box<RExpr>,
        /// Executed when `cond` is truthy.
        then_branch: Box<RExpr>,
        /// Optional `else` branch.
        else_branch: Option<Box<RExpr>>,
        /// Full span.
        span: Span,
    },
    /// `for (var in iter) body`.
    For {
        /// Loop induction variable name.
        var: String,
        /// Iterable expression (`1:n`, `seq_len(n)`, vector, etc.).
        iter: Box<RExpr>,
        /// Loop body expression.
        body: Box<RExpr>,
        /// Full span.
        span: Span,
    },
    /// `while (cond) body`.
    While {
        /// Loop continuation condition.
        cond: Box<RExpr>,
        /// Loop body expression.
        body: Box<RExpr>,
        /// Full span.
        span: Span,
    },
    /// `return(expr)` or bare `return()`.
    Return {
        /// Optional return expression.
        value: Option<Box<RExpr>>,
        /// Full span.
        span: Span,
    },
    /// `break`
    Break(Span),
    /// `next`
    Next(Span),
}

impl RExpr {
    /// Return the source [`Span`] of this expression.
    #[must_use]
    pub const fn span(&self) -> Span {
        match self {
            Self::Float(_, s)
            | Self::Int(_, s)
            | Self::Bool(_, s)
            | Self::Str(_, s)
            | Self::Null(s)
            | Self::Na(s)
            | Self::Ident(_, s)
            | Self::Group(_, s)
            | Self::Block(_, s)
            | Self::Assign { span: s, .. }
            | Self::Function { span: s, .. }
            | Self::Call { span: s, .. }
            | Self::Index { span: s, .. }
            | Self::Field { span: s, .. }
            | Self::Namespace { span: s, .. }
            | Self::Unary { span: s, .. }
            | Self::Binary { span: s, .. }
            | Self::If { span: s, .. }
            | Self::For { span: s, .. }
            | Self::While { span: s, .. }
            | Self::Return { span: s, .. }
            | Self::Break(s)
            | Self::Next(s) => *s,
        }
    }
}

struct Parser<'a> {
    tokens: Vec<Token>,
    pos: usize,
    paren_depth: usize,
    source: &'a str,
    filename: &'a str,
    diagnostics: Vec<SoR2Diagnostic>,
}

impl<'a> Parser<'a> {
    const fn new(tokens: Vec<Token>, source: &'a str, filename: &'a str) -> Self {
        Self {
            tokens,
            pos: 0,
            paren_depth: 0,
            source,
            filename,
            diagnostics: Vec::new(),
        }
    }

    fn current(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .or_else(|| self.tokens.last())
            .unwrap_or_else(|| {
                static EOF: Token = Token {
                    kind: TokenKind::Eof,
                    span: Span::synthetic(),
                };
                &EOF
            })
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.current().kind
    }

    fn bump(&mut self) -> Token {
        let tok = self.current().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn skip_newlines_and_comments(&mut self) {
        while matches!(self.peek_kind(), TokenKind::Newline | TokenKind::Comment(_)) {
            self.bump();
        }
    }

    fn collect_leading_comments(&mut self) -> Vec<String> {
        let mut comments = Vec::new();
        loop {
            match self.peek_kind() {
                TokenKind::Newline | TokenKind::Semi => {
                    self.bump();
                }
                TokenKind::Comment(text) => {
                    let cleaned = text.trim_start_matches('\'').trim().to_owned();
                    comments.push(cleaned);
                    self.bump();
                }
                _ => break,
            }
        }
        comments
    }

    fn skip_inline_comments(&mut self) {
        while matches!(self.peek_kind(), TokenKind::Comment(_)) {
            self.bump();
        }
    }

    fn next_non_trivia_kind(&self) -> &TokenKind {
        let mut idx = self.pos;
        while let Some(tok) = self.tokens.get(idx) {
            if matches!(tok.kind, TokenKind::Newline | TokenKind::Comment(_)) {
                idx += 1;
            } else {
                return &tok.kind;
            }
        }
        &TokenKind::Eof
    }

    fn error(&mut self, span: Span, msg: impl Into<String>, suggestion: Option<String>) {
        self.diagnostics.push(SoR2Diagnostic::new(
            DiagnosticCode::E006,
            msg,
            self.filename,
            span,
            self.source,
            suggestion,
        ));
    }

    fn expect(&mut self, expected: &TokenKind, label: &str) -> Result<Token, ()> {
        self.skip_inline_comments();
        if self.peek_kind() == expected {
            Ok(self.bump())
        } else {
            let tok = self.current().clone();
            self.error(
                tok.span,
                format!("expected {label}, found `{:?}`", tok.kind),
                None,
            );
            Err(())
        }
    }

    fn parse_module(mut self) -> Result<RModule, Vec<SoR2Diagnostic>> {
        let mut stmts = Vec::new();
        loop {
            let docs = self.collect_leading_comments();
            if matches!(self.peek_kind(), TokenKind::Eof) {
                break;
            }
            match self.parse_expr(0) {
                Ok(expr) => {
                    let span = expr.span();
                    stmts.push(RStmt {
                        doc_comments: docs,
                        expr,
                        span,
                    });
                    // Consume statement terminators.
                    self.skip_inline_comments();
                    while matches!(self.peek_kind(), TokenKind::Semi | TokenKind::Newline) {
                        self.bump();
                        self.skip_inline_comments();
                    }
                }
                Err(()) => {
                    // Synchronize to next newline or semicolon to collect remaining errors.
                    while !matches!(
                        self.peek_kind(),
                        TokenKind::Newline | TokenKind::Semi | TokenKind::Eof
                    ) {
                        self.bump();
                    }
                    if !matches!(self.peek_kind(), TokenKind::Eof) {
                        self.bump();
                    }
                }
            }
        }

        if self.diagnostics.is_empty() {
            Ok(RModule {
                filename: self.filename.to_owned(),
                stmts,
            })
        } else {
            Err(self.diagnostics)
        }
    }

    fn parse_expr(&mut self, min_bp: u8) -> Result<RExpr, ()> {
        self.skip_inline_comments();
        let mut lhs = self.parse_prefix()?;

        loop {
            if self.paren_depth > 0 {
                self.skip_newlines_and_comments();
            } else {
                self.skip_inline_comments();
            }

            // Postfix operators (`::`, `:::`, `$`, `@`, `(`, `[`, `[[`) bind tightest.
            match self.peek_kind() {
                TokenKind::ColonColon | TokenKind::ColonColonColon => {
                    let internal = matches!(self.peek_kind(), TokenKind::ColonColonColon);
                    let op_tok = self.bump();
                    self.skip_newlines_and_comments();
                    let name_tok = self.bump();
                    let name = match name_tok.kind {
                        TokenKind::Ident(s) | TokenKind::Str(s) => s,
                        other => {
                            self.error(
                                name_tok.span,
                                format!("expected symbol name after `::`, found `{other:?}`"),
                                None,
                            );
                            return Err(());
                        }
                    };
                    let pkg = match lhs {
                        RExpr::Ident(p, _) | RExpr::Str(p, _) => p,
                        other => {
                            self.error(
                                other.span().merge(op_tok.span),
                                "left-hand side of `::` must be a package identifier",
                                None,
                            );
                            return Err(());
                        }
                    };
                    let span = op_tok.span.merge(name_tok.span);
                    lhs = RExpr::Namespace {
                        package: pkg,
                        name,
                        internal,
                        span,
                    };
                    continue;
                }
                TokenKind::Dollar | TokenKind::At => {
                    let _op = self.bump();
                    self.skip_newlines_and_comments();
                    let field_tok = self.bump();
                    let field = match field_tok.kind {
                        TokenKind::Ident(s) | TokenKind::Str(s) => s,
                        other => {
                            self.error(
                                field_tok.span,
                                format!("expected field name after `$`, found `{other:?}`"),
                                None,
                            );
                            return Err(());
                        }
                    };
                    let span = lhs.span().merge(field_tok.span);
                    lhs = RExpr::Field {
                        target: Box::new(lhs),
                        field,
                        span,
                    };
                    continue;
                }
                TokenKind::LParen => {
                    lhs = self.parse_call(lhs)?;
                    continue;
                }
                TokenKind::LBracket => {
                    lhs = self.parse_index(lhs)?;
                    continue;
                }
                _ => {}
            }

            // Assignment operators (`<-`, `<<-`, `=`, `->`)
            if matches!(
                self.peek_kind(),
                TokenKind::LeftAssign | TokenKind::SuperAssign | TokenKind::Eq
            ) {
                let (l_bp, r_bp) = (50, 49);
                if l_bp < min_bp {
                    break;
                }
                let op_tok = self.bump();
                let is_super = matches!(op_tok.kind, TokenKind::SuperAssign);
                self.skip_newlines_and_comments();
                let rhs = self.parse_expr(r_bp)?;
                let span = lhs.span().merge(rhs.span());
                lhs = RExpr::Assign {
                    target: Box::new(lhs),
                    value: Box::new(rhs),
                    is_super,
                    span,
                };
                continue;
            }

            if matches!(self.peek_kind(), TokenKind::RightAssign) {
                let (l_bp, r_bp) = (50, 49);
                if l_bp < min_bp {
                    break;
                }
                let _op = self.bump();
                self.skip_newlines_and_comments();
                let target = self.parse_expr(r_bp)?;
                let span = lhs.span().merge(target.span());
                lhs = RExpr::Assign {
                    target: Box::new(target),
                    value: Box::new(lhs),
                    is_super: false,
                    span,
                };
                continue;
            }

            // Binary infix operators
            let Some((op, l_bp, r_bp)) = self.infix_binding_power() else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            self.bump();
            self.skip_newlines_and_comments();
            let rhs = self.parse_expr(r_bp)?;
            let span = lhs.span().merge(rhs.span());
            lhs = RExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span,
            };
        }

        Ok(lhs)
    }

    fn infix_binding_power(&self) -> Option<(RBinOp, u8, u8)> {
        match self.peek_kind() {
            TokenKind::Caret => Some((RBinOp::Pow, 190, 189)),
            TokenKind::Colon => Some((RBinOp::Seq, 170, 171)),
            TokenKind::MatMul => Some((RBinOp::MatMul, 160, 161)),
            TokenKind::Modulo => Some((RBinOp::Mod, 160, 161)),
            TokenKind::IntDiv => Some((RBinOp::IntDiv, 160, 161)),
            TokenKind::Infix(s) => Some((RBinOp::CustomInfix(s.clone()), 160, 161)),
            TokenKind::Star => Some((RBinOp::Mul, 150, 151)),
            TokenKind::Slash => Some((RBinOp::Div, 150, 151)),
            TokenKind::Plus => Some((RBinOp::Add, 140, 141)),
            TokenKind::Minus => Some((RBinOp::Sub, 140, 141)),
            TokenKind::Lt => Some((RBinOp::Lt, 130, 131)),
            TokenKind::Le => Some((RBinOp::Le, 130, 131)),
            TokenKind::Gt => Some((RBinOp::Gt, 130, 131)),
            TokenKind::Ge => Some((RBinOp::Ge, 130, 131)),
            TokenKind::EqEq => Some((RBinOp::Eq, 130, 131)),
            TokenKind::NotEq => Some((RBinOp::Ne, 130, 131)),
            TokenKind::And => Some((RBinOp::BitAnd, 110, 111)),
            TokenKind::AndAnd => Some((RBinOp::LogAnd, 110, 111)),
            TokenKind::Or => Some((RBinOp::BitOr, 100, 101)),
            TokenKind::OrOr => Some((RBinOp::LogOr, 100, 101)),
            TokenKind::Tilde => Some((RBinOp::Formula, 90, 89)),
            _ => None,
        }
    }

    fn parse_prefix(&mut self) -> Result<RExpr, ()> {
        let tok = self.current().clone();
        match tok.kind {
            TokenKind::Float(v) => {
                self.bump();
                Ok(RExpr::Float(v, tok.span))
            }
            TokenKind::Int(v) => {
                self.bump();
                Ok(RExpr::Int(v, tok.span))
            }
            TokenKind::Str(s) => {
                self.bump();
                Ok(RExpr::Str(s, tok.span))
            }
            TokenKind::KwTrue => {
                self.bump();
                Ok(RExpr::Bool(true, tok.span))
            }
            TokenKind::KwFalse => {
                self.bump();
                Ok(RExpr::Bool(false, tok.span))
            }
            TokenKind::KwNull => {
                self.bump();
                Ok(RExpr::Null(tok.span))
            }
            TokenKind::KwNa => {
                self.bump();
                Ok(RExpr::Na(tok.span))
            }
            TokenKind::KwInf => {
                self.bump();
                Ok(RExpr::Float(f64::INFINITY, tok.span))
            }
            TokenKind::KwNaN => {
                self.bump();
                Ok(RExpr::Float(f64::NAN, tok.span))
            }
            TokenKind::Ident(name) => {
                self.bump();
                Ok(RExpr::Ident(name, tok.span))
            }
            TokenKind::Minus => {
                self.bump();
                self.skip_newlines_and_comments();
                let operand = self.parse_expr(180)?;
                let span = tok.span.merge(operand.span());
                Ok(RExpr::Unary {
                    op: RUnaryOp::Neg,
                    expr: Box::new(operand),
                    span,
                })
            }
            TokenKind::Plus => {
                self.bump();
                self.skip_newlines_and_comments();
                let operand = self.parse_expr(180)?;
                let span = tok.span.merge(operand.span());
                Ok(RExpr::Unary {
                    op: RUnaryOp::Pos,
                    expr: Box::new(operand),
                    span,
                })
            }
            TokenKind::Bang => {
                self.bump();
                self.skip_newlines_and_comments();
                let operand = self.parse_expr(120)?;
                let span = tok.span.merge(operand.span());
                Ok(RExpr::Unary {
                    op: RUnaryOp::Not,
                    expr: Box::new(operand),
                    span,
                })
            }
            TokenKind::Tilde => {
                self.bump();
                self.skip_newlines_and_comments();
                let operand = self.parse_expr(90)?;
                let span = tok.span.merge(operand.span());
                Ok(RExpr::Unary {
                    op: RUnaryOp::Formula,
                    expr: Box::new(operand),
                    span,
                })
            }
            TokenKind::LParen => {
                self.bump();
                self.paren_depth += 1;
                self.skip_newlines_and_comments();
                let inner = self.parse_expr(0);
                self.skip_newlines_and_comments();
                self.paren_depth = self.paren_depth.saturating_sub(1);
                let inner = inner?;
                let close = self.expect(&TokenKind::RParen, "`)`")?;
                let span = tok.span.merge(close.span);
                Ok(RExpr::Group(Box::new(inner), span))
            }
            TokenKind::LBrace => self.parse_block(),
            TokenKind::KwFunction => self.parse_function(),
            TokenKind::KwIf => self.parse_if(),
            TokenKind::KwFor => self.parse_for(),
            TokenKind::KwWhile => self.parse_while(),
            TokenKind::KwReturn => self.parse_return(),
            TokenKind::KwBreak => {
                self.bump();
                Ok(RExpr::Break(tok.span))
            }
            TokenKind::KwNext => {
                self.bump();
                Ok(RExpr::Next(tok.span))
            }
            other => {
                self.error(
                    tok.span,
                    format!("unexpected token `{other:?}` while parsing expression"),
                    None,
                );
                Err(())
            }
        }
    }

    fn parse_block(&mut self) -> Result<RExpr, ()> {
        let open = self.expect(&TokenKind::LBrace, "`{`")?;
        let saved_depth = self.paren_depth;
        self.paren_depth = 0;
        let mut stmts = Vec::new();
        loop {
            let docs = self.collect_leading_comments();
            if matches!(self.peek_kind(), TokenKind::RBrace | TokenKind::Eof) {
                break;
            }
            let expr = match self.parse_expr(0) {
                Ok(e) => e,
                Err(()) => {
                    self.paren_depth = saved_depth;
                    return Err(());
                }
            };
            let span = expr.span();
            stmts.push(RStmt {
                doc_comments: docs,
                expr,
                span,
            });
            self.skip_inline_comments();
            while matches!(self.peek_kind(), TokenKind::Semi | TokenKind::Newline) {
                self.bump();
                self.skip_inline_comments();
            }
        }
        self.paren_depth = saved_depth;
        let close = self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(RExpr::Block(stmts, open.span.merge(close.span)))
    }

    fn parse_function(&mut self) -> Result<RExpr, ()> {
        let kw = self.expect(&TokenKind::KwFunction, "`function`")?;
        self.skip_newlines_and_comments();
        self.expect(&TokenKind::LParen, "`(`")?;
        self.skip_newlines_and_comments();
        let mut params = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
            let name_tok = self.bump();
            let name = match name_tok.kind {
                TokenKind::Ident(s) => s,
                other => {
                    self.error(
                        name_tok.span,
                        format!("expected parameter name, found `{other:?}`"),
                        None,
                    );
                    return Err(());
                }
            };
            self.skip_newlines_and_comments();
            let (default, end_span) = if matches!(self.peek_kind(), TokenKind::Eq) {
                self.bump();
                self.skip_newlines_and_comments();
                let val = self.parse_expr(51)?;
                let sp = val.span();
                (Some(val), sp)
            } else {
                (None, name_tok.span)
            };
            params.push(RParam {
                name,
                default,
                span: name_tok.span.merge(end_span),
            });
            self.skip_newlines_and_comments();
            if matches!(self.peek_kind(), TokenKind::Comma) {
                self.bump();
                self.skip_newlines_and_comments();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        self.skip_newlines_and_comments();
        let body = self.parse_expr(0)?;
        let span = kw.span.merge(body.span());
        Ok(RExpr::Function {
            params,
            body: Box::new(body),
            span,
        })
    }

    fn parse_if(&mut self) -> Result<RExpr, ()> {
        let kw = self.expect(&TokenKind::KwIf, "`if`")?;
        self.skip_newlines_and_comments();
        self.expect(&TokenKind::LParen, "`(`")?;
        self.skip_newlines_and_comments();
        let cond = self.parse_expr(0)?;
        self.skip_newlines_and_comments();
        self.expect(&TokenKind::RParen, "`)`")?;
        self.skip_newlines_and_comments();
        let then_branch = self.parse_expr(0)?;
        let mut span = kw.span.merge(then_branch.span());

        let else_branch = if matches!(self.next_non_trivia_kind(), TokenKind::KwElse) {
            self.skip_newlines_and_comments();
            self.bump(); // `else`
            self.skip_newlines_and_comments();
            let eb = self.parse_expr(0)?;
            span = span.merge(eb.span());
            Some(Box::new(eb))
        } else {
            None
        };

        Ok(RExpr::If {
            cond: Box::new(cond),
            then_branch: Box::new(then_branch),
            else_branch,
            span,
        })
    }

    fn parse_for(&mut self) -> Result<RExpr, ()> {
        let kw = self.expect(&TokenKind::KwFor, "`for`")?;
        self.skip_newlines_and_comments();
        self.expect(&TokenKind::LParen, "`(`")?;
        self.skip_newlines_and_comments();
        let var_tok = self.bump();
        let var = match var_tok.kind {
            TokenKind::Ident(s) => s,
            other => {
                self.error(
                    var_tok.span,
                    format!("expected loop variable identifier, found `{other:?}`"),
                    None,
                );
                return Err(());
            }
        };
        self.skip_newlines_and_comments();
        self.expect(&TokenKind::KwIn, "`in`")?;
        self.skip_newlines_and_comments();
        let iter = self.parse_expr(0)?;
        self.skip_newlines_and_comments();
        self.expect(&TokenKind::RParen, "`)`")?;
        self.skip_newlines_and_comments();
        let body = self.parse_expr(0)?;
        let span = kw.span.merge(body.span());
        Ok(RExpr::For {
            var,
            iter: Box::new(iter),
            body: Box::new(body),
            span,
        })
    }

    fn parse_while(&mut self) -> Result<RExpr, ()> {
        let kw = self.expect(&TokenKind::KwWhile, "`while`")?;
        self.skip_newlines_and_comments();
        self.expect(&TokenKind::LParen, "`(`")?;
        self.skip_newlines_and_comments();
        let cond = self.parse_expr(0)?;
        self.skip_newlines_and_comments();
        self.expect(&TokenKind::RParen, "`)`")?;
        self.skip_newlines_and_comments();
        let body = self.parse_expr(0)?;
        let span = kw.span.merge(body.span());
        Ok(RExpr::While {
            cond: Box::new(cond),
            body: Box::new(body),
            span,
        })
    }

    fn parse_return(&mut self) -> Result<RExpr, ()> {
        let kw = self.expect(&TokenKind::KwReturn, "`return`")?;
        self.skip_inline_comments();
        if !matches!(self.peek_kind(), TokenKind::LParen) {
            return Ok(RExpr::Return {
                value: None,
                span: kw.span,
            });
        }
        self.bump(); // `(`
        self.skip_newlines_and_comments();
        let value = if matches!(self.peek_kind(), TokenKind::RParen) {
            None
        } else {
            Some(Box::new(self.parse_expr(0)?))
        };
        self.skip_newlines_and_comments();
        let close = self.expect(&TokenKind::RParen, "`)`")?;
        Ok(RExpr::Return {
            value,
            span: kw.span.merge(close.span),
        })
    }

    fn parse_call(&mut self, callee: RExpr) -> Result<RExpr, ()> {
        self.expect(&TokenKind::LParen, "`(`")?;
        self.paren_depth += 1;
        self.skip_newlines_and_comments();
        let mut args = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
            // Check for `name = value` named argument.
            let is_named = matches!(self.peek_kind(), TokenKind::Ident(_) | TokenKind::Str(_))
                && self
                    .tokens
                    .get(self.pos + 1)
                    .is_some_and(|t| matches!(t.kind, TokenKind::Eq));
            if is_named {
                let name_tok = self.bump();
                let name = match name_tok.kind {
                    TokenKind::Ident(s) | TokenKind::Str(s) => s,
                    _ => String::new(),
                };
                self.bump(); // `=`
                self.skip_newlines_and_comments();
                let value = match self.parse_expr(51) {
                    Ok(v) => v,
                    Err(()) => {
                        self.paren_depth = self.paren_depth.saturating_sub(1);
                        return Err(());
                    }
                };
                let span = name_tok.span.merge(value.span());
                args.push(RArg::Named { name, value, span });
            } else {
                let expr = match self.parse_expr(0) {
                    Ok(e) => e,
                    Err(()) => {
                        self.paren_depth = self.paren_depth.saturating_sub(1);
                        return Err(());
                    }
                };
                args.push(RArg::Positional(expr));
            }
            self.skip_newlines_and_comments();
            if matches!(self.peek_kind(), TokenKind::Comma) {
                self.bump();
                self.skip_newlines_and_comments();
            } else {
                break;
            }
        }
        self.paren_depth = self.paren_depth.saturating_sub(1);
        let close = self.expect(&TokenKind::RParen, "`)`")?;
        let span = callee.span().merge(close.span);
        Ok(RExpr::Call {
            callee: Box::new(callee),
            args,
            span,
        })
    }

    fn parse_index(&mut self, target: RExpr) -> Result<RExpr, ()> {
        let open = self.expect(&TokenKind::LBracket, "`[`")?;
        let double_bracket = if matches!(self.peek_kind(), TokenKind::LBracket)
            && self.current().span.start == open.span.end
        {
            self.bump();
            true
        } else {
            false
        };

        self.skip_newlines_and_comments();
        let mut indices = Vec::new();
        if !matches!(self.peek_kind(), TokenKind::RBracket | TokenKind::Eof) {
            loop {
                self.skip_newlines_and_comments();
                if matches!(self.peek_kind(), TokenKind::Comma) {
                    let c = self.bump();
                    indices.push(RIndexArg::Empty(c.span));
                    self.skip_newlines_and_comments();
                    if matches!(self.peek_kind(), TokenKind::RBracket) {
                        indices.push(RIndexArg::Empty(self.current().span));
                        break;
                    }
                    continue;
                }
                if matches!(self.peek_kind(), TokenKind::RBracket) {
                    indices.push(RIndexArg::Empty(self.current().span));
                    break;
                }
                let expr = self.parse_expr(0)?;
                indices.push(RIndexArg::Expr(expr));
                self.skip_newlines_and_comments();
                if matches!(self.peek_kind(), TokenKind::Comma) {
                    self.bump();
                    self.skip_newlines_and_comments();
                    if matches!(self.peek_kind(), TokenKind::RBracket) {
                        indices.push(RIndexArg::Empty(self.current().span));
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        let close1 = self.expect(&TokenKind::RBracket, "`]`")?;
        let end_span = if double_bracket {
            let close2 = self.expect(&TokenKind::RBracket, "`]]`")?;
            close2.span
        } else {
            close1.span
        };
        let span = target.span().merge(end_span);
        Ok(RExpr::Index {
            target: Box::new(target),
            indices,
            double_bracket,
            span,
        })
    }
}

/// Parse R source code into a span-tracked [`RModule`].
///
/// # Errors
///
/// Returns `Vec<SoR2Diagnostic>` (`E006` / `E001`) on lexical or syntax errors.
pub fn parse_r_source(source: &str, filename: &str) -> Result<RModule, Vec<SoR2Diagnostic>> {
    let tokens = lex_r(source, filename)?;
    Parser::new(tokens, source, filename).parse_module()
}
