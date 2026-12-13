//! Span-tracked compiler diagnostics (`E001`–`E006`, `W001`–`W002`) and typed
//! top-level errors for `so-r2`.

use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Source byte and 1-based line/column span inside an R input file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct Span {
    /// Inclusive starting byte offset.
    pub start: usize,
    /// Exclusive ending byte offset.
    pub end: usize,
    /// 1-based starting line number.
    pub line: usize,
    /// 1-based starting column number.
    pub col: usize,
    /// 1-based ending line number.
    pub end_line: usize,
    /// 1-based ending column number.
    pub end_col: usize,
}

impl Span {
    /// Construct a new span from byte offsets and 1-based line/column coordinates.
    #[must_use]
    pub const fn new(
        start: usize,
        end: usize,
        line: usize,
        col: usize,
        end_line: usize,
        end_col: usize,
    ) -> Self {
        Self {
            start,
            end,
            line,
            col,
            end_line,
            end_col,
        }
    }

    /// Construct a synthetic zero-width span used for generated or file-level diagnostics.
    #[must_use]
    pub const fn synthetic() -> Self {
        Self {
            start: 0,
            end: 0,
            line: 1,
            col: 1,
            end_line: 1,
            end_col: 1,
        }
    }

    /// Merge two spans into the smallest enclosing span covering both.
    #[must_use]
    pub const fn merge(self, other: Self) -> Self {
        let (start, line, col) = if self.start <= other.start {
            (self.start, self.line, self.col)
        } else {
            (other.start, other.line, other.col)
        };
        let (end, end_line, end_col) = if self.end >= other.end {
            (self.end, self.end_line, self.end_col)
        } else {
            (other.end, other.end_line, other.end_col)
        };
        Self {
            start,
            end,
            line,
            col,
            end_line,
            end_col,
        }
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.col)
    }
}

/// Diagnostic severity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DiagnosticSeverity {
    /// Hard compilation error preventing code generation.
    Error,
    /// Non-fatal advisory warning preserved in `GeneratedArtifact::diagnostics`.
    Warning,
}

impl fmt::Display for DiagnosticSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Error => f.write_str("error"),
            Self::Warning => f.write_str("warning"),
        }
    }
}

/// Stable diagnostic codes emitted by `so-r2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DiagnosticCode {
    /// `E001`: Unsupported dynamic R metaprogramming (`eval`, `parse`, `assign`, `get`, `substitute`, `<<-`).
    E001,
    /// `E002`: Unsupported external CRAN package call (`pkg::fn`) or C/Fortran FFI (`.Call`/`.C`/`.Fortran`).
    E002,
    /// `E003`: Unresolved type ambiguity (untraced parameter or incompatible vector recycling).
    E003,
    /// `E004`: Non-differentiable construct inside an `optim()` objective when analytical AD is required.
    E004,
    /// `E005`: Unsupported R expression, operator, or control-flow construct.
    E005,
    /// `E006`: R lexer or parser syntax error.
    E006,
    /// `W001`: Non-differentiable `optim()` objective fell back to `so_optim::FiniteDiffObjective`.
    W001,
    /// `W002`: `1:n` loop may iterate in reverse `(1, 0)` when `n == 0` in R; prefer `seq_len(n)`.
    W002,
}

impl DiagnosticCode {
    /// Return the canonical string code (e.g. `"E001"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::E001 => "E001",
            Self::E002 => "E002",
            Self::E003 => "E003",
            Self::E004 => "E004",
            Self::E005 => "E005",
            Self::E006 => "E006",
            Self::W001 => "W001",
            Self::W002 => "W002",
        }
    }

    /// Return the default severity associated with this diagnostic code.
    #[must_use]
    pub const fn default_severity(self) -> DiagnosticSeverity {
        match self {
            Self::W001 | Self::W002 => DiagnosticSeverity::Warning,
            Self::E001 | Self::E002 | Self::E003 | Self::E004 | Self::E005 | Self::E006 => {
                DiagnosticSeverity::Error
            }
        }
    }
}

impl fmt::Display for DiagnosticCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured, span-located compiler diagnostic with source snippet and actionable help.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SoR2Diagnostic {
    /// Stable diagnostic code (`E001`–`E006` or `W001`–`W002`).
    pub code: DiagnosticCode,
    /// Error or warning severity.
    pub severity: DiagnosticSeverity,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Source filename associated with `span`.
    pub filename: String,
    /// Exact line/column span inside `filename`.
    pub span: Span,
    /// Optional single-line source snippet with caret underline.
    pub snippet: Option<String>,
    /// Optional actionable suggestion for resolving the diagnostic.
    pub suggestion: Option<String>,
}

impl SoR2Diagnostic {
    /// Build a diagnostic using the default severity for `code` and extracting a source snippet.
    #[must_use]
    pub fn new(
        code: DiagnosticCode,
        message: impl Into<String>,
        filename: impl Into<String>,
        span: Span,
        source: &str,
        suggestion: Option<String>,
    ) -> Self {
        Self {
            code,
            severity: code.default_severity(),
            message: message.into(),
            filename: filename.into(),
            span,
            snippet: extract_snippet(source, span),
            suggestion,
        }
    }

    /// Return `true` if this diagnostic is a hard error.
    #[must_use]
    pub const fn is_error(&self) -> bool {
        matches!(self.severity, DiagnosticSeverity::Error)
    }
}

/// Render the source line containing `span` with a caret underline beneath the offending range.
#[must_use]
pub fn extract_snippet(source: &str, span: Span) -> Option<String> {
    if span.line == 0 {
        return None;
    }
    let line_str = source.lines().nth(span.line.saturating_sub(1))?;
    let line_num = span.line.to_string();
    let pad = " ".repeat(line_num.len());
    let col_idx = span.col.saturating_sub(1);
    let caret_len = if span.end_line == span.line && span.end_col > span.col {
        span.end_col - span.col
    } else if span.end > span.start {
        (span.end - span.start).min(line_str.len().saturating_sub(col_idx).max(1))
    } else {
        1
    };
    let carets = format!("{}{}", " ".repeat(col_idx), "^".repeat(caret_len.max(1)));
    Some(format!(
        "{pad} |\n{line_num} | {line_str}\n{pad} | {carets}"
    ))
}

impl fmt::Display for SoR2Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}[{}]: {}", self.severity, self.code, self.message)?;
        writeln!(
            f,
            "  --> {}:{}:{}",
            self.filename, self.span.line, self.span.col
        )?;
        if let Some(snippet) = &self.snippet {
            writeln!(f, "{snippet}")?;
        }
        if let Some(suggestion) = &self.suggestion {
            writeln!(f, "  = help: {suggestion}")?;
        }
        Ok(())
    }
}

/// Top-level error enum for `so-r2` tracer, compiler, and CLI operations.
#[derive(Debug, Error)]
pub enum SoR2Error {
    /// Filesystem or subprocess I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization failure on a `TraceArtifact`.
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    /// Underlying StatOxide core validation error.
    #[error("StatOxide core error: {0}")]
    Core(#[from] so_core::SoError),

    /// `Rscript` executable could not be found or spawned.
    #[error("failed to execute Rscript (`{0}`): ensure R is installed and on PATH")]
    RscriptNotFound(String),

    /// `Rscript` exited with a non-zero status code.
    #[error("Rscript failed (status {status:?}): {stderr}")]
    RscriptFailed {
        /// Exit code returned by `Rscript`, if available.
        status: Option<i32>,
        /// Captured standard error output from `Rscript`.
        stderr: String,
    },

    /// `Rscript` exceeded the configured wall-clock timeout.
    #[error("Rscript trace timed out after {timeout_secs} second(s)")]
    RscriptTimeout {
        /// Configured wall-clock timeout in seconds.
        timeout_secs: u64,
    },

    /// Expected trace output file was not produced by the R harness.
    #[error("trace artifact missing: {0}")]
    TraceMissing(String),

    /// Compilation failed with one or more structured diagnostics.
    #[error("R-to-Rust compilation failed with {} diagnostic(s)", .0.len())]
    CompileFailed(Vec<SoR2Diagnostic>),

    /// Invalid CLI flag or type override syntax.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}
