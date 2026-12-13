//! Stage 2a: Pure-Rust span-tracked lexer for the statistical/numerical R subset.

use crate::error::{DiagnosticCode, SoR2Diagnostic, Span};

/// Lexical token kinds emitted by [`lex_r`].
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Literals
    /// Numeric floating-point literal (e.g. `1.5`, `1e-4`, `.25`).
    Float(f64),
    /// Explicit integer literal (`1L`, `0L`).
    Int(i64),
    /// Double- or single-quoted string literal (unescaped value).
    Str(String),
    /// Identifier (including dotted names like `lower.tail` or `qr.solve`).
    Ident(String),
    /// Leading/inline `#` comment text (without `#`).
    Comment(String),

    // Keywords & constants
    /// `function`
    KwFunction,
    /// `if`
    KwIf,
    /// `else`
    KwElse,
    /// `for`
    KwFor,
    /// `in`
    KwIn,
    /// `while`
    KwWhile,
    /// `repeat`
    KwRepeat,
    /// `break`
    KwBreak,
    /// `next`
    KwNext,
    /// `return`
    KwReturn,
    /// `TRUE`
    KwTrue,
    /// `FALSE`
    KwFalse,
    /// `NULL`
    KwNull,
    /// `NA`, `NA_real_`, `NA_integer_`
    KwNa,
    /// `Inf`
    KwInf,
    /// `NaN`
    KwNaN,

    // Assignment & namespace operators
    /// `<-`
    LeftAssign,
    /// `<<-`
    SuperAssign,
    /// `->`
    RightAssign,
    /// `=`
    Eq,
    /// `::`
    ColonColon,
    /// `:::`
    ColonColonColon,

    // Arithmetic & matrix operators
    /// `+`
    Plus,
    /// `-`
    Minus,
    /// `*`
    Star,
    /// `/`
    Slash,
    /// `^` or `**`
    Caret,
    /// `:`
    Colon,
    /// `~`
    Tilde,
    /// `$`
    Dollar,
    /// `@`
    At,
    /// `%*%`
    MatMul,
    /// `%%`
    Modulo,
    /// `%/%`
    IntDiv,
    /// Other custom infix `%...%` operator (e.g. `%in%`).
    Infix(String),

    // Relational & logical operators
    /// `==`
    EqEq,
    /// `!=`
    NotEq,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `&&`
    AndAnd,
    /// `&`
    And,
    /// `||`
    OrOr,
    /// `|`
    Or,
    /// `!`
    Bang,

    // Delimiters & separators
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `[`
    LBracket,
    /// `]`
    RBracket,
    /// `{`
    LBrace,
    /// `}`
    RBrace,
    /// `,`
    Comma,
    /// `;`
    Semi,
    /// Significant newline separator.
    Newline,
    /// End of input.
    Eof,
}

/// A single span-tracked lexical token.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// Discriminant and payload.
    pub kind: TokenKind,
    /// Exact source byte/line/column span.
    pub span: Span,
}

struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    filename: &'a str,
    pos: usize,
    line: usize,
    col: usize,
    diagnostics: Vec<SoR2Diagnostic>,
}

impl<'a> Lexer<'a> {
    const fn new(src: &'a str, filename: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            filename,
            pos: 0,
            line: 1,
            col: 1,
            diagnostics: Vec::new(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn bump_char(&mut self) -> Option<char> {
        let rest = self.src.get(self.pos..)?;
        let ch = rest.chars().next()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn span_from(&self, start: usize, line: usize, col: usize) -> Span {
        Span::new(start, self.pos, line, col, self.line, self.col)
    }

    fn push_error(&mut self, span: Span, msg: impl Into<String>, suggestion: Option<String>) {
        self.diagnostics.push(SoR2Diagnostic::new(
            DiagnosticCode::E006,
            msg,
            self.filename,
            span,
            self.src,
            suggestion,
        ));
    }

    fn lex_all(mut self) -> Result<Vec<Token>, Vec<SoR2Diagnostic>> {
        let mut tokens = Vec::new();
        while let Some(b) = self.peek() {
            // Horizontal whitespace
            if b == b' ' || b == b'\t' || b == b'\r' {
                self.bump_char();
                continue;
            }

            let start = self.pos;
            let start_line = self.line;
            let start_col = self.col;

            if b == b'\n' {
                self.bump_char();
                tokens.push(Token {
                    kind: TokenKind::Newline,
                    span: self.span_from(start, start_line, start_col),
                });
                continue;
            }

            if b == b'#' {
                self.bump_char();
                let comment_start = self.pos;
                while let Some(c) = self.peek() {
                    if c == b'\n' {
                        break;
                    }
                    self.bump_char();
                }
                let text = self
                    .src
                    .get(comment_start..self.pos)
                    .unwrap_or("")
                    .trim_end_matches('\r')
                    .to_owned();
                tokens.push(Token {
                    kind: TokenKind::Comment(text),
                    span: self.span_from(start, start_line, start_col),
                });
                continue;
            }

            if b == b'"' || b == b'\'' {
                let kind = self.lex_string(b, start, start_line, start_col);
                tokens.push(Token {
                    kind,
                    span: self.span_from(start, start_line, start_col),
                });
                continue;
            }

            if b == b'`' {
                let kind = self.lex_backtick_ident(start, start_line, start_col);
                tokens.push(Token {
                    kind,
                    span: self.span_from(start, start_line, start_col),
                });
                continue;
            }

            if b.is_ascii_digit()
                || (b == b'.' && self.peek_at(1).is_some_and(|n| n.is_ascii_digit()))
            {
                let kind = self.lex_number(start, start_line, start_col);
                tokens.push(Token {
                    kind,
                    span: self.span_from(start, start_line, start_col),
                });
                continue;
            }

            if b.is_ascii_alphabetic() || b == b'_' || b == b'.' {
                let kind = self.lex_ident_or_keyword();
                tokens.push(Token {
                    kind,
                    span: self.span_from(start, start_line, start_col),
                });
                continue;
            }

            if b == b'%' {
                let kind = self.lex_percent_op(start, start_line, start_col);
                tokens.push(Token {
                    kind,
                    span: self.span_from(start, start_line, start_col),
                });
                continue;
            }

            let kind = match b {
                b'(' => {
                    self.bump_char();
                    TokenKind::LParen
                }
                b')' => {
                    self.bump_char();
                    TokenKind::RParen
                }
                b'[' => {
                    self.bump_char();
                    TokenKind::LBracket
                }
                b']' => {
                    self.bump_char();
                    TokenKind::RBracket
                }
                b'{' => {
                    self.bump_char();
                    TokenKind::LBrace
                }
                b'}' => {
                    self.bump_char();
                    TokenKind::RBrace
                }
                b',' => {
                    self.bump_char();
                    TokenKind::Comma
                }
                b';' => {
                    self.bump_char();
                    TokenKind::Semi
                }
                b'+' => {
                    self.bump_char();
                    TokenKind::Plus
                }
                b'/' => {
                    self.bump_char();
                    TokenKind::Slash
                }
                b'^' => {
                    self.bump_char();
                    TokenKind::Caret
                }
                b'~' => {
                    self.bump_char();
                    TokenKind::Tilde
                }
                b'$' => {
                    self.bump_char();
                    TokenKind::Dollar
                }
                b'@' => {
                    self.bump_char();
                    TokenKind::At
                }
                b'*' => {
                    self.bump_char();
                    if self.peek() == Some(b'*') {
                        self.bump_char();
                        TokenKind::Caret
                    } else {
                        TokenKind::Star
                    }
                }
                b'-' => {
                    self.bump_char();
                    if self.peek() == Some(b'>') {
                        self.bump_char();
                        if self.peek() == Some(b'>') {
                            self.bump_char();
                            let sp = self.span_from(start, start_line, start_col);
                            self.diagnostics.push(SoR2Diagnostic::new(
                                DiagnosticCode::E001,
                                "super-assignment operator `->>` mutates enclosing lexical environments",
                                self.filename,
                                sp,
                                self.src,
                                Some("return updated state explicitly instead of using `->>`".to_owned()),
                            ));
                            TokenKind::SuperAssign
                        } else {
                            TokenKind::RightAssign
                        }
                    } else {
                        TokenKind::Minus
                    }
                }
                b'<' => {
                    self.bump_char();
                    if self.peek() == Some(b'-') {
                        self.bump_char();
                        TokenKind::LeftAssign
                    } else if self.peek() == Some(b'<') && self.peek_at(1) == Some(b'-') {
                        self.bump_char();
                        self.bump_char();
                        TokenKind::SuperAssign
                    } else if self.peek() == Some(b'=') {
                        self.bump_char();
                        TokenKind::Le
                    } else {
                        TokenKind::Lt
                    }
                }
                b'>' => {
                    self.bump_char();
                    if self.peek() == Some(b'=') {
                        self.bump_char();
                        TokenKind::Ge
                    } else {
                        TokenKind::Gt
                    }
                }
                b'=' => {
                    self.bump_char();
                    if self.peek() == Some(b'=') {
                        self.bump_char();
                        TokenKind::EqEq
                    } else {
                        TokenKind::Eq
                    }
                }
                b'!' => {
                    self.bump_char();
                    if self.peek() == Some(b'=') {
                        self.bump_char();
                        TokenKind::NotEq
                    } else {
                        TokenKind::Bang
                    }
                }
                b'&' => {
                    self.bump_char();
                    if self.peek() == Some(b'&') {
                        self.bump_char();
                        TokenKind::AndAnd
                    } else {
                        TokenKind::And
                    }
                }
                b'|' => {
                    self.bump_char();
                    if self.peek() == Some(b'|') {
                        self.bump_char();
                        TokenKind::OrOr
                    } else {
                        TokenKind::Or
                    }
                }
                b':' => {
                    self.bump_char();
                    if self.peek() == Some(b':') {
                        self.bump_char();
                        if self.peek() == Some(b':') {
                            self.bump_char();
                            TokenKind::ColonColonColon
                        } else {
                            TokenKind::ColonColon
                        }
                    } else {
                        TokenKind::Colon
                    }
                }
                _ => {
                    let ch = self.bump_char().unwrap_or('?');
                    let sp = self.span_from(start, start_line, start_col);
                    self.push_error(
                        sp,
                        format!("unexpected character `{ch}` in R source"),
                        Some("remove or quote non-standard character".to_owned()),
                    );
                    continue;
                }
            };

            tokens.push(Token {
                kind,
                span: self.span_from(start, start_line, start_col),
            });
        }

        let eof_span = Span::new(self.pos, self.pos, self.line, self.col, self.line, self.col);
        tokens.push(Token {
            kind: TokenKind::Eof,
            span: eof_span,
        });

        if self.diagnostics.is_empty() {
            Ok(tokens)
        } else {
            Err(self.diagnostics)
        }
    }

    fn lex_string(&mut self, quote: u8, start: usize, line: usize, col: usize) -> TokenKind {
        self.bump_char();
        let mut out = String::new();
        while let Some(ch) = self.bump_char() {
            if ch as u32 == u32::from(quote) {
                return TokenKind::Str(out);
            }
            if ch == '\\' {
                match self.bump_char() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('\\') => out.push('\\'),
                    Some('"') => out.push('"'),
                    Some('\'') => out.push('\''),
                    Some(other) => out.push(other),
                    None => break,
                }
            } else {
                out.push(ch);
            }
        }
        let sp = self.span_from(start, line, col);
        self.push_error(
            sp,
            "unterminated string literal",
            Some("close the string with a matching quote".to_owned()),
        );
        TokenKind::Str(out)
    }

    fn lex_backtick_ident(&mut self, start: usize, line: usize, col: usize) -> TokenKind {
        self.bump_char();
        let mut out = String::new();
        while let Some(ch) = self.bump_char() {
            if ch == '`' {
                return TokenKind::Ident(out);
            }
            out.push(ch);
        }
        let sp = self.span_from(start, line, col);
        self.push_error(
            sp,
            "unterminated backtick-quoted identifier",
            Some("close the identifier with `` ` ``".to_owned()),
        );
        TokenKind::Ident(out)
    }

    fn lex_number(&mut self, start: usize, line: usize, col: usize) -> TokenKind {
        // Hexadecimal integer literal (0x...)
        if self.peek() == Some(b'0') && matches!(self.peek_at(1), Some(b'x' | b'X')) {
            self.bump_char();
            self.bump_char();
            let hex_start = self.pos;
            while self.peek().is_some_and(|c| c.is_ascii_hexdigit()) {
                self.bump_char();
            }
            let is_int = self.peek() == Some(b'L');
            let hex_str = self.src.get(hex_start..self.pos).unwrap_or("");
            if is_int {
                self.bump_char();
            }
            if let Ok(val) = i64::from_str_radix(hex_str, 16) {
                return if is_int {
                    TokenKind::Int(val)
                } else {
                    TokenKind::Float(val as f64)
                };
            }
            let sp = self.span_from(start, line, col);
            self.push_error(
                sp,
                format!("invalid hexadecimal literal `0x{hex_str}`"),
                None,
            );
            return TokenKind::Float(0.0);
        }

        let mut has_dot = false;
        let mut has_exp = false;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.bump_char();
        }
        if self.peek() == Some(b'.') {
            has_dot = true;
            self.bump_char();
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.bump_char();
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            has_exp = true;
            self.bump_char();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.bump_char();
            }
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.bump_char();
            }
        }

        let raw = self.src.get(start..self.pos).unwrap_or("0");
        if self.peek() == Some(b'L') {
            self.bump_char();
            if !has_dot && !has_exp {
                if let Ok(v) = raw.parse::<i64>() {
                    return TokenKind::Int(v);
                }
            } else if let Ok(v) = raw.parse::<f64>() {
                return TokenKind::Int(v as i64);
            }
            let sp = self.span_from(start, line, col);
            self.push_error(sp, format!("invalid integer literal `{raw}L`"), None);
            return TokenKind::Int(0);
        }

        match raw.parse::<f64>() {
            Ok(v) => TokenKind::Float(v),
            Err(_) => {
                let sp = self.span_from(start, line, col);
                self.push_error(sp, format!("invalid numeric literal `{raw}`"), None);
                TokenKind::Float(0.0)
            }
        }
    }

    fn lex_ident_or_keyword(&mut self) -> TokenKind {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'.' {
                self.bump_char();
            } else {
                break;
            }
        }
        let ident = self.src.get(start..self.pos).unwrap_or("");
        match ident {
            "function" => TokenKind::KwFunction,
            "if" => TokenKind::KwIf,
            "else" => TokenKind::KwElse,
            "for" => TokenKind::KwFor,
            "in" => TokenKind::KwIn,
            "while" => TokenKind::KwWhile,
            "repeat" => TokenKind::KwRepeat,
            "break" => TokenKind::KwBreak,
            "next" => TokenKind::KwNext,
            "return" => TokenKind::KwReturn,
            "TRUE" => TokenKind::KwTrue,
            "FALSE" => TokenKind::KwFalse,
            "NULL" => TokenKind::KwNull,
            "NA" | "NA_real_" | "NA_integer_" | "NA_character_" | "NA_complex_" => TokenKind::KwNa,
            "Inf" => TokenKind::KwInf,
            "NaN" => TokenKind::KwNaN,
            other => TokenKind::Ident(other.to_owned()),
        }
    }

    fn lex_percent_op(&mut self, start: usize, line: usize, col: usize) -> TokenKind {
        self.bump_char(); // opening '%'
        while let Some(b) = self.peek() {
            if b == b'\n' {
                let sp = self.span_from(start, line, col);
                self.push_error(
                    sp,
                    "unterminated `%...%` infix operator",
                    Some("close the infix operator with `%`".to_owned()),
                );
                return TokenKind::Infix(self.src.get(start..self.pos).unwrap_or("%").to_owned());
            }
            self.bump_char();
            if b == b'%' {
                break;
            }
        }
        let op = self.src.get(start..self.pos).unwrap_or("%");
        match op {
            "%*%" => TokenKind::MatMul,
            "%%" => TokenKind::Modulo,
            "%/%" => TokenKind::IntDiv,
            other => TokenKind::Infix(other.to_owned()),
        }
    }
}

/// Tokenize R source code into a span-tracked token stream terminated by [`TokenKind::Eof`].
///
/// # Errors
///
/// Returns `Vec<SoR2Diagnostic>` (`E006` / `E001`) if invalid lexical tokens are encountered.
pub fn lex_r(source: &str, filename: &str) -> Result<Vec<Token>, Vec<SoR2Diagnostic>> {
    Lexer::new(source, filename).lex_all()
}
