//! PartDown 2 line-based tokenizer.

use crate::ast::{DiagnosticSeverity, PartdownDiagnostic, Span};

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum TokKind {
    Ident(String),
    Number(f64),
    String(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Colon,
    Comma,
    Dot,
    DotDot,
    Plus,
    Minus,
    Star,
    Slash,
    Amp,
    Tilde,
    Eq,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    Newline,
    Eof,
}

#[derive(Clone, Debug)]
pub(crate) struct Token {
    pub(crate) kind: TokKind,
    pub(crate) span: Span,
}

pub(crate) fn lex_line_tokens(
    line_str: &str,
    line_no: usize,
    out: &mut Vec<Token>,
) -> Result<(), PartdownDiagnostic> {
    let bytes = line_str.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b' ' || b == b'\t' || b == b'\r' {
            i += 1;
            continue;
        }
        // Comment `//`
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            break;
        }
        let col = i + 1;
        let span = Span { line: line_no, col };
        match b {
            b'(' => {
                out.push(Token { kind: TokKind::LParen, span });
                i += 1;
            }
            b')' => {
                out.push(Token { kind: TokKind::RParen, span });
                i += 1;
            }
            b'[' => {
                out.push(Token { kind: TokKind::LBracket, span });
                i += 1;
            }
            b']' => {
                out.push(Token { kind: TokKind::RBracket, span });
                i += 1;
            }
            b'{' => {
                out.push(Token { kind: TokKind::LBrace, span });
                i += 1;
            }
            b'}' => {
                out.push(Token { kind: TokKind::RBrace, span });
                i += 1;
            }
            b':' => {
                out.push(Token { kind: TokKind::Colon, span });
                i += 1;
            }
            b',' => {
                out.push(Token { kind: TokKind::Comma, span });
                i += 1;
            }
            b'.' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'.' {
                    out.push(Token { kind: TokKind::DotDot, span });
                    i += 2;
                } else {
                    out.push(Token { kind: TokKind::Dot, span });
                    i += 1;
                }
            }
            b'+' => {
                out.push(Token { kind: TokKind::Plus, span });
                i += 1;
            }
            b'-' => {
                out.push(Token { kind: TokKind::Minus, span });
                i += 1;
            }
            b'*' => {
                out.push(Token { kind: TokKind::Star, span });
                i += 1;
            }
            b'/' => {
                out.push(Token { kind: TokKind::Slash, span });
                i += 1;
            }
            b'&' => {
                out.push(Token { kind: TokKind::Amp, span });
                i += 1;
            }
            b'~' => {
                out.push(Token { kind: TokKind::Tilde, span });
                i += 1;
            }
            b'=' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Token { kind: TokKind::EqEq, span });
                    i += 2;
                } else {
                    out.push(Token { kind: TokKind::Eq, span });
                    i += 1;
                }
            }
            b'!' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Token { kind: TokKind::BangEq, span });
                i += 2;
            }
            b'<' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Token { kind: TokKind::Le, span });
                    i += 2;
                } else {
                    out.push(Token { kind: TokKind::Lt, span });
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Token { kind: TokKind::Ge, span });
                    i += 2;
                } else {
                    out.push(Token { kind: TokKind::Gt, span });
                    i += 1;
                }
            }
            b'"' => {
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 1;
                        s.push(bytes[i] as char);
                        i += 1;
                    } else if bytes[i] == b'"' {
                        i += 1;
                        closed = true;
                        break;
                    } else {
                        let ch = line_str[i..].chars().next().unwrap();
                        s.push(ch);
                        i += ch.len_utf8();
                    }
                }
                if !closed {
                    return Err(PartdownDiagnostic {
                        line: line_no,
                        column: col,
                        end_column: Some(bytes.len() + 1),
                        severity: DiagnosticSeverity::Error,
                        message: "unterminated string literal".into(),
                    });
                }
                out.push(Token { kind: TokKind::String(s), span });
            }
            b'0'..=b'9' => {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < bytes.len()
                    && bytes[i] == b'.'
                    && i + 1 < bytes.len()
                    && bytes[i + 1].is_ascii_digit()
                {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                // Optional scientific exponent, e.g. `23e-6`
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    let save = i;
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    let exp_start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == exp_start {
                        i = save;
                    }
                }
                let text = &line_str[start..i];
                let num = text.parse::<f64>().map_err(|_| PartdownDiagnostic {
                    line: line_no,
                    column: col,
                    end_column: Some(i + 1),
                    severity: DiagnosticSeverity::Error,
                    message: format!("invalid number literal {text:?}"),
                })?;
                out.push(Token { kind: TokKind::Number(num), span });
            }
            _ if b.is_ascii_alphabetic() || b == b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(Token { kind: TokKind::Ident(line_str[start..i].to_owned()), span });
            }
            _ => {
                let ch = line_str[i..].chars().next().unwrap();
                if ch == '°' {
                    out.push(Token { kind: TokKind::Ident("deg".to_owned()), span });
                    i += ch.len_utf8();
                } else {
                    return Err(PartdownDiagnostic {
                        line: line_no,
                        column: col,
                        end_column: Some(col + 1),
                        severity: DiagnosticSeverity::Error,
                        message: format!("unexpected character {ch:?}"),
                    });
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------
