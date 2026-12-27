use crate::{
    DiagnosticSeverity, EditorTheme, ScriptDiagnostic, char_offset_to_byte_offset,
    line_col_to_char_offset,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Text,
    Keyword,
    Builtin,
    Function,
    String,
    Number,
    Comment,
    Operator,
}

impl TokenKind {
    pub fn color(self, theme: &EditorTheme) -> egui::Color32 {
        match self {
            Self::Text => theme.text,
            Self::Keyword => theme.keyword,
            Self::Builtin => theme.accent,
            Self::Function => theme.function,
            Self::String => theme.string,
            Self::Number => theme.number,
            Self::Comment => theme.comment,
            Self::Operator => theme.operator,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HighlightSpan {
    pub start: usize,
    pub end: usize,
    pub kind: TokenKind,
}

const RHAI_KEYWORDS: &[&str] = &[
    "let", "const", "fn", "if", "else", "for", "in", "while", "loop", "break", "continue",
    "return", "true", "false", "switch", "match", "private", "import", "export", "as", "try",
    "catch", "throw",
];

const HOST_BUILTINS: &[&str] = &["scx", "params", "length", "angle", "number", "text", "choice"];

const PARTDOWN_KEYWORDS: &[&str] = &[
    "partdown",
    "part",
    "assembly",
    "param",
    "let",
    "sketch",
    "on",
    "in",
    "at",
    "frame",
    "use",
    "joint",
    "close",
    "pose",
    "check",
    "material",
    "color",
    "if",
    "else",
    "for",
    "true",
    "false",
    "length",
    "angle",
    "count",
    "ratio",
    "number",
    "choice",
    "bool",
    "toggle",
    "string",
    "text",
    "temperature",
    "stress",
    "made",
    "by",
    "then",
    "or",
    "as",
    "bought",
    "designation",
    "mass",
    "com",
    "datum",
    "tolerance",
    "fit",
    "keep",
];

const PARTDOWN_BUILTINS: &[&str] = &[
    "extrude",
    "cut",
    "hole",
    "fillet",
    "chamfer",
    "revolve",
    "loft",
    "tube",
    "sweep",
    "shell",
    "mirror",
    "mirrored",
    "repeat",
    "spin",
    "sew",
    "skin",
    "plot",
    "formula",
    "placed",
    "scaled",
    "spread",
    "outline",
    "sculpt",
    "flange",
    "rib",
    "lip",
    "fill",
    "thicken",
    "split",
    "rect",
    "circle",
    "slot",
    "polygon",
    "ngon",
    "gear",
    "union",
    "subtract",
    "intersect",
    "offset",
    "translate",
    "rotate",
    "scale",
    "row",
    "grid",
    "ring",
    "edges",
    "place",
    "axis",
    "xy",
    "xz",
    "yz",
    "pi",
    "gravity",
    "absolute_zero",
    "mm",
    "cm",
    "m",
    "ft",
    "deg",
    "rad",
    "concave",
    "convex",
    "vertical",
    "horizontal",
    "circular",
    "top",
    "bottom",
    "front",
    "back",
    "left",
    "right",
    "start",
    "end",
    "through",
    "both",
    "center",
    "all",
];

fn push_span(spans: &mut Vec<HighlightSpan>, start: usize, end: usize, kind: TokenKind) {
    if start >= end {
        return;
    }
    if let Some(last) = spans.last_mut()
        && last.kind == kind
        && last.end == start
    {
        last.end = end;
        return;
    }
    spans.push(HighlightSpan { start, end, kind });
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_operator_byte(b: u8) -> bool {
    matches!(
        b,
        b'+' | b'-'
            | b'*'
            | b'/'
            | b'%'
            | b'='
            | b'!'
            | b'<'
            | b'>'
            | b'&'
            | b'|'
            | b'^'
            | b'~'
            | b'?'
            | b':'
            | b'.'
    )
}

fn scan_string(code: &str, start: usize, quote: u8) -> usize {
    let bytes = code.as_bytes();
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i += 1;
            if i < bytes.len() {
                let ch_len = code[i..].chars().next().map_or(1, char::len_utf8);
                i += ch_len;
            }
            continue;
        }
        if b == quote {
            return i + 1;
        }
        i += 1;
    }
    bytes.len()
}

fn scan_line_comment(bytes: &[u8], start: usize) -> usize {
    let mut i = start + 2;
    while i < bytes.len() && bytes[i] != b'\n' {
        i += 1;
    }
    i
}

fn scan_block_comment(bytes: &[u8], start: usize) -> usize {
    let mut i = start + 2;
    let mut depth = 1usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'/' && bytes[i + 1] == b'*' {
            depth += 1;
            i += 2;
        } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
            depth -= 1;
            i += 2;
            if depth == 0 {
                return i;
            }
        } else {
            i += 1;
        }
    }
    bytes.len()
}

fn scan_number(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    if bytes[i] == b'0' && i + 1 < bytes.len() {
        match bytes[i + 1] {
            b'x' | b'X' => {
                i += 2;
                while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
                return i;
            }
            b'b' | b'B' => {
                i += 2;
                while i < bytes.len() && (matches!(bytes[i], b'0' | b'1' | b'_')) {
                    i += 1;
                }
                return i;
            }
            b'o' | b'O' => {
                i += 2;
                while i < bytes.len() && (matches!(bytes[i], b'0'..=b'7' | b'_')) {
                    i += 1;
                }
                return i;
            }
            _ => {}
        }
    }

    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
        i += 1;
    }

    if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
        i += 1;
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }

    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        let mut exp_i = i + 1;
        if exp_i < bytes.len() && matches!(bytes[exp_i], b'+' | b'-') {
            exp_i += 1;
        }
        if exp_i < bytes.len() && bytes[exp_i].is_ascii_digit() {
            i = exp_i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        }
    }

    i
}

/// Tokenizes Rhai source code into contiguous byte spans covering the entire input.
pub fn tokenize_rhai(code: &str) -> Vec<HighlightSpan> {
    tokenize_with_tables(code, RHAI_KEYWORDS, HOST_BUILTINS, false)
}

/// Tokenizes PartDown 2 source code into contiguous byte spans covering the entire input.
pub fn tokenize_partdown(code: &str) -> Vec<HighlightSpan> {
    tokenize_with_tables(code, PARTDOWN_KEYWORDS, PARTDOWN_BUILTINS, true)
}

fn tokenize_with_tables(
    code: &str,
    keywords: &[&str],
    builtins: &[&str],
    hash_comments: bool,
) -> Vec<HighlightSpan> {
    let bytes = code.as_bytes();
    let mut spans = Vec::with_capacity(code.len() / 6 + 4);
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];

        if hash_comments && b == b'#' {
            let mut end = i + 1;
            while end < bytes.len() && bytes[end] != b'\n' {
                end += 1;
            }
            push_span(&mut spans, i, end, TokenKind::Comment);
            i = end;
            continue;
        }

        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            let end = scan_line_comment(bytes, i);
            push_span(&mut spans, i, end, TokenKind::Comment);
            i = end;
            continue;
        }

        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let end = scan_block_comment(bytes, i);
            push_span(&mut spans, i, end, TokenKind::Comment);
            i = end;
            continue;
        }

        if b == b'"' || b == b'`' {
            let end = scan_string(code, i, b);
            push_span(&mut spans, i, end, TokenKind::String);
            i = end;
            continue;
        }

        if b.is_ascii_digit() {
            let end = scan_number(bytes, i);
            push_span(&mut spans, i, end, TokenKind::Number);
            i = end;
            continue;
        }

        if is_ident_start(b) {
            let mut end = i + 1;
            while end < bytes.len() && is_ident_continue(bytes[end]) {
                end += 1;
            }
            let ident = &code[i..end];
            let kind = if keywords.contains(&ident) {
                TokenKind::Keyword
            } else if builtins.contains(&ident) {
                TokenKind::Builtin
            } else {
                let mut look = end;
                while look < bytes.len() && matches!(bytes[look], b' ' | b'\t') {
                    look += 1;
                }
                if look < bytes.len() && bytes[look] == b'(' {
                    TokenKind::Function
                } else {
                    TokenKind::Text
                }
            };
            push_span(&mut spans, i, end, kind);
            i = end;
            continue;
        }

        if is_operator_byte(b) {
            let mut end = i + 1;
            while end < bytes.len() && is_operator_byte(bytes[end]) {
                if bytes[end] == b'/'
                    && end + 1 < bytes.len()
                    && matches!(bytes[end + 1], b'/' | b'*')
                {
                    break;
                }
                end += 1;
            }
            push_span(&mut spans, i, end, TokenKind::Operator);
            i = end;
            continue;
        }

        let ch_len = code[i..].chars().next().map_or(1, char::len_utf8);
        push_span(&mut spans, i, i + ch_len, TokenKind::Text);
        i += ch_len;
    }

    spans
}

fn default_diagnostic_end_byte(code: &str, start_byte: usize) -> usize {
    let Some(rest) = code.get(start_byte..) else {
        return start_byte;
    };
    let mut iter = rest.char_indices();
    let Some((_, first)) = iter.next() else {
        return start_byte;
    };
    if first == '\n' {
        return start_byte;
    }
    if !(first.is_ascii_alphanumeric() || first == '_') {
        return start_byte + first.len_utf8();
    }
    let mut len = first.len_utf8();
    for (idx, ch) in iter {
        if !(ch.is_ascii_alphanumeric() || ch == '_') {
            break;
        }
        len = idx + ch.len_utf8();
    }
    start_byte + len
}

fn diagnostic_byte_span(code: &str, diag: &ScriptDiagnostic) -> Option<(usize, usize)> {
    if code.is_empty() {
        return None;
    }
    let line = diag.line.max(1);
    let col = diag.column.max(1);
    let start_char = line_col_to_char_offset(code, line, col);
    let start_byte = char_offset_to_byte_offset(code, start_char);

    let end_byte = if let Some(end_col) = diag.end_column {
        let end_char = line_col_to_char_offset(code, line, end_col.max(col));
        char_offset_to_byte_offset(code, end_char)
    } else {
        default_diagnostic_end_byte(code, start_byte)
    };

    if end_byte > start_byte {
        Some((start_byte, end_byte))
    } else if start_byte < code.len() {
        let next = code[start_byte..].chars().next()?;
        if next == '\n' { None } else { Some((start_byte, start_byte + next.len_utf8())) }
    } else {
        None
    }
}

fn highest_severity_at(
    diag_spans: &[(usize, usize, DiagnosticSeverity)],
    byte_pos: usize,
) -> Option<DiagnosticSeverity> {
    let mut result = None;
    for &(start, end, severity) in diag_spans {
        if byte_pos >= start && byte_pos < end {
            match (result, severity) {
                (_, DiagnosticSeverity::Error) => return Some(DiagnosticSeverity::Error),
                (None, DiagnosticSeverity::Warning) => result = Some(DiagnosticSeverity::Warning),
                _ => {}
            }
        }
    }
    result
}

/// Builds a syntax-highlighted [`egui::text::LayoutJob`] with inline diagnostic underlines
/// for Rhai source code.
pub fn build_layout_job(
    code: &str,
    diagnostics: &[ScriptDiagnostic],
    theme: &EditorTheme,
    font_id: egui::FontId,
    wrap_width: f32,
) -> egui::text::LayoutJob {
    build_layout_job_for_language(code, "rhai", diagnostics, theme, font_id, wrap_width)
}

/// Builds a syntax-highlighted [`egui::text::LayoutJob`] with inline diagnostic underlines
/// for the given script language (`"rhai"` or `"partdown"`).
pub fn build_layout_job_for_language(
    code: &str,
    language: &str,
    diagnostics: &[ScriptDiagnostic],
    theme: &EditorTheme,
    font_id: egui::FontId,
    wrap_width: f32,
) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    job.wrap.max_width = wrap_width;

    if code.is_empty() {
        return job;
    }

    let spans = if language == "partdown" { tokenize_partdown(code) } else { tokenize_rhai(code) };
    let diag_spans: Vec<(usize, usize, DiagnosticSeverity)> = diagnostics
        .iter()
        .filter_map(|diag| diagnostic_byte_span(code, diag).map(|(s, e)| (s, e, diag.severity)))
        .collect();

    if diag_spans.is_empty() {
        for span in spans {
            job.append(
                &code[span.start..span.end],
                0.0,
                make_text_format(&font_id, span.kind.color(theme), egui::Stroke::NONE),
            );
        }
        return job;
    }

    let mut boundaries = Vec::with_capacity(diag_spans.len() * 2);
    for &(start, end, _) in &diag_spans {
        boundaries.push(start);
        boundaries.push(end);
    }
    boundaries.sort_unstable();
    boundaries.dedup();

    for span in spans {
        let mut cursor = span.start;
        for &boundary in &boundaries {
            if boundary <= cursor {
                continue;
            }
            if boundary >= span.end {
                break;
            }
            append_formatted_segment(
                &mut job,
                &code[cursor..boundary],
                span.kind,
                highest_severity_at(&diag_spans, cursor),
                theme,
                &font_id,
            );
            cursor = boundary;
        }
        if cursor < span.end {
            append_formatted_segment(
                &mut job,
                &code[cursor..span.end],
                span.kind,
                highest_severity_at(&diag_spans, cursor),
                theme,
                &font_id,
            );
        }
    }

    job
}

fn make_text_format(
    font_id: &egui::FontId,
    color: egui::Color32,
    underline: egui::Stroke,
) -> egui::TextFormat {
    egui::TextFormat {
        font_id: font_id.clone(),
        color,
        underline,
        line_height: Some((font_id.size * 1.48).round()),
        ..Default::default()
    }
}

fn append_formatted_segment(
    job: &mut egui::text::LayoutJob,
    slice: &str,
    kind: TokenKind,
    severity: Option<DiagnosticSeverity>,
    theme: &EditorTheme,
    font_id: &egui::FontId,
) {
    let underline = match severity {
        Some(DiagnosticSeverity::Error) => egui::Stroke::new(1.5, theme.error),
        Some(DiagnosticSeverity::Warning) => egui::Stroke::new(1.5, theme.warning),
        None => egui::Stroke::NONE,
    };
    job.append(slice, 0.0, make_text_format(font_id, kind.color(theme), underline));
}
