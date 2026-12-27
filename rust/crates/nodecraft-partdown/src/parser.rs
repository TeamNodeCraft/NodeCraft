//! PartDown 2 recursive-descent parser.

use crate::ast::{
    BinaryOp, CallArg, DiagnosticSeverity, DocKind, Expr, PartdownDiagnostic, PartdownDoc,
    SketchStmt, Span, Statement, StmtKind, UnaryOp,
};
use crate::lexer::{TokKind, Token, lex_line_tokens};
use crate::units::{convert_unit, eval_const_number, unit_kind};
use crate::validate::validate_v3;

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn peek_offset(&self, offset: usize) -> Option<&Token> {
        self.tokens.get(self.pos + offset)
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn skip_newlines(&mut self) {
        while matches!(self.peek().kind, TokKind::Newline) {
            self.bump();
        }
    }

    fn expect(&mut self, expected: &TokKind, desc: &str) -> Result<Token, PartdownDiagnostic> {
        let tok = self.peek().clone();
        if &tok.kind == expected {
            Ok(self.bump())
        } else {
            Err(PartdownDiagnostic {
                line: tok.span.line,
                column: tok.span.col,
                end_column: None,
                severity: DiagnosticSeverity::Error,
                message: format!("expected {desc}, found {:?}", tok.kind),
            })
        }
    }

    fn expect_ident(&mut self, desc: &str) -> Result<String, PartdownDiagnostic> {
        let tok = self.peek().clone();
        if let TokKind::Ident(name) = tok.kind {
            self.bump();
            Ok(name)
        } else {
            Err(PartdownDiagnostic {
                line: tok.span.line,
                column: tok.span.col,
                end_column: None,
                severity: DiagnosticSeverity::Error,
                message: format!("expected {desc}, found {:?}", tok.kind),
            })
        }
    }

    fn expect_string(&mut self, desc: &str) -> Result<String, PartdownDiagnostic> {
        let tok = self.peek().clone();
        if let TokKind::String(s) = tok.kind {
            self.bump();
            Ok(s)
        } else {
            Err(PartdownDiagnostic {
                line: tok.span.line,
                column: tok.span.col,
                end_column: None,
                severity: DiagnosticSeverity::Error,
                message: format!("expected {desc}, found {:?}", tok.kind),
            })
        }
    }

    fn skip_to_eol(&mut self) -> String {
        let mut raw = String::new();
        while !matches!(self.peek().kind, TokKind::Newline | TokKind::Eof | TokKind::RBrace) {
            let tok = self.bump();
            if !raw.is_empty() {
                raw.push(' ');
            }
            match tok.kind {
                TokKind::Ident(s) | TokKind::String(s) => raw.push_str(&s),
                TokKind::Number(n) => raw.push_str(&n.to_string()),
                _ => {}
            }
        }
        raw
    }

    fn parse_doc(&mut self) -> Result<PartdownDoc, PartdownDiagnostic> {
        self.skip_newlines();
        let mut version = 2u32;
        if let TokKind::Ident(kw) = &self.peek().kind
            && kw == "partdown"
        {
            let v_span = self.peek().span;
            self.bump();
            if let TokKind::Number(n) = self.peek().kind {
                let v = n as u32;
                if !(1..=3).contains(&v) || (n - f64::from(v)).abs() > 1e-9 {
                    return Err(PartdownDiagnostic {
                        line: v_span.line,
                        column: v_span.col,
                        end_column: None,
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "unsupported PartDown version {n}; supported versions are 1, 2, and 3"
                        ),
                    });
                }
                version = v;
                self.bump();
            } else {
                return Err(PartdownDiagnostic {
                    line: v_span.line,
                    column: v_span.col,
                    end_column: None,
                    severity: DiagnosticSeverity::Error,
                    message: "expected PartDown version number (1, 2, or 3) after 'partdown'"
                        .into(),
                });
            }
            self.skip_newlines();
        }

        let (kind, name, wrapped) = match &self.peek().kind {
            TokKind::Ident(kw) if kw == "part" => {
                self.bump();
                let name = self.expect_string("part name")?;
                self.skip_newlines();
                self.expect(&TokKind::LBrace, "'{'")?;
                (DocKind::Part, name, true)
            }
            TokKind::Ident(kw) if kw == "assembly" => {
                self.bump();
                let name = self.expect_string("assembly name")?;
                self.skip_newlines();
                self.expect(&TokKind::LBrace, "'{'")?;
                (DocKind::Assembly, name, true)
            }
            _ => (DocKind::Part, "Part".to_owned(), false),
        };

        let mut statements = Vec::new();
        loop {
            self.skip_newlines();
            if matches!(self.peek().kind, TokKind::Eof) {
                if wrapped {
                    return Err(PartdownDiagnostic {
                        line: self.peek().span.line,
                        column: self.peek().span.col,
                        end_column: None,
                        severity: DiagnosticSeverity::Error,
                        message: "expected '}' to close part/assembly block".into(),
                    });
                }
                break;
            }
            if matches!(self.peek().kind, TokKind::RBrace) {
                self.bump();
                break;
            }
            statements.push(self.parse_statement()?);
        }

        Ok(PartdownDoc { version, kind, name, statements })
    }

    fn parse_statement(&mut self) -> Result<Statement, PartdownDiagnostic> {
        let span = self.peek().span;
        let kw = match &self.peek().kind {
            TokKind::Ident(s) => s.clone(),
            other => {
                return Err(PartdownDiagnostic {
                    line: span.line,
                    column: span.col,
                    end_column: None,
                    severity: DiagnosticSeverity::Error,
                    message: format!("unexpected token {other:?} at start of statement"),
                });
            }
        };

        let kind = match kw.as_str() {
            "material" => {
                self.bump();
                let name = self.expect_string("material name")?;
                let mut density_g_mm3 = None;
                if matches!(self.peek().kind, TokKind::LParen) {
                    self.bump();
                    while !matches!(self.peek().kind, TokKind::RParen | TokKind::Eof) {
                        if let TokKind::Ident(k) = &self.peek().kind
                            && k == "density"
                        {
                            self.bump();
                            self.expect(&TokKind::Colon, "':'")?;
                            let expr = self.parse_expr()?;
                            density_g_mm3 = eval_const_number(&expr);
                        } else {
                            self.bump();
                        }
                        if matches!(self.peek().kind, TokKind::Comma) {
                            self.bump();
                        }
                    }
                    self.expect(&TokKind::RParen, "')'")?;
                }
                StmtKind::Material { name, density_g_mm3 }
            }
            "color" => {
                self.bump();
                if let TokKind::String(hex) = self.peek().kind.clone() {
                    self.bump();
                    StmtKind::Color { target: None, hex }
                } else {
                    let target = self.parse_expr()?;
                    let hex = self.expect_string("hex color")?;
                    StmtKind::Color { target: Some(target), hex }
                }
            }
            "param" => {
                self.bump();
                let name = self.expect_ident("parameter name")?;
                let (explicit_kind, mut kind) = if matches!(self.peek().kind, TokKind::Colon) {
                    self.bump();
                    (true, self.expect_ident("parameter kind")?)
                } else {
                    (false, String::new())
                };
                self.expect(&TokKind::Eq, "'='")?;
                let default = self.parse_expr()?;
                if !explicit_kind {
                    kind = infer_expr_unit(&default)
                        .and_then(unit_kind)
                        .map(|k| k.as_param_kind().to_owned())
                        .unwrap_or_else(|| "length".to_owned());
                }
                let range = if matches!(&self.peek().kind, TokKind::Ident(s) if s == "in") {
                    self.bump();
                    let mut lo = self.parse_additive()?;
                    self.expect(&TokKind::DotDot, "'..'")?;
                    let hi = self.parse_additive()?;
                    // PartDown 3 range shorthand: `10..60 mm` applies the trailing unit to `lo`.
                    if let Some(hi_unit) = infer_expr_unit(&hi) {
                        propagate_unit_if_bare(&mut lo, hi_unit);
                    }
                    Some((lo, hi))
                } else {
                    None
                };
                let label = if let TokKind::String(s) = self.peek().kind.clone() {
                    self.bump();
                    Some(s)
                } else {
                    None
                };
                StmtKind::Param { name, kind, explicit_kind, default, range, label }
            }
            "let" => {
                self.bump();
                let name = self.expect_ident("variable name")?;
                self.expect(&TokKind::Eq, "'='")?;
                let value = self.parse_expr()?;
                StmtKind::Let { name, value }
            }
            "use" => {
                self.bump();
                let name = self.expect_ident("imported part name")?;
                self.expect(&TokKind::Eq, "'='")?;
                let value = self.parse_expr()?;
                StmtKind::Use { name, value }
            }
            "sketch" => {
                self.bump();
                let name = self.expect_ident("sketch name")?;
                let on_kw = self.expect_ident("'on'")?;
                if on_kw != "on" {
                    return Err(PartdownDiagnostic {
                        line: span.line,
                        column: span.col,
                        end_column: None,
                        severity: DiagnosticSeverity::Error,
                        message: format!("expected 'on' after sketch name, found {on_kw:?}"),
                    });
                }
                let plane = self.parse_expr()?;
                let at = if matches!(&self.peek().kind, TokKind::Ident(s) if s == "at") {
                    self.bump();
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                self.skip_newlines();
                self.expect(&TokKind::LBrace, "'{'")?;
                let mut body = Vec::new();
                loop {
                    self.skip_newlines();
                    if matches!(self.peek().kind, TokKind::RBrace | TokKind::Eof) {
                        break;
                    }
                    let s_span = self.peek().span;
                    if matches!(&self.peek().kind, TokKind::Ident(s) if s == "keep") {
                        self.bump();
                        let expr = self.parse_expr()?;
                        body.push(SketchStmt::Keep { expr, span: s_span });
                    } else {
                        let s_name = self.expect_ident("sketch shape name")?;
                        self.expect(&TokKind::Eq, "'='")?;
                        let value = self.parse_expr()?;
                        body.push(SketchStmt::Assign { name: s_name, value, span: s_span });
                    }
                }
                self.expect(&TokKind::RBrace, "'}'")?;
                StmtKind::Sketch { name, plane, at, body }
            }
            "frame" => {
                self.bump();
                let name = self.expect_ident("frame name")?;
                self.expect(&TokKind::Eq, "'='")?;
                let value = self.parse_expr()?;
                StmtKind::Frame { name, value }
            }
            "joint" | "close" => {
                let is_close = kw == "close";
                self.bump();
                let name = self.expect_ident("joint name")?;
                self.expect(&TokKind::Eq, "'='")?;
                let value = self.parse_expr()?;
                StmtKind::Joint { name, is_close, value }
            }
            "pose" => {
                self.bump();
                let name = self.expect_ident("pose name")?;
                self.expect(&TokKind::Eq, "'='")?;
                self.expect(&TokKind::LBracket, "'['")?;
                let mut entries = Vec::new();
                while !matches!(self.peek().kind, TokKind::RBracket | TokKind::Eof) {
                    self.skip_newlines();
                    let j_name = self.expect_ident("joint name")?;
                    self.expect(&TokKind::Colon, "':'")?;
                    let val = self.parse_expr()?;
                    entries.push((j_name, val));
                    if matches!(self.peek().kind, TokKind::Comma) {
                        self.bump();
                    }
                    self.skip_newlines();
                }
                self.expect(&TokKind::RBracket, "']'")?;
                StmtKind::Pose { name, entries }
            }
            "check" => {
                self.bump();
                let expr = self.parse_expr()?;
                StmtKind::Check { expr }
            }
            "mass" | "com" | "bought" | "made" | "or" | "designation" | "datum" | "tolerance"
            | "fit" | "physics" | "arm" => {
                self.bump();
                let raw = self.skip_to_eol();
                StmtKind::Metadata { keyword: kw, raw }
            }
            _ => {
                self.bump();
                self.expect(&TokKind::Eq, "'='")?;
                let value = self.parse_expr()?;
                StmtKind::Feature { name: kw, value }
            }
        };

        Ok(Statement { span, suppressed: false, kind })
    }

    fn parse_expr(&mut self) -> Result<Expr, PartdownDiagnostic> {
        let left = self.parse_comparison()?;
        if matches!(self.peek().kind, TokKind::DotDot) {
            self.bump();
            let right = self.parse_comparison()?;
            Ok(Expr::Range { start: Box::new(left), end: Box::new(right) })
        } else {
            Ok(left)
        }
    }

    fn parse_comparison(&mut self) -> Result<Expr, PartdownDiagnostic> {
        let mut left = self.parse_intersection()?;
        loop {
            let op = match self.peek().kind {
                TokKind::EqEq => BinaryOp::Eq,
                TokKind::BangEq => BinaryOp::Ne,
                TokKind::Lt => BinaryOp::Lt,
                TokKind::Le => BinaryOp::Le,
                TokKind::Gt => BinaryOp::Gt,
                TokKind::Ge => BinaryOp::Ge,
                _ => break,
            };
            self.bump();
            let right = self.parse_intersection()?;
            left = Expr::Binary { op, left: Box::new(left), right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_intersection(&mut self) -> Result<Expr, PartdownDiagnostic> {
        let mut left = self.parse_additive()?;
        while matches!(self.peek().kind, TokKind::Amp) {
            self.bump();
            let right = self.parse_additive()?;
            left = Expr::Binary { op: BinaryOp::And, left: Box::new(left), right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_additive(&mut self) -> Result<Expr, PartdownDiagnostic> {
        let mut left = self.parse_multiplicative()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Plus => BinaryOp::Add,
                TokKind::Minus => BinaryOp::Sub,
                _ => break,
            };
            self.bump();
            let right = self.parse_multiplicative()?;
            left = Expr::Binary { op, left: Box::new(left), right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_multiplicative(&mut self) -> Result<Expr, PartdownDiagnostic> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Star => BinaryOp::Mul,
                TokKind::Slash => BinaryOp::Div,
                _ => break,
            };
            self.bump();
            let right = self.parse_unary()?;
            left = Expr::Binary { op, left: Box::new(left), right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, PartdownDiagnostic> {
        match self.peek().kind {
            TokKind::Minus => {
                self.bump();
                Ok(Expr::Unary { op: UnaryOp::Neg, expr: Box::new(self.parse_unary()?) })
            }
            TokKind::Tilde => {
                self.bump();
                Ok(Expr::Unary { op: UnaryOp::Guess, expr: Box::new(self.parse_unary()?) })
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, PartdownDiagnostic> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek().kind {
                TokKind::Dot => {
                    self.bump();
                    let field = self.expect_ident("member name")?;
                    expr = Expr::Member { object: Box::new(expr), field };
                }
                TokKind::LBracket => {
                    self.bump();
                    let idx = self.parse_expr()?;
                    self.expect(&TokKind::RBracket, "']'")?;
                    expr = Expr::Index { object: Box::new(expr), index: Box::new(idx) };
                }
                TokKind::LParen => {
                    self.bump();
                    let mut args = Vec::new();
                    loop {
                        self.skip_newlines();
                        if matches!(self.peek().kind, TokKind::RParen | TokKind::Eof) {
                            break;
                        }
                        let is_named = matches!(self.peek().kind, TokKind::Ident(_))
                            && matches!(self.peek_offset(1).map(|t| &t.kind), Some(TokKind::Colon));
                        if is_named {
                            let name = self.expect_ident("argument name")?;
                            self.bump(); // ':'
                            let value = self.parse_expr()?;
                            args.push(CallArg { name: Some(name), value });
                        } else {
                            let value = self.parse_expr()?;
                            args.push(CallArg { name: None, value });
                        }
                        self.skip_newlines();
                        if matches!(self.peek().kind, TokKind::Comma) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(&TokKind::RParen, "')'")?;
                    expr = Expr::Call { callee: Box::new(expr), args };
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, PartdownDiagnostic> {
        let tok = self.peek().clone();
        match tok.kind {
            TokKind::Number(n) => {
                self.bump();
                // Check for unit suffix like `deg`, `mm`, `inch`, `kg/m3`, `m/s2`.
                let unit = self.try_parse_unit_suffix();
                Ok(Expr::Number { value: n, unit })
            }
            TokKind::String(s) => {
                self.bump();
                Ok(Expr::String(s))
            }
            TokKind::Ident(ref s) if s == "true" => {
                self.bump();
                Ok(Expr::Bool(true))
            }
            TokKind::Ident(ref s) if s == "false" => {
                self.bump();
                Ok(Expr::Bool(false))
            }
            TokKind::Ident(s) => {
                self.bump();
                Ok(Expr::Ident(s))
            }
            TokKind::LParen => {
                self.bump();
                self.skip_newlines();
                let inner = self.parse_expr()?;
                self.skip_newlines();
                self.expect(&TokKind::RParen, "')'")?;
                Ok(inner)
            }
            TokKind::LBracket => {
                self.bump();
                self.skip_newlines();
                if matches!(self.peek().kind, TokKind::RBracket) {
                    self.bump();
                    return Ok(Expr::List(Vec::new()));
                }
                // Check for map literal `[key: val, ...]`
                let is_map = matches!(self.peek().kind, TokKind::Ident(_))
                    && matches!(self.peek_offset(1).map(|t| &t.kind), Some(TokKind::Colon));
                if is_map {
                    let mut entries = Vec::new();
                    loop {
                        self.skip_newlines();
                        if matches!(self.peek().kind, TokKind::RBracket | TokKind::Eof) {
                            break;
                        }
                        let k = self.expect_ident("map key")?;
                        self.expect(&TokKind::Colon, "':'")?;
                        let v = self.parse_expr()?;
                        entries.push((k, v));
                        self.skip_newlines();
                        if matches!(self.peek().kind, TokKind::Comma) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(&TokKind::RBracket, "']'")?;
                    Ok(Expr::Map(entries))
                } else {
                    let mut items = Vec::new();
                    loop {
                        self.skip_newlines();
                        if matches!(self.peek().kind, TokKind::RBracket | TokKind::Eof) {
                            break;
                        }
                        items.push(self.parse_expr()?);
                        self.skip_newlines();
                        if matches!(self.peek().kind, TokKind::Comma) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(&TokKind::RBracket, "']'")?;
                    Ok(Expr::List(items))
                }
            }
            other => Err(PartdownDiagnostic {
                line: tok.span.line,
                column: tok.span.col,
                end_column: None,
                severity: DiagnosticSeverity::Error,
                message: format!("expected expression, found {other:?}"),
            }),
        }
    }

    fn try_parse_unit_suffix(&mut self) -> Option<String> {
        let TokKind::Ident(u) = &self.peek().kind else {
            return None;
        };
        // Don't swallow keywords like `in` (used in `param x: length = 40 in 20..80`)!
        if u == "in" || u == "on" || u == "at" || u == "as" || u == "then" || u == "by" {
            return None;
        }
        // Check 3-part compound units like `W/m2/K`
        if matches!(self.peek_offset(1).map(|t| &t.kind), Some(TokKind::Slash))
            && let Some(Token { kind: TokKind::Ident(mid), .. }) = self.peek_offset(2)
            && matches!(self.peek_offset(3).map(|t| &t.kind), Some(TokKind::Slash))
            && let Some(Token { kind: TokKind::Ident(den), .. }) = self.peek_offset(4)
        {
            let compound3 = format!("{u}/{mid}/{den}");
            if convert_unit(1.0, &compound3).is_some() {
                for _ in 0..5 {
                    self.bump();
                }
                return Some(compound3);
            }
        }
        // Check hyphenated compound units like `kgf-cm`
        if matches!(self.peek_offset(1).map(|t| &t.kind), Some(TokKind::Minus))
            && let Some(Token { kind: TokKind::Ident(rhs), .. }) = self.peek_offset(2)
        {
            let compound_dash = format!("{u}-{rhs}");
            if convert_unit(1.0, &compound_dash).is_some() {
                for _ in 0..3 {
                    self.bump();
                }
                return Some(compound_dash);
            }
        }
        // Check 2-part compound units like `kg/m3`, `g/cm3`, `m/s2`, `deg/s`, `mm/rev`, `lbf/in`
        if matches!(self.peek_offset(1).map(|t| &t.kind), Some(TokKind::Slash))
            && let Some(Token { kind: TokKind::Ident(den), .. }) = self.peek_offset(2)
        {
            let compound = format!("{u}/{den}");
            if convert_unit(1.0, &compound).is_some() {
                self.bump();
                self.bump();
                self.bump();
                return Some(compound);
            }
        }
        if convert_unit(1.0, u).is_some() {
            let unit = u.clone();
            self.bump();
            return Some(unit);
        }
        None
    }
}

/// Extract the unit suffix of a simple constant expression (for `param` kind inference
/// and `10..60 mm` range unit propagation).
pub(crate) fn infer_expr_unit(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Number { unit, .. } => unit.as_deref(),
        Expr::Unary { expr, .. } => infer_expr_unit(expr),
        Expr::Binary { left, right, .. } => {
            infer_expr_unit(right).or_else(|| infer_expr_unit(left))
        }
        _ => None,
    }
}

fn propagate_unit_if_bare(expr: &mut Expr, unit: &str) {
    match expr {
        Expr::Number { unit: u, .. } if u.is_none() => *u = Some(unit.to_owned()),
        Expr::Unary { expr: inner, .. } => propagate_unit_if_bare(inner, unit),
        _ => {}
    }
}

/// Parse PartDown 1, 2, or 3 source code into a [`PartdownDoc`].
pub fn parse_partdown(code: &str) -> Result<PartdownDoc, Vec<PartdownDiagnostic>> {
    let mut tokens = Vec::new();
    let mut errors = Vec::new();
    let mut suppressed_lines = Vec::new();

    for (idx, line) in code.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = line.trim_start();
        if trimmed.starts_with("//off ") || trimmed == "//off" {
            suppressed_lines.push(line_no);
            continue;
        }
        if let Err(diag) = lex_line_tokens(line, line_no, &mut tokens) {
            errors.push(diag);
        }
        tokens.push(Token {
            kind: TokKind::Newline,
            span: Span { line: line_no, col: line.len() + 1 },
        });
    }
    if !errors.is_empty() {
        return Err(errors);
    }
    let last_line = code.lines().count().max(1);
    tokens.push(Token { kind: TokKind::Eof, span: Span { line: last_line, col: 1 } });

    let mut parser = Parser::new(tokens);
    let doc = parser.parse_doc().map_err(|diag| vec![diag])?;
    if doc.version == 3 {
        let v3_errors = validate_v3(&doc);
        if !v3_errors.is_empty() {
            return Err(v3_errors);
        }
    }
    Ok(doc)
}
