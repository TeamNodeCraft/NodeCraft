//! Parametric Surface: exact B-rep NURBS sheet (or thickened solid) generated
//! from built-in mathematical presets, user-supplied `x(u, v), y(u, v), z(u, v)`
//! equations, or an explicit 2D grid of 3D points.

use std::f64::consts::{E, PI, TAU};

use nodecraft_solidcore::scx_make;
use nodecraft_solidcore::scx_num::units::Length;
use nodecraft_solidcore::scx_nurbs_surface::{Net, fit};
use nodecraft_solidcore::{Brep, SolidBody};

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex};

const BODY_NAME: &str = "Parametric Surface";
const MIN_SAMPLES: usize = 2;
const MAX_SAMPLES: usize = 128;
const THICKEN_EPS: f64 = 1.0e-6;

/// Registered for the `parametric_surface` contract id.
pub(crate) struct ParametricSurfaceNode;

impl BuiltinNode for ParametricSurfaceNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["parametric_surface"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let mode = read_text("parametric_surface", node.values, "mode", "preset")
            .trim()
            .to_ascii_lowercase();
        let thickness = read_number("parametric_surface", node.values, "thickness", 0.0).max(0.0);
        if !thickness.is_finite() {
            return Err("Parametric Surface: thickness must be finite.".into());
        }

        let grid = match mode.as_str() {
            "preset" => build_preset_grid(node.values)?,
            "equation" => build_equation_grid(node.values)?,
            "grid" => parse_point_grid(node.values)?,
            other => {
                return Err(format!(
                    "Parametric Surface: unsupported mode {other:?}; expected \"preset\", \"equation\", or \"grid\"."
                ));
            }
        };

        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let brep = build_nurbs_brep(kernel, grid, thickness)?;
            Ok(TaskResult::from(NodeOutput::Shape(SolidBody::new(brep))))
        }))?;
        if !result.warnings.is_empty() {
            ctx.warn(result.warnings);
        }
        let body = result
            .output
            .into_shape()
            .ok_or_else(|| "Parametric Surface task returned no shape.".to_owned())?;

        let mut part = Part::from_bodies([body]);
        if let Some(inst) = part.bodies.first_mut() {
            inst.name = Some(BODY_NAME.to_owned());
        }
        Ok(part)
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        8
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
        None
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(vec![node.id.to_owned()])
    }
}

struct SampleGrid {
    u_count: usize,
    v_count: usize,
    points: Vec<[f64; 3]>,
}

fn read_number(node_type: &str, values: &serde_json::Value, key: &str, default: f64) -> f64 {
    if let Some(v) = nodecraft_node_contract::resolve_number(node_type, values, key) {
        return v;
    }
    values
        .get(key)
        .and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok())))
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn read_text<'a>(
    node_type: &str,
    values: &'a serde_json::Value,
    key: &str,
    default: &'a str,
) -> std::borrow::Cow<'a, str> {
    if let Some(v) = nodecraft_node_contract::resolve_text(node_type, values, key) {
        return v;
    }
    values
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(std::borrow::Cow::Borrowed)
        .unwrap_or(std::borrow::Cow::Borrowed(default))
}

fn read_sample_count(values: &serde_json::Value, key: &str, default: usize) -> usize {
    let raw = read_number("parametric_surface", values, key, default as f64);
    if !raw.is_finite() {
        return default;
    }
    (raw.round() as isize).clamp(MIN_SAMPLES as isize, MAX_SAMPLES as isize) as usize
}

fn build_preset_grid(values: &serde_json::Value) -> Result<SampleGrid, String> {
    let preset =
        read_text("parametric_surface", values, "preset", "wave").trim().to_ascii_lowercase();
    let u_samples = read_sample_count(values, "uSamples", 12);
    let v_samples = read_sample_count(values, "vSamples", 12);
    let amplitude = read_number("parametric_surface", values, "amplitude", 15.0);
    let width = read_number("parametric_surface", values, "width", 80.0);
    let depth = read_number("parametric_surface", values, "depth", 80.0);

    if !amplitude.is_finite() || !width.is_finite() || !depth.is_finite() {
        return Err("Parametric Surface: amplitude, width, and depth must be finite.".into());
    }
    if width.abs() < 1.0e-3 || depth.abs() < 1.0e-3 {
        return Err("Parametric Surface: width and depth must be non-zero.".into());
    }

    let mut points = Vec::with_capacity(u_samples * v_samples);
    for i in 0..u_samples {
        let u = (i as f64) / ((u_samples - 1) as f64);
        for j in 0..v_samples {
            let v = (j as f64) / ((v_samples - 1) as f64);
            let p = match preset.as_str() {
                "wave" => {
                    let x = (u - 0.5) * width;
                    let y = (v - 0.5) * depth;
                    let z = amplitude * (u * TAU).sin() * (v * TAU).cos();
                    [x, y, z]
                }
                "saddle" => {
                    let s = 2.0 * u - 1.0;
                    let t = 2.0 * v - 1.0;
                    let x = (u - 0.5) * width;
                    let y = (v - 0.5) * depth;
                    let z = amplitude * (s * s - t * t);
                    [x, y, z]
                }
                "dome" => {
                    let x = (u - 0.5) * width;
                    let y = (v - 0.5) * depth;
                    let z = amplitude * ((u - 0.5) * PI).cos() * ((v - 0.5) * PI).cos();
                    [x, y, z]
                }
                "torus" => {
                    let major = (width.abs() * 0.35).max(5.0);
                    let minor = amplitude.abs().max(2.0).min(major * 0.65);
                    // Open tiny slit so clamped B-spline endpoints never trigger non-smooth seam refusal.
                    let theta = u * TAU * 0.995;
                    let phi = v * TAU * 0.995;
                    let ring = major + minor * phi.cos();
                    [ring * theta.cos(), ring * theta.sin(), minor * phi.sin()]
                }
                "mobius" => {
                    let major = (width.abs() * 0.35).max(5.0);
                    let strip = depth.abs() * 0.25;
                    // Open tiny slit so the Möbius strip remains an orientable manifold B-rep face.
                    let theta = u * TAU * 0.995;
                    let s = (v - 0.5) * strip;
                    let half = theta * 0.5;
                    let r = major + s * half.cos();
                    [r * theta.cos(), r * theta.sin(), s * half.sin()]
                }
                "hyperboloid" => {
                    let a = (width.abs() * 0.25).max(2.0);
                    let b = (depth.abs() * 0.25).max(2.0);
                    let h = amplitude.abs().max(5.0) * 2.0;
                    let theta = u * TAU * 0.995;
                    let t = (v - 0.5) * 2.0;
                    let rad = (1.0 + t * t).sqrt();
                    [a * rad * theta.cos(), b * rad * theta.sin(), h * t]
                }
                other => {
                    return Err(format!(
                        "Parametric Surface: unsupported preset {other:?}; expected \"wave\", \"saddle\", \"dome\", \"torus\", \"mobius\", or \"hyperboloid\"."
                    ));
                }
            };
            points.push(p);
        }
    }

    Ok(SampleGrid { u_count: u_samples, v_count: v_samples, points })
}

fn build_equation_grid(values: &serde_json::Value) -> Result<SampleGrid, String> {
    let x_src = read_text("parametric_surface", values, "xExpr", "(u - 0.5) * 80");
    let y_src = read_text("parametric_surface", values, "yExpr", "(v - 0.5) * 80");
    let z_src =
        read_text("parametric_surface", values, "zExpr", "sin(u * tau) * cos(v * tau) * 15");

    let x_expr = parse_expr(&x_src).map_err(|e| format!("Parametric Surface xExpr: {e}"))?;
    let y_expr = parse_expr(&y_src).map_err(|e| format!("Parametric Surface yExpr: {e}"))?;
    let z_expr = parse_expr(&z_src).map_err(|e| format!("Parametric Surface zExpr: {e}"))?;

    let u_min = read_number("parametric_surface", values, "uMin", 0.0);
    let u_max = read_number("parametric_surface", values, "uMax", 1.0);
    let v_min = read_number("parametric_surface", values, "vMin", 0.0);
    let v_max = read_number("parametric_surface", values, "vMax", 1.0);
    if !u_min.is_finite() || !u_max.is_finite() || !v_min.is_finite() || !v_max.is_finite() {
        return Err("Parametric Surface: u/v bounds must be finite.".into());
    }
    if (u_max - u_min).abs() < 1.0e-12 || (v_max - v_min).abs() < 1.0e-12 {
        return Err(
            "Parametric Surface: uMin/uMax and vMin/vMax must span a non-zero range.".into()
        );
    }

    let u_samples = read_sample_count(values, "uSamples", 12);
    let v_samples = read_sample_count(values, "vSamples", 12);

    let mut points = Vec::with_capacity(u_samples * v_samples);
    for i in 0..u_samples {
        let su = (i as f64) / ((u_samples - 1) as f64);
        let u = u_min + su * (u_max - u_min);
        for j in 0..v_samples {
            let sv = (j as f64) / ((v_samples - 1) as f64);
            let v = v_min + sv * (v_max - v_min);
            let x = x_expr.eval(u, v)?;
            let y = y_expr.eval(u, v)?;
            let z = z_expr.eval(u, v)?;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(format!(
                    "Parametric Surface: equation produced non-finite coordinates at (u={u}, v={v})."
                ));
            }
            points.push([x, y, z]);
        }
    }

    Ok(SampleGrid { u_count: u_samples, v_count: v_samples, points })
}

fn parse_point_grid(values: &serde_json::Value) -> Result<SampleGrid, String> {
    let raw = values.get("points").ok_or_else(|| {
        "Parametric Surface: \"grid\" mode requires a 2D \"points\" array of [x, y, z] coordinates."
            .to_owned()
    })?;

    let parsed_owned: serde_json::Value;
    let rows_val = if let Some(s) = raw.as_str() {
        parsed_owned = serde_json::from_str(s)
            .map_err(|e| format!("Parametric Surface: failed to parse \"points\" JSON: {e}"))?;
        &parsed_owned
    } else {
        raw
    };

    let rows = rows_val
        .as_array()
        .ok_or_else(|| "Parametric Surface: \"points\" must be a 2D array of rows.".to_owned())?;
    if rows.len() < 2 {
        return Err("Parametric Surface: \"points\" grid must have at least 2 rows.".into());
    }

    let mut v_count: Option<usize> = None;
    let mut points = Vec::new();
    for (row_idx, row_val) in rows.iter().enumerate() {
        let cols = row_val.as_array().ok_or_else(|| {
            format!("Parametric Surface: \"points\" row {row_idx} must be an array.")
        })?;
        if cols.len() < 2 {
            return Err(format!(
                "Parametric Surface: \"points\" row {row_idx} must have at least 2 points."
            ));
        }
        match v_count {
            None => v_count = Some(cols.len()),
            Some(expected) if expected != cols.len() => {
                return Err(format!(
                    "Parametric Surface: \"points\" grid is ragged (row {row_idx} has {} points, expected {expected}).",
                    cols.len()
                ));
            }
            Some(_) => {}
        }
        for (col_idx, item) in cols.iter().enumerate() {
            let pt = parse_point3(item).ok_or_else(|| {
                format!(
                    "Parametric Surface: invalid 3D point at grid[{row_idx}][{col_idx}]; expected [x, y, z] or {{\"x\", \"y\", \"z\"}}."
                )
            })?;
            points.push(pt);
        }
    }

    Ok(SampleGrid { u_count: rows.len(), v_count: v_count.unwrap_or(0), points })
}

fn parse_point3(v: &serde_json::Value) -> Option<[f64; 3]> {
    if let Some(arr) = v.as_array() {
        if arr.len() >= 3 {
            let x = arr[0].as_f64()?;
            let y = arr[1].as_f64()?;
            let z = arr[2].as_f64()?;
            if x.is_finite() && y.is_finite() && z.is_finite() {
                return Some([x, y, z]);
            }
        }
        return None;
    }
    if let Some(obj) = v.as_object() {
        let x = obj.get("x").and_then(serde_json::Value::as_f64)?;
        let y = obj.get("y").and_then(serde_json::Value::as_f64)?;
        let z = obj.get("z").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
        if x.is_finite() && y.is_finite() && z.is_finite() {
            return Some([x, y, z]);
        }
    }
    None
}

fn uniform_params(count: usize) -> Vec<f64> {
    if count <= 1 {
        return vec![0.0];
    }
    let denom = (count - 1) as f64;
    (0..count).map(|i| (i as f64) / denom).collect()
}

fn build_nurbs_brep(
    kernel: &mut crate::kernel_pool::Kernel,
    grid: SampleGrid,
    thickness: f64,
) -> Result<Brep, String> {
    let net = Net::new(grid.u_count, grid.v_count, grid.points)
        .map_err(|e| format!("Parametric Surface net: {e}"))?;
    let u_params = uniform_params(grid.u_count);
    let v_params = uniform_params(grid.v_count);
    let deg_u = (grid.u_count - 1).min(3);
    let deg_v = (grid.v_count - 1).min(3);

    let surface = fit::interpolate(&net, &u_params, &v_params, (deg_u, deg_v))
        .map_err(|e| format!("Parametric Surface NURBS fit: {e}"))?;

    let made = kernel
        .with_cx(|cx| scx_make::nurbs_sheet(surface, None, cx))
        .map_err(|e| format!("Parametric Surface B-rep sheet: {e}"))?;
    let sheet = Brep::new(made.body);

    if thickness > THICKEN_EPS {
        let how = scx_offset::Thicken::Out(Length::from_mm(thickness));
        let done = kernel
            .with_cx(|cx| scx_offset::thicken(sheet.inner(), how, scx_offset::Join::Extend, cx))
            .map_err(|e| format!("Parametric Surface thicken: {e}"))?;
        Ok(sheet.carry_changes(done.body, &done.changes, &[]))
    } else {
        Ok(sheet)
    }
}

// ---------------------------------------------------------------------------
// Deterministic zero-dependency recursive-descent math expression evaluator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
}

#[derive(Debug, Clone)]
enum Expr {
    Const(f64),
    VarU,
    VarV,
    Neg(Box<Expr>),
    BinOp { op: BinOp, lhs: Box<Expr>, rhs: Box<Expr> },
    UnaryFn { func: UnaryFn, arg: Box<Expr> },
    BinaryFn { func: BinaryFn, a: Box<Expr>, b: Box<Expr> },
}

#[derive(Debug, Clone, Copy)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Debug, Clone, Copy)]
enum UnaryFn {
    Sin,
    Cos,
    Tan,
    Sqrt,
    Abs,
    Exp,
    Ln,
}

#[derive(Debug, Clone, Copy)]
enum BinaryFn {
    Pow,
    Min,
    Max,
    Atan2,
}

impl Expr {
    fn eval(&self, u: f64, v: f64) -> Result<f64, String> {
        let value = match self {
            Self::Const(c) => *c,
            Self::VarU => u,
            Self::VarV => v,
            Self::Neg(inner) => -inner.eval(u, v)?,
            Self::BinOp { op, lhs, rhs } => {
                let a = lhs.eval(u, v)?;
                let b = rhs.eval(u, v)?;
                match op {
                    BinOp::Add => a + b,
                    BinOp::Sub => a - b,
                    BinOp::Mul => a * b,
                    BinOp::Div => a / b,
                    BinOp::Pow => a.powf(b),
                }
            }
            Self::UnaryFn { func, arg } => {
                let x = arg.eval(u, v)?;
                match func {
                    UnaryFn::Sin => x.sin(),
                    UnaryFn::Cos => x.cos(),
                    UnaryFn::Tan => x.tan(),
                    UnaryFn::Sqrt => x.sqrt(),
                    UnaryFn::Abs => x.abs(),
                    UnaryFn::Exp => x.exp(),
                    UnaryFn::Ln => x.ln(),
                }
            }
            Self::BinaryFn { func, a, b } => {
                let x = a.eval(u, v)?;
                let y = b.eval(u, v)?;
                match func {
                    BinaryFn::Pow => x.powf(y),
                    BinaryFn::Min => x.min(y),
                    BinaryFn::Max => x.max(y),
                    BinaryFn::Atan2 => x.atan2(y),
                }
            }
        };
        if !value.is_finite() {
            return Err(format!("non-finite result ({value})"));
        }
        Ok(value)
    }
}

fn tokenize(src: &str) -> Result<Vec<Token>, String> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut tokens = Vec::new();
    while i < bytes.len() {
        let ch = bytes[i] as char;
        if ch.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match ch {
            '+' => {
                tokens.push(Token::Plus);
                i += 1;
            }
            '-' => {
                tokens.push(Token::Minus);
                i += 1;
            }
            '*' => {
                tokens.push(Token::Star);
                i += 1;
            }
            '/' => {
                tokens.push(Token::Slash);
                i += 1;
            }
            '^' => {
                tokens.push(Token::Caret);
                i += 1;
            }
            '(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            ',' => {
                tokens.push(Token::Comma);
                i += 1;
            }
            c if c.is_ascii_digit() || c == '.' => {
                let start = i;
                while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                    i += 1;
                }
                if i < bytes.len() && bytes[i] == b'.' {
                    i += 1;
                    while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    let exp_start = i;
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    let digits_start = i;
                    while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                        i += 1;
                    }
                    if i == digits_start {
                        // Not a valid exponent; roll back.
                        i = exp_start;
                    }
                }
                let slice = &src[start..i];
                let num: f64 =
                    slice.parse().map_err(|_| format!("invalid number literal {slice:?}"))?;
                tokens.push(Token::Number(num));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < bytes.len()
                    && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_')
                {
                    i += 1;
                }
                tokens.push(Token::Ident(src[start..i].to_ascii_lowercase()));
            }
            other => {
                return Err(format!("unexpected character {other:?} in expression"));
            }
        }
    }
    Ok(tokens)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            let tok = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(tok)
        } else {
            None
        }
    }

    fn parse_add_sub(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul_div()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Token::Plus => BinOp::Add,
                Token::Minus => BinOp::Sub,
                _ => break,
            };
            self.next();
            let rhs = self.parse_mul_div()?;
            lhs = Expr::BinOp { op, lhs: Box::new(lhs), rhs: Box::new(rhs) };
        }
        Ok(lhs)
    }

    fn parse_mul_div(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Token::Star => BinOp::Mul,
                Token::Slash => BinOp::Div,
                _ => break,
            };
            self.next();
            let rhs = self.parse_unary()?;
            lhs = Expr::BinOp { op, lhs: Box::new(lhs), rhs: Box::new(rhs) };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(Token::Plus) => {
                self.next();
                self.parse_unary()
            }
            Some(Token::Minus) => {
                self.next();
                Ok(Expr::Neg(Box::new(self.parse_unary()?)))
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<Expr, String> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(Token::Caret)) {
            self.next();
            // Right-associative: `a ^ b ^ c == a ^ (b ^ c)`.
            let exp = self.parse_unary()?;
            Ok(Expr::BinOp { op: BinOp::Pow, lhs: Box::new(base), rhs: Box::new(exp) })
        } else {
            Ok(base)
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Some(Token::Number(n)) => Ok(Expr::Const(n)),
            Some(Token::LParen) => {
                let expr = self.parse_add_sub()?;
                match self.next() {
                    Some(Token::RParen) => Ok(expr),
                    _ => Err("expected closing ')'".into()),
                }
            }
            Some(Token::Ident(name)) => {
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.next();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        loop {
                            args.push(self.parse_add_sub()?);
                            match self.peek() {
                                Some(Token::Comma) => {
                                    self.next();
                                }
                                Some(Token::RParen) => break,
                                _ => return Err("expected ',' or ')' in function call".into()),
                            }
                        }
                    }
                    self.next(); // consume ')'
                    build_function_call(&name, args)
                } else {
                    match name.as_str() {
                        "u" => Ok(Expr::VarU),
                        "v" => Ok(Expr::VarV),
                        "pi" => Ok(Expr::Const(PI)),
                        "tau" => Ok(Expr::Const(TAU)),
                        "e" => Ok(Expr::Const(E)),
                        other => Err(format!("unknown variable or constant {other:?}")),
                    }
                }
            }
            Some(other) => Err(format!("unexpected token {other:?}")),
            None => Err("unexpected end of expression".into()),
        }
    }
}

fn build_function_call(name: &str, mut args: Vec<Expr>) -> Result<Expr, String> {
    let unary = match name {
        "sin" => Some(UnaryFn::Sin),
        "cos" => Some(UnaryFn::Cos),
        "tan" => Some(UnaryFn::Tan),
        "sqrt" => Some(UnaryFn::Sqrt),
        "abs" => Some(UnaryFn::Abs),
        "exp" => Some(UnaryFn::Exp),
        "ln" | "log" => Some(UnaryFn::Ln),
        _ => None,
    };
    if let Some(func) = unary {
        if args.len() != 1 {
            return Err(format!("function {name}() expects 1 argument, got {}", args.len()));
        }
        return Ok(Expr::UnaryFn { func, arg: Box::new(args.remove(0)) });
    }

    let binary = match name {
        "pow" => Some(BinaryFn::Pow),
        "min" => Some(BinaryFn::Min),
        "max" => Some(BinaryFn::Max),
        "atan2" => Some(BinaryFn::Atan2),
        _ => None,
    };
    if let Some(func) = binary {
        if args.len() != 2 {
            return Err(format!("function {name}() expects 2 arguments, got {}", args.len()));
        }
        let b = args.pop().expect("two args");
        let a = args.pop().expect("two args");
        return Ok(Expr::BinaryFn { func, a: Box::new(a), b: Box::new(b) });
    }

    Err(format!("unknown function {name:?}"))
}

fn parse_expr(src: &str) -> Result<Expr, String> {
    let tokens = tokenize(src)?;
    if tokens.is_empty() {
        return Err("expression is empty".into());
    }
    let mut parser = Parser { tokens, pos: 0 };
    let expr = parser.parse_add_sub()?;
    if let Some(extra) = parser.peek() {
        return Err(format!("unexpected trailing token {extra:?}"));
    }
    Ok(expr)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::SketchOutput;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestEval;

    impl PartEval for TestEval {
        fn input_part(&mut self, _ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            Ok(None)
        }
        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }
        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("unused")
        }
        fn input_state(&mut self, _port: &str) -> InputState {
            InputState::Unconnected
        }
        fn union_run(&mut self, _node: NodeView<'_>) -> Option<UnionRun> {
            None
        }
        fn input_parts(&mut self, _port: &str) -> Vec<Result<Arc<Part>, String>> {
            Vec::new()
        }
        fn input_sketch(&mut self, _port: &str) -> Result<Option<Arc<SketchOutput>>, String> {
            Ok(None)
        }
        fn input_sections(&mut self, _port: &str) -> Vec<InputSection> {
            Vec::new()
        }
        fn input_profile(&mut self, _ports: &[&str]) -> Result<ProfileInput, String> {
            Err("unused".into())
        }
        fn publish_sketch(&mut self, _node: NodeView<'_>, _sketch: Arc<SketchOutput>) {}
        fn cached_brep(
            &mut self,
            _node: NodeView<'_>,
        ) -> Result<Arc<nodecraft_solidcore::Brep>, String> {
            Err("unused".into())
        }
        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "parametric-surface-test", 0)
                .map(TaskResult::from)
        }
        fn warn(&mut self, _warnings: Vec<String>) {}
        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}
        fn record_error(&mut self, _message: String) {}
    }

    #[test]
    fn expr_evaluator_handles_precedence_and_functions() {
        let e = parse_expr("sin(u * pi) * cos(v * pi) * 10 + max(1, 2) ^ 3 - abs(-2)")
            .expect("parse expr");
        let val = e.eval(0.5, 0.0).expect("eval");
        // sin(pi/2)*cos(0)*10 + 8 - 2 = 10 + 8 - 2 = 16
        assert!((val - 16.0).abs() < 1.0e-9, "got {val}");
    }

    #[test]
    fn wave_preset_produces_valid_brep_sheet_and_bounds() {
        let mut ctx = TestEval;
        let values = serde_json::json!({
            "mode": "preset",
            "preset": "wave",
            "width": 80.0,
            "depth": 60.0,
            "amplitude": 12.0,
            "uSamples": 10,
            "vSamples": 10,
            "thickness": 0.0
        });
        let view = NodeView::new("ps-wave", "parametric_surface", &values, false);
        let part = ParametricSurfaceNode.evaluate(view, &mut ctx).expect("wave preset");

        assert_eq!(part.bodies.len(), 1);
        let brep = part.bodies[0].body.brep();
        assert!(brep.faces().count() >= 1, "expected NURBS sheet face");
        let (lo, hi) = brep.bounds().expect("bounds");
        assert!(
            (lo[0] + 40.0).abs() < 1.0 && (hi[0] - 40.0).abs() < 1.0,
            "x bounds {lo:?}..{hi:?}"
        );
        assert!(
            (lo[1] + 30.0).abs() < 1.0 && (hi[1] - 30.0).abs() < 1.0,
            "y bounds {lo:?}..{hi:?}"
        );
        assert!(hi[2] - lo[2] > 10.0, "expected non-flat wave Z span, got {lo:?}..{hi:?}");
    }

    #[test]
    fn saddle_preset_produces_valid_brep_sheet() {
        let mut ctx = TestEval;
        let values = serde_json::json!({
            "mode": "preset",
            "preset": "saddle",
            "width": 60.0,
            "depth": 60.0,
            "amplitude": 15.0,
            "uSamples": 9,
            "vSamples": 9,
            "thickness": 0.0
        });
        let view = NodeView::new("ps-saddle", "parametric_surface", &values, false);
        let part = ParametricSurfaceNode.evaluate(view, &mut ctx).expect("saddle preset");

        assert_eq!(part.bodies.len(), 1);
        let brep = part.bodies[0].body.brep();
        assert!(brep.faces().count() >= 1);
        let (lo, hi) = brep.bounds().expect("bounds");
        assert!((lo[2] + 15.0).abs() < 1.0, "expected saddle min Z ≈ -15, got {}", lo[2]);
        assert!((hi[2] - 15.0).abs() < 1.0, "expected saddle max Z ≈ +15, got {}", hi[2]);
    }

    #[test]
    fn custom_equation_evaluates_exact_surface() {
        let mut ctx = TestEval;
        let values = serde_json::json!({
            "mode": "equation",
            "xExpr": "(u - 0.5) * 50",
            "yExpr": "(v - 0.5) * 50",
            "zExpr": "sin(u * pi) * cos(v * pi) * 10",
            "uMin": 0.0,
            "uMax": 1.0,
            "vMin": 0.0,
            "vMax": 1.0,
            "uSamples": 11,
            "vSamples": 11,
            "thickness": 0.0
        });
        let view = NodeView::new("ps-eq", "parametric_surface", &values, false);
        let part = ParametricSurfaceNode.evaluate(view, &mut ctx).expect("custom equation");

        assert_eq!(part.bodies.len(), 1);
        let brep = part.bodies[0].body.brep();
        assert!(brep.faces().count() >= 1);
        let (lo, hi) = brep.bounds().expect("bounds");
        assert!((lo[0] + 25.0).abs() < 0.5 && (hi[0] - 25.0).abs() < 0.5);
        assert!((lo[2] + 10.0).abs() < 0.5 && (hi[2] - 10.0).abs() < 0.5);
    }

    #[test]
    fn grid_mode_interpolates_explicit_points() {
        let mut ctx = TestEval;
        let values = serde_json::json!({
            "mode": "grid",
            "points": [
                [[0.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 40.0, 0.0]],
                [[20.0, 0.0, 0.0], [20.0, 20.0, 8.0], [20.0, 40.0, 0.0]],
                [[40.0, 0.0, 0.0], [40.0, 20.0, 0.0], [40.0, 40.0, 0.0]]
            ],
            "thickness": 0.0
        });
        let view = NodeView::new("ps-grid", "parametric_surface", &values, false);
        let part = ParametricSurfaceNode.evaluate(view, &mut ctx).expect("grid mode");

        assert_eq!(part.bodies.len(), 1);
        let brep = part.bodies[0].body.brep();
        assert!(brep.faces().count() >= 1);
        let (lo, hi) = brep.bounds().expect("bounds");
        assert!((lo[0] - 0.0).abs() < 0.5 && (hi[0] - 40.0).abs() < 0.5);
        assert!((lo[1] - 0.0).abs() < 0.5 && (hi[1] - 40.0).abs() < 0.5);
        assert!(hi[2] >= 7.5, "expected center peak >= 7.5, got {}", hi[2]);
    }
}
