//! PartDown 3 static unit, parameter, and naming validation.
//!
//! Runs only when `doc.version == 3`, keeping `partdown 1` and `partdown 2`
//! files fully backwards-compatible with bare-millimeter numbers.

use std::collections::{HashMap, HashSet};

use crate::ast::{
    BinaryOp, CallArg, DiagnosticSeverity, Expr, PartdownDiagnostic, PartdownDoc, SketchStmt, Span,
    StmtKind, UnaryOp,
};
use crate::parser::infer_expr_unit;
use crate::units::{UnitKind, unit_kind};

const RESERVED_IDENT: &[&str] = &["in", "on", "true", "false", "material"];
const RESERVED_VALUE_NAME: &[&str] = &["mass", "volume", "area"];

pub(crate) fn validate_v3(doc: &PartdownDoc) -> Vec<PartdownDiagnostic> {
    let mut diags = Vec::new();
    let mut defined: HashSet<String> = HashSet::new();
    let mut var_dims: HashMap<String, UnitKind> = HashMap::new();
    var_dims.insert("pi".into(), UnitKind::Unitless);
    var_dims.insert("gravity".into(), UnitKind::Accel);
    var_dims.insert("absolute_zero".into(), UnitKind::Temperature);

    for stmt in &doc.statements {
        if stmt.suppressed {
            continue;
        }
        let span = stmt.span;
        match &stmt.kind {
            StmtKind::Param { name, kind, explicit_kind, default, range, .. } => {
                check_name(name, true, span, &mut defined, &mut diags);
                let default_unit = infer_expr_unit(default);
                if !explicit_kind && default_unit.is_none() {
                    diags.push(err(
                        span,
                        format!(
                            "param '{name}': it isn't clear what this param measures; add a unit (e.g. 'mm') or a kind (': count' or ': ratio')"
                        ),
                    ));
                }
                let dim =
                    default_unit.and_then(unit_kind).unwrap_or_else(|| kind_str_to_unit_kind(kind));
                var_dims.insert(name.clone(), dim);
                check_expr(default, span, &var_dims, &mut diags);
                if let Some((lo, hi)) = range {
                    check_expr(lo, span, &var_dims, &mut diags);
                    check_expr(hi, span, &var_dims, &mut diags);
                }
            }
            StmtKind::Let { name, value } => {
                check_name(name, true, span, &mut defined, &mut diags);
                check_expr(value, span, &var_dims, &mut diags);
                if let Some(dim) = expr_dim(value, &var_dims) {
                    var_dims.insert(name.clone(), dim);
                }
            }
            StmtKind::Use { name, value }
            | StmtKind::Frame { name, value }
            | StmtKind::Joint { name, value, .. }
            | StmtKind::Feature { name, value } => {
                check_name(name, false, span, &mut defined, &mut diags);
                check_expr(value, span, &var_dims, &mut diags);
            }
            StmtKind::Sketch { name, plane, at, body } => {
                check_name(name, false, span, &mut defined, &mut diags);
                check_expr(plane, span, &var_dims, &mut diags);
                if let Some(at_expr) = at {
                    check_expr(at_expr, span, &var_dims, &mut diags);
                }
                for s in body {
                    match s {
                        SketchStmt::Assign { value, span: s_span, .. }
                        | SketchStmt::Keep { expr: value, span: s_span } => {
                            check_expr(value, *s_span, &var_dims, &mut diags);
                        }
                    }
                }
            }
            StmtKind::Pose { name, entries } => {
                check_name(name, false, span, &mut defined, &mut diags);
                for (_, val) in entries {
                    check_expr(val, span, &var_dims, &mut diags);
                }
            }
            StmtKind::Check { expr } => {
                check_expr(expr, span, &var_dims, &mut diags);
            }
            StmtKind::Color { target: Some(t), .. } => {
                check_expr(t, span, &var_dims, &mut diags);
            }
            StmtKind::Material { .. }
            | StmtKind::Color { target: None, .. }
            | StmtKind::Metadata { .. } => {}
        }
    }
    diags
}

fn check_name(
    name: &str,
    is_value_binding: bool,
    span: Span,
    defined: &mut HashSet<String>,
    diags: &mut Vec<PartdownDiagnostic>,
) {
    if RESERVED_IDENT.contains(&name) {
        diags.push(err(span, format!("'{name}' is a reserved word and cannot be used as a name")));
        return;
    }
    if is_value_binding && RESERVED_VALUE_NAME.contains(&name) {
        diags.push(err(span, format!("param or let cannot be named '{name}' in partdown 3")));
        return;
    }
    if !defined.insert(name.to_owned()) {
        diags.push(err(span, format!("duplicate definition of '{name}'")));
    }
}

fn kind_str_to_unit_kind(kind: &str) -> UnitKind {
    match kind {
        "length" => UnitKind::Length,
        "angle" => UnitKind::Angle,
        "mass" => UnitKind::Mass,
        "force" => UnitKind::Force,
        "torque" => UnitKind::Torque,
        "stress" | "pressure" => UnitKind::Pressure,
        "area" => UnitKind::Area,
        "volume" => UnitKind::Volume,
        "density" => UnitKind::Density,
        "time" => UnitKind::Time,
        "frequency" => UnitKind::Frequency,
        "temperature" | "temperatureChange" => UnitKind::Temperature,
        _ => UnitKind::Unitless,
    }
}

fn expr_dim(expr: &Expr, vars: &HashMap<String, UnitKind>) -> Option<UnitKind> {
    match expr {
        Expr::Number { value, unit } => {
            if let Some(u) = unit {
                unit_kind(u)
            } else if value.abs() == 0.0 {
                None
            } else {
                Some(UnitKind::Unitless)
            }
        }
        Expr::Ident(name) => vars.get(name).copied(),
        Expr::Unary { expr, .. } => expr_dim(expr, vars),
        Expr::Binary { op, left, right } => {
            let ld = expr_dim(left, vars);
            let rd = expr_dim(right, vars);
            match op {
                BinaryOp::Add | BinaryOp::Sub => ld.or(rd),
                BinaryOp::Mul => match (ld, rd) {
                    (Some(UnitKind::Unitless), other) | (other, Some(UnitKind::Unitless)) => other,
                    (Some(d), None) | (None, Some(d)) => Some(d),
                    _ => None,
                },
                BinaryOp::Div => {
                    // `3/4 inch` fractional literal
                    if let (Expr::Number { unit: None, .. }, Expr::Number { unit: Some(u), .. }) =
                        (left.as_ref(), right.as_ref())
                    {
                        return unit_kind(u);
                    }
                    match (ld, rd) {
                        (Some(a), Some(b)) if a == b => Some(UnitKind::Unitless),
                        (Some(a), Some(UnitKind::Unitless)) => Some(a),
                        _ => None,
                    }
                }
                _ => None,
            }
        }
        Expr::Call { callee, args } => {
            if let Expr::Ident(fn_name) = callee.as_ref() {
                match fn_name.as_str() {
                    "min" | "max" | "abs" => args.first().and_then(|a| expr_dim(&a.value, vars)),
                    "sin" | "cos" | "tan" | "floor" | "ceil" | "round" => Some(UnitKind::Unitless),
                    "asin" | "acos" | "atan" | "atan2" => Some(UnitKind::Angle),
                    _ => None,
                }
            } else {
                None
            }
        }
        _ => None,
    }
}

fn check_expr(
    expr: &Expr,
    span: Span,
    vars: &HashMap<String, UnitKind>,
    diags: &mut Vec<PartdownDiagnostic>,
) {
    match expr {
        Expr::Unary { expr: inner, .. } => check_expr(inner, span, vars, diags),
        Expr::Binary { op, left, right } => {
            check_expr(left, span, vars, diags);
            check_expr(right, span, vars, diags);
            if matches!(op, BinaryOp::Add | BinaryOp::Sub) {
                let ld = expr_dim(left, vars);
                let rd = expr_dim(right, vars);
                if let (Some(UnitKind::Length), Some(n)) = (ld, bare_nonzero_literal(right)) {
                    diags.push(err(
                        span,
                        format!(
                            "missing unit on bare number {n} added to a length (did you mean '{n} mm'?)"
                        ),
                    ));
                } else if let (Some(n), Some(UnitKind::Length)) = (bare_nonzero_literal(left), rd) {
                    diags.push(err(
                        span,
                        format!(
                            "missing unit on bare number {n} added to a length (did you mean '{n} mm'?)"
                        ),
                    ));
                }
            }
        }
        Expr::List(items) => {
            for item in items {
                check_expr(item, span, vars, diags);
            }
        }
        Expr::Map(entries) => {
            for (_, v) in entries {
                check_expr(v, span, vars, diags);
            }
        }
        Expr::Range { start, end } => {
            check_expr(start, span, vars, diags);
            check_expr(end, span, vars, diags);
        }
        Expr::Member { object, .. } => check_expr(object, span, vars, diags),
        Expr::Index { object, index } => {
            check_expr(object, span, vars, diags);
            check_expr(index, span, vars, diags);
        }
        Expr::Call { callee, args } => {
            check_expr(callee, span, vars, diags);
            for arg in args {
                check_expr(&arg.value, span, vars, diags);
            }
            if let Expr::Ident(fn_name) = callee.as_ref() {
                check_call_units(fn_name, args, span, diags);
            }
        }
        Expr::Number { .. } | Expr::Bool(_) | Expr::String(_) | Expr::Ident(_) => {}
    }
}

fn bare_nonzero_literal(expr: &Expr) -> Option<f64> {
    match expr {
        Expr::Number { value, unit: None } if value.abs() > 0.0 => Some(*value),
        Expr::Unary { op: UnaryOp::Neg | UnaryOp::Guess, expr } => bare_nonzero_literal(expr),
        _ => None,
    }
}

fn check_length_arg(expr: &Expr, span: Span, diags: &mut Vec<PartdownDiagnostic>) {
    if let Some(n) = bare_nonzero_literal(expr) {
        diags.push(err(
            span,
            format!("missing unit on length {n} (did you mean '{n} mm'?) in partdown 3"),
        ));
    }
}

fn check_angle_arg(expr: &Expr, span: Span, diags: &mut Vec<PartdownDiagnostic>) {
    if let Some(n) = bare_nonzero_literal(expr) {
        diags.push(err(
            span,
            format!("missing unit on angle {n} (did you mean '{n} deg'?) in partdown 3"),
        ));
    }
}

fn check_call_units(
    fn_name: &str,
    args: &[CallArg],
    span: Span,
    diags: &mut Vec<PartdownDiagnostic>,
) {
    let pos_arg = |idx: usize| -> Option<&Expr> {
        args.iter().filter(|a| a.name.is_none()).nth(idx).map(|a| &a.value)
    };
    let named_arg = |key: &str| -> Option<&Expr> {
        args.iter().find(|a| a.name.as_deref() == Some(key)).map(|a| &a.value)
    };

    // Named length arguments across all sketch/feature calls
    for key in [
        "d",
        "r",
        "width",
        "end_width",
        "height",
        "depth",
        "corner",
        "wall",
        "bend",
        "thick",
        "thickness",
        "from",
        "across",
        "margin",
        "counterbore_d",
        "counterbore_depth",
        "countersink_d",
        "pitch",
        "detail",
        "blend",
        "module",
        "relief",
        "inset",
        "wider",
    ] {
        // `plot(t, from: 0, to: 1, ...)` and `row(from: [...])` use `from:` for non-length values too.
        if key == "from" && matches!(fn_name, "plot" | "row") {
            continue;
        }
        if let Some(expr) = named_arg(key) {
            check_length_arg(expr, span, diags);
        }
    }

    // Named angle arguments
    for key in ["turn", "angle", "draft", "start", "step", "countersink_angle", "pressure_angle"] {
        if key == "step" && matches!(fn_name, "grid" | "spread") {
            if let Some(expr) = named_arg(key) {
                check_length_arg(expr, span, diags);
            }
            continue;
        }
        if let Some(expr) = named_arg(key) {
            check_angle_arg(expr, span, diags);
        }
    }

    // Positional length/angle arguments for core primitives & features
    match fn_name {
        "rect" | "ellipse" => {
            if let Some(e) = pos_arg(0) {
                check_length_arg(e, span, diags);
            }
            if let Some(e) = pos_arg(1) {
                check_length_arg(e, span, diags);
            }
        }
        "extrude" | "fillet" | "chamfer" | "round" | "offset" | "thicken" | "flange" => {
            if let Some(e) = pos_arg(1) {
                check_length_arg(e, span, diags);
            }
        }
        "xy" | "xz" | "yz" => {
            if let Some(e) = pos_arg(0) {
                check_length_arg(e, span, diags);
            }
        }
        "turn" => {
            if let Some(e) = pos_arg(1) {
                check_angle_arg(e, span, diags);
            }
        }
        _ => {}
    }
}

fn err(span: Span, message: String) -> PartdownDiagnostic {
    PartdownDiagnostic {
        line: span.line,
        column: span.col,
        end_column: None,
        severity: DiagnosticSeverity::Error,
        message,
    }
}
