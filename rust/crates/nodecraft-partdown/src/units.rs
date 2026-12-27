//! PartDown 1/2/3 unit conversions, dimensionality, constant folding, linter, and control extraction.

use nodecraft_node_contract::{ScriptControl, ScriptControlKind};

use crate::ast::{BinaryOp, Expr, PartdownDiagnostic, StmtKind, UnaryOp};
use crate::parser::parse_partdown;

/// Dimensional kind of a PartDown quantity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitKind {
    Length,
    Angle,
    Mass,
    Force,
    Torque,
    Pressure,
    Area,
    Volume,
    Density,
    Time,
    Frequency,
    Speed,
    Accel,
    Power,
    Temperature,
    Electric,
    Unitless,
}

impl UnitKind {
    /// Canonical param kind string (`"length"`, `"angle"`, `"count"`, etc.).
    #[must_use]
    pub const fn as_param_kind(self) -> &'static str {
        match self {
            Self::Length => "length",
            Self::Angle => "angle",
            Self::Mass => "mass",
            Self::Force => "force",
            Self::Torque => "torque",
            Self::Pressure => "stress",
            Self::Area => "area",
            Self::Volume => "volume",
            Self::Density => "density",
            Self::Time => "time",
            Self::Frequency => "frequency",
            Self::Speed => "speed",
            Self::Accel => "accel",
            Self::Power => "power",
            Self::Temperature => "temperature",
            Self::Electric => "electric",
            Self::Unitless => "ratio",
        }
    }
}

/// Classify a PartDown unit suffix into its dimensional [`UnitKind`].
#[must_use]
pub fn unit_kind(unit: &str) -> Option<UnitKind> {
    match unit {
        "mm" | "cm" | "m" | "um" | "µm" | "inch" | "in" | "ft" => Some(UnitKind::Length),
        "deg" | "°" | "rad" | "rev" => Some(UnitKind::Angle),
        "g" | "kg" | "mg" | "lb" | "lbs" | "oz" => Some(UnitKind::Mass),
        "N" | "kN" | "kgf" | "lbf" => Some(UnitKind::Force),
        "Nmm" | "Nm" | "kgf-cm" => Some(UnitKind::Torque),
        "MPa" | "Pa" | "kPa" | "GPa" | "psi" => Some(UnitKind::Pressure),
        "mm2" | "cm2" | "m2" => Some(UnitKind::Area),
        "mm3" | "cm3" | "mL" | "ml" | "L" | "l" | "fl_oz" => Some(UnitKind::Volume),
        "g/mm3" | "g/cm3" | "kg/m3" => Some(UnitKind::Density),
        "s" | "ms" | "min" | "h" => Some(UnitKind::Time),
        "Hz" | "kHz" => Some(UnitKind::Frequency),
        "mm/s" | "m/s" | "deg/s" | "mm/rev" => Some(UnitKind::Speed),
        "mm/s2" | "m/s2" => Some(UnitKind::Accel),
        "W" | "mW" | "kW" | "Nmm/s" | "W/m2/K" | "m2·K/W" => Some(UnitKind::Power),
        "K" | "degC" | "degF" | "°C" | "°F" => Some(UnitKind::Temperature),
        "V" | "mV" | "A" | "mA" | "mAh" | "Ah" | "Wh" => Some(UnitKind::Electric),
        "lbf/in" | "N/mm" | "mm4" | "1/K" => Some(UnitKind::Unitless),
        _ => None,
    }
}

/// Convert a value with a PartDown unit suffix into PartDown's canonical unit
/// (`mm`, `deg`, `g`, `N`, `Nmm`, `MPa`, `s`, `mm3`, `g/mm3`, `Hz`, `Nmm/s`, `degC`).
#[must_use]
pub fn convert_unit(value: f64, unit: &str) -> Option<f64> {
    match unit {
        // Length -> mm
        "mm" => Some(value),
        "cm" => Some(value * 10.0),
        "m" => Some(value * 1000.0),
        "um" | "µm" => Some(value * 1e-3),
        "inch" | "in" => Some(value * 25.4),
        "ft" => Some(value * 304.8),
        // Angle -> deg
        "deg" | "°" => Some(value),
        "rad" => Some(value.to_degrees()),
        "rev" => Some(value * 360.0),
        // Mass -> g
        "g" => Some(value),
        "kg" => Some(value * 1000.0),
        "mg" => Some(value * 1e-3),
        "lb" | "lbs" => Some(value * 453.592_37),
        "oz" => Some(value * 28.349_523_125),
        // Force -> N
        "N" => Some(value),
        "kN" => Some(value * 1000.0),
        "kgf" => Some(value * 9.806_65),
        "lbf" => Some(value * 4.448_221_615),
        // Torque -> Nmm
        "Nmm" => Some(value),
        "Nm" => Some(value * 1000.0),
        "kgf-cm" => Some(value * 98.066_5),
        // Pressure / stress -> MPa
        "MPa" => Some(value),
        "Pa" => Some(value * 1e-6),
        "kPa" => Some(value * 1e-3),
        "GPa" => Some(value * 1000.0),
        "psi" => Some(value * 0.006_894_757),
        // Area -> mm2
        "mm2" => Some(value),
        "cm2" => Some(value * 100.0),
        "m2" => Some(value * 1e6),
        // Volume -> mm3
        "mm3" => Some(value),
        "cm3" | "mL" | "ml" => Some(value * 1000.0),
        "L" | "l" => Some(value * 1e6),
        "fl_oz" => Some(value * 29_573.529_562_5),
        // Density -> g/mm3
        "g/mm3" => Some(value),
        "g/cm3" => Some(value * 1e-3),
        "kg/m3" => Some(value * 1e-6),
        // Time -> s
        "s" => Some(value),
        "ms" => Some(value * 1e-3),
        "min" => Some(value * 60.0),
        "h" => Some(value * 3600.0),
        // Frequency -> Hz
        "Hz" => Some(value),
        "kHz" => Some(value * 1000.0),
        // Speed / accel / power
        "mm/s" => Some(value),
        "m/s" => Some(value * 1000.0),
        "mm/s2" => Some(value),
        "m/s2" => Some(value * 1000.0),
        "deg/s" => Some(value),
        "mm/rev" => Some(value),
        "W" => Some(value * 1000.0),
        "mW" => Some(value),
        "kW" => Some(value * 1e6),
        "Nmm/s" => Some(value),
        "W/m2/K" | "m2·K/W" => Some(value),
        // Temperature -> degC (kelvin delta preserved as value)
        "K" | "degC" | "°C" => Some(value),
        "degF" | "°F" => Some((value - 32.0) * (5.0 / 9.0)),
        // Electrical & miscellaneous compound units
        "V" | "A" | "mAh" | "Ah" | "Wh" | "mm4" | "1/K" | "N/mm" => Some(value),
        "mV" | "mA" => Some(value * 1e-3),
        "lbf/in" => Some(value * (4.448_221_615 / 25.4)),
        _ => None,
    }
}

/// Evaluate a constant numeric expression (used for `param` defaults and ranges).
pub fn eval_const_number(expr: &Expr) -> Option<f64> {
    match expr {
        Expr::Number { value, unit } => {
            if let Some(u) = unit {
                convert_unit(*value, u).or(Some(*value))
            } else {
                Some(*value)
            }
        }
        Expr::Ident(name) if name == "pi" => Some(std::f64::consts::PI),
        Expr::Ident(name) if name == "gravity" => Some(9806.65),
        Expr::Ident(name) if name == "absolute_zero" => Some(-273.15),
        Expr::Unary { op: UnaryOp::Neg, expr } => eval_const_number(expr).map(|v| -v),
        Expr::Unary { op: UnaryOp::Guess, expr } => eval_const_number(expr),
        Expr::Binary { op: BinaryOp::Div, left, right } => {
            // Handle fractional quantities like `3/4 inch` -> (3 / 4) * 25.4 mm.
            if let (
                Expr::Number { value: num, unit: None },
                Expr::Number { value: den, unit: Some(u) },
            ) = (left.as_ref(), right.as_ref())
                && den.abs() > 1e-12
            {
                return convert_unit(*num / *den, u);
            }
            let l = eval_const_number(left)?;
            let r = eval_const_number(right)?;
            if r.abs() > 1e-12 { Some(l / r) } else { None }
        }
        Expr::Binary { op, left, right } => {
            let l = eval_const_number(left)?;
            let r = eval_const_number(right)?;
            match op {
                BinaryOp::Add => Some(l + r),
                BinaryOp::Sub => Some(l - r),
                BinaryOp::Mul => Some(l * r),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Extract NodeCraft inspector controls from every `param` declaration in PartDown code.
#[must_use]
pub fn describe_partdown_controls(code: &str) -> Vec<ScriptControl> {
    let Ok(doc) = parse_partdown(code) else {
        return Vec::new();
    };
    let mut controls = Vec::new();
    for stmt in &doc.statements {
        if stmt.suppressed {
            continue;
        }
        if let StmtKind::Param { name, kind, default, range, label, .. } = &stmt.kind {
            let default_val = eval_const_number(default).unwrap_or(0.0);
            let min = range.as_ref().and_then(|(lo, _)| eval_const_number(lo));
            let max = range.as_ref().and_then(|(_, hi)| eval_const_number(hi));
            let (control_kind, step) = match kind.as_str() {
                "length" => (ScriptControlKind::Length, 0.5),
                "angle" => (ScriptControlKind::Angle, 1.0),
                "count" => (ScriptControlKind::Unitless, 1.0),
                _ => (ScriptControlKind::Unitless, 0.1),
            };
            controls.push(ScriptControl {
                key: name.clone(),
                label: label.clone().unwrap_or_else(|| name.replace('_', " ")),
                kind: control_kind,
                default: serde_json::json!(default_val),
                min,
                max,
                step: Some(step),
                choices: Vec::new(),
            });
        }
    }
    controls
}

/// Lint PartDown source and return 1-based line/column diagnostics for the code editor.
#[must_use]
pub fn lint_partdown(code: &str) -> Vec<PartdownDiagnostic> {
    match parse_partdown(code) {
        Ok(_) => Vec::new(),
        Err(diags) => diags,
    }
}
