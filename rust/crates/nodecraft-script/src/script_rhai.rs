//! Sandboxed Rhai scripting runtime backed by [`OwnedScxHost`].
//!
//! Scripts declare inspector controls via an optional zero-argument `fn controls()`
//! and return one body handle (or an array of body handles) built through `scx`.
//! Compiled ASTs are cached by SHA-256 of the script source so slider drags do
//! not re-parse the script.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use nodecraft_node_contract::{
    MAX_SCRIPT_PORTS, ScriptControl, ScriptControlKind, is_reserved_script_field,
};
use nodecraft_solidcore::{SolidBody, cancel};
use sha2::{Digest, Sha256};

use crate::Kernel;
use crate::scx_host::{BodyHandle, OwnedScxHost};

const AST_CACHE_LIMIT: usize = 256;

static AST_CACHE: OnceLock<Mutex<HashMap<[u8; 32], Arc<rhai::AST>>>> = OnceLock::new();

fn ast_cache() -> &'static Mutex<HashMap<[u8; 32], Arc<rhai::AST>>> {
    AST_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn new_sandboxed_engine() -> rhai::Engine {
    let mut engine = rhai::Engine::new();
    engine.set_max_operations(500_000);
    engine.set_max_expr_depths(64, 32);
    engine.set_max_call_levels(32);
    engine.set_max_array_size(10_000);
    engine.set_max_string_size(64 * 1024);
    engine.on_progress(|_| {
        if cancel::current_stop().is_set() { Some(rhai::Dynamic::from("cancelled")) } else { None }
    });
    register_control_helpers(&mut engine);
    engine
}

fn compile_ast_cached(code: &str) -> Result<Arc<rhai::AST>, rhai::ParseError> {
    let hash: [u8; 32] = Sha256::digest(code.as_bytes()).into();
    {
        let cache = ast_cache().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(ast) = cache.get(&hash) {
            return Ok(Arc::clone(ast));
        }
    }

    let engine = new_sandboxed_engine();
    let ast = Arc::new(engine.compile(code)?);

    let mut cache = ast_cache().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if cache.len() >= AST_CACHE_LIMIT
        && !cache.contains_key(&hash)
        && let Some(evict) = cache.keys().next().copied()
    {
        cache.remove(&evict);
    }
    cache.insert(hash, Arc::clone(&ast));
    Ok(ast)
}

fn compile_cached(code: &str) -> Result<Arc<rhai::AST>, String> {
    compile_ast_cached(code).map_err(|error| error.to_string())
}

fn parse_points_2d(pts: rhai::Array) -> Result<Vec<[f64; 2]>, Box<rhai::EvalAltResult>> {
    let mut points = Vec::with_capacity(pts.len());
    for (idx, item) in pts.into_iter().enumerate() {
        let pair = item
            .into_array()
            .map_err(|_| rhai_err(format!("profile point {idx} must be a [r, z] array")))?;
        if pair.len() != 2 {
            return Err(rhai_err(format!(
                "profile point {idx} must have 2 coordinates, got {}",
                pair.len()
            )));
        }
        points.push([as_f64(pair[0].clone(), "r")?, as_f64(pair[1].clone(), "z")?]);
    }
    Ok(points)
}

fn rhai_err(message: impl Into<String>) -> Box<rhai::EvalAltResult> {
    Box::new(rhai::EvalAltResult::ErrorRuntime(
        rhai::Dynamic::from(message.into()),
        rhai::Position::NONE,
    ))
}

fn format_rhai_error(error: Box<rhai::EvalAltResult>) -> String {
    if cancel::current_stop().is_set() {
        return "cancelled".to_owned();
    }
    match *error {
        rhai::EvalAltResult::ErrorTerminated(token, _)
            if token.clone().into_string().is_ok_and(|s| s == "cancelled") =>
        {
            "cancelled".to_owned()
        }
        other => other.to_string(),
    }
}

fn as_f64(value: rhai::Dynamic, label: &str) -> Result<f64, Box<rhai::EvalAltResult>> {
    let number = if let Ok(v) = value.as_float() {
        v
    } else if let Ok(v) = value.as_int() {
        v as f64
    } else {
        return Err(rhai_err(format!("{label} must be a number, got {}", value.type_name())));
    };
    if !number.is_finite() {
        return Err(rhai_err(format!("{label} must be finite")));
    }
    Ok(number)
}

fn as_opt_f64(value: rhai::Dynamic, label: &str) -> Result<Option<f64>, Box<rhai::EvalAltResult>> {
    if value.is_unit() { Ok(None) } else { as_f64(value, label).map(Some) }
}

fn as_usize(value: rhai::Dynamic, label: &str) -> Result<usize, Box<rhai::EvalAltResult>> {
    let index = value
        .as_int()
        .map_err(|_| rhai_err(format!("{label} must be an integer, got {}", value.type_name())))?;
    usize::try_from(index).map_err(|_| rhai_err(format!("{label} cannot be negative ({index})")))
}

fn as_usize_vec(items: rhai::Array, label: &str) -> Result<Vec<usize>, Box<rhai::EvalAltResult>> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(as_usize(item, label)?);
    }
    Ok(out)
}

fn as_sample_count(value: rhai::Dynamic) -> Result<usize, Box<rhai::EvalAltResult>> {
    if let Ok(v) = value.as_int() {
        return usize::try_from(v)
            .map_err(|_| rhai_err(format!("sample count cannot be negative ({v})")));
    }
    if let Ok(v) = value.as_float() {
        if !v.is_finite() || v < 0.0 {
            return Err(rhai_err(format!(
                "sample count must be a non-negative finite number, got {v}"
            )));
        }
        return Ok(v.clamp(0.0, 5000.0).round() as usize);
    }
    Err(rhai_err(format!("sample count must be a number, got {}", value.type_name())))
}

fn as_seed(value: rhai::Dynamic) -> Result<u64, Box<rhai::EvalAltResult>> {
    if let Ok(v) = value.as_int() {
        return Ok(v as u64);
    }
    if let Ok(v) = value.as_float() {
        if !v.is_finite() {
            return Err(rhai_err("seed must be finite"));
        }
        if v >= 0.0 && v.fract() == 0.0 && v <= (u64::MAX as f64) {
            return Ok(v as u64);
        }
        return Ok(v.to_bits());
    }
    Err(rhai_err(format!("seed must be a number, got {}", value.type_name())))
}

fn make_numeric_control(
    kind: ScriptControlKind,
    key: &str,
    label: &str,
    default: rhai::Dynamic,
    min: rhai::Dynamic,
    max: rhai::Dynamic,
    step: rhai::Dynamic,
) -> Result<rhai::Dynamic, Box<rhai::EvalAltResult>> {
    let default_val = as_f64(default, "control default")?;
    let default_json = serde_json::Number::from_f64(default_val)
        .map(serde_json::Value::Number)
        .ok_or_else(|| rhai_err("control default must be finite"))?;
    let control = ScriptControl {
        key: key.to_owned(),
        label: label.to_owned(),
        kind,
        default: default_json,
        min: as_opt_f64(min, "control min")?,
        max: as_opt_f64(max, "control max")?,
        step: as_opt_f64(step, "control step")?,
        choices: Vec::new(),
    };
    rhai::serde::to_dynamic(&control).map_err(|error| rhai_err(error.to_string()))
}

fn parse_choice_item(item: rhai::Dynamic) -> Result<(String, String), Box<rhai::EvalAltResult>> {
    if let Ok(text) = item.clone().into_string() {
        return Ok((text.clone(), text));
    }
    if let Ok(pair) = item.into_array()
        && pair.len() == 2
    {
        let value = pair[0]
            .clone()
            .into_string()
            .map_err(|_| rhai_err("choice pair value must be a string"))?;
        let label = pair[1]
            .clone()
            .into_string()
            .map_err(|_| rhai_err("choice pair label must be a string"))?;
        return Ok((value, label));
    }
    Err(rhai_err("choice entries must be strings or [value, label] pairs"))
}

fn make_switch_control(
    key: &str,
    label: &str,
    default: bool,
) -> Result<rhai::Dynamic, Box<rhai::EvalAltResult>> {
    let control = ScriptControl {
        key: key.to_owned(),
        label: label.to_owned(),
        kind: ScriptControlKind::Switch,
        default: serde_json::Value::Bool(default),
        min: None,
        max: None,
        step: None,
        choices: Vec::new(),
    };
    rhai::serde::to_dynamic(&control).map_err(|error| rhai_err(error.to_string()))
}

fn register_control_helpers(engine: &mut rhai::Engine) {
    engine.register_fn(
        "length",
        |key: &str,
         label: &str,
         default: rhai::Dynamic,
         min: rhai::Dynamic,
         max: rhai::Dynamic,
         step: rhai::Dynamic| {
            make_numeric_control(ScriptControlKind::Length, key, label, default, min, max, step)
        },
    );
    engine.register_fn(
        "angle",
        |key: &str,
         label: &str,
         default: rhai::Dynamic,
         min: rhai::Dynamic,
         max: rhai::Dynamic,
         step: rhai::Dynamic| {
            make_numeric_control(ScriptControlKind::Angle, key, label, default, min, max, step)
        },
    );
    engine.register_fn(
        "number",
        |key: &str,
         label: &str,
         default: rhai::Dynamic,
         min: rhai::Dynamic,
         max: rhai::Dynamic,
         step: rhai::Dynamic| {
            make_numeric_control(ScriptControlKind::Unitless, key, label, default, min, max, step)
        },
    );
    engine.register_fn("length", |key: &str, label: &str, default: rhai::Dynamic| {
        make_numeric_control(
            ScriptControlKind::Length,
            key,
            label,
            default,
            rhai::Dynamic::UNIT,
            rhai::Dynamic::UNIT,
            rhai::Dynamic::from(1.0_f64),
        )
    });
    engine.register_fn("angle", |key: &str, label: &str, default: rhai::Dynamic| {
        make_numeric_control(
            ScriptControlKind::Angle,
            key,
            label,
            default,
            rhai::Dynamic::UNIT,
            rhai::Dynamic::UNIT,
            rhai::Dynamic::from(1.0_f64),
        )
    });
    engine.register_fn("number", |key: &str, label: &str, default: rhai::Dynamic| {
        make_numeric_control(
            ScriptControlKind::Unitless,
            key,
            label,
            default,
            rhai::Dynamic::UNIT,
            rhai::Dynamic::UNIT,
            rhai::Dynamic::from(1.0_f64),
        )
    });
    // `switch` is a statement keyword in Rhai, so disable the keyword and
    // parse `switch(key, label, default)` as custom syntax for `fn controls()`.
    engine.disable_symbol("switch");
    engine
        .register_custom_syntax(
            ["switch", "(", "$expr$", ",", "$expr$", ",", "$expr$", ")"],
            false,
            |context, inputs| {
                let key = context
                    .eval_expression_tree(&inputs[0])?
                    .into_string()
                    .map_err(|_| rhai_err("switch key must be a string"))?;
                let label = context
                    .eval_expression_tree(&inputs[1])?
                    .into_string()
                    .map_err(|_| rhai_err("switch label must be a string"))?;
                let default = context
                    .eval_expression_tree(&inputs[2])?
                    .as_bool()
                    .map_err(|_| rhai_err("switch default must be a boolean"))?;
                make_switch_control(&key, &label, default)
            },
        )
        .expect("register switch custom syntax");
    engine.register_fn("text", |key: &str, label: &str, default: &str| {
        let control = ScriptControl {
            key: key.to_owned(),
            label: label.to_owned(),
            kind: ScriptControlKind::Text,
            default: serde_json::Value::String(default.to_owned()),
            min: None,
            max: None,
            step: None,
            choices: Vec::new(),
        };
        rhai::serde::to_dynamic(&control).map_err(|error| rhai_err(error.to_string()))
    });
    engine.register_fn("choice", |key: &str, label: &str, default: &str, choices: rhai::Array| {
        let mut parsed = Vec::with_capacity(choices.len());
        for item in choices {
            parsed.push(parse_choice_item(item)?);
        }
        let control = ScriptControl {
            key: key.to_owned(),
            label: label.to_owned(),
            kind: ScriptControlKind::Choice,
            default: serde_json::Value::String(default.to_owned()),
            min: None,
            max: None,
            step: None,
            choices: parsed,
        };
        rhai::serde::to_dynamic(&control).map_err(|error| rhai_err(error.to_string()))
    });
}

struct InspectedControls {
    controls: Vec<ScriptControl>,
    warnings: Vec<String>,
}

fn inspect_script_controls_from_ast(ast: &rhai::AST) -> Result<InspectedControls, String> {
    if !ast.iter_functions().any(|func| func.name == "controls" && func.params.is_empty()) {
        return Ok(InspectedControls { controls: Vec::new(), warnings: Vec::new() });
    }
    let engine = new_sandboxed_engine();
    let mut scope = rhai::Scope::new();
    let result = engine
        .call_fn_with_options::<rhai::Dynamic>(
            rhai::CallFnOptions::new().eval_ast(false),
            &mut scope,
            ast,
            "controls",
            (),
        )
        .map_err(format_rhai_error)?;
    let items = result
        .into_array()
        .map_err(|_| "controls() must return an array of controls".to_owned())?;
    let mut seen = HashSet::new();
    let mut controls = Vec::with_capacity(items.len());
    let mut warnings = Vec::new();
    for (idx, item) in items.into_iter().enumerate() {
        let Ok(control) = rhai::serde::from_dynamic::<ScriptControl>(&item) else {
            warnings.push(format!(
                "controls()[{idx}] is not a valid control definition and will be ignored"
            ));
            continue;
        };
        if control.key.trim().is_empty() {
            warnings.push(format!("controls()[{idx}] has an empty key and will be ignored"));
            continue;
        }
        if is_reserved_script_field(&control.key) {
            warnings.push(format!("Control key {:?} is reserved and will be ignored", control.key));
            continue;
        }
        if seen.insert(control.key.clone()) {
            controls.push(control);
        } else {
            warnings.push(format!("Duplicate control key {:?} will be ignored", control.key));
        }
    }
    Ok(InspectedControls { controls, warnings })
}

/// Inspect `code` and evaluate its zero-arg `fn controls()` (if present) inside
/// the Rhai sandbox without running the main geometry script.
pub fn describe_script_controls(code: &str) -> Result<Vec<ScriptControl>, String> {
    let ast = compile_cached(code)?;
    Ok(inspect_script_controls_from_ast(&ast)?.controls)
}

struct InspectedPorts {
    ports: Vec<String>,
    warnings: Vec<String>,
}

fn inspect_script_ports_from_ast(
    ast: &rhai::AST,
    fn_name: &str,
) -> Result<Option<InspectedPorts>, String> {
    if !ast.iter_functions().any(|func| func.name == fn_name && func.params.is_empty()) {
        return Ok(None);
    }
    let engine = new_sandboxed_engine();
    let mut scope = rhai::Scope::new();
    let result = engine
        .call_fn_with_options::<rhai::Dynamic>(
            rhai::CallFnOptions::new().eval_ast(false),
            &mut scope,
            ast,
            fn_name,
            (),
        )
        .map_err(format_rhai_error)?;
    let items = result
        .into_array()
        .map_err(|_| format!("{fn_name}() must return an array of port names"))?;
    let mut seen = HashSet::new();
    let mut ports = Vec::with_capacity(items.len().min(MAX_SCRIPT_PORTS));
    let mut warnings = Vec::new();
    for (idx, item) in items.into_iter().enumerate() {
        let Ok(raw) = item.into_string() else {
            warnings.push(format!("{fn_name}()[{idx}] is not a string and will be ignored"));
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            warnings.push(format!("{fn_name}()[{idx}] is empty and will be ignored"));
            continue;
        }
        if !seen.insert(trimmed.to_owned()) {
            warnings.push(format!("Duplicate port {trimmed:?} in {fn_name}() will be ignored"));
            continue;
        }
        if ports.len() >= MAX_SCRIPT_PORTS {
            warnings.push(format!(
                "{fn_name}() exceeds maximum of {MAX_SCRIPT_PORTS} ports; extra port {trimmed:?} will be ignored"
            ));
            continue;
        }
        ports.push(trimmed.to_owned());
    }
    Ok(Some(InspectedPorts { ports, warnings }))
}

fn describe_script_ports(code: &str, fn_name: &str) -> Result<Option<Vec<String>>, String> {
    let ast = compile_cached(code)?;
    Ok(inspect_script_ports_from_ast(&ast, fn_name)?.map(|inspected| inspected.ports))
}

/// Inspect `code` and evaluate its zero-arg `fn inputs()` (if present) inside
/// the Rhai sandbox without running the main geometry script.
pub fn describe_script_inputs(code: &str) -> Result<Option<Vec<String>>, String> {
    describe_script_ports(code, "inputs")
}

/// Inspect `code` and evaluate its zero-arg `fn outputs()` (if present) inside
/// the Rhai sandbox without running the main geometry script.
pub fn describe_script_outputs(code: &str) -> Result<Option<Vec<String>>, String> {
    describe_script_ports(code, "outputs")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScriptLintSeverity {
    Error,
    Warning,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptLintDiagnostic {
    pub line: usize,   // 1-based
    pub column: usize, // 1-based
    pub end_column: Option<usize>,
    pub severity: ScriptLintSeverity,
    pub message: String,
}

fn find_fn_location(code: &str, fn_name: &str) -> (usize, usize) {
    for (idx, line) in code.lines().enumerate() {
        if line.trim_start().starts_with("//") {
            continue;
        }
        let mut search_start = 0;
        while let Some(rel) = line[search_start..].find("fn") {
            let fn_idx = search_start + rel;
            let prev_ok = fn_idx == 0
                || !line[..fn_idx]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
            let after_fn = &line[fn_idx + 2..];
            let ws_trimmed = after_fn.trim_start();
            if prev_ok
                && after_fn.len() > ws_trimmed.len()
                && let Some(after_name) = ws_trimmed.strip_prefix(fn_name)
                && after_name.trim_start().starts_with('(')
            {
                let col = line[..fn_idx].chars().count() + 1;
                return (idx + 1, col);
            }
            search_start = fn_idx + 2;
        }
    }
    (1, 1)
}

fn mentions_identifier(code: &str, ident: &str) -> bool {
    let mut start = 0;
    while let Some(rel) = code[start..].find(ident) {
        let idx = start + rel;
        let end = idx + ident.len();
        let prev_ok = idx == 0
            || !code[..idx]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        let next_ok = end == code.len()
            || !code[end..].chars().next().is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if prev_ok && next_ok {
            return true;
        }
        start = end;
    }
    false
}

/// Fast, zero-geometry static and `fn controls()` check for a Rhai script.
///
/// Compiles the script and optionally evaluates `fn controls()` in the sandbox
/// without ever executing `scx` geometry operations.
#[must_use]
pub fn lint_rhai_script(code: &str) -> Vec<ScriptLintDiagnostic> {
    if code.trim().is_empty() {
        return vec![ScriptLintDiagnostic {
            line: 1,
            column: 1,
            end_column: None,
            severity: ScriptLintSeverity::Warning,
            message:
                "Script is empty; return a body handle from scx (e.g. scx.box(20.0, 20.0, 20.0))."
                    .to_owned(),
        }];
    }

    let ast = match compile_ast_cached(code) {
        Ok(ast) => ast,
        Err(parse_err) => {
            let pos = parse_err.position();
            return vec![ScriptLintDiagnostic {
                line: pos.line().unwrap_or(1),
                column: pos.position().unwrap_or(1),
                end_column: None,
                severity: ScriptLintSeverity::Error,
                message: parse_err.to_string(),
            }];
        }
    };

    let mut diagnostics = Vec::new();
    let (controls_line, controls_col) = find_fn_location(code, "controls");
    match inspect_script_controls_from_ast(&ast) {
        Ok(inspected) => {
            for warning in inspected.warnings {
                diagnostics.push(ScriptLintDiagnostic {
                    line: controls_line,
                    column: controls_col,
                    end_column: None,
                    severity: ScriptLintSeverity::Warning,
                    message: warning,
                });
            }
        }
        Err(msg) => {
            diagnostics.push(ScriptLintDiagnostic {
                line: controls_line,
                column: controls_col,
                end_column: None,
                severity: ScriptLintSeverity::Error,
                message: msg,
            });
        }
    }

    for fn_name in ["inputs", "outputs"] {
        let (fn_line, fn_col) = find_fn_location(code, fn_name);
        match inspect_script_ports_from_ast(&ast, fn_name) {
            Ok(Some(inspected)) => {
                for warning in inspected.warnings {
                    diagnostics.push(ScriptLintDiagnostic {
                        line: fn_line,
                        column: fn_col,
                        end_column: None,
                        severity: ScriptLintSeverity::Warning,
                        message: warning,
                    });
                }
            }
            Ok(None) => {}
            Err(msg) => {
                diagnostics.push(ScriptLintDiagnostic {
                    line: fn_line,
                    column: fn_col,
                    end_column: None,
                    severity: ScriptLintSeverity::Error,
                    message: msg,
                });
            }
        }
    }

    if !mentions_identifier(code, "scx") {
        diagnostics.push(ScriptLintDiagnostic {
            line: 1,
            column: 1,
            end_column: None,
            severity: ScriptLintSeverity::Warning,
            message: "Script does not reference `scx`; return a body handle from `scx` (e.g. scx.box(20.0, 20.0, 20.0))."
                .to_owned(),
        });
    }

    diagnostics
}

/// Single source of truth for linting a `script` node's code across supported
/// script languages (`"rhai"` and `"partdown"`).
#[must_use]
pub fn lint_script(language: &str, code: &str) -> Vec<ScriptLintDiagnostic> {
    if language == "partdown" {
        return nodecraft_partdown::lint_partdown(code)
            .into_iter()
            .map(|diag| ScriptLintDiagnostic {
                line: diag.line,
                column: diag.column,
                end_column: diag.end_column,
                severity: match diag.severity {
                    nodecraft_partdown::DiagnosticSeverity::Error => ScriptLintSeverity::Error,
                    nodecraft_partdown::DiagnosticSeverity::Warning => ScriptLintSeverity::Warning,
                },
                message: diag.message,
            })
            .collect();
    }
    lint_rhai_script(code)
}

/// Single source of truth for resolving a `script` node's dynamic controls:
/// prefers `param` declarations (PartDown) or `fn controls()` (Rhai) from
/// `values["code"]` when present and non-empty, otherwise falls back to stored
/// `values["controls"]`.
#[must_use]
pub fn resolve_script_controls(values: &serde_json::Value) -> Vec<ScriptControl> {
    let language = values.get("language").and_then(serde_json::Value::as_str).unwrap_or("rhai");
    if let Some(code) = values.get("code").and_then(serde_json::Value::as_str) {
        let controls = if language == "partdown" {
            nodecraft_partdown::describe_partdown_controls(code)
        } else {
            describe_script_controls(code).unwrap_or_default()
        };
        if !controls.is_empty() {
            return controls;
        }
    }
    nodecraft_node_contract::parse_script_controls(values)
}

fn resolve_script_ports(
    values: &serde_json::Value,
    field: &str,
    describe: fn(&str) -> Result<Option<Vec<String>>, String>,
) -> Vec<String> {
    let language = values.get("language").and_then(serde_json::Value::as_str).unwrap_or("rhai");
    if language == "rhai"
        && let Some(code) = values.get("code").and_then(serde_json::Value::as_str)
        && let Ok(Some(ports)) = describe(code)
    {
        return ports;
    }
    nodecraft_node_contract::parse_script_ports(values, field)
}

/// Single source of truth for resolving a `script` node's input port names:
/// prefers `fn inputs()` from `values["code"]` when defined, otherwise falls
/// back to stored `values["inputs"]` (or `["shape"]` by default).
#[must_use]
pub fn resolve_script_inputs(values: &serde_json::Value) -> Vec<String> {
    resolve_script_ports(values, "inputs", describe_script_inputs)
}

/// Single source of truth for resolving a `script` node's output port names:
/// prefers `fn outputs()` from `values["code"]` when defined, otherwise falls
/// back to stored `values["outputs"]` (or `["shape"]` by default).
#[must_use]
pub fn resolve_script_outputs(values: &serde_json::Value) -> Vec<String> {
    resolve_script_ports(values, "outputs", describe_script_outputs)
}

#[derive(Clone)]
struct RhaiScx {
    host: Arc<Mutex<Option<OwnedScxHost>>>,
}

impl RhaiScx {
    fn with_host<R>(
        &self,
        f: impl FnOnce(&mut OwnedScxHost) -> Result<R, String>,
    ) -> Result<R, Box<rhai::EvalAltResult>> {
        let mut guard = self.host.lock().map_err(|_| rhai_err("script host mutex poisoned"))?;
        let host = guard.as_mut().ok_or_else(|| rhai_err("script host is no longer active"))?;
        f(host).map_err(rhai_err)
    }

    fn input_count(&mut self) -> Result<i64, Box<rhai::EvalAltResult>> {
        self.with_host(|host| Ok(host.input_count() as i64))
    }

    fn has_input(&mut self, port: &str) -> Result<bool, Box<rhai::EvalAltResult>> {
        self.with_host(|host| Ok(host.has_input(port)))
    }

    fn input(&mut self, arg: rhai::Dynamic) -> Result<i64, Box<rhai::EvalAltResult>> {
        if arg.is_string() {
            let port = arg.into_string().map_err(|_| rhai_err("input port must be a string"))?;
            return self.with_host(|host| host.input_by_name(&port).map(|handle| handle as i64));
        }
        let idx = as_usize(arg, "input index")?;
        self.with_host(|host| host.input_body(idx).map(|handle| handle as i64))
    }

    fn inputs(&mut self, port: &str) -> Result<rhai::Array, Box<rhai::EvalAltResult>> {
        let handles = self.with_host(|host| Ok(host.inputs_by_name(port)))?;
        Ok(handles.into_iter().map(|handle| rhai::Dynamic::from(handle as i64)).collect())
    }

    fn make_box(
        &mut self,
        l: rhai::Dynamic,
        w: rhai::Dynamic,
        h: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let l = as_f64(l, "length")?;
        let w = as_f64(w, "width")?;
        let h = as_f64(h, "height")?;
        self.with_host(|host| host.make_box(l, w, h).map(|handle| handle as i64))
    }

    fn box_at(
        &mut self,
        x: rhai::Dynamic,
        y: rhai::Dynamic,
        z: rhai::Dynamic,
        l: rhai::Dynamic,
        w: rhai::Dynamic,
        h: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let x = as_f64(x, "x")?;
        let y = as_f64(y, "y")?;
        let z = as_f64(z, "z")?;
        let l = as_f64(l, "length")?;
        let w = as_f64(w, "width")?;
        let h = as_f64(h, "height")?;
        self.with_host(|host| host.make_box_at(x, y, z, l, w, h).map(|handle| handle as i64))
    }

    fn cylinder(
        &mut self,
        r: rhai::Dynamic,
        h: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let r = as_f64(r, "radius")?;
        let h = as_f64(h, "height")?;
        self.with_host(|host| host.make_cylinder(r, h).map(|handle| handle as i64))
    }

    fn cylinder_at(
        &mut self,
        x: rhai::Dynamic,
        y: rhai::Dynamic,
        z: rhai::Dynamic,
        r: rhai::Dynamic,
        h: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let x = as_f64(x, "x")?;
        let y = as_f64(y, "y")?;
        let z = as_f64(z, "z")?;
        let r = as_f64(r, "radius")?;
        let h = as_f64(h, "height")?;
        self.with_host(|host| host.make_cylinder_at(x, y, z, r, h).map(|handle| handle as i64))
    }

    fn sphere(&mut self, r: rhai::Dynamic) -> Result<i64, Box<rhai::EvalAltResult>> {
        let r = as_f64(r, "radius")?;
        self.with_host(|host| host.make_sphere(r).map(|handle| handle as i64))
    }

    fn sphere_at(
        &mut self,
        x: rhai::Dynamic,
        y: rhai::Dynamic,
        z: rhai::Dynamic,
        r: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let x = as_f64(x, "x")?;
        let y = as_f64(y, "y")?;
        let z = as_f64(z, "z")?;
        let r = as_f64(r, "radius")?;
        self.with_host(|host| host.make_sphere_at(x, y, z, r).map(|handle| handle as i64))
    }

    fn cone(
        &mut self,
        r_bot: rhai::Dynamic,
        r_top: rhai::Dynamic,
        h: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let r_bot = as_f64(r_bot, "bottom_radius")?;
        let r_top = as_f64(r_top, "top_radius")?;
        let h = as_f64(h, "height")?;
        self.with_host(|host| host.make_cone(r_bot, r_top, h).map(|handle| handle as i64))
    }

    fn torus(
        &mut self,
        r_major: rhai::Dynamic,
        r_minor: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let r_major = as_f64(r_major, "major_radius")?;
        let r_minor = as_f64(r_minor, "minor_radius")?;
        self.with_host(|host| host.make_torus(r_major, r_minor).map(|handle| handle as i64))
    }

    fn extrude_polygon(
        &mut self,
        pts: rhai::Array,
        h: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let height = as_f64(h, "height")?;
        let mut points = Vec::with_capacity(pts.len());
        for (idx, item) in pts.into_iter().enumerate() {
            let pair = item.into_array().map_err(|_| {
                rhai_err(format!("extrude_polygon point {idx} must be a [x, y] array"))
            })?;
            if pair.len() != 2 {
                return Err(rhai_err(format!(
                    "extrude_polygon point {idx} must have 2 coordinates, got {}",
                    pair.len()
                )));
            }
            let x = as_f64(pair[0].clone(), "point x")?;
            let y = as_f64(pair[1].clone(), "point y")?;
            points.push([x, y]);
        }
        self.with_host(|host| host.extrude_polygon(&points, height).map(|handle| handle as i64))
    }

    fn translate(
        &mut self,
        b: rhai::Dynamic,
        x: rhai::Dynamic,
        y: rhai::Dynamic,
        z: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let x = as_f64(x, "x")?;
        let y = as_f64(y, "y")?;
        let z = as_f64(z, "z")?;
        self.with_host(|host| host.translate(handle, x, y, z).map(|out| out as i64))
    }

    fn rotate(
        &mut self,
        b: rhai::Dynamic,
        rx: rhai::Dynamic,
        ry: rhai::Dynamic,
        rz: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let rx = as_f64(rx, "rx")?;
        let ry = as_f64(ry, "ry")?;
        let rz = as_f64(rz, "rz")?;
        self.with_host(|host| host.rotate_deg(handle, rx, ry, rz).map(|out| out as i64))
    }

    fn scale(
        &mut self,
        b: rhai::Dynamic,
        f: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let factor = as_f64(f, "scale factor")?;
        self.with_host(|host| host.scale(handle, factor).map(|out| out as i64))
    }

    fn scale_xyz(
        &mut self,
        b: rhai::Dynamic,
        sx: rhai::Dynamic,
        sy: rhai::Dynamic,
        sz: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let sx = as_f64(sx, "sx")?;
        let sy = as_f64(sy, "sy")?;
        let sz = as_f64(sz, "sz")?;
        self.with_host(|host| host.scale_xyz(handle, sx, sy, sz).map(|h| h as i64))
    }

    fn revolve_bezier(
        &mut self,
        controls: rhai::Array,
        angle_deg: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let pts = parse_points_2d(controls)?;
        let angle = as_f64(angle_deg, "angle_deg")?;
        self.with_host(|host| host.revolve_bezier(&pts, angle).map(|h| h as i64))
    }

    fn revolve_bezier_full(
        &mut self,
        controls: rhai::Array,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let pts = parse_points_2d(controls)?;
        self.with_host(|host| host.revolve_bezier(&pts, 360.0).map(|h| h as i64))
    }

    fn revolve_profile(
        &mut self,
        points: rhai::Array,
        angle_deg: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let pts = parse_points_2d(points)?;
        let angle = as_f64(angle_deg, "angle_deg")?;
        self.with_host(|host| host.revolve_profile(&pts, angle).map(|h| h as i64))
    }

    fn revolve_profile_full(
        &mut self,
        points: rhai::Array,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let pts = parse_points_2d(points)?;
        self.with_host(|host| host.revolve_profile(&pts, 360.0).map(|h| h as i64))
    }

    fn revolve_spline(
        &mut self,
        points: rhai::Array,
        angle_deg: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let pts = parse_points_2d(points)?;
        let angle = as_f64(angle_deg, "angle_deg")?;
        self.with_host(|host| host.revolve_spline(&pts, angle).map(|h| h as i64))
    }

    fn revolve_spline_full(
        &mut self,
        points: rhai::Array,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let pts = parse_points_2d(points)?;
        self.with_host(|host| host.revolve_spline(&pts, 360.0).map(|h| h as i64))
    }

    fn loft_circles(&mut self, stations: rhai::Array) -> Result<i64, Box<rhai::EvalAltResult>> {
        let mut parsed = Vec::with_capacity(stations.len());
        for (i, item) in stations.into_iter().enumerate() {
            let row = item.into_array().map_err(|_| {
                rhai_err(format!("loft station {i} must be [z, radius] or [cx, cy, z, radius]"))
            })?;
            match row.len() {
                2 => {
                    let z = as_f64(row[0].clone(), "z")?;
                    let r = as_f64(row[1].clone(), "radius")?;
                    parsed.push([0.0, 0.0, z, r]);
                }
                4 => {
                    let cx = as_f64(row[0].clone(), "cx")?;
                    let cy = as_f64(row[1].clone(), "cy")?;
                    let z = as_f64(row[2].clone(), "z")?;
                    let r = as_f64(row[3].clone(), "radius")?;
                    parsed.push([cx, cy, z, r]);
                }
                other => {
                    return Err(rhai_err(format!(
                        "loft station {i} expected 2 or 4 numbers, got {other}"
                    )));
                }
            }
        }
        self.with_host(|host| host.loft_circles(&parsed).map(|h| h as i64))
    }

    fn parse_points_3d(
        points: rhai::Array,
        label: &str,
    ) -> Result<Vec<[f64; 3]>, Box<rhai::EvalAltResult>> {
        let mut pts = Vec::with_capacity(points.len());
        for (i, item) in points.into_iter().enumerate() {
            let row = item
                .into_array()
                .map_err(|_| rhai_err(format!("{label} point {i} must be [x, y, z]")))?;
            if row.len() == 2 {
                pts.push([as_f64(row[0].clone(), "x")?, as_f64(row[1].clone(), "y")?, 0.0]);
            } else if row.len() == 3 {
                pts.push([
                    as_f64(row[0].clone(), "x")?,
                    as_f64(row[1].clone(), "y")?,
                    as_f64(row[2].clone(), "z")?,
                ]);
            } else {
                return Err(rhai_err(format!(
                    "{label} point {i} expected 2 or 3 numbers, got {}",
                    row.len()
                )));
            }
        }
        Ok(pts)
    }

    fn pipe(
        &mut self,
        points: rhai::Array,
        radius: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let pts = Self::parse_points_3d(points, "pipe")?;
        let r = as_f64(radius, "radius")?;
        self.with_host(|host| host.pipe(&pts, r).map(|h| h as i64))
    }

    fn emit_path_open(&mut self, points: rhai::Array) -> Result<(), Box<rhai::EvalAltResult>> {
        let pts = Self::parse_points_3d(points, "path")?;
        self.with_host(|host| host.emit_path(pts, None))
    }

    fn emit_path_closed(&mut self, points: rhai::Array) -> Result<(), Box<rhai::EvalAltResult>> {
        let mut pts = Self::parse_points_3d(points, "path_closed")?;
        if pts.len() >= 2 && pts.first() != pts.last() {
            pts.push(pts[0]);
        }
        self.with_host(|host| host.emit_path(pts, None))
    }

    fn emit_spline_open(&mut self, points: rhai::Array) -> Result<(), Box<rhai::EvalAltResult>> {
        let pts = Self::parse_points_3d(points, "spline")?;
        let sampled = crate::sample_catmull_rom_3d(&pts, 12, false);
        self.with_host(|host| host.emit_path(sampled, Some(pts)))
    }

    fn emit_spline_closed(&mut self, points: rhai::Array) -> Result<(), Box<rhai::EvalAltResult>> {
        let pts = Self::parse_points_3d(points, "spline_closed")?;
        let sampled = crate::sample_catmull_rom_3d(&pts, 12, true);
        self.with_host(|host| host.emit_path(sampled, Some(pts)))
    }

    fn mirror(
        &mut self,
        b: rhai::Dynamic,
        nx: rhai::Dynamic,
        ny: rhai::Dynamic,
        nz: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let nx = as_f64(nx, "nx")?;
        let ny = as_f64(ny, "ny")?;
        let nz = as_f64(nz, "nz")?;
        self.with_host(|host| host.mirror(handle, nx, ny, nz).map(|out| out as i64))
    }

    fn place_on_normal(
        &mut self,
        b: rhai::Dynamic,
        x: rhai::Dynamic,
        y: rhai::Dynamic,
        z: rhai::Dynamic,
        nx: rhai::Dynamic,
        ny: rhai::Dynamic,
        nz: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let x = as_f64(x, "x")?;
        let y = as_f64(y, "y")?;
        let z = as_f64(z, "z")?;
        let nx = as_f64(nx, "nx")?;
        let ny = as_f64(ny, "ny")?;
        let nz = as_f64(nz, "nz")?;
        self.with_host(|host| {
            host.place_on_normal(handle, [x, y, z], [nx, ny, nz]).map(|out| out as i64)
        })
    }

    fn place_on_normal_map(
        &mut self,
        b: rhai::Dynamic,
        sample: rhai::Map,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let field = |name: &str| -> Result<f64, Box<rhai::EvalAltResult>> {
            let value = sample.get(name).cloned().ok_or_else(|| {
                rhai_err(format!("place_on_normal sample map is missing `{name}`"))
            })?;
            as_f64(value, name)
        };
        let point = [field("x")?, field("y")?, field("z")?];
        let normal = [field("nx")?, field("ny")?, field("nz")?];
        self.with_host(|host| host.place_on_normal(handle, point, normal).map(|out| out as i64))
    }

    fn sample_surface(
        &mut self,
        b: rhai::Dynamic,
        count: rhai::Dynamic,
        seed: rhai::Dynamic,
    ) -> Result<rhai::Array, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let count = as_sample_count(count)?;
        let seed = as_seed(seed)?;
        let samples = self.with_host(|host| host.sample_surface(handle, count, seed))?;
        Ok(samples_to_rhai_array(samples))
    }

    fn sample_surface_spaced(
        &mut self,
        b: rhai::Dynamic,
        count: rhai::Dynamic,
        seed: rhai::Dynamic,
        min_spacing: rhai::Dynamic,
    ) -> Result<rhai::Array, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let count = as_sample_count(count)?;
        let seed = as_seed(seed)?;
        let min_spacing = as_f64(min_spacing, "min_spacing")?;
        let samples =
            self.with_host(|host| host.sample_surface_spaced(handle, count, seed, min_spacing))?;
        Ok(samples_to_rhai_array(samples))
    }

    fn union(
        &mut self,
        a: rhai::Dynamic,
        b: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let a = as_usize(a, "body handle a")?;
        let b = as_usize(b, "body handle b")?;
        self.with_host(|host| host.union(a, b).map(|out| out as i64))
    }

    fn subtract(
        &mut self,
        a: rhai::Dynamic,
        b: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let a = as_usize(a, "body handle a")?;
        let b = as_usize(b, "body handle b")?;
        self.with_host(|host| host.subtract(a, b).map(|out| out as i64))
    }

    fn intersect(
        &mut self,
        a: rhai::Dynamic,
        b: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let a = as_usize(a, "body handle a")?;
        let b = as_usize(b, "body handle b")?;
        self.with_host(|host| host.intersect(a, b).map(|out| out as i64))
    }

    fn union_all(&mut self, arr: rhai::Array) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handles = as_usize_vec(arr, "body handle")?;
        self.with_host(|host| host.union_all(&handles).map(|out| out as i64))
    }

    fn subtract_all(
        &mut self,
        target: rhai::Dynamic,
        tools: rhai::Array,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let target = as_usize(target, "target body handle")?;
        let tool_handles = as_usize_vec(tools, "tool body handle")?;
        self.with_host(|host| host.subtract_all(target, &tool_handles).map(|out| out as i64))
    }

    fn fillet_all(
        &mut self,
        b: rhai::Dynamic,
        r: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let radius = as_f64(r, "fillet radius")?;
        self.with_host(|host| host.fillet_all(handle, radius).map(|out| out as i64))
    }

    fn fillet_edges(
        &mut self,
        b: rhai::Dynamic,
        edges: rhai::Array,
        r: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let edge_indices = as_usize_vec(edges, "edge index")?;
        let radius = as_f64(r, "fillet radius")?;
        self.with_host(|host| {
            host.fillet_edges(handle, &edge_indices, radius).map(|out| out as i64)
        })
    }

    fn chamfer_all(
        &mut self,
        b: rhai::Dynamic,
        d: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let distance = as_f64(d, "chamfer distance")?;
        self.with_host(|host| host.chamfer_all(handle, distance).map(|out| out as i64))
    }

    fn chamfer_edges(
        &mut self,
        b: rhai::Dynamic,
        edges: rhai::Array,
        d: rhai::Dynamic,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let edge_indices = as_usize_vec(edges, "edge index")?;
        let distance = as_f64(d, "chamfer distance")?;
        self.with_host(|host| {
            host.chamfer_edges(handle, &edge_indices, distance).map(|out| out as i64)
        })
    }

    fn shell(
        &mut self,
        b: rhai::Dynamic,
        thickness: rhai::Dynamic,
        open_faces: rhai::Array,
    ) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let thickness = as_f64(thickness, "shell thickness")?;
        let open_face_indices = as_usize_vec(open_faces, "face index")?;
        self.with_host(|host| {
            host.shell(handle, thickness, &open_face_indices).map(|out| out as i64)
        })
    }

    fn volume(&mut self, b: rhai::Dynamic) -> Result<f64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        self.with_host(|host| host.volume(handle))
    }

    fn bounds(&mut self, b: rhai::Dynamic) -> Result<rhai::Array, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        let bounds = self.with_host(|host| host.bounds(handle))?;
        Ok(bounds.into_iter().map(rhai::Dynamic::from).collect())
    }

    fn face_count(&mut self, b: rhai::Dynamic) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        self.with_host(|host| host.face_count(handle).map(|count| count as i64))
    }

    fn edge_count(&mut self, b: rhai::Dynamic) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        self.with_host(|host| host.edge_count(handle).map(|count| count as i64))
    }

    fn check(&mut self, b: rhai::Dynamic) -> Result<bool, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        self.with_host(|host| host.check(handle))
    }

    fn clone_body(&mut self, b: rhai::Dynamic) -> Result<i64, Box<rhai::EvalAltResult>> {
        let handle = as_usize(b, "body handle")?;
        self.with_host(|host| host.clone_body(handle).map(|out| out as i64))
    }
}

fn samples_to_rhai_array(samples: Vec<crate::scx_host::SurfaceSample>) -> rhai::Array {
    let mut out = Vec::with_capacity(samples.len());
    for sample in samples {
        let mut map = rhai::Map::new();
        map.insert("x".into(), rhai::Dynamic::from(sample.point[0]));
        map.insert("y".into(), rhai::Dynamic::from(sample.point[1]));
        map.insert("z".into(), rhai::Dynamic::from(sample.point[2]));
        map.insert("nx".into(), rhai::Dynamic::from(sample.normal[0]));
        map.insert("ny".into(), rhai::Dynamic::from(sample.normal[1]));
        map.insert("nz".into(), rhai::Dynamic::from(sample.normal[2]));
        out.push(rhai::Dynamic::from_map(map));
    }
    out
}

fn register_scx(engine: &mut rhai::Engine) {
    engine.register_type_with_name::<RhaiScx>("Scx");
    engine.register_fn("input_count", RhaiScx::input_count);
    engine.register_fn("has_input", RhaiScx::has_input);
    engine.register_fn("input", RhaiScx::input);
    engine.register_fn("inputs", RhaiScx::inputs);
    engine.register_fn("box", RhaiScx::make_box);
    engine.register_fn("make_box", RhaiScx::make_box);
    engine.register_fn("box_at", RhaiScx::box_at);
    engine.register_fn("cylinder", RhaiScx::cylinder);
    engine.register_fn("cylinder_at", RhaiScx::cylinder_at);
    engine.register_fn("sphere", RhaiScx::sphere);
    engine.register_fn("sphere_at", RhaiScx::sphere_at);
    engine.register_fn("cone", RhaiScx::cone);
    engine.register_fn("torus", RhaiScx::torus);
    engine.register_fn("extrude_polygon", RhaiScx::extrude_polygon);
    engine.register_fn("translate", RhaiScx::translate);
    engine.register_fn("rotate", RhaiScx::rotate);
    engine.register_fn("scale", RhaiScx::scale);
    engine.register_fn("scale", RhaiScx::scale_xyz);
    engine.register_fn("scale_xyz", RhaiScx::scale_xyz);
    engine.register_fn("revolve_bezier", RhaiScx::revolve_bezier);
    engine.register_fn("revolve_bezier", RhaiScx::revolve_bezier_full);
    engine.register_fn("revolve_profile", RhaiScx::revolve_profile);
    engine.register_fn("revolve_profile", RhaiScx::revolve_profile_full);
    engine.register_fn("revolve_spline", RhaiScx::revolve_spline);
    engine.register_fn("revolve_spline", RhaiScx::revolve_spline_full);
    engine.register_fn("loft_circles", RhaiScx::loft_circles);
    engine.register_fn("pipe", RhaiScx::pipe);
    engine.register_fn("path", RhaiScx::emit_path_open);
    engine.register_fn("path_closed", RhaiScx::emit_path_closed);
    engine.register_fn("spline", RhaiScx::emit_spline_open);
    engine.register_fn("spline_closed", RhaiScx::emit_spline_closed);
    engine.register_fn("curve", RhaiScx::emit_spline_open);
    engine.register_fn("mirror", RhaiScx::mirror);
    engine.register_fn("place_on_normal", RhaiScx::place_on_normal);
    engine.register_fn("place_on_normal", RhaiScx::place_on_normal_map);
    engine.register_fn("sample_surface", RhaiScx::sample_surface);
    engine.register_fn("sample_surface", RhaiScx::sample_surface_spaced);
    engine.register_fn("union", RhaiScx::union);
    engine.register_fn("subtract", RhaiScx::subtract);
    engine.register_fn("intersect", RhaiScx::intersect);
    engine.register_fn("union_all", RhaiScx::union_all);
    engine.register_fn("subtract_all", RhaiScx::subtract_all);
    engine.register_fn("fillet_all", RhaiScx::fillet_all);
    engine.register_fn("fillet_edges", RhaiScx::fillet_edges);
    engine.register_fn("chamfer_all", RhaiScx::chamfer_all);
    engine.register_fn("chamfer_edges", RhaiScx::chamfer_edges);
    engine.register_fn("shell", RhaiScx::shell);
    engine.register_fn("volume", RhaiScx::volume);
    engine.register_fn("bounds", RhaiScx::bounds);
    engine.register_fn("face_count", RhaiScx::face_count);
    engine.register_fn("edge_count", RhaiScx::edge_count);
    engine.register_fn("check", RhaiScx::check);
    engine.register_fn("clone_body", RhaiScx::clone_body);
}

struct KernelRestoreGuard<'a> {
    target: &'a mut Kernel,
    slot: Arc<Mutex<Option<OwnedScxHost>>>,
}

impl Drop for KernelRestoreGuard<'_> {
    fn drop(&mut self) {
        let mut guard = self.slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(host) = guard.take() {
            *self.target = host.into_kernel();
        }
    }
}

fn dynamic_to_scalar_json(value: &rhai::Dynamic) -> Result<serde_json::Value, String> {
    if value.is_float() {
        let number = value.as_float().map_err(|_| "expected float".to_owned())?;
        return serde_json::Number::from_f64(number)
            .map(serde_json::Value::Number)
            .ok_or_else(|| format!("parameter must be finite, got {number}"));
    }
    if value.is_int() {
        let number = value.as_int().map_err(|_| "expected integer".to_owned())?;
        return Ok(serde_json::Value::Number(number.into()));
    }
    if value.is_bool() {
        let flag = value.as_bool().map_err(|_| "expected bool".to_owned())?;
        return Ok(serde_json::Value::Bool(flag));
    }
    if value.is_string() {
        let text = value.clone().into_string().map_err(|_| "expected string".to_owned())?;
        return Ok(serde_json::Value::String(text));
    }
    Err(format!("expected scalar parameter (number, bool, or string), got {}", value.type_name()))
}

fn json_to_rhai_dynamic(value: &serde_json::Value) -> Result<rhai::Dynamic, String> {
    match value {
        serde_json::Value::Number(number) => {
            if let Some(i) = number.as_i64() {
                Ok(rhai::Dynamic::from(i))
            } else if let Some(f) = number.as_f64() {
                if !f.is_finite() {
                    return Err(format!("parameter must be finite, got {f}"));
                }
                Ok(rhai::Dynamic::from(f))
            } else {
                Err(format!("unsupported numeric parameter {number}"))
            }
        }
        serde_json::Value::Bool(flag) => Ok(rhai::Dynamic::from(*flag)),
        serde_json::Value::String(text) => Ok(rhai::Dynamic::from(text.clone())),
        other => rhai::serde::to_dynamic(other).map_err(|error| error.to_string()),
    }
}

fn dynamic_to_data_json(value: &rhai::Dynamic) -> Result<serde_json::Value, String> {
    if value.is_array() {
        let arr = value.clone().cast::<rhai::Array>();
        let mut out = Vec::with_capacity(arr.len());
        for item in &arr {
            out.push(dynamic_to_data_json(item)?);
        }
        return Ok(serde_json::Value::Array(out));
    }
    if value.is_map() {
        let map = value.clone().cast::<rhai::Map>();
        let mut out = serde_json::Map::new();
        for (k, v) in &map {
            out.insert(k.to_string(), dynamic_to_data_json(v)?);
        }
        return Ok(serde_json::Value::Object(out));
    }
    dynamic_to_scalar_json(value)
}

fn extract_param_map(
    value: &rhai::Dynamic,
) -> Result<Option<BTreeMap<String, serde_json::Value>>, String> {
    if value.is_map() {
        let map = value.clone().cast::<rhai::Map>();
        let mut params = BTreeMap::new();
        for (key, item) in map {
            let val = dynamic_to_data_json(&item)
                .map_err(|error| format!("parameter {key:?}: {error}"))?;
            params.insert(key.to_string(), val);
        }
        return Ok(Some(params));
    }
    if value.is_float() || value.is_int() || value.is_bool() || value.is_string() {
        let scalar = dynamic_to_scalar_json(value)?;
        let mut params = BTreeMap::new();
        params.insert("value".to_owned(), scalar);
        return Ok(Some(params));
    }
    Ok(None)
}

pub use nodecraft_data::ScriptDataOutput;

/// Whether [`evaluate_script_data`] runs this script: Rhai code that never names `scx`. Such a
/// script gives values, unless it returns `()`.
#[must_use]
pub fn may_compute_data(code: &str, values: &serde_json::Value) -> bool {
    let rhai = values
        .get("language")
        .and_then(serde_json::Value::as_str)
        .is_none_or(|lang| lang.trim().is_empty() || lang == "rhai");
    rhai && !code.trim().is_empty() && !mentions_identifier(code, "scx")
}

/// Evaluate a pure-data Rhai script (no `scx` calls) with optional wired
/// `DataValue` inputs overlaid on its controls/values. Returns `Ok(None)` for
/// geometry scripts that reference `scx` or return `()`.
pub fn evaluate_script_data(
    code: &str,
    values: &serde_json::Value,
    wired: &std::collections::HashMap<&str, nodecraft_data::DataValue>,
) -> Result<Option<ScriptDataOutput>, String> {
    if cancel::current_stop().is_set() {
        return Err("cancelled".to_owned());
    }
    if !may_compute_data(code, values) {
        return Ok(None);
    }
    let ast = compile_cached(code)?;
    let engine = new_sandboxed_engine();
    let mut scope = rhai::Scope::new();
    let mut params_map = rhai::Map::new();
    let mut merged = collect_param_script_inputs(values);
    for (&k, v) in wired {
        merged.insert(k.to_owned(), v.to_json());
    }
    for (key, value) in merged {
        let dynamic = json_to_rhai_dynamic(&value)
            .map_err(|error| format!("invalid script parameter {key:?}: {error}"))?;
        params_map.insert(key.as_str().into(), dynamic.clone());
        if key != "scx" && key != "params" {
            scope.push_dynamic(key, dynamic);
        }
    }
    scope.push("params", params_map);
    let output =
        engine.eval_ast_with_scope::<rhai::Dynamic>(&mut scope, &ast).map_err(format_rhai_error)?;
    if output.is_unit() {
        return Ok(None);
    }
    if output.is_map() {
        let map = output.cast::<rhai::Map>();
        let mut entries = Vec::with_capacity(map.len());
        for (k, v) in map {
            let json = dynamic_to_data_json(&v)?;
            if let Some(dv) = nodecraft_data::DataValue::from_json(&json) {
                entries.push((k.to_string(), dv));
            }
        }
        return Ok(Some(ScriptDataOutput::Map(entries)));
    }
    let json = dynamic_to_data_json(&output)?;
    Ok(nodecraft_data::DataValue::from_json(&json).map(ScriptDataOutput::Single))
}

fn collect_param_script_inputs(
    values: &serde_json::Value,
) -> serde_json::Map<String, serde_json::Value> {
    let mut params = serde_json::Map::new();
    for control in resolve_script_controls(values) {
        params.insert(control.key, control.default);
    }
    if let Some(obj) = values.as_object() {
        for (key, value) in obj {
            if is_reserved_script_field(key) {
                continue;
            }
            if value.is_null() && params.contains_key(key) {
                continue;
            }
            params.insert(key.clone(), value.clone());
        }
    }
    params
}

/// Evaluate a pure parameter Rhai script (one that does not reference `scx`)
/// and return its named scalar parameters (`rhai::Map`), or a single scalar
/// stored under `"value"`. Returns `Ok(None)` for geometry scripts that
/// reference `scx` or return non-parameter values.
pub fn evaluate_script_params(
    code: &str,
    values: &serde_json::Value,
) -> Result<Option<BTreeMap<String, serde_json::Value>>, String> {
    if cancel::current_stop().is_set() {
        return Err("cancelled".to_owned());
    }
    if values
        .get("language")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|lang| !lang.trim().is_empty() && lang != "rhai")
    {
        return Ok(None);
    }
    if code.trim().is_empty() || mentions_identifier(code, "scx") {
        return Ok(None);
    }
    let ast = compile_cached(code)?;
    let engine = new_sandboxed_engine();
    let mut scope = rhai::Scope::new();
    let mut params_map = rhai::Map::new();
    for (key, value) in collect_param_script_inputs(values) {
        let dynamic = json_to_rhai_dynamic(&value)
            .map_err(|error| format!("invalid script parameter {key:?}: {error}"))?;
        params_map.insert(key.as_str().into(), dynamic.clone());
        if key != "scx" && key != "params" {
            scope.push_dynamic(key, dynamic);
        }
    }
    scope.push("params", params_map);
    let output =
        engine.eval_ast_with_scope::<rhai::Dynamic>(&mut scope, &ast).map_err(format_rhai_error)?;
    extract_param_map(&output)
}

/// Evaluate a Rhai parameter expression (for example `"hub_r + 1.0"` or
/// `"height * 0.5"`) in the sandbox with every entry of `scope` bound as a
/// variable, returning a scalar JSON value (finite number, bool, or string).
pub fn eval_param_expression(
    expr: &str,
    scope: &BTreeMap<String, serde_json::Value>,
) -> Result<serde_json::Value, String> {
    if cancel::current_stop().is_set() {
        return Err("cancelled".to_owned());
    }
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Err("expression cannot be empty".to_owned());
    }
    let engine = new_sandboxed_engine();
    let ast = engine.compile_expression(trimmed).map_err(|error| error.to_string())?;
    let mut rhai_scope = rhai::Scope::new();
    for (key, value) in scope {
        let dynamic = json_to_rhai_dynamic(value)
            .map_err(|error| format!("invalid parameter {key:?}: {error}"))?;
        rhai_scope.push_dynamic(key.clone(), dynamic);
    }
    let output = engine
        .eval_ast_with_scope::<rhai::Dynamic>(&mut rhai_scope, &ast)
        .map_err(format_rhai_error)?;
    dynamic_to_scalar_json(&output)
}

fn extract_output_handles(
    value: rhai::Dynamic,
    uses_scx: bool,
    has_paths: bool,
) -> Result<Vec<BodyHandle>, String> {
    if value.is_map() {
        let _ = extract_param_map(&value)?;
        return Ok(Vec::new());
    }
    if value.is_float() || value.is_bool() || value.is_string() {
        let _ = dynamic_to_scalar_json(&value)?;
        return Ok(Vec::new());
    }
    if value.is_int() {
        if !uses_scx {
            return Ok(Vec::new());
        }
        let handle = as_usize(value, "script output handle").map_err(|e| e.to_string())?;
        return Ok(vec![handle]);
    }
    if value.is_array() {
        if !uses_scx {
            let _ = dynamic_to_data_json(&value)?;
            return Ok(Vec::new());
        }
        let arr = value.into_array().map_err(|_| "expected array of body handles".to_owned())?;
        return as_usize_vec(arr, "script output handle").map_err(|e| e.to_string());
    }
    if value.is_unit() {
        if has_paths {
            return Ok(Vec::new());
        }
        return Err(
            "script returned `()` instead of a body handle (omit trailing `;` on the final expression)"
                .to_owned(),
        );
    }
    Err(format!(
        "script must return a body handle, array of body handles, parameter map, or scalar, got {}",
        value.type_name()
    ))
}

/// Evaluate a Rhai CAD script against `kernel` with `params` and `input_bodies`
/// registered under `"shape"`.
///
/// The worker's persistent [`Kernel`] is moved temporarily into an [`OwnedScxHost`]
/// and restored via a drop guard on every exit path (including errors and panics).
pub fn run_rhai_script(
    kernel: &mut Kernel,
    code: &str,
    params: &serde_json::Map<String, serde_json::Value>,
    input_bodies: Vec<SolidBody>,
) -> Result<(Vec<SolidBody>, Vec<String>), String> {
    let named_inputs =
        if input_bodies.is_empty() { Vec::new() } else { vec![("shape".to_owned(), input_bodies)] };
    run_rhai_script_with_named_inputs(kernel, code, params, named_inputs)
}

/// Evaluate a Rhai CAD script against `kernel` with `params` and `named_inputs`,
/// returning both 3D solid bodies and any live 3D paths emitted via `scx.path` / `scx.spline`.
pub fn run_rhai_script_output_with_named_inputs(
    kernel: &mut Kernel,
    code: &str,
    params: &serde_json::Map<String, serde_json::Value>,
    named_inputs: Vec<(String, Vec<SolidBody>)>,
) -> Result<crate::ScriptOutput, String> {
    if cancel::current_stop().is_set() {
        return Err("cancelled".to_owned());
    }

    let uses_scx = mentions_identifier(code, "scx");
    let ast = compile_cached(code)?;
    let mut engine = new_sandboxed_engine();
    register_scx(&mut engine);

    let shared = Arc::new(Mutex::new(Some(OwnedScxHost::with_named_inputs(
        std::mem::take(kernel),
        named_inputs,
    ))));
    let _restore_guard = KernelRestoreGuard { target: kernel, slot: Arc::clone(&shared) };

    let mut scope = rhai::Scope::new();
    let mut params_map = rhai::Map::new();
    for (key, value) in params {
        let dynamic = json_to_rhai_dynamic(value)
            .map_err(|error| format!("invalid script parameter {key:?}: {error}"))?;
        params_map.insert(key.as_str().into(), dynamic.clone());
        if key != "scx" && key != "params" {
            scope.push_dynamic(key, dynamic);
        }
    }
    scope.push("params", params_map);
    scope.push("scx", RhaiScx { host: Arc::clone(&shared) });

    let output =
        engine.eval_ast_with_scope::<rhai::Dynamic>(&mut scope, &ast).map_err(format_rhai_error)?;

    let mut guard = shared.lock().map_err(|_| "script host mutex poisoned".to_owned())?;
    let host = guard.as_mut().ok_or_else(|| "script host is no longer active".to_owned())?;
    let handles = extract_output_handles(output, uses_scx, host.has_paths())?;
    let bodies = if handles.is_empty() { Vec::new() } else { host.take_outputs(&handles)? };
    let paths = host.take_paths();
    let warnings = host.take_warnings();
    Ok(crate::ScriptOutput { bodies, paths, warnings })
}

/// Evaluate a Rhai CAD script against `kernel` with `params` and `named_inputs`.
///
/// The worker's persistent [`Kernel`] is moved temporarily into an [`OwnedScxHost`]
/// and restored via a drop guard on every exit path (including errors and panics).
pub fn run_rhai_script_with_named_inputs(
    kernel: &mut Kernel,
    code: &str,
    params: &serde_json::Map<String, serde_json::Value>,
    named_inputs: Vec<(String, Vec<SolidBody>)>,
) -> Result<(Vec<SolidBody>, Vec<String>), String> {
    let out = run_rhai_script_output_with_named_inputs(kernel, code, params, named_inputs)?;
    Ok((out.bodies, out.warnings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_node_contract::DEFAULT_SCRIPT_CODE;
    use nodecraft_solidcore::cancel::{Token, within};

    #[test]
    fn describe_default_script_controls_returns_expected_schema() {
        let controls = describe_script_controls(DEFAULT_SCRIPT_CODE).expect("describe controls");
        assert_eq!(controls.len(), 4);

        assert_eq!(controls[0].key, "width");
        assert_eq!(controls[0].label, "Width");
        assert_eq!(controls[0].kind, ScriptControlKind::Length);
        assert_eq!(controls[0].default, serde_json::json!(30.0));
        assert_eq!(controls[0].min, Some(2.0));
        assert_eq!(controls[0].max, Some(200.0));
        assert_eq!(controls[0].step, Some(0.5));

        assert_eq!(controls[1].key, "height");
        assert_eq!(controls[1].default, serde_json::json!(20.0));

        assert_eq!(controls[2].key, "hole_radius");
        assert_eq!(controls[2].default, serde_json::json!(6.0));
        assert_eq!(controls[2].min, Some(0.0));
        assert_eq!(controls[2].max, Some(80.0));

        assert_eq!(controls[3].key, "fillet_radius");
        assert_eq!(controls[3].default, serde_json::json!(2.0));
        assert_eq!(controls[3].min, Some(0.0));
        assert_eq!(controls[3].max, Some(20.0));
        assert_eq!(controls[3].step, Some(0.25));
    }

    #[test]
    fn describe_controls_supports_all_control_types_and_filters_reserved_and_duplicates() {
        let code = r#"
            fn controls() {
                [
                    length("len", "Length", 10, 1, 50, 1),
                    angle("ang", "Angle", 45, -180, 180, 5),
                    number("cnt", "Count", 3, 1, 10, 1),
                    switch("flag", "Flag", true),
                    text("label", "Label", "abc"),
                    choice("mode", "Mode", "a", [["a", "Alpha"], "beta"]),
                    text("code", "Reserved", "nope"),
                    text("   ", "Empty", "nope"),
                    length("len", "Duplicate", 99, 0, 100, 1),
                ]
            }
            scx.box(10, 10, 10)
        "#;
        let controls = describe_script_controls(code).expect("describe all");
        let keys: Vec<&str> = controls.iter().map(|c| c.key.as_str()).collect();
        assert_eq!(keys, ["len", "ang", "cnt", "flag", "label", "mode"]);
        assert_eq!(controls[0].default, serde_json::json!(10.0));
        assert_eq!(controls[1].kind, ScriptControlKind::Angle);
        assert_eq!(controls[2].kind, ScriptControlKind::Unitless);
        assert_eq!(controls[3].kind, ScriptControlKind::Switch);
        assert_eq!(controls[3].default, serde_json::json!(true));
        assert_eq!(controls[4].kind, ScriptControlKind::Text);
        assert_eq!(controls[5].kind, ScriptControlKind::Choice);
        assert_eq!(
            controls[5].choices,
            vec![("a".into(), "Alpha".into()), ("beta".into(), "beta".into())]
        );
    }

    #[test]
    fn resolve_script_controls_falls_back_when_controls_fn_absent() {
        let values = serde_json::json!({
            "code": "scx.box(10, 10, 10)",
            "controls": [
                {"key": "size", "label": "Size", "kind": "length", "default": 12.0}
            ]
        });
        let resolved = resolve_script_controls(&values);
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].key, "size");
    }

    #[test]
    fn run_default_script_produces_valid_filleted_holed_solid() {
        let mut kernel = Kernel::new();
        let controls = describe_script_controls(DEFAULT_SCRIPT_CODE).expect("controls");
        let mut params = serde_json::Map::new();
        for control in controls {
            params.insert(control.key, control.default);
        }
        let (bodies, warnings) =
            run_rhai_script(&mut kernel, DEFAULT_SCRIPT_CODE, &params, Vec::new())
                .expect("run default script");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(bodies.len(), 1);
        let volume = bodies[0].volume().expect("volume");
        let box_minus_hole = 30.0 * 30.0 * 20.0 - std::f64::consts::PI * 36.0 * 20.0;
        assert!(volume > 0.0 && volume < box_minus_hole, "unexpected volume {volume}");
        assert!(bodies[0].prove().is_ok());
    }

    #[test]
    fn infinite_loop_hits_sandbox_limit_and_cancellation_aborts_cleanly() {
        let mut kernel = Kernel::new();

        // Uncancelled infinite loop is stopped by the Rhai sandbox op limit.
        let op_err = run_rhai_script(&mut kernel, "loop {}", &serde_json::Map::new(), Vec::new())
            .expect_err("infinite loop must hit sandbox limit");
        assert!(op_err.contains("Too many operations"), "unexpected error: {op_err}");

        // Cancellation token aborts a running script cleanly and restores the kernel.
        let token = Token::new();
        let canceller_token = token.clone();
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(5));
            canceller_token.cancel();
        });
        let result = within(&token, || {
            run_rhai_script(
                &mut kernel,
                "loop { scx.box(10.0, 10.0, 10.0); }",
                &serde_json::Map::new(),
                Vec::new(),
            )
        });
        canceller.join().expect("canceller");
        let err = result.expect_err("cancelled loop must abort");
        assert!(err.contains("cancelled"), "unexpected error: {err}");

        // Kernel was restored and remains usable after both failures.
        let (bodies, _) = run_rhai_script(
            &mut kernel,
            "scx.box(10, 10, 10)",
            &serde_json::Map::new(),
            Vec::new(),
        )
        .expect("kernel restored after cancel");
        assert_eq!(bodies.len(), 1);
    }

    #[test]
    fn all_scx_primitives_transforms_booleans_and_queries_work() {
        let mut kernel = Kernel::new();
        let code = r#"
            let p = scx.extrude_polygon([[0, 0], [10, 0], [10, 10], [0, 10]], 5);
            let t = scx.translate(p, 2, 0, 0);
            let r = scx.rotate(t, 0, 0, 90);
            let s = scx.scale(r, 1.0);
            let m = scx.mirror(s, 1, 0, 0);
            let b = scx.box_at(0, 0, 0, 20, 20, 20);
            let c = scx.cylinder_at(0, 0, 0, 3, 30);
            let sp = scx.sphere_at(0, 0, 0, 2);
            let co = scx.cone(5, 0, 10);
            let to = scx.torus(10, 2);
            let cl = scx.clone_body(b);
            let sub = scx.subtract(cl, c);
            let ch = scx.chamfer_edges(b, [0], 1);
            let sh = scx.shell(b, 1, [0]);
            if !scx.check(sub) || scx.volume(sub) <= 0.0 || scx.bounds(b).len() != 6 || scx.face_count(b) != 6 || scx.edge_count(b) != 12 {
                throw "query mismatch";
            }
            let u = scx.union_all([sp, co]);
            [sub, ch, sh, m, u, to]
        "#;
        let (bodies, _) = run_rhai_script(&mut kernel, code, &serde_json::Map::new(), Vec::new())
            .expect("all scx operations");
        assert_eq!(bodies.len(), 6);
    }

    #[test]
    fn lint_rhai_script_reports_clean_for_default_script() {
        let diagnostics = lint_rhai_script(DEFAULT_SCRIPT_CODE);
        assert!(diagnostics.is_empty(), "expected clean lint, got {diagnostics:?}");
    }

    #[test]
    fn lint_rhai_script_reports_exact_line_and_column_for_syntax_error() {
        let code = "let a = 1;\nlet b = 2;\n  let = 3;\nscx.box(a, b, 10)";
        let diagnostics = lint_rhai_script(code);
        assert_eq!(diagnostics.len(), 1, "expected 1 error, got {diagnostics:?}");
        assert_eq!(diagnostics[0].severity, ScriptLintSeverity::Error);
        assert_eq!(diagnostics[0].line, 3);
        assert_eq!(diagnostics[0].column, 7);
        assert_eq!(diagnostics[0].end_column, None);
        assert!(!diagnostics[0].message.is_empty());
    }

    #[test]
    fn lint_rhai_script_reports_controls_runtime_error() {
        let code = "let x = 1;\n  fn controls() {\n    length(\"w\", \"Width\", \"bad\", 1.0, 10.0, 1.0)\n  }\nloop {}\nscx.box(10, 10, 10)";
        let diagnostics = lint_rhai_script(code);
        assert_eq!(diagnostics.len(), 1, "expected 1 controls error, got {diagnostics:?}");
        assert_eq!(diagnostics[0].severity, ScriptLintSeverity::Error);
        assert_eq!(diagnostics[0].line, 2);
        assert_eq!(diagnostics[0].column, 3);
        assert!(
            diagnostics[0].message.contains("must be a number"),
            "unexpected message: {}",
            diagnostics[0].message
        );

        let warn_code = r#"
            fn controls() {
                [
                    length("w", "Width", 10, 1, 20, 1),
                    text("code", "Reserved", "nope"),
                    length("w", "Duplicate", 12, 1, 20, 1),
                ]
            }
            scx.box(w, 10, 10)
        "#;
        let warnings = lint_rhai_script(warn_code);
        assert_eq!(warnings.len(), 2, "expected 2 control warnings, got {warnings:?}");
        assert!(warnings.iter().all(|d| d.severity == ScriptLintSeverity::Warning));
        assert!(warnings[0].message.contains("reserved"));
        assert!(warnings[1].message.contains("Duplicate"));
    }

    #[test]
    fn lint_rhai_script_warns_on_empty_or_missing_scx() {
        for empty in ["", "   \n\t  "] {
            let diagnostics = lint_rhai_script(empty);
            assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
            assert_eq!(diagnostics[0].severity, ScriptLintSeverity::Warning);
            assert_eq!(diagnostics[0].line, 1);
            assert_eq!(diagnostics[0].column, 1);
            assert_eq!(
                diagnostics[0].message,
                "Script is empty; return a body handle from scx (e.g. scx.box(20.0, 20.0, 20.0))."
            );
        }

        let no_scx = "let x = 1 + 2;\nx";
        let diagnostics = lint_rhai_script(no_scx);
        assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
        assert_eq!(diagnostics[0].severity, ScriptLintSeverity::Warning);
        assert!(diagnostics[0].message.contains("scx"), "{diagnostics:?}");
    }

    #[test]
    fn sample_surface_and_place_on_normal_scatter_on_sphere_and_box() {
        let mut kernel = Kernel::new();
        let code = r#"
            let base = scx.sphere(10);
            let cone = scx.cone(0.8, 0.0, 2.0);
            let samples = scx.sample_surface(base, 12, 7);
            if samples.len() != 12 {
                throw "unexpected sample count";
            }
            let out = [base];
            for s in samples {
                out.push(scx.place_on_normal(cone, s));
            }
            let box_body = scx.box(10, 10, 10);
            let box_samples = scx.sample_surface(box_body, 4.0, 99.0);
            let cyl = scx.cylinder(0.4, 2.0);
            for s in box_samples {
                out.push(scx.place_on_normal(cyl, s.x, s.y, s.z, s.nx, s.ny, s.nz));
            }
            out
        "#;
        let (bodies, warnings) =
            run_rhai_script(&mut kernel, code, &serde_json::Map::new(), Vec::new())
                .expect("scatter script");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(bodies.len(), 1 + 12 + 4);
        for body in &bodies {
            assert!(body.prove().is_ok(), "expected valid placed body");
        }
    }

    #[test]
    fn describe_and_resolve_script_inputs_and_outputs() {
        assert_eq!(describe_script_inputs("scx.box(10, 10, 10)").expect("absent"), None);
        assert_eq!(describe_script_outputs("scx.box(10, 10, 10)").expect("absent"), None);

        let zero_in = "fn inputs() { [] }\nfn outputs() { [\"mesh\"] }\nscx.box(10, 10, 10)";
        assert_eq!(describe_script_inputs(zero_in).expect("empty inputs"), Some(Vec::new()));
        assert_eq!(
            describe_script_outputs(zero_in).expect("outputs"),
            Some(vec!["mesh".to_owned()])
        );

        let multi = r#"
            fn inputs() { [" target ", "item", "target", "", "  ", 123, "a", "b", "c", "d", "e", "f", "g"] }
            fn outputs() { ["main", "main", "debug"] }
            scx.box(10, 10, 10)
        "#;
        assert_eq!(
            describe_script_inputs(multi).expect("dedup/cap inputs"),
            Some(vec![
                "target".to_owned(),
                "item".to_owned(),
                "a".to_owned(),
                "b".to_owned(),
                "c".to_owned(),
                "d".to_owned(),
                "e".to_owned(),
                "f".to_owned(),
            ])
        );
        assert_eq!(
            describe_script_outputs(multi).expect("dedup outputs"),
            Some(vec!["main".to_owned(), "debug".to_owned()])
        );

        // `resolve_script_inputs` preserves explicit `[]` and falls back when absent.
        assert!(
            resolve_script_inputs(&serde_json::json!({
                "code": zero_in,
                "inputs": ["fallback"]
            }))
            .is_empty()
        );
        assert_eq!(
            resolve_script_inputs(&serde_json::json!({
                "code": "scx.box(10, 10, 10)",
                "inputs": ["a", "b"]
            })),
            vec!["a", "b"]
        );
        assert_eq!(
            resolve_script_inputs(&serde_json::json!({
                "code": "scx.box(10, 10, 10)"
            })),
            vec!["shape"]
        );
        assert_eq!(
            resolve_script_outputs(&serde_json::json!({
                "code": "scx.box(10, 10, 10)",
                "outputs": ["result"]
            })),
            vec!["result"]
        );
    }

    #[test]
    fn lint_rhai_script_validates_inputs_and_outputs_functions() {
        let bad_inputs = "let x = 1;\n  fn inputs() {\n    42\n  }\nscx.box(10, 10, 10)";
        let diags = lint_rhai_script(bad_inputs);
        assert_eq!(diags.len(), 1, "{diags:?}");
        assert_eq!(diags[0].severity, ScriptLintSeverity::Error);
        assert_eq!(diags[0].line, 2);
        assert_eq!(diags[0].column, 3);
        assert!(diags[0].message.contains("inputs() must return an array"), "{diags:?}");

        let bad_outputs = "fn outputs() {\n  throw \"boom\";\n}\nscx.box(10, 10, 10)";
        let diags = lint_rhai_script(bad_outputs);
        assert_eq!(diags.len(), 1, "{diags:?}");
        assert_eq!(diags[0].severity, ScriptLintSeverity::Error);
        assert_eq!(diags[0].line, 1);
        assert!(diags[0].message.contains("boom"), "{diags:?}");

        let valid = "fn inputs() { [\"target\", \"item\"] }\nfn outputs() { [\"shape\"] }\nscx.input(\"target\")";
        let diags = lint_rhai_script(valid);
        assert!(diags.is_empty(), "{diags:?}");
    }

    #[test]
    fn rhai_scx_reads_named_inputs_via_has_input_input_and_inputs() {
        let mut kernel = Kernel::new();
        let target = SolidBody::new(crate::scx_test_box([-5.0, -5.0, -5.0], [10.0, 10.0, 10.0]));
        let item_a = SolidBody::new(crate::scx_test_box([-1.0, -1.0, -1.0], [2.0, 2.0, 2.0]));
        let item_b = SolidBody::new(crate::scx_test_box([5.0, -1.0, -1.0], [2.0, 2.0, 2.0]));
        let code = r#"
            fn inputs() { ["target", "item"] }
            if !scx.has_input("target") || !scx.has_input("item") || scx.has_input("missing") {
                throw "has_input mismatch";
            }
            let t = scx.input("target");
            let t0 = scx.input(0);
            if t != t0 {
                throw "expected target == input(0)";
            }
            let items = scx.inputs("item");
            if items.len() != 2 || scx.input("item") != items[0] || !scx.inputs("missing").is_empty() {
                throw "inputs mismatch";
            }
            [t, items[0], items[1]]
        "#;
        let (bodies, warnings) = run_rhai_script_with_named_inputs(
            &mut kernel,
            code,
            &serde_json::Map::new(),
            vec![("target".to_owned(), vec![target]), ("item".to_owned(), vec![item_a, item_b])],
        )
        .expect("named inputs script");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(bodies.len(), 3);
    }

    #[test]
    fn rhai_scx_supports_spaced_sample_surface_and_subtract_all() {
        let mut kernel = Kernel::new();
        let code = r#"
            let host = scx.sphere(15.0);
            let proto = scx.translate(scx.cylinder(1.5, 4.0), 0.0, 0.0, 0.5);
            let samples = scx.sample_surface(host, 12, 7, 6.0);
            if samples.len() < 4 {
                throw "expected at least 4 spaced samples";
            }
            let cutters = [];
            for s in samples {
                cutters.push(scx.place_on_normal(proto, s));
            }
            let host_vol = scx.volume(host);
            let cut = scx.subtract_all(host, cutters);
            if scx.volume(cut) >= host_vol {
                throw "expected subtract_all to remove volume";
            }
            cut
        "#;
        let (bodies, warnings) =
            run_rhai_script(&mut kernel, code, &serde_json::Map::new(), Vec::new())
                .expect("spaced scatter + subtract_all script");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(bodies.len(), 1);
    }
}
