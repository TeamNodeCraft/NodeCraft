//! PartDown 2 B-Rep evaluator backed by [`ScxHost`] / `scx` / SolidCore.
//!
//! Runs inside `ExactNodeTask::Script` when `language == "partdown"`, sharing
//! the same kernel pool, cancellation token, parameter override map, and named
//! geometry inputs as Rhai scripts.

mod expr;
mod features;
mod helpers;
mod types;

use std::collections::HashMap;
use std::f64::consts::PI;

pub use nodecraft_partdown::{DEFAULT_PARTDOWN_CODE, describe_partdown_controls};
use nodecraft_partdown::{Expr, PartdownDoc, SketchStmt, StmtKind, parse_partdown};
use nodecraft_solidcore::SolidBody;

use crate::Kernel;
use crate::scx_host::{BodyHandle, ScxHost};
use helpers::collect_idents;
use types::{FaceSelection, FeatureRecord, PdFrame, PdSketch, PdValue, Shape2D};

/// Evaluate a PartDown 2 script on the shared `scx` / SolidCore kernel pool,
/// returning both 3D bodies and any live 3D paths emitted via `path(...)` / `curve(...)`.
pub fn run_partdown_script_output_with_named_inputs(
    kernel: &mut Kernel,
    code: &str,
    params: &serde_json::Map<String, serde_json::Value>,
    named_inputs: Vec<(String, Vec<SolidBody>)>,
) -> Result<crate::ScriptOutput, String> {
    let doc = parse_partdown(code).map_err(|diags| {
        diags
            .into_iter()
            .map(|d| format!("line {}:{}: {}", d.line, d.column, d.message))
            .collect::<Vec<_>>()
            .join("; ")
    })?;

    let mut host = ScxHost::with_named_inputs(kernel, named_inputs);
    let mut env = PdEnv::new(&mut host, params);
    env.eval_doc(&doc)?;
    let PdEnv { warnings, current_body: body, extra_bodies: extra, .. } = env;

    let mut handles = Vec::new();
    if let Some(h) = body {
        handles.push(h);
    }
    handles.extend(extra);
    let paths = host.take_paths();
    if handles.is_empty() && paths.is_empty() {
        return Err("PartDown script produced no solid geometry or paths".into());
    }
    let bodies = if handles.is_empty() { Vec::new() } else { host.take_outputs(&handles)? };
    let mut all_warnings = host.take_warnings();
    all_warnings.extend(warnings);
    Ok(crate::ScriptOutput { bodies, paths, warnings: all_warnings })
}

/// Evaluate a PartDown 2 script on the shared `scx` / SolidCore kernel pool.
pub fn run_partdown_script_with_named_inputs(
    kernel: &mut Kernel,
    code: &str,
    params: &serde_json::Map<String, serde_json::Value>,
    named_inputs: Vec<(String, Vec<SolidBody>)>,
) -> Result<(Vec<SolidBody>, Vec<String>), String> {
    let out = run_partdown_script_output_with_named_inputs(kernel, code, params, named_inputs)?;
    Ok((out.bodies, out.warnings))
}

struct PdEnv<'a, 'k> {
    host: &'a mut ScxHost<'k>,
    param_overrides: &'a serde_json::Map<String, serde_json::Value>,
    vars: HashMap<String, PdValue>,
    features: HashMap<String, FeatureRecord>,
    current_body: Option<BodyHandle>,
    extra_bodies: Vec<BodyHandle>,
    warnings: Vec<String>,
}

impl<'a, 'k> PdEnv<'a, 'k> {
    fn new(
        host: &'a mut ScxHost<'k>,
        param_overrides: &'a serde_json::Map<String, serde_json::Value>,
    ) -> Self {
        let mut vars = HashMap::new();
        vars.insert("pi".into(), PdValue::Number(PI));
        vars.insert("xy".into(), PdValue::Frame(PdFrame::xy(0.0)));
        vars.insert("xz".into(), PdValue::Frame(PdFrame::xz(0.0)));
        vars.insert("yz".into(), PdValue::Frame(PdFrame::yz(0.0)));
        vars.insert("world".into(), PdValue::Frame(PdFrame::xy(0.0)));
        // Seed current_body from upstream `shape` input if connected
        let current_body = if host.has_input("shape") {
            host.input_by_name("shape").ok()
        } else if host.input_count() > 0 {
            host.input_body(0).ok()
        } else {
            None
        };
        Self {
            host,
            param_overrides,
            vars,
            features: HashMap::new(),
            current_body,
            extra_bodies: Vec::new(),
            warnings: Vec::new(),
        }
    }

    fn eval_doc(&mut self, doc: &PartdownDoc) -> Result<(), String> {
        for stmt in &doc.statements {
            if stmt.suppressed {
                continue;
            }
            match &stmt.kind {
                StmtKind::Material { .. } | StmtKind::Metadata { .. } => {}
                StmtKind::Color { .. } => {}
                StmtKind::Param { name, default, .. } => {
                    let val = if let Some(override_v) = self.param_overrides.get(name) {
                        if let Some(n) = override_v.as_f64() {
                            PdValue::Number(n)
                        } else if let Some(b) = override_v.as_bool() {
                            PdValue::Bool(b)
                        } else if let Some(s) = override_v.as_str() {
                            PdValue::String(s.to_owned())
                        } else {
                            self.eval_expr(default)?
                        }
                    } else {
                        self.eval_expr(default)?
                    };
                    self.vars.insert(name.clone(), val);
                }
                StmtKind::Let { name, value } => {
                    let v = self.eval_expr(value)?;
                    self.vars.insert(name.clone(), v);
                }
                StmtKind::Frame { name, value } => {
                    let v = self.eval_expr(value)?;
                    self.vars.insert(name.clone(), v);
                }
                StmtKind::Sketch { name, plane, at, body } => {
                    let mut frame = self.resolve_frame_expr(plane)?;
                    if let Some(at_expr) = at {
                        let p = self.eval_expr(at_expr)?.as_point3()?;
                        frame.origin = p;
                    }
                    let shape = self.eval_sketch_body(body)?;
                    self.vars
                        .insert(name.clone(), PdValue::Sketch(PdSketch { plane: frame, shape }));
                }
                StmtKind::Feature { name, value } => {
                    let res = self.eval_feature(name, value);
                    match res {
                        Ok(()) => {
                            self.vars.insert(name.clone(), PdValue::Feature(name.clone()));
                        }
                        Err(err) => {
                            self.warnings.push(format!(
                                "line {}: feature '{name}' skipped: {err}",
                                stmt.span.line
                            ));
                        }
                    }
                }
                StmtKind::Use { name, .. } => {
                    self.warnings.push(format!(
                        "line {}: external `use {name}` file import is not loaded in inline Script mode",
                        stmt.span.line
                    ));
                }
                StmtKind::Joint { .. } | StmtKind::Pose { .. } | StmtKind::Check { .. } => {}
            }
        }
        Ok(())
    }

    fn eval_sketch_body(&mut self, body: &[SketchStmt]) -> Result<Shape2D, String> {
        let mut local_shapes: HashMap<String, Shape2D> = HashMap::new();
        let mut used: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut order: Vec<String> = Vec::new();
        let saved_vars = self.vars.clone();

        for s in body {
            match s {
                SketchStmt::Assign { name, value, .. } => {
                    collect_idents(value, &mut used);
                    let val = self.eval_expr(value)?;
                    match val {
                        PdValue::Shape2D(shape) => {
                            local_shapes.insert(name.clone(), shape.clone());
                            order.push(name.clone());
                            self.vars.insert(name.clone(), PdValue::Shape2D(shape));
                        }
                        other => {
                            self.vars.insert(name.clone(), other);
                        }
                    }
                }
                SketchStmt::Keep { .. } => {}
            }
        }
        self.vars = saved_vars;

        // Per PartDown spec: a shape used in another shape is not drawn by itself.
        let mut combined = Shape2D { add_loops: Vec::new(), sub_loops: Vec::new() };
        for name in &order {
            if !used.contains(name)
                && let Some(shape) = local_shapes.get(name)
            {
                combined = combined.union_with(shape);
            }
        }
        if combined.add_loops.is_empty()
            && let Some(last) = order.last().and_then(|n| local_shapes.get(n))
        {
            combined = last.clone();
        }
        if combined.add_loops.is_empty() {
            return Err("sketch produced no closed shapes".into());
        }
        Ok(combined)
    }

    fn resolve_frame_expr(&mut self, expr: &Expr) -> Result<PdFrame, String> {
        match self.eval_expr(expr)? {
            PdValue::Frame(f) => Ok(f),
            PdValue::Face(sel) => self.face_to_frame(&sel),
            other => Err(format!("expected plane, face, or frame; got {other:?}")),
        }
    }

    fn face_to_frame(&self, sel: &FaceSelection) -> Result<PdFrame, String> {
        let b = sel
            .feature_bounds
            .or_else(|| self.current_body.and_then(|h| self.host.bounds(h).ok()))
            .unwrap_or([-10.0, -10.0, 0.0, 10.0, 10.0, 10.0]);
        // PartDown spec face directions:
        // top: x=+X, y=+Y, z=+Z at z=max_z
        // bottom: x=+X, y=-Y, z=-Z at z=min_z
        // front: x=+X, y=+Z, z=-Y at y=min_y
        // back: x=-X, y=+Z, z=+Y at y=max_y
        // right: x=+Y, y=+Z, z=+X at x=max_x
        // left: x=-Y, y=+Z, z=-X at x=min_x
        Ok(match sel.dir.as_str() {
            "top" | "end" => PdFrame {
                origin: [0.0, 0.0, b[5]],
                x: [1.0, 0.0, 0.0],
                y: [0.0, 1.0, 0.0],
                z: [0.0, 0.0, 1.0],
            },
            "bottom" | "start" => PdFrame {
                origin: [0.0, 0.0, b[2]],
                x: [1.0, 0.0, 0.0],
                y: [0.0, -1.0, 0.0],
                z: [0.0, 0.0, -1.0],
            },
            "front" => PdFrame {
                origin: [0.0, b[1], 0.0],
                x: [1.0, 0.0, 0.0],
                y: [0.0, 0.0, 1.0],
                z: [0.0, -1.0, 0.0],
            },
            "back" => PdFrame {
                origin: [0.0, b[4], 0.0],
                x: [-1.0, 0.0, 0.0],
                y: [0.0, 0.0, 1.0],
                z: [0.0, 1.0, 0.0],
            },
            "right" => PdFrame {
                origin: [b[3], 0.0, 0.0],
                x: [0.0, 1.0, 0.0],
                y: [0.0, 0.0, 1.0],
                z: [1.0, 0.0, 0.0],
            },
            "left" => PdFrame {
                origin: [b[0], 0.0, 0.0],
                x: [0.0, -1.0, 0.0],
                y: [0.0, 0.0, 1.0],
                z: [-1.0, 0.0, 0.0],
            },
            _ => PdFrame::xy(b[5]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_partdown::DEFAULT_PARTDOWN_CODE;

    #[test]
    fn shelf_bracket_evaluates_to_valid_solid_brep() {
        let mut kernel = Kernel::new();
        let params = serde_json::Map::new();
        let (bodies, warnings) = run_partdown_script_with_named_inputs(
            &mut kernel,
            DEFAULT_PARTDOWN_CODE,
            &params,
            Vec::new(),
        )
        .expect("shelf bracket evaluates");
        assert_eq!(bodies.len(), 1, "warnings: {warnings:?}");
        let vol = bodies[0].volume().expect("volume");
        // Foot (40*60*5 = 12,000) + wall (40*50*5 = 10,000) - overlap (40*5*5 = 1,000) - 3 holes (~238) + fillet (~340) ≈ 21,000 mm^3
        assert!(vol > 18_000.0 && vol < 24_000.0, "unexpected bracket volume: {vol}");
    }

    #[test]
    fn partdown_path_and_curve_emit_live_3d_paths() {
        let mut kernel = Kernel::new();
        let code = r#"
spine = curve(along: [[0, 0, 0], [20, 5, 12], [40, 0, 4]], samples: 8)
rail = path(along: [[0, -10, 0], [40, -10, 0]])
"#;
        let out = run_partdown_script_output_with_named_inputs(
            &mut kernel,
            code,
            &serde_json::Map::new(),
            Vec::new(),
        )
        .expect("PartDown path/curve script should evaluate");
        assert!(out.bodies.is_empty());
        assert_eq!(out.paths.len(), 2);
        assert!(out.paths[0].points.len() > 10, "smooth curve should be interpolated");
        assert_eq!(out.paths[1].points.len(), 2, "polyline path should preserve vertices");
    }

    #[test]
    fn partdown_circle_and_rounded_rect_extrude_as_exact_analytic_breps() {
        let mut kernel = Kernel::new();
        let cyl_code = r#"
partdown 2
part "Smooth Cylinder" {
  sketch s on xy { outline = circle(d: 36) }
  cyl = extrude(s, 24)
}
"#;
        let (bodies, _) = run_partdown_script_with_named_inputs(
            &mut kernel,
            cyl_code,
            &serde_json::Map::new(),
            Vec::new(),
        )
        .expect("circle extrude");
        assert_eq!(bodies.len(), 1);
        let cyl_faces = bodies[0].brep().faces().count();
        assert_eq!(
            cyl_faces, 3,
            "analytic circle extrude must have 3 faces (2 caps + 1 smooth cylinder), not {cyl_faces} faceted planes"
        );

        let rrect_code = r#"
partdown 2
part "Smooth Rounded Rect" {
  sketch s on xy { outline = rect(42, 42, corner: 4) }
  body = extrude(s, 10)
}
"#;
        let (rbodies, _) = run_partdown_script_with_named_inputs(
            &mut kernel,
            rrect_code,
            &serde_json::Map::new(),
            Vec::new(),
        )
        .expect("rounded rect extrude");
        assert_eq!(rbodies.len(), 1);
        let rrect_faces = rbodies[0].brep().faces().count();
        assert_eq!(
            rrect_faces, 10,
            "analytic rounded rect extrude must have 10 faces (2 caps + 4 flats + 4 cylindrical corners), not {rrect_faces}"
        );
    }
}
