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
        vars.insert("gravity".into(), PdValue::Number(9806.65));
        vars.insert("absolute_zero".into(), PdValue::Number(-273.15));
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

    #[test]
    fn partdown_v1_v2_v3_conformance_boxes_and_units() {
        let mut kernel = Kernel::new();
        for (label, code) in [
            (
                "v1 bare",
                "partdown 1\npart \"Box\" {\n  sketch p on xy { outline = rect(40, 20) }\n  b = extrude(p, 10)\n}\n",
            ),
            (
                "v2 bare",
                "partdown 2\npart \"Box\" {\n  sketch p on xy { outline = rect(40, 20) }\n  b = extrude(p, 10)\n}\n",
            ),
            (
                "v3 units",
                "partdown 3\npart \"Box\" {\n  sketch p on xy { outline = rect(40 mm, 20 mm) }\n  b = extrude(p, 10 mm)\n}\n",
            ),
        ] {
            let (bodies, warnings) = run_partdown_script_with_named_inputs(
                &mut kernel,
                code,
                &serde_json::Map::new(),
                Vec::new(),
            )
            .unwrap_or_else(|e| panic!("{label} failed: {e}"));
            assert_eq!(bodies.len(), 1, "{label} warnings={warnings:?}");
            let vol = bodies[0].volume().expect("volume");
            assert!((vol - 8000.0).abs() < 1e-3, "{label}: expected 8000 mm3, got {vol}");
            let (lo, hi) = bodies[0].bounds().expect("bounds");
            assert!(
                (lo[0] + 20.0).abs() < 1e-4 && (hi[0] - 20.0).abs() < 1e-4,
                "{label} x: {lo:?}..{hi:?}"
            );
            assert!(
                (lo[1] + 10.0).abs() < 1e-4 && (hi[1] - 10.0).abs() < 1e-4,
                "{label} y: {lo:?}..{hi:?}"
            );
            assert!(lo[2].abs() < 1e-4 && (hi[2] - 10.0).abs() < 1e-4, "{label} z: {lo:?}..{hi:?}");
        }

        // Mounting plate & Open enclosure examples from PARTDOWN.md
        let plate = r##"partdown 3
part "Mounting plate" {
  material "6061-T6"
  color "#b9c4cf"
  made by machine

  param width = 80 mm in 50..150 mm "Width"
  param depth = 50 mm in 30..100 mm "Depth"
  param thick = 8 mm in 4..20 mm "Thickness"
  param inset = 8 mm in 6..14 mm "Hole distance from edge"

  sketch plan on xy { outline = rect(width, depth, corner: 5 mm) }
  plate = extrude(plan, thick)
  screws = hole(plate.top, at: grid(center: [0, 0], count: [2, 2], step: [width - 2 * inset, depth - 2 * inset]), d: 4.5 mm)
  rim = chamfer(edges(plate.top, plate.sides), 0.5 mm)
  check min_wall >= 2 mm
}
"##;
        let (bodies, warnings) = run_partdown_script_with_named_inputs(
            &mut kernel,
            plate,
            &serde_json::Map::new(),
            Vec::new(),
        )
        .expect("partdown 3 mounting plate evaluates");
        assert_eq!(bodies.len(), 1, "warnings: {warnings:?}");
        assert!(bodies[0].volume().expect("vol") > 25_000.0);
    }

    #[test]
    fn partdown_v3_g2_corner_cube_sew_matches_reference_volume_and_bounds() {
        let mut kernel = Kernel::new();
        let code = r##"partdown 3
part "G2 corner cube" {
  material "6061-T6"
  color "#b9c4cf"
  made by machine
  or made by print, material "PLA"

  param size = 20 mm in 10..60 mm "Cube size"
  param reach = 10 mm in 3..14 mm "Fillet reach along each face"

  let h = size / 2
  let r = min(reach, 0.8 * size)
  let c = h - r
  let zc = size - r
  let far = h + size / 4
  let low = -size / 4

  let k = formula(a, b, d, is: r / sqrt(sqrt(a * a * a * a + b * b * b * b + d * d * d * d)))
  let spot = formula(a, b, d, is: [c + a * k(a, b, d), -c - b * k(a, b, d), zc + d * k(a, b, d)])
  let corner = plot(v, from: 0 deg, to: 90 deg, count: 49, at: plot(u, from: 0 deg, to: 90 deg, count: 49, at: spot(cos(u) * cos(v), sin(u) * cos(v), sin(v))))

  let arc_z = formula(z, is: plot(u, from: 0 deg, to: 90 deg, count: 49, at: [c + cos(u) * k(cos(u), sin(u), 0), -c - sin(u) * k(cos(u), sin(u), 0), z]))
  let arc_y = formula(y, is: plot(u, from: 0 deg, to: 90 deg, count: 49, at: [c + cos(u) * k(cos(u), 0, sin(u)), y, zc + sin(u) * k(cos(u), 0, sin(u))]))
  let arc_x = formula(x, is: plot(u, from: 0 deg, to: 90 deg, count: 49, at: [x, -c - cos(u) * k(0, cos(u), sin(u)), zc + sin(u) * k(0, cos(u), sin(u))]))

  let top_flat = [[[c, -c, size], [-far, -c, size]], [[c, far, size], [-far, far, size]]]
  let right_flat = [[[h, -c, zc], [h, far, zc]], [[h, -c, low], [h, far, low]]]
  let front_flat = [[[c, -h, zc], [-far, -h, zc]], [[c, -h, low], [-far, -h, low]]]

  let tip = [-2 * size, 2 * size, -size]
  let tips = plot(u, from: 0, to: 1, count: 49, at: tip)
  let close = formula(a, b, is: [[tip, tip], [a, b]])

  sketch stock_plan on xy { outline = rect(size + 2 mm, size + 2 mm, center: [1 mm, -1 mm]) }
  stock = extrude(stock_plan, size + 2 mm)

  blend = cut(sew: [corner, [arc_z(zc), arc_z(low)], [arc_y(-c), arc_y(far)], [arc_x(c), arc_x(-far)], top_flat, right_flat, front_flat, [tips, arc_z(low)], [tips, arc_y(far)], [tips, arc_x(-far)], close([c, far, size], [-far, far, size]), close([-far, -c, size], [-far, far, size]), close([h, far, zc], [h, far, low]), close([h, -c, low], [h, far, low]), close([-far, -h, zc], [-far, -h, low]), close([c, -h, low], [-far, -h, low])], outside: true)
}
"##;
        let (bodies, warnings) = run_partdown_script_with_named_inputs(
            &mut kernel,
            code,
            &serde_json::Map::new(),
            Vec::new(),
        )
        .expect("g2_corner_cube.part evaluates");
        assert!(warnings.is_empty(), "g2_corner_cube warnings: {warnings:?}");
        assert_eq!(bodies.len(), 1);
        let vol = bodies[0].volume().expect("volume");
        let (lo, hi) = bodies[0].bounds().expect("bounds");
        let dx = hi[0] - lo[0];
        let dy = hi[1] - lo[1];
        let dz = hi[2] - lo[2];
        assert!(
            (dx - 20.0).abs() < 0.05 && (dy - 20.0).abs() < 0.05 && (dz - 20.0).abs() < 0.05,
            "expected 20x20x20 bounds, got {dx:.3}x{dy:.3}x{dz:.3}"
        );
        assert!(
            (vol - 7591.0).abs() < 25.0,
            "expected ~7591 mm3 (PARTDOWN.md conformance value), got {vol:.2}"
        );
    }
}
