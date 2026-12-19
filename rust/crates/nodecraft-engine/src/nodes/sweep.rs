//! Sweep: sweep a sketch profile along a path curve.

use nodecraft_solidcore::scx_num::vector3d::{Point3, UnitVec3, Vec3};
use nodecraft_solidcore::{Brep, SolidBody, scx_make};

use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::sketch::CurveKind;
use crate::{Part, RequestIndex, SketchOutput, contract_number, contract_text};

use super::{BuiltinNode, NodeView, PartEval};

/// Registered for the `sweep` contract id.
pub(crate) struct Sweep;

impl BuiltinNode for Sweep {
    fn node_types(&self) -> &'static [&'static str] {
        &["sweep"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let profile = ctx
            .input_sketch("profile")?
            .ok_or_else(|| format!("Sweep {}: requires a connected profile sketch.", node.id))?;
        let path = ctx
            .input_sketch("path")?
            .ok_or_else(|| format!("Sweep {}: requires a connected path sketch.", node.id))?;

        let orientation_name = contract_text("sweep", node.values, "orientation");
        let twist_deg = contract_number("sweep", node.values, "twist");
        let end_scale = contract_number("sweep", node.values, "endScale");

        if !twist_deg.is_finite() {
            return Err("Sweep twist must be finite.".into());
        }
        if !end_scale.is_finite() || end_scale <= 0.0 {
            return Err("Sweep end scale must be positive and finite.".into());
        }

        let orientation = match orientation_name.as_ref() {
            "perpendicular" => scx_make::Orientation::Perpendicular,
            "parallel" => scx_make::Orientation::Parallel { least_crossing: 0.05 },
            other => {
                return Err(format!(
                    "Sweep: unsupported orientation {other:?}; expected \"perpendicular\" or \"parallel\"."
                ));
            }
        };

        let shape = scx_make::Shape { orientation, twist: twist_deg.to_radians(), end_scale };

        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let body = sweep_sketches(kernel, &profile, &path, shape)?;
            Ok(TaskResult::from(NodeOutput::Shape(body)))
        }))?;
        if !result.warnings.is_empty() {
            ctx.warn(result.warnings);
        }
        let body =
            result.output.into_shape().ok_or_else(|| "Sweep task returned no shape".to_owned())?;
        Ok(Part::from_bodies([body]))
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        4
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["profile", "shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(vec![node.id.to_owned()])
    }
}

fn pt3(coords: [f64; 3]) -> Point3 {
    Point3::new(coords[0], coords[1], coords[2])
}

/// If the path sketch has uniform scale and orthogonal X/Y axes, return its
/// right-handed plane normal `normalize(X × Y)` for exact 3D circular arcs.
fn sketch_arc_axis(path: &SketchOutput) -> Option<UnitVec3> {
    let x = Vec3::new(path.rotation[0][0], path.rotation[1][0], path.rotation[2][0]);
    let y = Vec3::new(path.rotation[0][1], path.rotation[1][1], path.rotation[2][1]);
    let sx = x.length();
    let sy = y.length();
    if !sx.is_finite() || !sy.is_finite() || sx <= 1.0e-12 || sy <= 1.0e-12 {
        return None;
    }
    let tol = 1.0e-6 * sx.max(1.0);
    if (sx - sy).abs() > tol || x.dot(y).abs() > tol * sx {
        return None;
    }
    x.cross(y).normalized()
}

fn push_polyline_lines(path: &SketchOutput, curve_index: usize, pieces: &mut Vec<scx_make::Piece>) {
    let pts = path.sketch.polyline(curve_index);
    for pair in pts.windows(2) {
        let from = pt3(path.point(pair[0].x, pair[0].y));
        let to = pt3(path.point(pair[1].x, pair[1].y));
        if (to - from).length() > 1.0e-7 {
            pieces.push(scx_make::Piece::Line { from, to });
        }
    }
}

fn sketch_to_pieces(path: &SketchOutput) -> Result<Vec<scx_make::Piece>, String> {
    if let Some(pts) = path.path_3d_world() {
        let mut pieces = Vec::new();
        for pair in pts.windows(2) {
            let from = pt3(pair[0]);
            let to = pt3(pair[1]);
            if (to - from).length() > 1.0e-7 {
                pieces.push(scx_make::Piece::Line { from, to });
            }
        }
        if pieces.is_empty() {
            return Err("Sweep path curve contains no geometry.".into());
        }
        return Ok(chain_pieces(pieces));
    }

    let arc_axis = sketch_arc_axis(path);
    let mut pieces = Vec::new();

    for (index, curve) in path.sketch.curves.iter().enumerate() {
        if curve.construction || curve.centerline {
            continue;
        }
        match &curve.kind {
            CurveKind::Line { a, b } => {
                let (Some(pa), Some(pb)) = (path.sketch.point(*a), path.sketch.point(*b)) else {
                    continue;
                };
                let from = pt3(path.point(pa.x, pa.y));
                let to = pt3(path.point(pb.x, pb.y));
                if (to - from).length() > 1.0e-7 {
                    pieces.push(scx_make::Piece::Line { from, to });
                }
            }
            CurveKind::Arc { c, a, b } => {
                if let (Some(axis), Some(pc), Some(pa), Some(pb)) =
                    (arc_axis, path.sketch.point(*c), path.sketch.point(*a), path.sketch.point(*b))
                {
                    let a_ang = (pa.y - pc.y).atan2(pa.x - pc.x);
                    let b_ang = (pb.y - pc.y).atan2(pb.x - pc.x);
                    let mut angle = b_ang - a_ang;
                    if angle <= 0.0 {
                        angle += std::f64::consts::TAU;
                    }
                    let centre = pt3(path.point(pc.x, pc.y));
                    let start = pt3(path.point(pa.x, pa.y));
                    if (start - centre).length() > 1.0e-7 && angle.abs() > 1.0e-7 {
                        pieces.push(scx_make::Piece::Arc { centre, axis, start, angle });
                    }
                } else {
                    push_polyline_lines(path, index, &mut pieces);
                }
            }
            CurveKind::Circle { c, r } => {
                if let (Some(axis), Some(pc)) = (arc_axis, path.sketch.point(*c)) {
                    if *r > 1.0e-7 {
                        let centre = pt3(path.point(pc.x, pc.y));
                        let start = pt3(path.point(pc.x + *r, pc.y));
                        pieces.push(scx_make::Piece::Arc {
                            centre,
                            axis,
                            start,
                            angle: std::f64::consts::TAU,
                        });
                    }
                } else {
                    push_polyline_lines(path, index, &mut pieces);
                }
            }
            _ => {
                push_polyline_lines(path, index, &mut pieces);
            }
        }
    }

    if pieces.is_empty() {
        return Err("Sweep path sketch contains no curve geometry.".into());
    }
    Ok(chain_pieces(pieces))
}

fn rotate_about(point: Point3, centre: Point3, axis: UnitVec3, angle: f64) -> Point3 {
    let v = point - centre;
    let k = axis.as_vec();
    let cos_a = angle.cos();
    let sin_a = angle.sin();
    let rotated = v * cos_a + k.cross(v) * sin_a + k * (k.dot(v) * (1.0 - cos_a));
    centre + rotated
}

fn piece_endpoints(piece: &scx_make::Piece) -> (Point3, Point3) {
    match *piece {
        scx_make::Piece::Line { from, to } => (from, to),
        scx_make::Piece::Arc { centre, axis, start, angle } => {
            (start, rotate_about(start, centre, axis, angle))
        }
        scx_make::Piece::Helix { centre, axis, start, angle, rise } => {
            let end = rotate_about(start, centre, axis, angle) + axis.as_vec() * rise;
            (start, end)
        }
    }
}

fn reverse_piece(piece: scx_make::Piece) -> scx_make::Piece {
    match piece {
        scx_make::Piece::Line { from, to } => scx_make::Piece::Line { from: to, to: from },
        scx_make::Piece::Arc { centre, axis, start, angle } => {
            let end = rotate_about(start, centre, axis, angle);
            scx_make::Piece::Arc { centre, axis, start: end, angle: -angle }
        }
        scx_make::Piece::Helix { centre, axis, start, angle, rise } => {
            let end = rotate_about(start, centre, axis, angle) + axis.as_vec() * rise;
            scx_make::Piece::Helix { centre, axis, start: end, angle: -angle, rise: -rise }
        }
    }
}

fn chain_pieces(pieces: Vec<scx_make::Piece>) -> Vec<scx_make::Piece> {
    if pieces.len() <= 1 {
        return pieces;
    }
    let tol = 1.0e-4;
    let already_chained = pieces.windows(2).all(|pair| {
        let (_, end_a) = piece_endpoints(&pair[0]);
        let (start_b, _) = piece_endpoints(&pair[1]);
        (end_a - start_b).length() <= tol
    });
    if already_chained {
        return pieces;
    }

    let endpoints: Vec<(Point3, Point3)> = pieces.iter().map(piece_endpoints).collect();
    let touches_other = |idx: usize, pt: Point3| -> bool {
        endpoints.iter().enumerate().any(|(other, (s, e))| {
            other != idx && ((pt - *s).length() <= tol || (pt - *e).length() <= tol)
        })
    };

    // Start from an open endpoint if one exists, otherwise keep piece 0.
    let mut start_idx = 0usize;
    let mut flip_start = false;
    for (idx, (s, e)) in endpoints.iter().enumerate() {
        let s_connected = touches_other(idx, *s);
        let e_connected = touches_other(idx, *e);
        if !s_connected && e_connected {
            start_idx = idx;
            flip_start = false;
            break;
        }
        if s_connected && !e_connected {
            start_idx = idx;
            flip_start = true;
            break;
        }
    }

    let mut used = vec![false; pieces.len()];
    let mut ordered = Vec::with_capacity(pieces.len());
    let first = if flip_start { reverse_piece(pieces[start_idx]) } else { pieces[start_idx] };
    used[start_idx] = true;
    let mut current_end = piece_endpoints(&first).1;
    ordered.push(first);

    while ordered.len() < pieces.len() {
        let mut next_match: Option<(usize, bool)> = None;
        for (idx, (s, e)) in endpoints.iter().enumerate() {
            if used[idx] {
                continue;
            }
            if (current_end - *s).length() <= tol {
                next_match = Some((idx, false));
                break;
            }
            if (current_end - *e).length() <= tol {
                next_match = Some((idx, true));
                break;
            }
        }
        let Some((idx, flip)) = next_match else {
            // Append any remaining pieces as-is so `sweep_path` can report the exact gap error.
            for (rem_idx, piece) in pieces.iter().enumerate() {
                if !used[rem_idx] {
                    ordered.push(*piece);
                }
            }
            break;
        };
        used[idx] = true;
        let next_piece = if flip { reverse_piece(pieces[idx]) } else { pieces[idx] };
        current_end = piece_endpoints(&next_piece).1;
        ordered.push(next_piece);
    }

    ordered
}

fn sweep_sketches(
    kernel: &mut crate::kernel_pool::Kernel,
    profile: &SketchOutput,
    path: &SketchOutput,
    shape: scx_make::Shape,
) -> Result<SolidBody, String> {
    let geometry = profile.record_geometry()?;
    let plane = crate::record_plane_to_frame(&geometry.plane)?;
    let region = crate::record_region_to_scx(&geometry.region)?;

    let pieces = sketch_to_pieces(path)?;
    let res = nodecraft_kernel_profile::document().resolution();
    let sweep_path = scx_make::sweep_path(&pieces, &region, res)
        .map_err(|error| format!("Sweep path: {error}"))?;
    let path_frame = scx_make::PathFrame::Shaped(shape);

    let made = kernel
        .with_cx(|cx| scx_make::sweep(&region, &plane, &sweep_path, &path_frame, cx))
        .map_err(|error| format!("Sweep: {error}"))?;
    Ok(SolidBody::new(Brep::new(made.body)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_protocol::Request;

    fn square_sketch(half: f64) -> crate::sketch::Sketch {
        let mut sketch = crate::sketch::Sketch::new();
        let a = sketch.add_point(crate::sketch::Vec2::new(-half, -half), None).expect("a");
        let b = sketch.add_point(crate::sketch::Vec2::new(half, -half), None).expect("b");
        let c = sketch.add_point(crate::sketch::Vec2::new(half, half), None).expect("c");
        let d = sketch.add_point(crate::sketch::Vec2::new(-half, half), None).expect("d");
        sketch.add_line_pts(a, b, None).expect("ab");
        sketch.add_line_pts(b, c, None).expect("bc");
        sketch.add_line_pts(c, d, None).expect("cd");
        sketch.add_line_pts(d, a, None).expect("da");
        sketch
    }

    fn line_sketch(x0: f64, y0: f64, x1: f64, y1: f64) -> crate::sketch::Sketch {
        let mut sketch = crate::sketch::Sketch::new();
        let a = sketch.add_point(crate::sketch::Vec2::new(x0, y0), None).expect("a");
        let b = sketch.add_point(crate::sketch::Vec2::new(x1, y1), None).expect("b");
        sketch.add_line_pts(a, b, None).expect("ab");
        sketch
    }

    fn arc_sketch(radius: f64) -> crate::sketch::Sketch {
        // 90° CCW arc in XY plane: center (radius, 0), from (0, 0) to (radius, radius) — wait:
        // center (0, 0), start (radius, 0) to end (0, radius) has tangent +Y at start!
        let mut sketch = crate::sketch::Sketch::new();
        let c = sketch.add_point(crate::sketch::Vec2::new(0.0, 0.0), None).expect("c");
        let a = sketch.add_point(crate::sketch::Vec2::new(radius, 0.0), None).expect("a");
        let b = sketch.add_point(crate::sketch::Vec2::new(0.0, radius), None).expect("b");
        sketch.add_curve(CurveKind::Arc { c, a, b }, None).expect("arc");
        sketch
    }

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("record");
        nodecraft_step::record_volume(&record).expect("volume")
    }

    #[test]
    fn registry_routes_sweep() {
        let builtin = crate::nodes::find("sweep").expect("sweep registered");
        assert_eq!(builtin.node_types(), &["sweep"]);
        let values = serde_json::json!({});
        let view = NodeView::new("sw", "sweep", &values, false);
        assert_eq!(builtin.body_layout(view, &[]), Some(vec!["sw".to_owned()]));
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "nodes": [{"id": "sw", "type": "sweep", "values": {}}],
            "connections": [
                {"from": "prof", "to": "sw", "in": "profile", "out": "sketch"},
                {"from": "path", "to": "sw", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("sweep registry request");
        let index = RequestIndex::new(&request);
        assert_eq!(builtin.suppression_source(view, &index), Some("prof".into()));
    }

    #[test]
    fn sweep_straight_line_volume() {
        // 10x10 square profile in XY plane ([-5..5] x [-5..5]), swept along a 20mm line
        // running along +Z (line (0,0)->(0,20) rotated +90° about X so +Y becomes +Z).
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "profile", "type": "sketch", "values": {"sketch": serde_json::to_value(square_sketch(5.0)).unwrap()}, "cache": {"key": "profile"}},
                {"id": "path_raw", "type": "sketch", "values": {"sketch": serde_json::to_value(line_sketch(0.0, 0.0, 0.0, 20.0)).unwrap()}, "cache": {"key": "path_raw"}},
                {"id": "path", "type": "translate", "values": {"rx": 90.0}, "cache": {"key": "path"}},
                {"id": "sweep", "type": "sweep", "values": {}, "cache": {"key": "sweep"}}
            ],
            "connections": [
                {"from": "path_raw", "to": "path", "in": "shape", "out": "sketch"},
                {"from": "profile", "to": "sweep", "in": "profile", "out": "sketch"},
                {"from": "path", "to": "sweep", "in": "path", "out": "shape"}
            ]
        }))
        .expect("straight sweep request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("sweep").expect("sweep exact part");
        assert_eq!(part.bodies.len(), 1);
        let actual = volume(&part.bodies[0].brep);
        assert!((actual - 2_000.0).abs() < 1.0, "expected 10x10x20 = 2000, got {actual}");
    }

    #[test]
    fn sweep_quarter_arc_volume() {
        // 10x10 square profile in XZ plane centered at (30, 0, 0) (rotated rx=90 then translated x=30),
        // swept along a 90° arc of radius 30 in XY plane from (30, 0, 0) to (0, 30, 0).
        // By Pappus's theorem, V = area * arc_length = 100 * (pi/2 * 30) = 1500 * pi.
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "prof_raw", "type": "sketch", "values": {"sketch": serde_json::to_value(square_sketch(5.0)).unwrap()}, "cache": {"key": "prof_raw"}},
                {"id": "profile", "type": "translate", "values": {"x": 30.0, "rx": 90.0}, "cache": {"key": "profile"}},
                {"id": "path", "type": "sketch", "values": {"sketch": serde_json::to_value(arc_sketch(30.0)).unwrap()}, "cache": {"key": "path"}},
                {"id": "sweep", "type": "sweep", "values": {}, "cache": {"key": "sweep"}}
            ],
            "connections": [
                {"from": "prof_raw", "to": "profile", "in": "shape", "out": "sketch"},
                {"from": "profile", "to": "sweep", "in": "profile", "out": "shape"},
                {"from": "path", "to": "sweep", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("arc sweep request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("sweep").expect("sweep exact part");
        assert_eq!(part.bodies.len(), 1);
        let expected = 100.0 * (std::f64::consts::FRAC_PI_2 * 30.0);
        let actual = volume(&part.bodies[0].brep);
        assert!(
            (actual - expected).abs() < 2.0,
            "expected quarter-torus volume ~{expected}, got {actual}"
        );
    }

    #[test]
    fn sweep_suppression_passes_through_profile() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "profile", "type": "sketch", "values": {"sketch": serde_json::to_value(square_sketch(5.0)).unwrap()}, "cache": {"key": "profile"}},
                {"id": "path", "type": "sketch", "values": {"sketch": serde_json::to_value(line_sketch(0.0, 0.0, 0.0, 20.0)).unwrap()}, "cache": {"key": "path"}},
                {"id": "sweep", "type": "sweep", "suppressed": true, "values": {}, "cache": {"key": "sweep"}}
            ],
            "connections": [
                {"from": "profile", "to": "sweep", "in": "profile", "out": "sketch"},
                {"from": "path", "to": "sweep", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("suppressed sweep request");
        let mut eval = crate::Eval::new(&request, None);
        let part = eval.evaluate_part("sweep").expect("suppressed sweep part");
        assert!(part.bodies.is_empty());
        assert_eq!(part.sketches.len(), 1);
    }

    #[test]
    fn sweep_errors_on_missing_profile_or_path() {
        let missing_profile: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "path", "type": "sketch", "values": {"sketch": serde_json::to_value(line_sketch(0.0, 0.0, 0.0, 20.0)).unwrap()}, "cache": {"key": "path"}},
                {"id": "sweep", "type": "sweep", "values": {}, "cache": {"key": "sweep"}}
            ],
            "connections": [
                {"from": "path", "to": "sweep", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("missing profile request");
        let out1 = crate::evaluate_exact(missing_profile, crate::EngineCache::new(), None);
        assert!(
            out1.response.node_errors.contains_key("sweep"),
            "expected error on missing profile"
        );

        let missing_path: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "profile", "type": "sketch", "values": {"sketch": serde_json::to_value(square_sketch(5.0)).unwrap()}, "cache": {"key": "profile"}},
                {"id": "sweep", "type": "sweep", "values": {}, "cache": {"key": "sweep"}}
            ],
            "connections": [
                {"from": "profile", "to": "sweep", "in": "profile", "out": "sketch"}
            ]
        }))
        .expect("missing path request");
        let out2 = crate::evaluate_exact(missing_path, crate::EngineCache::new(), None);
        assert!(out2.response.node_errors.contains_key("sweep"), "expected error on missing path");
    }

    #[test]
    fn sweep_tapered_end_scale_volume() {
        // 10x10 square (area 100) swept 20mm along +Z with endScale=0.5 (end 5x5, area 25):
        // Frustum volume = h/3 * (A1 + A2 + sqrt(A1*A2)) = 20/3 * (100 + 25 + 50) = 3500/3.
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "profile", "type": "sketch", "values": {"sketch": serde_json::to_value(square_sketch(5.0)).unwrap()}, "cache": {"key": "profile"}},
                {"id": "path_raw", "type": "sketch", "values": {"sketch": serde_json::to_value(line_sketch(0.0, 0.0, 0.0, 20.0)).unwrap()}, "cache": {"key": "path_raw"}},
                {"id": "path", "type": "translate", "values": {"rx": 90.0}, "cache": {"key": "path"}},
                {"id": "sweep", "type": "sweep", "values": {"endScale": 0.5}, "cache": {"key": "sweep"}}
            ],
            "connections": [
                {"from": "path_raw", "to": "path", "in": "shape", "out": "sketch"},
                {"from": "profile", "to": "sweep", "in": "profile", "out": "sketch"},
                {"from": "path", "to": "sweep", "in": "path", "out": "shape"}
            ]
        }))
        .expect("tapered sweep request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("sweep").expect("tapered sweep exact part");
        assert_eq!(part.bodies.len(), 1);
        let expected = (20.0 / 3.0) * (100.0 + 25.0 + 50.0);
        let actual = volume(&part.bodies[0].brep);
        assert!(
            (actual - expected).abs() < 2.0,
            "expected frustum volume ~{expected}, got {actual}"
        );
    }
}
