//! Helix: 3D helical or conical spiral curve generator.
//!
//! Outputs a `SketchOutput` carrying `path_3d` samples in local sketch space
//! (with any optional connected datum `axis` stored as the sketch's affine
//! frame), so `translate`, `circularpattern`, `mirror`, `scale`, and `sweep`
//! all share one transform path.

use super::{BuiltinNode, NodeView, OutputKind, PartEval};
use crate::{Part, RequestIndex, SketchOutput, contract_bool, contract_number};

const SAMPLES_PER_TURN: f64 = 32.0;
const MIN_SEGMENTS: usize = 16;
const MAX_SEGMENTS: usize = 512;

/// Registered for the `helix` contract id.
pub(crate) struct Helix;

impl BuiltinNode for Helix {
    fn node_types(&self) -> &'static [&'static str] {
        &["helix"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let radius = contract_number("helix", node.values, "radius");
        let top_radius = contract_number("helix", node.values, "topRadius");
        let height = contract_number("helix", node.values, "height");
        let turns = contract_number("helix", node.values, "turns");
        let clockwise = contract_bool("helix", node.values, "clockwise");

        if !radius.is_finite() || radius < 0.1 {
            return Err("Helix radius must be finite and at least 0.1.".into());
        }
        if !top_radius.is_finite() || top_radius < 0.1 {
            return Err("Helix top radius must be finite and at least 0.1.".into());
        }
        if !height.is_finite() || height < 0.1 {
            return Err("Helix height must be finite and at least 0.1.".into());
        }
        if !turns.is_finite() || !(0.05..=50.0).contains(&turns) {
            return Err("Helix turns must be finite and between 0.05 and 50.".into());
        }

        let points = sample_helix_points(radius, top_radius, height, turns, clockwise);
        let spec = crate::HelixSpec { radius, top_radius, height, turns, clockwise };
        let mut output = SketchOutput::from_helix_3d(points, spec);

        if let Some(axis) = ctx.input_part(&["axis"])?.as_deref().and_then(Part::datum_axis) {
            let matrix = axis_frame_matrix(axis.origin, axis.dir)?;
            output = output.with_affine(matrix);
        }

        let output = std::sync::Arc::new(output);
        ctx.publish_sketch(node, output.clone());
        Ok(Part::from_sketch(output))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn output_kind(&self) -> OutputKind {
        OutputKind::Sketch
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
        // A helix is a generator: suppressing it turns it off.
        None
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        // A helix contributes no display body; the curve is a path/overlay value.
        Some(Vec::new())
    }
}

/// Sample a helical (when `radius == top_radius`) or conical spiral curve along
/// local `+Z` from `z = 0` to `z = height`.
fn sample_helix_points(
    radius: f64,
    top_radius: f64,
    height: f64,
    turns: f64,
    clockwise: bool,
) -> Vec<[f64; 3]> {
    let segments = ((turns * SAMPLES_PER_TURN).ceil() as usize).clamp(MIN_SEGMENTS, MAX_SEGMENTS);
    let sign = if clockwise { -1.0 } else { 1.0 };
    let total_angle = sign * turns * std::f64::consts::TAU;

    let mut points = Vec::with_capacity(segments + 1);
    for i in 0..=segments {
        let t = i as f64 / segments as f64;
        let r = radius + (top_radius - radius) * t;
        let angle = total_angle * t;
        points.push([r * angle.cos(), r * angle.sin(), height * t]);
    }
    points
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize3(v: [f64; 3]) -> Result<[f64; 3], String> {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !len.is_finite() || len <= 1.0e-12 {
        return Err("Helix axis direction must be non-zero and finite.".into());
    }
    Ok([v[0] / len, v[1] / len, v[2] / len])
}

/// Build a right-handed orthonormal frame whose local `+Z` matches `dir` and
/// whose origin sits at `origin`. For world `+Z`, returns the identity frame.
fn axis_frame_matrix(origin: [f64; 3], dir: [f64; 3]) -> Result<nodecraft_exact::Affine3, String> {
    if !origin.iter().all(|v| v.is_finite()) {
        return Err("Helix axis origin must have finite coordinates.".into());
    }
    let w = normalize3(dir)?;
    let reference = if w[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let u = normalize3(cross3(reference, w))?;
    let v = cross3(w, u);
    Ok(nodecraft_exact::Affine3::from_linear_translation(
        [[u[0], v[0], w[0]], [u[1], v[1], w[1]], [u[2], v[2], w[2]]],
        origin,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_protocol::Request;

    fn circle_sketch(radius: f64) -> crate::sketch::Sketch {
        let mut sketch = crate::sketch::Sketch::new();
        let c = sketch.add_point(crate::sketch::Vec2::new(0.0, 0.0), None).expect("c");
        sketch.add_curve(crate::sketch::CurveKind::Circle { c, r: radius }, None).expect("circle");
        sketch
    }

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("record");
        nodecraft_step::record_volume(&record).expect("volume")
    }

    #[test]
    fn registry_routes_helix() {
        let builtin = crate::nodes::find("helix").expect("helix registered");
        assert_eq!(builtin.node_types(), &["helix"]);
        assert_eq!(builtin.output_kind(), OutputKind::Sketch);
        let values = serde_json::json!({});
        let view = NodeView::new("h", "helix", &values, false);
        assert_eq!(crate::nodes::output_kind(view), OutputKind::Sketch);
        assert_eq!(builtin.body_layout(view, &[]), Some(Vec::new()));
    }

    #[test]
    fn sample_cylindrical_helix_geometry() {
        let pts = sample_helix_points(20.0, 20.0, 40.0, 1.5, false);
        assert!(pts.len() >= 49);
        assert!((pts[0][0] - 20.0).abs() < 1.0e-9);
        assert!(pts[0][1].abs() < 1.0e-9);
        assert!(pts[0][2].abs() < 1.0e-9);

        let last = *pts.last().expect("last point");
        assert!(
            (last[0] + 20.0).abs() < 1.0e-6,
            "1.5 turns CCW ends at (-20, 0, 40), got {last:?}"
        );
        assert!(last[1].abs() < 1.0e-6);
        assert!((last[2] - 40.0).abs() < 1.0e-9);

        for p in &pts {
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((r - 20.0).abs() < 1.0e-9, "constant radius expected, got {r}");
        }
    }

    #[test]
    fn sample_conical_spiral_geometry_and_handedness() {
        let pts = sample_helix_points(10.0, 30.0, 25.0, 0.25, true);
        let first = pts[0];
        let last = *pts.last().expect("last point");
        assert!((first[0] - 10.0).abs() < 1.0e-9);
        assert!(first[1].abs() < 1.0e-9);
        assert!(first[2].abs() < 1.0e-9);

        // 0.25 turns clockwise ends at -90° = (0, -30, 25).
        assert!(last[0].abs() < 1.0e-6, "expected x=0, got {last:?}");
        assert!((last[1] + 30.0).abs() < 1.0e-6, "expected y=-30, got {last:?}");
        assert!((last[2] - 25.0).abs() < 1.0e-9, "expected z=25, got {last:?}");
    }

    #[test]
    fn axis_frame_identity_for_world_z_and_orthonormal_for_tilted() {
        let id = axis_frame_matrix([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]).expect("identity");
        let p = id.apply_point([3.0, 4.0, 5.0]);
        assert!((p[0] - 3.0).abs() < 1.0e-12);
        assert!((p[1] - 4.0).abs() < 1.0e-12);
        assert!((p[2] - 5.0).abs() < 1.0e-12);

        let tilted = axis_frame_matrix([10.0, 20.0, 30.0], [1.0, 1.0, 0.0]).expect("tilted");
        let origin = tilted.apply_point([0.0, 0.0, 0.0]);
        assert!((origin[0] - 10.0).abs() < 1.0e-12);
        assert!((origin[1] - 20.0).abs() < 1.0e-12);
        assert!((origin[2] - 30.0).abs() < 1.0e-12);
        let tip = tilted.apply_point([0.0, 0.0, 10.0]);
        let d = [tip[0] - origin[0], tip[1] - origin[1], tip[2] - origin[2]];
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2 * 10.0;
        assert!((d[0] - inv_sqrt2).abs() < 1.0e-9);
        assert!((d[1] - inv_sqrt2).abs() < 1.0e-9);
        assert!(d[2].abs() < 1.0e-9);
    }

    #[test]
    fn helix_evaluates_and_transforms_via_shared_matrix() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["helix", "moved"], "meshTargets": [],
            "nodes": [
                {
                    "id": "helix",
                    "type": "helix",
                    "values": {"radius": 15.0, "topRadius": 25.0, "height": 30.0, "turns": 0.5, "clockwise": false},
                    "cache": {"key": "helix"}
                },
                {
                    "id": "moved",
                    "type": "translate",
                    "values": {"x": 5.0, "y": -3.0, "z": 12.0},
                    "cache": {"key": "moved"}
                }
            ],
            "connections": [
                {"from": "helix", "to": "moved", "in": "shape", "out": "sketch"}
            ]
        }))
        .expect("helix request");
        let mut eval = crate::Eval::new(&request, None);
        let part = eval.evaluate_part("helix").expect("helix part");
        assert_eq!(part.sketches.len(), 1);
        assert!(eval.sketches.contains_key("helix"));
        let pts = part.sketches[0].realized().path_3d_world().expect("world path_3d");
        assert!((pts[0][0] - 15.0).abs() < 1.0e-9);
        let last = *pts.last().expect("last");
        assert!((last[0] + 25.0).abs() < 1.0e-6);
        assert!((last[2] - 30.0).abs() < 1.0e-9);

        let moved = eval.evaluate_part("moved").expect("moved helix part");
        let mpts = moved.sketches[0].realized().path_3d_world().expect("moved path_3d");
        assert!((mpts[0][0] - 20.0).abs() < 1.0e-9);
        assert!((mpts[0][1] + 3.0).abs() < 1.0e-9);
        assert!((mpts[0][2] - 12.0).abs() < 1.0e-9);
    }

    #[test]
    fn helix_sweep_produces_valid_solid() {
        // Place a small circle (radius 1.5) in the XZ plane at (20, 0, 0) and sweep
        // along a cylindrical helix starting at (20, 0, 0).
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "prof_raw", "type": "sketch", "values": {"sketch": serde_json::to_value(circle_sketch(1.5)).unwrap()}, "cache": {"key": "prof_raw"}},
                {"id": "profile", "type": "translate", "values": {"x": 20.0, "rx": 90.0}, "cache": {"key": "profile"}},
                {
                    "id": "path",
                    "type": "helix",
                    "values": {"radius": 20.0, "topRadius": 20.0, "height": 30.0, "turns": 0.5, "clockwise": false},
                    "cache": {"key": "path"}
                },
                {"id": "sweep", "type": "sweep", "values": {"orientation": "perpendicular"}, "cache": {"key": "sweep"}}
            ],
            "connections": [
                {"from": "prof_raw", "to": "profile", "in": "shape", "out": "sketch"},
                {"from": "profile", "to": "sweep", "in": "profile", "out": "shape"},
                {"from": "path", "to": "sweep", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("helix sweep request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("sweep").expect("sweep exact part");
        assert_eq!(part.bodies.len(), 1);
        let vol = volume(&part.bodies[0].brep);
        assert!(vol.is_finite() && vol > 100.0, "expected positive solid volume, got {vol}");
    }

    #[test]
    fn conical_helix_sweep_produces_valid_solid() {
        // Fractional conical spiral (turbine blade spine style): radius 15 -> 30, 0.2 turns.
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "prof_raw", "type": "sketch", "values": {"sketch": serde_json::to_value(circle_sketch(1.0)).unwrap()}, "cache": {"key": "prof_raw"}},
                {"id": "profile", "type": "translate", "values": {"x": 15.0, "rx": 90.0}, "cache": {"key": "profile"}},
                {
                    "id": "path",
                    "type": "helix",
                    "values": {"radius": 15.0, "topRadius": 30.0, "height": 20.0, "turns": 0.2, "clockwise": false},
                    "cache": {"key": "path"}
                },
                {"id": "sweep", "type": "sweep", "values": {"orientation": "perpendicular"}, "cache": {"key": "sweep"}}
            ],
            "connections": [
                {"from": "prof_raw", "to": "profile", "in": "shape", "out": "sketch"},
                {"from": "profile", "to": "sweep", "in": "profile", "out": "shape"},
                {"from": "path", "to": "sweep", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("conical helix sweep request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("sweep").expect("sweep exact part");
        assert_eq!(part.bodies.len(), 1);
        let vol = volume(&part.bodies[0].brep);
        assert!(vol.is_finite() && vol > 10.0, "expected positive solid volume, got {vol}");
    }
}
