//! Revolve: revolve a sketch profile around an axis.

use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::{Brep, SolidBody, scx_make};

use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex, SketchOutput, contract_number, contract_text};

use super::{BuiltinNode, NodeView, PartEval, ProfileInput};

/// Registered for the `revolve` contract id.
pub(crate) struct Revolve;

impl BuiltinNode for Revolve {
    fn node_types(&self) -> &'static [&'static str] {
        &["revolve"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let profile = ctx.input_profile(&["profile", "shape"])?;
        let angle = contract_number("revolve", node.values, "angle");
        let turn = parse_turn(angle)?;
        let (axis_dir, origin) =
            if let Some(ax) = ctx.input_part(&["axis"])?.as_deref().and_then(Part::datum_axis) {
                (Vec3::new(ax.dir[0], ax.dir[1], ax.dir[2]), ax.origin)
            } else {
                let axis_name = contract_text("revolve", node.values, "axis");
                let origin = [
                    contract_number("revolve", node.values, "originX"),
                    contract_number("revolve", node.values, "originY"),
                    contract_number("revolve", node.values, "originZ"),
                ];
                (parse_axis(&axis_name)?, origin)
            };
        if !origin.iter().all(|v| v.is_finite()) {
            return Err("Revolve axis origin must have finite coordinates.".into());
        }

        let sketches = match profile {
            ProfileInput::Sketches(sketches) => sketches,
            ProfileInput::Body(_) => {
                return Err(format!(
                    "Revolve {}: requires a sketch profile input, got a solid body.",
                    node.id
                ));
            }
        };

        let mut bodies = Vec::with_capacity(sketches.len());
        for output in sketches {
            let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
                let body = revolve_sketch(kernel, &output, axis_dir, origin, turn)?;
                Ok(TaskResult::from(NodeOutput::Shape(body)))
            }))?;
            if !result.warnings.is_empty() {
                ctx.warn(result.warnings);
            }
            let body = result
                .output
                .into_shape()
                .ok_or_else(|| "Revolve task returned no shape".to_owned())?;
            bodies.push(body);
        }

        Ok(Part::from_bodies(bodies))
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        3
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

fn parse_turn(angle_deg: f64) -> Result<scx_make::Turn, String> {
    if !angle_deg.is_finite() || angle_deg.abs() <= 1.0e-6 {
        return Err("Revolve angle must be non-zero.".into());
    }
    if angle_deg.abs() > 360.0 + 1.0e-6 {
        return Err("Revolve angle must be between -360 and 360 degrees.".into());
    }
    if angle_deg.abs() >= 360.0 - 1.0e-6 {
        Ok(scx_make::Turn::Full)
    } else {
        let rad = angle_deg.to_radians();
        if rad > 0.0 {
            Ok(scx_make::Turn::Partial { from: 0.0, to: rad })
        } else {
            Ok(scx_make::Turn::Partial { from: rad, to: 0.0 })
        }
    }
}

fn parse_axis(axis: &str) -> Result<Vec3, String> {
    match axis {
        "x" => Ok(Vec3::new(1.0, 0.0, 0.0)),
        "y" => Ok(Vec3::new(0.0, 1.0, 0.0)),
        "z" => Ok(Vec3::new(0.0, 0.0, 1.0)),
        other => {
            Err(format!("Revolve: unsupported axis {other:?}; expected \"x\", \"y\", or \"z\"."))
        }
    }
}

/// Pure 2D rigid transform (rotation + translation) mapping sketch coordinates
/// onto the revolution frame's XY plane.
struct Rigid2D {
    tx: f64,
    ty: f64,
    r00: f64,
    r01: f64,
    r10: f64,
    r11: f64,
    rot_angle: f64,
}

impl Rigid2D {
    fn map_point(&self, p: scx_num::vector2d::Point2) -> scx_num::vector2d::Point2 {
        scx_num::vector2d::Point2::new(
            self.tx + self.r00 * p.x + self.r01 * p.y,
            self.ty + self.r10 * p.x + self.r11 * p.y,
        )
    }

    fn map_seg(&self, seg: scx_profile::Seg2) -> scx_profile::Seg2 {
        use scx_profile::{Bezier, Seg2};
        match seg {
            Seg2::Line { a, b } => Seg2::Line { a: self.map_point(a), b: self.map_point(b) },
            Seg2::Arc { centre, radius, start, sweep } => Seg2::Arc {
                centre: self.map_point(centre),
                radius,
                start: start + self.rot_angle,
                sweep,
            },
            Seg2::Cubic { p0, p1, p2, p3 } => Seg2::Cubic {
                p0: self.map_point(p0),
                p1: self.map_point(p1),
                p2: self.map_point(p2),
                p3: self.map_point(p3),
            },
            Seg2::Conic { a, apex, b, w } => Seg2::Conic {
                a: self.map_point(a),
                apex: self.map_point(apex),
                b: self.map_point(b),
                w,
            },
            Seg2::Bezier(bez) => {
                let pts: Vec<_> =
                    bez.controls().iter().copied().map(|p| self.map_point(p)).collect();
                Bezier::new(&pts).map_or(Seg2::Bezier(bez), Seg2::Bezier)
            }
        }
    }

    fn map_loop(&self, loop2: &scx_profile::Loop2) -> scx_profile::Loop2 {
        scx_profile::Loop2 {
            segs: loop2.segs.iter().copied().map(|seg| self.map_seg(seg)).collect(),
        }
    }

    fn map_region(&self, region: &scx_profile::Region2) -> scx_profile::Region2 {
        scx_profile::Region2 {
            outer: self.map_loop(&region.outer),
            holes: region.holes.iter().map(|hole| self.map_loop(hole)).collect(),
        }
    }
}

fn revolve_sketch(
    kernel: &mut crate::kernel_pool::Kernel,
    output: &SketchOutput,
    axis_dir: Vec3,
    origin: [f64; 3],
    turn: scx_make::Turn,
) -> Result<SolidBody, String> {
    let geometry = output.record_geometry()?;
    let plane = &geometry.plane;

    let o_s = Vec3::new(plane.origin.x, plane.origin.y, plane.origin.z);
    let x_s = Vec3::new(plane.x.x, plane.x.y, plane.x.z);
    let y_s = Vec3::new(plane.y.x, plane.y.y, plane.y.z);
    let n_s = x_s.cross(y_s);
    let n_len = n_s.length();
    if !n_len.is_finite() || n_len <= 1.0e-12 {
        return Err("Revolve: sketch plane frame is degenerate.".into());
    }
    let n_s = n_s * (1.0 / n_len);

    // `scx_make::revolve` revolves the region in `rev_frame`'s XY plane about
    // `rev_frame`'s +Y axis through `rev_frame.origin()`. The sketch plane must
    // contain that revolution line.
    if axis_dir.dot(n_s).abs() > 1.0e-6 {
        return Err(
            "Revolve: sketch plane must contain the revolution axis (axis is not parallel to the sketch plane)."
                .into(),
        );
    }

    let o_r = Vec3::new(origin[0], origin[1], origin[2]);
    let delta = o_s - o_r;
    if delta.dot(n_s).abs() > 1.0e-6 {
        return Err("Revolve: revolution axis origin must lie on the sketch plane.".into());
    }

    // Right-handed basis with +Y = axis_dir and +Z = n_s => +X = axis_dir × n_s.
    let x_r = axis_dir.cross(n_s);
    let y_r = axis_dir;
    let rev_frame = Frame::new(Point3::new(origin[0], origin[1], origin[2]), n_s, x_r)
        .ok_or_else(|| "Revolve: degenerate revolution frame.".to_owned())?;

    let r00 = x_s.dot(x_r);
    let r01 = y_s.dot(x_r);
    let r10 = x_s.dot(y_r);
    let r11 = y_s.dot(y_r);
    let rigid = Rigid2D {
        tx: delta.dot(x_r),
        ty: delta.dot(y_r),
        r00,
        r01,
        r10,
        r11,
        rot_angle: r10.atan2(r00),
    };

    let mapped_region = rigid.map_region(&geometry.region);
    let region = crate::record_region_to_scx(&mapped_region)?;

    let made = kernel
        .with_cx(|cx| scx_make::revolve(&region, &rev_frame, turn, cx))
        .map_err(|error| format!("Revolve: {error}"))?;
    Ok(SolidBody::new(Brep::new(made.body)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_protocol::Request;

    fn rect_sketch(x0: f64, y0: f64, x1: f64, y1: f64) -> crate::sketch::Sketch {
        let mut sketch = crate::sketch::Sketch::new();
        let a = sketch.add_point(crate::sketch::Vec2::new(x0, y0), None).expect("a");
        let b = sketch.add_point(crate::sketch::Vec2::new(x1, y0), None).expect("b");
        let c = sketch.add_point(crate::sketch::Vec2::new(x1, y1), None).expect("c");
        let d = sketch.add_point(crate::sketch::Vec2::new(x0, y1), None).expect("d");
        sketch.add_line_pts(a, b, None).expect("ab");
        sketch.add_line_pts(b, c, None).expect("bc");
        sketch.add_line_pts(c, d, None).expect("cd");
        sketch.add_line_pts(d, a, None).expect("da");
        sketch
    }

    fn revolve_request(sketch: crate::sketch::Sketch, values: serde_json::Value) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["revolve"], "meshTargets": [],
            "nodes": [
                {"id": "sketch", "type": "sketch", "values": {"sketch": serde_json::to_value(sketch).unwrap()}, "cache": {"key": "sketch"}},
                {"id": "revolve", "type": "revolve", "values": values, "cache": {"key": "revolve"}}
            ],
            "connections": [{"from": "sketch", "to": "revolve", "in": "profile", "out": "sketch"}]
        }))
        .expect("revolve request")
    }

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("record");
        nodecraft_step::record_volume(&record).expect("volume")
    }

    #[test]
    fn registry_routes_revolve() {
        let builtin = crate::nodes::find("revolve").expect("revolve registered");
        assert_eq!(builtin.node_types(), &["revolve"]);
        let values = serde_json::json!({});
        let view = NodeView::new("r", "revolve", &values, false);
        assert_eq!(builtin.body_layout(view, &[]), Some(vec!["r".to_owned()]));
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "nodes": [{"id": "r", "type": "revolve", "values": {}}],
            "connections": [
                {"from": "sketch", "to": "r", "in": "profile", "out": "sketch"}
            ]
        }))
        .expect("revolve registry request");
        let index = RequestIndex::new(&request);
        assert_eq!(builtin.suppression_source(view, &index), Some("sketch".into()));
    }

    #[test]
    fn revolve_full_360_hollow_cylinder_volume() {
        // Rectangle [10..20] x [0..10] revolved 360° around Y:
        // V = pi * (R_out^2 - R_in^2) * h = pi * (400 - 100) * 10 = 3000 * pi
        let request = revolve_request(rect_sketch(10.0, 0.0, 20.0, 10.0), serde_json::json!({}));
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("revolve").expect("revolve exact part");
        assert_eq!(part.bodies.len(), 1);
        let expected = std::f64::consts::PI * (20.0_f64.powi(2) - 10.0_f64.powi(2)) * 10.0;
        let actual = volume(&part.bodies[0].brep);
        assert!(
            (actual - expected).abs() < 1.0,
            "expected hollow cylinder volume ~{expected}, got {actual}"
        );
    }

    #[test]
    fn revolve_partial_180_is_half_volume() {
        let request = revolve_request(
            rect_sketch(10.0, 0.0, 20.0, 10.0),
            serde_json::json!({"angle": 180.0, "axis": "y"}),
        );
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("revolve").expect("revolve exact part");
        assert_eq!(part.bodies.len(), 1);
        let expected = 0.5 * std::f64::consts::PI * (20.0_f64.powi(2) - 10.0_f64.powi(2)) * 10.0;
        let actual = volume(&part.bodies[0].brep);
        assert!((actual - expected).abs() < 1.0, "expected 180° volume ~{expected}, got {actual}");
    }

    #[test]
    fn revolve_around_x_axis_and_shifted_origin() {
        // Rectangle [0..10] x [15..25] revolved 360° around X at origin (0, 5, 0):
        // Radial distance from y=5 is [10..20], height along X is 10 => same 3000 * pi volume.
        let request = revolve_request(
            rect_sketch(0.0, 15.0, 10.0, 25.0),
            serde_json::json!({"angle": 360.0, "axis": "x", "originY": 5.0}),
        );
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("revolve").expect("revolve exact part");
        assert_eq!(part.bodies.len(), 1);
        let expected = std::f64::consts::PI * (20.0_f64.powi(2) - 10.0_f64.powi(2)) * 10.0;
        let actual = volume(&part.bodies[0].brep);
        assert!((actual - expected).abs() < 1.0, "expected {expected}, got {actual}");
    }

    #[test]
    fn revolve_suppression_passes_through_profile() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["revolve"], "meshTargets": [],
            "nodes": [
                {"id": "sketch", "type": "sketch", "values": {"sketch": serde_json::to_value(rect_sketch(10.0, 0.0, 20.0, 10.0)).unwrap()}, "cache": {"key": "sketch"}},
                {"id": "revolve", "type": "revolve", "suppressed": true, "values": {}, "cache": {"key": "revolve"}}
            ],
            "connections": [{"from": "sketch", "to": "revolve", "in": "profile", "out": "sketch"}]
        }))
        .expect("suppressed revolve request");
        let mut eval = crate::Eval::new(&request, None);
        let part = eval.evaluate_part("revolve").expect("suppressed revolve part");
        assert!(part.bodies.is_empty());
        assert_eq!(part.sketches.len(), 1);
    }

    #[test]
    fn revolve_errors_on_missing_profile() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["revolve"], "meshTargets": [],
            "nodes": [
                {"id": "revolve", "type": "revolve", "values": {}, "cache": {"key": "revolve"}}
            ],
            "connections": []
        }))
        .expect("missing profile request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(
            output.response.node_errors.contains_key("revolve"),
            "expected error on missing profile"
        );
    }

    #[test]
    fn revolve_negative_angle_and_error_cases() {
        let neg_req = revolve_request(
            rect_sketch(10.0, 0.0, 20.0, 10.0),
            serde_json::json!({"angle": -180.0, "axis": "y"}),
        );
        let neg_out = crate::evaluate_exact(neg_req, crate::EngineCache::new(), None);
        assert!(neg_out.response.node_errors.is_empty(), "{:?}", neg_out.response.node_errors);
        let part = neg_out.exact_parts.get("revolve").expect("neg revolve exact part");
        let expected = 0.5 * std::f64::consts::PI * (20.0_f64.powi(2) - 10.0_f64.powi(2)) * 10.0;
        let actual = volume(&part.bodies[0].brep);
        assert!((actual - expected).abs() < 1.0, "expected {expected}, got {actual}");

        // Axis perpendicular to XY sketch plane (Z axis) is refused with a clear message.
        let bad_axis_req = revolve_request(
            rect_sketch(10.0, 0.0, 20.0, 10.0),
            serde_json::json!({"angle": 360.0, "axis": "z"}),
        );
        let bad_axis_out = crate::evaluate_exact(bad_axis_req, crate::EngineCache::new(), None);
        let err = bad_axis_out.response.node_errors.get("revolve").expect("non-coplanar error");
        assert!(err.contains("sketch plane"), "{err}");

        // Profile crossing the Y axis is refused by the kernel.
        let crossing_req = revolve_request(
            rect_sketch(-5.0, 0.0, 5.0, 10.0),
            serde_json::json!({"angle": 360.0, "axis": "y"}),
        );
        let crossing_out = crate::evaluate_exact(crossing_req, crate::EngineCache::new(), None);
        assert!(
            crossing_out.response.node_errors.contains_key("revolve"),
            "expected error when profile crosses revolution axis"
        );
    }
}
