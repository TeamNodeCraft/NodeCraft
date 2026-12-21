//! Cable Route: routes a cylindrical wire harness along a 3D path (sketch,
//! spline, or helix), computes total wire length including slack allowance, and
//! validates minimum bend radius along the curve.

use std::collections::HashMap;

use nodecraft_solidcore::scx_make;
use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::math::Affine;
use nodecraft_solidcore::scx_num::units::Length;
use nodecraft_solidcore::scx_num::vector2d::Point2;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::{Brep, SolidBody};
use scx_boolean::BooleanOp;

use super::{BuiltinNode, NodeView, PartEval};
use crate::data_eval::DataValue;
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::sketch::CurveKind;
use crate::{Part, RequestIndex, SketchOutput, contract_number};

/// Analysis summary for a [`CableRouteNode`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CableRouteAnalysis {
    /// Raw centerline path length (mm).
    pub raw_length: f64,
    /// Total wire length including slack percentage (mm).
    pub wire_length: f64,
    /// Minimum circumcircle radius of curvature detected along the path (mm),
    /// or `f64::INFINITY` for straight / collinear paths.
    pub min_bend_radius_detected: f64,
    /// True when `min_bend_radius_detected >= minBendRadius`.
    pub valid: bool,
    pub warnings: Vec<String>,
}

impl CableRouteAnalysis {
    /// Convert computed cable-route metrics into typed data-port outputs
    /// (`"wireLength"` and `"valid"`).
    #[must_use]
    pub(crate) fn data_outputs(&self) -> HashMap<String, DataValue> {
        let mut out = HashMap::new();
        out.insert("wireLength".to_owned(), DataValue::Number(self.wire_length));
        out.insert("valid".to_owned(), DataValue::Bool(self.valid));
        out
    }
}

/// Registered for the `cableroute` contract id.
pub(crate) struct CableRouteNode;

impl BuiltinNode for CableRouteNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["cableroute"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let path = ctx
            .input_sketch("path")?
            .ok_or_else(|| format!("Cable Route {}: requires a connected path sketch.", node.id))?;

        let diameter = contract_number("cableroute", node.values, "diameter");
        let min_bend_radius = contract_number("cableroute", node.values, "minBendRadius");
        let slack_percent = contract_number("cableroute", node.values, "slackPercent");

        if !diameter.is_finite() || diameter <= 1.0e-4 {
            return Err("Cable Route: diameter must be positive and finite.".into());
        }
        if !min_bend_radius.is_finite() || min_bend_radius < 0.0 {
            return Err("Cable Route: minBendRadius must be non-negative and finite.".into());
        }
        if !slack_percent.is_finite() || slack_percent < 0.0 {
            return Err("Cable Route: slackPercent must be non-negative and finite.".into());
        }

        let pts = extract_path_polyline_3d(&path)?;
        let analysis = analyze_cable_route(&pts, min_bend_radius, slack_percent);
        if !analysis.warnings.is_empty() {
            ctx.warn(analysis.warnings.clone());
        }

        let radius = diameter * 0.5;
        let pts_for_task = pts.clone();
        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let body = build_cable_solid(kernel, &pts_for_task, radius)?;
            Ok(TaskResult::from(NodeOutput::Shape(body)))
        }))?;
        if !result.warnings.is_empty() {
            ctx.warn(result.warnings);
        }
        let body = result
            .output
            .into_shape()
            .ok_or_else(|| "Cable Route task returned no shape".to_owned())?;

        let mut part = Part::from_bodies([body]);
        if let Some(inst) = part.bodies.first_mut() {
            inst.name = Some("Cable Route".to_owned());
        }
        Ok(part)
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        4
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["path", "shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(vec![node.id.to_owned()])
    }
}

/// Extract an ordered 3D world-space polyline from a `SketchOutput` (3D spline,
/// helix, or 2D sketch curves).
pub(crate) fn extract_path_polyline_3d(path: &SketchOutput) -> Result<Vec<[f64; 3]>, String> {
    if let Some(pts) = path.path_3d_world() {
        let dedup = dedup_points(&pts, 1.0e-6);
        if dedup.len() >= 2 {
            return Ok(dedup);
        }
    }

    let mut segments: Vec<Vec<[f64; 3]>> = Vec::new();
    for (index, curve) in path.sketch.curves.iter().enumerate() {
        if curve.construction || curve.centerline {
            continue;
        }
        let seg_pts: Vec<[f64; 3]> = match &curve.kind {
            CurveKind::Line { a, b } => {
                let (Some(pa), Some(pb)) = (path.sketch.point(*a), path.sketch.point(*b)) else {
                    continue;
                };
                vec![path.point(pa.x, pa.y), path.point(pb.x, pb.y)]
            }
            _ => path.sketch.polyline(index).into_iter().map(|p| path.point(p.x, p.y)).collect(),
        };
        let cleaned = dedup_points(&seg_pts, 1.0e-6);
        if cleaned.len() >= 2 {
            segments.push(cleaned);
        }
    }

    if segments.is_empty() {
        return Err("Cable Route path contains no curve geometry.".into());
    }

    let chained = chain_polylines(segments);
    if chained.len() < 2 {
        return Err("Cable Route path has fewer than two distinct points.".into());
    }
    Ok(chained)
}

/// Compute raw path length, slack-adjusted `wireLength`, and minimum
/// circumcircle radius of curvature across consecutive triples `(p0, p1, p2)`.
#[must_use]
pub(crate) fn analyze_cable_route(
    pts: &[[f64; 3]],
    min_bend_radius: f64,
    slack_percent: f64,
) -> CableRouteAnalysis {
    let mut raw_length = 0.0_f64;
    for pair in pts.windows(2) {
        raw_length += dist3(pair[0], pair[1]);
    }
    let wire_length = raw_length * (1.0 + slack_percent / 100.0);

    let mut min_r = f64::INFINITY;
    for triple in pts.windows(3) {
        let p0 = triple[0];
        let p1 = triple[1];
        let p2 = triple[2];

        let a = dist3(p0, p1);
        let b = dist3(p1, p2);
        let c = dist3(p0, p2);
        if a <= 1.0e-7 || b <= 1.0e-7 || c <= 1.0e-7 {
            continue;
        }
        let area = 0.5 * len3(cross3(sub3(p1, p0), sub3(p2, p0)));
        // Skip collinear triples.
        if area <= 1.0e-9 * a * b {
            continue;
        }
        let r = (a * b * c) / (4.0 * area);
        if r.is_finite() {
            min_r = min_r.min(r);
        }
    }

    let valid = min_r >= min_bend_radius - 1.0e-6;
    let mut warnings = Vec::new();
    if !valid {
        warnings.push(format!(
            "Cable Route: minimum bend radius {min_r:.2} mm is below minBendRadius ({min_bend_radius:.2} mm)."
        ));
    }

    CableRouteAnalysis { raw_length, wire_length, min_bend_radius_detected: min_r, valid, warnings }
}

fn build_cable_solid(
    kernel: &mut crate::kernel_pool::Kernel,
    pts: &[[f64; 3]],
    radius: f64,
) -> Result<SolidBody, String> {
    if pts.len() < 2 {
        return Err("Cable Route: path requires at least two distinct points.".into());
    }
    let max_turn = max_turn_angle_deg(pts);
    if pts.len() <= 16 && (max_turn > 20.0 || pts.len() == 2) {
        build_segmented_cable(pts, radius)
    } else {
        build_swept_cable(kernel, pts, radius)
    }
}

fn build_segmented_cable(pts: &[[f64; 3]], radius: f64) -> Result<SolidBody, String> {
    let mut acc: Option<SolidBody> = None;

    for pair in pts.windows(2) {
        let seg_vec = sub3(pair[1], pair[0]);
        let seg_len = len3(seg_vec);
        if seg_len <= 1.0e-6 {
            continue;
        }
        let dir = Vec3::new(seg_vec[0] / seg_len, seg_vec[1] / seg_len, seg_vec[2] / seg_len);
        let ref_up = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let x_axis = ref_up
            .cross(dir)
            .normalized()
            .ok_or_else(|| "Cable Route: degenerate cylinder frame.".to_owned())?
            .as_vec();
        let frame = Frame::new(Point3::new(pair[0][0], pair[0][1], pair[0][2]), dir, x_axis)
            .ok_or_else(|| "Cable Route: invalid cylinder frame.".to_owned())?;
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::cylinder(&frame, Length::from_mm(radius), Length::from_mm(seg_len), cx)
        })
        .map_err(|e| format!("Cable Route cylinder failed: {e}"))?;
        let cyl = SolidBody::new(Brep::new(made.body));
        acc = Some(match acc {
            None => cyl,
            Some(prev) => union_solids(prev, cyl),
        });
    }

    for p in &pts[1..pts.len().saturating_sub(1)] {
        let frame = Frame::new(Point3::new(p[0], p[1], p[2]), Vec3::Z, Vec3::X)
            .ok_or_else(|| "Cable Route: invalid joint sphere frame.".to_owned())?;
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::sphere(&frame, Length::from_mm(radius), cx)
        })
        .map_err(|e| format!("Cable Route joint sphere failed: {e}"))?;
        let joint = SolidBody::new(Brep::new(made.body));
        acc = Some(match acc {
            None => joint,
            Some(prev) => union_solids(prev, joint),
        });
    }

    acc.ok_or_else(|| "Cable Route: path produced no solid geometry.".to_owned())
}

fn union_solids(a: SolidBody, b: SolidBody) -> SolidBody {
    let outcome = nodecraft_solidcore::with_cx(|cx| {
        scx_boolean::boolean(a.brep().inner(), b.brep().inner(), BooleanOp::Union, cx)
    });
    match outcome {
        Ok(done) if done.body.faces().len() > 0 => {
            let carried = a.brep().carry_changes(done.body, &done.changes, &[b.brep()]);
            SolidBody::new(carried)
        }
        _ => a,
    }
}

fn build_swept_cable(
    kernel: &mut crate::kernel_pool::Kernel,
    pts: &[[f64; 3]],
    radius: f64,
) -> Result<SolidBody, String> {
    let pts3: Vec<Point3> = pts.iter().map(|p| Point3::new(p[0], p[1], p[2])).collect();
    let resampled = resample_polyline(&pts3, 28);
    let frames = parallel_transport_frames(&resampled)?;
    let unit_circle = [scx_profile::Seg2::Arc {
        centre: Point2::new(0.0, 0.0),
        radius: 1.0,
        start: 0.0,
        sweep: std::f64::consts::TAU,
    }];
    let stations: Vec<Affine> = frames.iter().map(|&f| station_affine(f, radius)).collect();
    let brep = crate::scx_ops::sweep_profile_stations(kernel, &unit_circle, &stations)
        .map_err(|error| format!("Cable Route sweep: {error}"))?;
    Ok(SolidBody::new(brep))
}

fn station_affine(frame: Frame, scale: f64) -> Affine {
    Affine::from_axes(
        frame.x().as_vec() * scale,
        frame.y().as_vec() * scale,
        frame.z().as_vec(),
        frame.origin(),
    )
}

fn resample_polyline(pts: &[Point3], max_stations: usize) -> Vec<Point3> {
    if pts.len() <= max_stations {
        return pts.to_vec();
    }
    let mut cum = Vec::with_capacity(pts.len());
    cum.push(0.0_f64);
    for pair in pts.windows(2) {
        cum.push(cum.last().copied().unwrap_or(0.0) + (pair[1] - pair[0]).length());
    }
    let total = *cum.last().unwrap_or(&0.0);
    if total <= 1.0e-7 {
        return vec![pts[0], *pts.last().unwrap()];
    }
    let count = max_stations.max(2);
    let mut out = Vec::with_capacity(count);
    let mut seg = 0usize;
    for i in 0..count {
        let target = total * (i as f64 / (count - 1) as f64);
        while seg + 1 < cum.len() - 1 && cum[seg + 1] < target {
            seg += 1;
        }
        let seg_len = (cum[seg + 1] - cum[seg]).max(1.0e-12);
        let u = ((target - cum[seg]) / seg_len).clamp(0.0, 1.0);
        out.push(pts[seg] + (pts[seg + 1] - pts[seg]) * u);
    }
    out
}

fn parallel_transport_frames(pts: &[Point3]) -> Result<Vec<Frame>, String> {
    if pts.len() < 2 {
        return Err("Cable Route: path needs at least 2 distinct points.".to_owned());
    }
    let n = pts.len();
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let raw = if i == 0 {
            pts[1] - pts[0]
        } else if i + 1 == n {
            pts[n - 1] - pts[n - 2]
        } else {
            let a = (pts[i] - pts[i - 1])
                .normalized()
                .map(|u| u.as_vec())
                .unwrap_or(Vec3::new(0.0, 0.0, 0.0));
            let b = (pts[i + 1] - pts[i])
                .normalized()
                .map(|u| u.as_vec())
                .unwrap_or(Vec3::new(0.0, 0.0, 0.0));
            let sum = a + b;
            if sum.length() > 1.0e-7 { sum } else { pts[i + 1] - pts[i - 1] }
        };
        let t = raw
            .normalized()
            .ok_or_else(|| "Cable Route: degenerate path tangent.".to_owned())?
            .as_vec();
        tangents.push(t);
    }

    let t0 = tangents[0];
    let ref_up = if t0.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let mut x_axis = ref_up
        .cross(t0)
        .normalized()
        .ok_or_else(|| "Cable Route: degenerate start frame.".to_owned())?
        .as_vec();

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let ti = tangents[i];
        if i > 0 {
            let t_prev = tangents[i - 1];
            let axis = t_prev.cross(ti);
            let sin_a = axis.length();
            let cos_a = t_prev.dot(ti).clamp(-1.0, 1.0);
            if sin_a > 1.0e-8 {
                let k = axis * (1.0 / sin_a);
                let angle = sin_a.atan2(cos_a);
                x_axis = x_axis * angle.cos()
                    + k.cross(x_axis) * angle.sin()
                    + k * (k.dot(x_axis) * (1.0 - angle.cos()));
            }
            x_axis = (x_axis - ti * x_axis.dot(ti))
                .normalized()
                .ok_or_else(|| "Cable Route: transport frame became degenerate.".to_owned())?
                .as_vec();
        }
        let frame = Frame::new(pts[i], ti, x_axis)
            .ok_or_else(|| "Cable Route: degenerate station frame.".to_owned())?;
        out.push(frame);
    }
    Ok(out)
}

fn max_turn_angle_deg(pts: &[[f64; 3]]) -> f64 {
    let mut max_deg = 0.0_f64;
    for i in 1..pts.len().saturating_sub(1) {
        if let (Some(d_in), Some(d_out)) =
            (normalize3(sub3(pts[i], pts[i - 1])), normalize3(sub3(pts[i + 1], pts[i])))
        {
            let deg = dot3(d_in, d_out).clamp(-1.0, 1.0).acos().to_degrees();
            max_deg = max_deg.max(deg);
        }
    }
    max_deg
}

fn dedup_points(pts: &[[f64; 3]], tol: f64) -> Vec<[f64; 3]> {
    let mut out: Vec<[f64; 3]> = Vec::with_capacity(pts.len());
    for &p in pts {
        if out.last().is_none_or(|&prev| dist3(prev, p) > tol) {
            out.push(p);
        }
    }
    out
}

fn chain_polylines(mut segs: Vec<Vec<[f64; 3]>>) -> Vec<[f64; 3]> {
    if segs.is_empty() {
        return Vec::new();
    }
    let tol = 1.0e-4;
    let mut chain = segs.remove(0);
    while !segs.is_empty() {
        let tail = *chain.last().expect("non-empty chain");
        let head = chain[0];
        let mut matched: Option<(usize, bool, bool)> = None;
        for (idx, seg) in segs.iter().enumerate() {
            let s_start = seg[0];
            let s_end = *seg.last().expect("non-empty seg");
            if dist3(tail, s_start) <= tol {
                matched = Some((idx, false, false));
                break;
            }
            if dist3(tail, s_end) <= tol {
                matched = Some((idx, true, false));
                break;
            }
            if dist3(head, s_end) <= tol {
                matched = Some((idx, false, true));
                break;
            }
            if dist3(head, s_start) <= tol {
                matched = Some((idx, true, true));
                break;
            }
        }
        let Some((idx, reverse, prepend)) = matched else {
            let next = segs.remove(0);
            chain.extend(next);
            continue;
        };
        let mut seg = segs.remove(idx);
        if reverse {
            seg.reverse();
        }
        if prepend {
            seg.pop();
            seg.extend(chain);
            chain = seg;
        } else {
            chain.extend(seg.into_iter().skip(1));
        }
    }
    dedup_points(&chain, 1.0e-6)
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    len3(sub3(a, b))
}

fn normalize3(a: [f64; 3]) -> Option<[f64; 3]> {
    let l = len3(a);
    if l > 1.0e-12 && l.is_finite() { Some([a[0] / l, a[1] / l, a[2] / l]) } else { None }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;
    use std::sync::Arc;

    use super::*;
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestCableEval {
        path: Option<Arc<SketchOutput>>,
        warnings: Vec<String>,
    }

    impl PartEval for TestCableEval {
        fn input_part(&mut self, _ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            Ok(None)
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in CableRouteNode tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            if port == "path" && self.path.is_some() {
                InputState::Active
            } else {
                InputState::Unconnected
            }
        }

        fn union_run(&mut self, _node: NodeView<'_>) -> Option<UnionRun> {
            None
        }

        fn input_parts(&mut self, _port: &str) -> Vec<Result<Arc<Part>, String>> {
            Vec::new()
        }

        fn input_sketch(&mut self, port: &str) -> Result<Option<Arc<SketchOutput>>, String> {
            if port == "path" { Ok(self.path.clone()) } else { Ok(None) }
        }

        fn input_sections(&mut self, _port: &str) -> Vec<InputSection> {
            Vec::new()
        }

        fn input_profile(&mut self, _ports: &[&str]) -> Result<ProfileInput, String> {
            Err("unused".into())
        }

        fn publish_sketch(&mut self, _node: NodeView<'_>, _sketch: Arc<SketchOutput>) {}

        fn cached_brep(&mut self, _node: NodeView<'_>) -> Result<Arc<Brep>, String> {
            Err("unused".into())
        }

        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "cableroute-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, warnings: Vec<String>) {
            self.warnings.extend(warnings);
        }

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn arc_points_3d(radius: f64, steps: usize) -> Vec<[f64; 3]> {
        (0..=steps)
            .map(|i| {
                let t = FRAC_PI_2 * (i as f64 / steps as f64);
                [radius * t.cos(), radius * t.sin(), 0.0]
            })
            .collect()
    }

    #[test]
    fn wire_length_applies_slack_percent_and_validates_gentle_vs_tight_bends() {
        // Gentle R=50mm quarter-circle arc against minBendRadius=24mm => valid.
        let gentle_pts = arc_points_3d(50.0, 20);
        let gentle = analyze_cable_route(&gentle_pts, 24.0, 10.0);
        let expected_wire = gentle.raw_length * 1.10;
        assert!((gentle.wire_length - expected_wire).abs() < 1.0e-9);
        assert!(
            (gentle.min_bend_radius_detected - 50.0).abs() < 0.2,
            "expected circumradius ~50, got {}",
            gentle.min_bend_radius_detected
        );
        assert!(gentle.valid);
        assert!(gentle.warnings.is_empty());
        assert_eq!(gentle.data_outputs().get("valid"), Some(&DataValue::Bool(true)));

        // Tight R=10mm quarter-circle arc against minBendRadius=24mm => invalid.
        let tight_pts = arc_points_3d(10.0, 20);
        let tight = analyze_cable_route(&tight_pts, 24.0, 5.0);
        assert!(
            (tight.min_bend_radius_detected - 10.0).abs() < 0.2,
            "expected circumradius ~10, got {}",
            tight.min_bend_radius_detected
        );
        assert!(!tight.valid);
        assert!(!tight.warnings.is_empty());
        assert_eq!(tight.data_outputs().get("valid"), Some(&DataValue::Bool(false)));
    }

    #[test]
    fn evaluates_swept_cable_body_named_cable_route_and_warns_on_tight_bend() {
        let tight_pts = arc_points_3d(10.0, 16);
        let path = Arc::new(SketchOutput::from_spline_3d(tight_pts, None));
        let mut ctx = TestCableEval { path: Some(path), warnings: Vec::new() };
        let values = serde_json::json!({
            "diameter": 6.0,
            "minBendRadius": 24.0,
            "slackPercent": 5.0
        });
        let view = NodeView::new("cable-1", "cableroute", &values, false);
        let part = CableRouteNode.evaluate(view, &mut ctx).expect("cableroute evaluate");
        assert_eq!(part.bodies.len(), 1);
        assert_eq!(part.bodies[0].name.as_deref(), Some("Cable Route"));
        assert!(!ctx.warnings.is_empty(), "expected minBendRadius warning");

        let vol: f64 = part
            .realized_bodies()
            .expect("realized")
            .iter()
            .map(|b| nodecraft_layers::kernel_volume(b.brep()).expect("vol"))
            .sum();
        assert!(vol > 100.0, "expected positive swept cable volume, got {vol}");
    }
}
