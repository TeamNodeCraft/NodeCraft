//! Project Curve: project a 2D sketch or 3D curve onto a 3D solid's surface
//! along a chosen principal axis (`+Z`/`-Z`, `+X`/`-X`, or `+Y`/`-Y`).
//!
//! Emits a 3D `SketchOutput` carrying `path_3d` samples so downstream nodes
//! (`sweep`, `pipe`, `curvepattern`, `cableroute`) and the 3D overlay consume
//! the projected curve directly through the shared transform path.

use std::sync::Arc;

use nodecraft_solidcore::SolidBody;

use super::{BuiltinNode, NodeView, OutputKind, PartEval};
use crate::{Part, RequestIndex, SketchInstance, SketchOutput, contract_number, contract_text};

const MIN_SAMPLES: usize = 4;
const MAX_SAMPLES: usize = 256;
const CHAIN_TOL: f64 = 1.0e-5;
const TESS_TOLERANCE: f64 = 0.25;
const BARY_EPS: f64 = 1.0e-7;

/// Registered for the `projectcurve` contract id.
pub(crate) struct ProjectCurveNode;

impl BuiltinNode for ProjectCurveNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["projectcurve"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(curve_part) = ctx.input_part(&["curve"])? else {
            return Err("Project Curve requires a curve or sketch input.".into());
        };
        if curve_part.sketches.is_empty() {
            return Err("Project Curve curve input contains no sketch or 3D curve.".into());
        }
        let Some(shape_part) = ctx.input_part(&["shape"])? else {
            return Err("Project Curve requires a target shape input.".into());
        };
        let bodies = shape_part.realized_bodies()?;
        if bodies.is_empty() {
            return Err("Project Curve target shape contains no solid bodies.".into());
        }

        let dir_raw = contract_text("projectcurve", node.values, "direction");
        let axis = ProjectionAxis::parse(dir_raw.as_ref())?;
        let samples = sample_count(node.values);

        let mut source_polylines = Vec::new();
        for sketch_inst in &curve_part.sketches {
            let realized = sketch_inst.realized();
            source_polylines.extend(extract_polylines(&realized));
        }
        if source_polylines.is_empty() {
            return Err("Project Curve input curve contains no non-construction geometry.".into());
        }

        let mesh = ProjectionMesh::from_bodies(&bodies, axis)?;

        let mut projected_curves: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut total_hits = 0usize;
        for poly in &source_polylines {
            let sampled = resample_polyline(poly, samples);
            let mut hits = Vec::with_capacity(sampled.len());
            for point in sampled {
                if let Some(hit) = mesh.project_point(point, axis) {
                    total_hits += 1;
                    hits.push(hit);
                }
            }
            if hits.len() >= 2 {
                projected_curves.push(hits);
            }
        }

        if total_hits == 0 {
            return Err(format!(
                "Project Curve: zero curve points intersected the target shape along the {} axis.",
                axis.label()
            ));
        }
        if projected_curves.is_empty() {
            return Err(format!(
                "Project Curve: only {total_hits} point(s) intersected the target shape along the {} axis; at least 2 points are required.",
                axis.label()
            ));
        }

        let outputs: Vec<Arc<SketchOutput>> = projected_curves
            .into_iter()
            .map(|pts| Arc::new(SketchOutput::from_spline_3d(pts, None)))
            .collect();

        ctx.publish_sketch(node, outputs[0].clone());

        if outputs.len() == 1 {
            return Ok(Part::from_sketch(outputs.into_iter().next().expect("one output")));
        }

        let sketches = outputs
            .into_iter()
            .map(|output| SketchInstance {
                placement: nodecraft_exact::Placement::from_matrix(
                    nodecraft_exact::Affine3::from_linear_translation(
                        output.rotation,
                        output.offset,
                    ),
                ),
                output,
            })
            .collect();

        Ok(Part { bodies: Vec::new(), sketches, datums: Vec::new() })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        4
    }

    fn output_kind(&self) -> OutputKind {
        OutputKind::Sketch
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["curve", "sketch"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(Vec::new())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProjectionAxis {
    X,
    Y,
    Z,
}

impl ProjectionAxis {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "x" => Ok(Self::X),
            "y" => Ok(Self::Y),
            "z" => Ok(Self::Z),
            other => Err(format!(
                "Project Curve: unsupported projection direction `{other}` (expected `x`, `y`, or `z`)."
            )),
        }
    }

    fn dir(self) -> [f64; 3] {
        match self {
            Self::X => [1.0, 0.0, 0.0],
            Self::Y => [0.0, 1.0, 0.0],
            Self::Z => [0.0, 0.0, 1.0],
        }
    }

    /// Indices of the two axes perpendicular to the projection ray.
    fn perp_axes(self) -> (usize, usize) {
        match self {
            Self::X => (1, 2),
            Self::Y => (0, 2),
            Self::Z => (0, 1),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }
}

fn sample_count(values: &serde_json::Value) -> usize {
    let raw = contract_number("projectcurve", values, "samples");
    if !raw.is_finite() {
        return 32;
    }
    raw.round().clamp(MIN_SAMPLES as f64, MAX_SAMPLES as f64) as usize
}

/// Extract world-space 3D polylines from a realized [`SketchOutput`].
///
/// 3D curves (`spline`, `helix`, or chained `projectcurve` outputs) are read
/// directly from `path_3d_world()`; 2D sketches sample every non-construction
/// curve and chain adjacent polylines that share endpoints.
fn extract_polylines(sketch_out: &SketchOutput) -> Vec<Vec<[f64; 3]>> {
    if let Some(pts) = sketch_out.path_3d_world() {
        return if pts.len() >= 2 { vec![pts] } else { Vec::new() };
    }

    let mut raw_segments: Vec<Vec<[f64; 3]>> = Vec::new();
    for (idx, curve) in sketch_out.sketch.curves.iter().enumerate() {
        if curve.construction || curve.centerline {
            continue;
        }
        let pts2 = sketch_out.sketch.polyline(idx);
        if pts2.len() < 2 {
            continue;
        }
        let pts3: Vec<[f64; 3]> = pts2.into_iter().map(|p| sketch_out.point(p.x, p.y)).collect();
        raw_segments.push(pts3);
    }

    chain_polylines(raw_segments)
}

/// Greedily chain open polylines whose endpoints coincide within [`CHAIN_TOL`].
fn chain_polylines(mut segments: Vec<Vec<[f64; 3]>>) -> Vec<Vec<[f64; 3]>> {
    let mut chains = Vec::new();
    while !segments.is_empty() {
        let mut chain = segments.remove(0);
        // Closed loops (such as full circles) stay standalone.
        if points_close(chain[0], *chain.last().expect("non-empty")) {
            chains.push(chain);
            continue;
        }
        loop {
            let tail = *chain.last().expect("non-empty");
            let head = chain[0];
            let mut merged = false;
            for i in 0..segments.len() {
                let s_head = segments[i][0];
                let s_tail = *segments[i].last().expect("non-empty");
                if points_close(tail, s_head) {
                    let seg = segments.remove(i);
                    chain.extend_from_slice(&seg[1..]);
                    merged = true;
                    break;
                }
                if points_close(tail, s_tail) {
                    let mut seg = segments.remove(i);
                    seg.reverse();
                    chain.extend_from_slice(&seg[1..]);
                    merged = true;
                    break;
                }
                if points_close(head, s_tail) {
                    let mut seg = segments.remove(i);
                    seg.extend_from_slice(&chain[1..]);
                    chain = seg;
                    merged = true;
                    break;
                }
                if points_close(head, s_head) {
                    let mut seg = segments.remove(i);
                    seg.reverse();
                    seg.extend_from_slice(&chain[1..]);
                    chain = seg;
                    merged = true;
                    break;
                }
            }
            if !merged || points_close(chain[0], *chain.last().expect("non-empty")) {
                break;
            }
        }
        chains.push(chain);
    }
    chains
}

/// Resample a 3D polyline uniformly by arc length to `samples` points.
fn resample_polyline(points: &[[f64; 3]], samples: usize) -> Vec<[f64; 3]> {
    if points.len() < 2 || samples < 2 {
        return points.to_vec();
    }

    let mut cumulative = Vec::with_capacity(points.len());
    cumulative.push(0.0);
    let mut total_len = 0.0;
    for pair in points.windows(2) {
        total_len += dist3(pair[0], pair[1]);
        cumulative.push(total_len);
    }

    if total_len <= 1.0e-12 {
        return vec![points[0]; samples];
    }

    let mut result = Vec::with_capacity(samples);
    let mut seg_idx = 0usize;
    for i in 0..samples {
        let target = total_len * (i as f64 / (samples - 1) as f64);
        while seg_idx + 1 < cumulative.len() - 1 && cumulative[seg_idx + 1] < target {
            seg_idx += 1;
        }
        let seg_start = cumulative[seg_idx];
        let seg_end = cumulative[seg_idx + 1];
        let seg_len = seg_end - seg_start;
        let t =
            if seg_len > 1.0e-12 { ((target - seg_start) / seg_len).clamp(0.0, 1.0) } else { 0.0 };
        result.push(lerp3(points[seg_idx], points[seg_idx + 1], t));
    }
    result
}

struct ProjTri {
    verts: [[f64; 3]; 3],
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
}

struct ProjectionMesh {
    tris: Vec<ProjTri>,
}

impl ProjectionMesh {
    fn from_bodies(bodies: &[SolidBody], axis: ProjectionAxis) -> Result<Self, String> {
        let (u_ax, v_ax) = axis.perp_axes();
        let mut tris = Vec::new();
        for body in bodies {
            let display = nodecraft_layers::tessellate_kernel(body.brep(), TESS_TOLERANCE)
                .map_err(|error| format!("Project Curve tessellation failed: {error}"))?;
            let mesh = &display.mesh;
            tris.reserve(mesh.faces.len());
            for &[i0, i1, i2] in &mesh.faces {
                let Some(&p0) = mesh.vertices.get(i0 as usize) else { continue };
                let Some(&p1) = mesh.vertices.get(i1 as usize) else { continue };
                let Some(&p2) = mesh.vertices.get(i2 as usize) else { continue };
                let v0 = [f64::from(p0[0]), f64::from(p0[1]), f64::from(p0[2])];
                let v1 = [f64::from(p1[0]), f64::from(p1[1]), f64::from(p1[2])];
                let v2 = [f64::from(p2[0]), f64::from(p2[1]), f64::from(p2[2])];
                let u_min = v0[u_ax].min(v1[u_ax]).min(v2[u_ax]) - BARY_EPS;
                let u_max = v0[u_ax].max(v1[u_ax]).max(v2[u_ax]) + BARY_EPS;
                let v_min = v0[v_ax].min(v1[v_ax]).min(v2[v_ax]) - BARY_EPS;
                let v_max = v0[v_ax].max(v1[v_ax]).max(v2[v_ax]) + BARY_EPS;
                tris.push(ProjTri { verts: [v0, v1, v2], u_min, u_max, v_min, v_max });
            }
        }
        if tris.is_empty() {
            return Err("Project Curve target shape produced no triangles.".into());
        }
        Ok(Self { tris })
    }

    /// Cast a bidirectional ray from `origin` along `axis`.
    ///
    /// Picks the highest hit along the positive axis (`t >= -1e-9`, largest `t`),
    /// or the nearest hit along the negative axis (`t < -1e-9`, largest `t`) if
    /// only negative hits exist.
    fn project_point(&self, origin: [f64; 3], axis: ProjectionAxis) -> Option<[f64; 3]> {
        let dir = axis.dir();
        let (u_ax, v_ax) = axis.perp_axes();
        let ou = origin[u_ax];
        let ov = origin[v_ax];

        let mut best_pos_t: Option<f64> = None;
        let mut best_neg_t: Option<f64> = None;

        for tri in &self.tris {
            if ou < tri.u_min || ou > tri.u_max || ov < tri.v_min || ov > tri.v_max {
                continue;
            }
            if let Some(t) = ray_triangle_intersect(origin, dir, tri.verts) {
                if t >= -1.0e-9 {
                    best_pos_t = Some(best_pos_t.map_or(t, |cur| cur.max(t)));
                } else {
                    best_neg_t = Some(best_neg_t.map_or(t, |cur| cur.max(t)));
                }
            }
        }

        let t = best_pos_t.or(best_neg_t)?;
        Some([origin[0] + dir[0] * t, origin[1] + dir[1] * t, origin[2] + dir[2] * t])
    }
}

/// Möller–Trumbore line/ray-triangle intersection returning signed parameter `t`
/// along `origin + t * dir`.
fn ray_triangle_intersect(origin: [f64; 3], dir: [f64; 3], tri: [[f64; 3]; 3]) -> Option<f64> {
    let edge1 = sub3(tri[1], tri[0]);
    let edge2 = sub3(tri[2], tri[0]);
    let h = cross3(dir, edge2);
    let a = dot3(edge1, h);
    if a.abs() < 1.0e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = sub3(origin, tri[0]);
    let u = f * dot3(s, h);
    if !(-BARY_EPS..=1.0 + BARY_EPS).contains(&u) {
        return None;
    }
    let q = cross3(s, edge1);
    let v = f * dot3(dir, q);
    if v < -BARY_EPS || u + v > 1.0 + BARY_EPS {
        return None;
    }
    let t = f * dot3(edge2, q);
    t.is_finite().then_some(t)
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub3(a, b);
    dot3(d, d).sqrt()
}

#[inline]
fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

#[inline]
fn points_close(a: [f64; 3], b: [f64; 3]) -> bool {
    dist3(a, b) <= CHAIN_TOL
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestProjectEval {
        curve: Option<Arc<Part>>,
        shape: Option<Arc<Part>>,
        published: Option<Arc<SketchOutput>>,
    }

    impl PartEval for TestProjectEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"curve") {
                Ok(self.curve.clone())
            } else if ports.contains(&"shape") {
                Ok(self.shape.clone())
            } else {
                Ok(None)
            }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in ProjectCurveNode tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            match port {
                "curve" if self.curve.is_some() => InputState::Active,
                "shape" if self.shape.is_some() => InputState::Active,
                _ => InputState::Unconnected,
            }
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

        fn publish_sketch(&mut self, _node: NodeView<'_>, sketch: Arc<SketchOutput>) {
            self.published = Some(sketch);
        }

        fn cached_brep(
            &mut self,
            _node: NodeView<'_>,
        ) -> Result<Arc<nodecraft_solidcore::Brep>, String> {
            Err("unused".into())
        }

        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "projectcurve-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, _warnings: Vec<String>) {}

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn line_sketch(x0: f64, y0: f64, x1: f64, y1: f64) -> Part {
        let mut sketch = crate::sketch::Sketch::new();
        let a = sketch.add_point(crate::sketch::Vec2::new(x0, y0), None).expect("a");
        let b = sketch.add_point(crate::sketch::Vec2::new(x1, y1), None).expect("b");
        sketch.add_line_pts(a, b, None).expect("line");
        Part::from_sketch(Arc::new(SketchOutput::new(sketch)))
    }

    fn circle_sketch(cx: f64, cy: f64, radius: f64) -> Part {
        let mut sketch = crate::sketch::Sketch::new();
        sketch.add_circle(crate::sketch::Vec2::new(cx, cy), radius, None, None).expect("circle");
        Part::from_sketch(Arc::new(SketchOutput::new(sketch)))
    }

    fn primitive_part(values: serde_json::Value) -> Part {
        let node: nodecraft_protocol::Node = serde_json::from_value(serde_json::json!({
            "id": "prim",
            "type": "primitive",
            "values": values
        }))
        .expect("primitive node");
        let brep = crate::nodes::primitive_brep(&node).expect("primitive brep");
        Part::from_brep(brep)
    }

    #[test]
    fn project_line_onto_box_top_along_z() {
        // Box spans [-10..10] x [-10..10] x [0..15].
        let target = Part::from_brep(crate::scx_test_box([-10.0, -10.0, 0.0], [20.0, 20.0, 15.0]));
        let curve = line_sketch(-8.0, -4.0, 8.0, 4.0);
        let mut ctx = TestProjectEval {
            curve: Some(Arc::new(curve)),
            shape: Some(Arc::new(target)),
            published: None,
        };
        let values = serde_json::json!({ "direction": "z", "samples": 24 });
        let view = NodeView::new("proj-box", "projectcurve", &values, false);
        let out = ProjectCurveNode.evaluate(view, &mut ctx).expect("project onto box");

        assert!(ctx.published.is_some(), "projected curve must be published");
        assert_eq!(out.sketches.len(), 1);
        let pts = out.sketches[0].realized().path_3d_world().expect("3d projected points");
        assert_eq!(pts.len(), 24);
        for p in &pts {
            assert!((p[2] - 15.0).abs() < 1.0e-4, "expected projected Z = 15.0, got {p:?}");
        }
        assert!((pts[0][0] - -8.0).abs() < 1.0e-6 && (pts[0][1] - -4.0).abs() < 1.0e-6);
        let last = *pts.last().expect("last point");
        assert!((last[0] - 8.0).abs() < 1.0e-6 && (last[1] - 4.0).abs() < 1.0e-6);
    }

    #[test]
    fn project_circle_onto_sphere_upper_hemisphere_along_z() {
        let radius = 20.0_f64;
        let sphere = primitive_part(serde_json::json!({
            "primitiveType": "sphere",
            "radius": radius
        }));
        let circle_r = 10.0_f64;
        let curve = circle_sketch(0.0, 0.0, circle_r);
        let mut ctx = TestProjectEval {
            curve: Some(Arc::new(curve)),
            shape: Some(Arc::new(sphere)),
            published: None,
        };
        let values = serde_json::json!({ "direction": "z", "samples": 32 });
        let view = NodeView::new("proj-sphere", "projectcurve", &values, false);
        let out = ProjectCurveNode.evaluate(view, &mut ctx).expect("project onto sphere");

        let pts = out.sketches[0].realized().path_3d_world().expect("3d projected points");
        assert_eq!(pts.len(), 32);
        let expected_z = (radius * radius - circle_r * circle_r).sqrt();
        for p in &pts {
            assert!(
                (p[2] - expected_z).abs() < 0.35,
                "expected sphere hemisphere Z ≈ {expected_z:.3}, got {p:?}"
            );
        }
    }

    #[test]
    fn project_circle_onto_cylinder_top_along_z() {
        let cylinder = primitive_part(serde_json::json!({
            "primitiveType": "cylinder",
            "radius": 20.0,
            "height": 30.0
        }));
        let (_, hi) = cylinder.bodies[0].body.brep().bounds().expect("cylinder bounds");
        let curve = circle_sketch(0.0, 0.0, 8.0);
        let mut ctx = TestProjectEval {
            curve: Some(Arc::new(curve)),
            shape: Some(Arc::new(cylinder)),
            published: None,
        };
        let values = serde_json::json!({ "direction": "z", "samples": 24 });
        let view = NodeView::new("proj-cyl", "projectcurve", &values, false);
        let out = ProjectCurveNode.evaluate(view, &mut ctx).expect("project onto cylinder");

        let pts = out.sketches[0].realized().path_3d_world().expect("3d projected points");
        assert_eq!(pts.len(), 24);
        for p in &pts {
            assert!((p[2] - hi[2]).abs() < 1.0e-3, "expected projected Z = {}, got {p:?}", hi[2]);
        }
    }

    #[test]
    fn project_curve_missing_target_returns_helpful_error() {
        let target = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let curve = line_sketch(100.0, 100.0, 120.0, 100.0);
        let mut ctx = TestProjectEval {
            curve: Some(Arc::new(curve)),
            shape: Some(Arc::new(target)),
            published: None,
        };
        let values = serde_json::json!({ "direction": "z", "samples": 16 });
        let view = NodeView::new("proj-miss", "projectcurve", &values, false);
        let err = ProjectCurveNode.evaluate(view, &mut ctx).expect_err("expected miss error");
        assert!(err.contains("zero curve points intersected"), "unexpected error: {err}");
    }
}
