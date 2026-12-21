//! Clearance Check: detect solid overlaps and verify minimum clearance between
//! two Parts or pairwise across bodies inside a single multi-body Part.

use nodecraft_solidcore::SolidBody;

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_number};

/// Summary of a clearance check across body pairs.
#[derive(Clone, Debug)]
pub(crate) struct ClearanceReport {
    pub collisions: usize,
    pub min_distance_mm: f64,
    pub passed: bool,
    pub pairs: Vec<(usize, usize, f64)>,
}

/// Fast Euclidean separation distance between two axis-aligned bounding boxes.
/// Returns `0.0` when the boxes touch or overlap on all three axes.
fn aabb_separation(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3])) -> f64 {
    let mut sq = 0.0;
    for axis in 0..3 {
        let gap = if a.1[axis] < b.0[axis] {
            b.0[axis] - a.1[axis]
        } else if b.1[axis] < a.0[axis] {
            a.0[axis] - b.1[axis]
        } else {
            0.0
        };
        sq += gap * gap;
    }
    sq.sqrt()
}

/// Exact solid intersection test via `scx_boolean`. Returns `true` when the
/// intersection produces a positive-volume solid (real penetration, not merely
/// face-to-face contact).
fn exact_bodies_intersect(a: &SolidBody, b: &SolidBody) -> bool {
    let result = nodecraft_solidcore::with_cx(|cx| {
        scx_boolean::boolean(
            a.brep().inner(),
            b.brep().inner(),
            scx_boolean::BooleanOp::Intersect,
            cx,
        )
    });
    match result {
        Ok(done) if done.body.faces().len() > 0 => {
            let brep = nodecraft_solidcore::Brep::new(done.body);
            nodecraft_layers::kernel_volume(&brep).is_ok_and(|vol| vol > 1.0e-6)
        }
        _ => false,
    }
}

struct CachedTriMesh {
    tris: Vec<([[f64; 3]; 3], ([f64; 3], [f64; 3]))>,
}

impl CachedTriMesh {
    fn from_body(body: &SolidBody) -> Option<Self> {
        let display = nodecraft_layers::tessellate_kernel(body.brep(), 0.25).ok()?;
        let mesh = &display.mesh;
        let mut tris = Vec::with_capacity(mesh.faces.len());
        for &[i0, i1, i2] in &mesh.faces {
            let Some(&p0) = mesh.vertices.get(i0 as usize) else { continue };
            let Some(&p1) = mesh.vertices.get(i1 as usize) else { continue };
            let Some(&p2) = mesh.vertices.get(i2 as usize) else { continue };
            let v0 = [f64::from(p0[0]), f64::from(p0[1]), f64::from(p0[2])];
            let v1 = [f64::from(p1[0]), f64::from(p1[1]), f64::from(p1[2])];
            let v2 = [f64::from(p2[0]), f64::from(p2[1]), f64::from(p2[2])];
            let lo = [
                v0[0].min(v1[0]).min(v2[0]),
                v0[1].min(v1[1]).min(v2[1]),
                v0[2].min(v1[2]).min(v2[2]),
            ];
            let hi = [
                v0[0].max(v1[0]).max(v2[0]),
                v0[1].max(v1[1]).max(v2[1]),
                v0[2].max(v1[2]).max(v2[2]),
            ];
            tris.push(([v0, v1, v2], (lo, hi)));
        }
        (!tris.is_empty()).then_some(Self { tris })
    }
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
fn dist_sq3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub3(a, b);
    dot3(d, d)
}

/// Squared distance from point `p` to triangle `(a, b, c)` (Ericson, Real-Time
/// Collision Detection §5.1.5).
fn point_triangle_dist_sq(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return dist_sq3(p, a);
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return dist_sq3(p, b);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
        return dist_sq3(p, q);
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return dist_sq3(p, c);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
        return dist_sq3(p, q);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = sub3(c, b);
        let q = [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]];
        return dist_sq3(p, q);
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let q =
        [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w];
    dist_sq3(p, q)
}

/// Squared distance between segments `(p1, q1)` and `(p2, q2)` (Ericson §5.1.9).
fn segment_segment_dist_sq(p1: [f64; 3], q1: [f64; 3], p2: [f64; 3], q2: [f64; 3]) -> f64 {
    let d1 = sub3(q1, p1);
    let d2 = sub3(q2, p2);
    let r = sub3(p1, p2);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);

    let (s, t) = if a <= 1.0e-18 && e <= 1.0e-18 {
        (0.0, 0.0)
    } else if a <= 1.0e-18 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot3(d1, r);
        if e <= 1.0e-18 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom != 0.0 { ((b * f - c * e) / denom).clamp(0.0, 1.0) } else { 0.0 };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };

    let c1 = [p1[0] + d1[0] * s, p1[1] + d1[1] * s, p1[2] + d1[2] * s];
    let c2 = [p2[0] + d2[0] * t, p2[1] + d2[1] * t, p2[2] + d2[2] * t];
    dist_sq3(c1, c2)
}

/// Minimum squared distance between two disjoint triangles.
fn triangle_triangle_dist_sq(ta: [[f64; 3]; 3], tb: [[f64; 3]; 3]) -> f64 {
    let mut best = f64::INFINITY;
    for &v in &ta {
        best = best.min(point_triangle_dist_sq(v, tb[0], tb[1], tb[2]));
    }
    for &v in &tb {
        best = best.min(point_triangle_dist_sq(v, ta[0], ta[1], ta[2]));
    }
    let edges_a = [(ta[0], ta[1]), (ta[1], ta[2]), (ta[2], ta[0])];
    let edges_b = [(tb[0], tb[1]), (tb[1], tb[2]), (tb[2], tb[0])];
    for &(a0, a1) in &edges_a {
        for &(b0, b1) in &edges_b {
            best = best.min(segment_segment_dist_sq(a0, a1, b0, b1));
        }
    }
    best
}

fn mesh_min_distance(a: &CachedTriMesh, b: &CachedTriMesh) -> f64 {
    let mut best_sq = f64::INFINITY;
    let mut best = f64::INFINITY;
    for &(ta, box_a) in &a.tris {
        for &(tb, box_b) in &b.tris {
            if aabb_separation(box_a, box_b) >= best {
                continue;
            }
            let d_sq = triangle_triangle_dist_sq(ta, tb);
            if d_sq < best_sq {
                best_sq = d_sq;
                best = d_sq.sqrt();
                if best <= 1.0e-9 {
                    return 0.0;
                }
            }
        }
    }
    best
}

fn eval_pair(
    body_a: &SolidBody,
    bounds_a: Option<([f64; 3], [f64; 3])>,
    mesh_a: &mut Option<Option<CachedTriMesh>>,
    body_b: &SolidBody,
    bounds_b: Option<([f64; 3], [f64; 3])>,
    mesh_b: &mut Option<Option<CachedTriMesh>>,
    min_clearance: f64,
) -> (bool, f64) {
    let aabb_dist = match (bounds_a, bounds_b) {
        (Some(ba), Some(bb)) => aabb_separation(ba, bb),
        _ => 0.0,
    };
    if aabb_dist > min_clearance + 1.0e-9 {
        return (false, aabb_dist);
    }
    if aabb_dist <= 1.0e-6 && exact_bodies_intersect(body_a, body_b) {
        return (true, 0.0);
    }
    let ma = mesh_a.get_or_insert_with(|| CachedTriMesh::from_body(body_a));
    let mb = mesh_b.get_or_insert_with(|| CachedTriMesh::from_body(body_b));
    let dist = match (ma.as_ref(), mb.as_ref()) {
        (Some(ma), Some(mb)) => mesh_min_distance(ma, mb).max(aabb_dist),
        _ => aabb_dist,
    };
    (false, dist)
}

/// Check clearance between every body in `a` and every body in `b` (when `b` is
/// `Some`), or pairwise across distinct `(i, j)` with `i < j` inside `a` (when
/// `b` is `None`).
pub(crate) fn check_clearance(a: &Part, b: Option<&Part>, min_clearance: f64) -> ClearanceReport {
    let bodies_a = a.realized_bodies().unwrap_or_default();
    let bounds_a: Vec<Option<([f64; 3], [f64; 3])>> =
        bodies_a.iter().map(|body| body.brep().bounds()).collect();
    let mut meshes_a: Vec<Option<Option<CachedTriMesh>>> =
        (0..bodies_a.len()).map(|_| None).collect();

    let mut collisions = 0usize;
    let mut min_distance_mm = f64::INFINITY;
    let mut pairs = Vec::new();

    if let Some(b_part) = b {
        let bodies_b = b_part.realized_bodies().unwrap_or_default();
        let bounds_b: Vec<Option<([f64; 3], [f64; 3])>> =
            bodies_b.iter().map(|body| body.brep().bounds()).collect();
        let mut meshes_b: Vec<Option<Option<CachedTriMesh>>> =
            (0..bodies_b.len()).map(|_| None).collect();

        for i in 0..bodies_a.len() {
            for j in 0..bodies_b.len() {
                let (hit, dist) = eval_pair(
                    &bodies_a[i],
                    bounds_a[i],
                    &mut meshes_a[i],
                    &bodies_b[j],
                    bounds_b[j],
                    &mut meshes_b[j],
                    min_clearance,
                );
                if hit {
                    collisions += 1;
                }
                min_distance_mm = min_distance_mm.min(dist);
                pairs.push((i, j, dist));
            }
        }
    } else {
        for i in 0..bodies_a.len() {
            for j in (i + 1)..bodies_a.len() {
                let (left, right) = meshes_a.split_at_mut(j);
                let (hit, dist) = eval_pair(
                    &bodies_a[i],
                    bounds_a[i],
                    &mut left[i],
                    &bodies_a[j],
                    bounds_a[j],
                    &mut right[0],
                    min_clearance,
                );
                if hit {
                    collisions += 1;
                }
                min_distance_mm = min_distance_mm.min(dist);
                pairs.push((i, j, dist));
            }
        }
    }

    if pairs.is_empty() {
        return ClearanceReport { collisions: 0, min_distance_mm: 0.0, passed: true, pairs };
    }

    let passed = collisions == 0 && min_distance_mm + 1.0e-6 >= min_clearance;
    ClearanceReport { collisions, min_distance_mm, passed, pairs }
}

/// Registered for the `clearance` contract id.
pub(crate) struct ClearanceNode;

impl BuiltinNode for ClearanceNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["clearance"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(a) = ctx.input_part(&["a", "shape"])? else {
            return Err("Clearance Check has no A input".into());
        };
        let b = ctx.input_part(&["b"])?;
        let min_clearance = contract_number("clearance", node.values, "minClearance").max(0.0);

        let report = check_clearance(a.as_ref(), b.as_deref(), min_clearance);
        if !report.passed {
            let message = if report.collisions > 0 {
                format!(
                    "Clearance check failed: {} collision(s), min distance {:.3} mm (required {:.3} mm)",
                    report.collisions, report.min_distance_mm, min_clearance
                )
            } else {
                format!(
                    "Clearance check failed: 0 collisions, min distance {:.3} mm below required {:.3} mm",
                    report.min_distance_mm, min_clearance
                )
            };
            ctx.warn(vec![message]);
        }

        let mut bodies = a.bodies.clone();
        let mut sketches = a.sketches.clone();
        let mut datums = a.datums.clone();
        if let Some(b_part) = b {
            bodies.extend(b_part.bodies.clone());
            sketches.extend(b_part.sketches.clone());
            datums.extend(b_part.datums.clone());
        }
        Ok(Part { bodies, sketches, datums })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        4
    }

    fn node_report(
        &self,
        node: NodeView<'_>,
        part: &Part,
    ) -> Option<std::collections::BTreeMap<String, serde_json::Value>> {
        let min_clearance = contract_number("clearance", node.values, "minClearance").max(0.0);
        let r = check_clearance(part, None, min_clearance);
        let mut out = std::collections::BTreeMap::new();
        out.insert("passed".into(), serde_json::json!(r.passed));
        out.insert("collisions".into(), serde_json::json!(r.collisions));
        out.insert(
            "min_distance_mm".into(),
            serde_json::json!((r.min_distance_mm * 1000.0).round() / 1000.0),
        );
        out.insert("required_mm".into(), serde_json::json!(min_clearance));
        Some(out)
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index
            .first_incoming(node.id, "a")
            .or_else(|| index.first_incoming(node.id, "shape"))
            .map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        let mut layout = Vec::new();
        if let Some(a) = super::input_layout(inputs, "a") {
            layout.extend(a.iter().cloned());
        }
        if let Some(b) = super::input_layout(inputs, "b") {
            layout.extend(b.iter().cloned());
        }
        (!layout.is_empty()).then_some(layout)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestClearanceEval {
        a: Option<Arc<Part>>,
        b: Option<Arc<Part>>,
        warnings: Vec<String>,
    }

    impl PartEval for TestClearanceEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"a") {
                Ok(self.a.clone())
            } else if ports.contains(&"b") {
                Ok(self.b.clone())
            } else {
                Ok(None)
            }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in ClearanceNode tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            match port {
                "a" if self.a.is_some() => InputState::Active,
                "b" if self.b.is_some() => InputState::Active,
                _ => InputState::Unconnected,
            }
        }

        fn union_run(&mut self, _node: NodeView<'_>) -> Option<UnionRun> {
            None
        }

        fn input_parts(&mut self, _port: &str) -> Vec<Result<Arc<Part>, String>> {
            Vec::new()
        }

        fn input_sketch(
            &mut self,
            _port: &str,
        ) -> Result<Option<Arc<crate::SketchOutput>>, String> {
            Ok(None)
        }

        fn input_sections(&mut self, _port: &str) -> Vec<InputSection> {
            Vec::new()
        }

        fn input_profile(&mut self, _ports: &[&str]) -> Result<ProfileInput, String> {
            Err("unused".into())
        }

        fn publish_sketch(&mut self, _node: NodeView<'_>, _sketch: Arc<crate::SketchOutput>) {}

        fn cached_brep(
            &mut self,
            _node: NodeView<'_>,
        ) -> Result<Arc<nodecraft_solidcore::Brep>, String> {
            Err("unused".into())
        }

        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "clearance-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, warnings: Vec<String>) {
            self.warnings.extend(warnings);
        }

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    #[test]
    fn separated_boxes_pass_with_accurate_min_distance() {
        let a = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let b = Part::from_brep(crate::scx_test_box([15.0, 0.0, 0.0], [10.0, 10.0, 10.0]));

        let report = check_clearance(&a, Some(&b), 0.2);
        assert!(report.passed, "expected separated boxes to pass: {report:?}");
        assert_eq!(report.collisions, 0);
        assert_eq!(report.pairs.len(), 1);
        assert!(
            (report.min_distance_mm - 5.0).abs() < 1.0e-3,
            "expected ~5.0 mm gap, got {}",
            report.min_distance_mm
        );
    }

    #[test]
    fn overlapping_boxes_report_collision_and_fail() {
        let a = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let b = Part::from_brep(crate::scx_test_box([5.0, 0.0, 0.0], [10.0, 10.0, 10.0]));

        let report = check_clearance(&a, Some(&b), 0.2);
        assert!(!report.passed, "expected overlapping boxes to fail: {report:?}");
        assert_eq!(report.collisions, 1);
        assert_eq!(report.min_distance_mm, 0.0);
        assert_eq!(report.pairs.len(), 1);
    }

    #[test]
    fn single_multibody_part_pairwise_check_detects_overlap_and_clean_pairs() {
        let bodies = vec![
            SolidBody::new(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])),
            SolidBody::new(crate::scx_test_box([6.0, 0.0, 0.0], [10.0, 10.0, 10.0])),
            SolidBody::new(crate::scx_test_box([30.0, 0.0, 0.0], [10.0, 10.0, 10.0])),
        ];
        let part = Part::from_bodies(bodies);

        let report = check_clearance(&part, None, 0.2);
        assert_eq!(report.pairs.len(), 3, "3 bodies have 3 distinct pairs");
        assert_eq!(report.collisions, 1, "only bodies 0 and 1 overlap");
        assert!(!report.passed);
        assert_eq!(report.min_distance_mm, 0.0);

        let clean_part = Part::from_bodies(vec![
            SolidBody::new(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])),
            SolidBody::new(crate::scx_test_box([14.0, 0.0, 0.0], [10.0, 10.0, 10.0])),
        ]);
        let clean = check_clearance(&clean_part, None, 0.2);
        assert!(clean.passed);
        assert_eq!(clean.collisions, 0);
        assert!((clean.min_distance_mm - 4.0).abs() < 1.0e-3);
    }

    #[test]
    fn clearance_node_warns_on_collision_and_combines_parts() {
        let a = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let b = Part::from_brep(crate::scx_test_box([5.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let mut ctx =
            TestClearanceEval { a: Some(Arc::new(a)), b: Some(Arc::new(b)), warnings: Vec::new() };
        let values = serde_json::json!({ "minClearance": 0.5 });
        let view = NodeView::new("clr-1", "clearance", &values, false);
        let combined = ClearanceNode.evaluate(view, &mut ctx).expect("clearance evaluate");

        assert_eq!(combined.bodies.len(), 2);
        assert_eq!(ctx.warnings.len(), 1);
        assert!(ctx.warnings[0].contains("1 collision"), "{:?}", ctx.warnings);
        assert!(ctx.warnings[0].contains("0.000 mm"), "{:?}", ctx.warnings);
    }
}
