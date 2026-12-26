//! CNC DFM Check: inspect realized B-rep bodies against 3-axis CNC
//! manufacturability rules (sharp concave internal edges below minimum tool
//! radius, thin bounding wall dimensions, and deep narrow pocket/bore aspect
//! ratios), emitting warnings while passing the input `Part` through unchanged.

use nodecraft_solidcore::Brep;
use nodecraft_solidcore::scx_brep::{Edge, EdgeId, EdgeShape, Face, FaceId, FaceSide};
use nodecraft_solidcore::scx_curve::Curve;
use nodecraft_solidcore::scx_num::frame::Sense;
use nodecraft_solidcore::scx_surface::Surface;

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_number};

/// Dihedral convexity dot-product deadband to skip smooth/tangent edges.
const CONVEXITY_EPS: f64 = 1.0e-3;

/// Interior dihedral angle threshold (degrees) below which a concave edge is
/// treated as a sharp internal corner rather than a smooth tangent join.
const SHARP_INTERNAL_DIHEDRAL_DEG: f64 = 175.0;

/// Summary of 3-axis CNC manufacturability checks across a [`Part`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DfmReport {
    pub passed: bool,
    pub issues: Vec<String>,
    pub sharp_internal_edges: usize,
    pub thin_bbox_warning: bool,
}

/// Inspect each realized body of `part` for:
/// 1. Sharp concave internal edges (interior dihedral < 175° with radius <
///    `min_tool_radius`, including straight concave edges and small fillets).
/// 2. Minimum bounding-box dimension below `min_wall`.
/// 3. Deep narrow internal bores or concave pockets whose depth:width aspect
///    ratio exceeds `max_depth_ratio`.
pub(crate) fn analyze_cnc_dfm(
    part: &Part,
    min_tool_radius: f64,
    min_wall: f64,
    max_depth_ratio: f64,
) -> DfmReport {
    let min_tool_radius = min_tool_radius.max(0.0);
    let min_wall = min_wall.max(0.0);
    let max_depth_ratio = max_depth_ratio.max(0.0);

    let bodies = part.realized_bodies().unwrap_or_default();
    let mut issues = Vec::new();
    let mut sharp_internal_edges = 0usize;
    let mut thin_bbox_warning = false;

    for (body_idx, body) in bodies.iter().enumerate() {
        let brep = body.brep();
        let body_num = body_idx + 1;

        // (a) Sharp concave internal edges + concave edge envelope for pocket ratio.
        let mut body_sharp = 0usize;
        let mut concave_min = [f64::INFINITY; 3];
        let mut concave_max = [f64::NEG_INFINITY; 3];
        let mut has_concave_pts = false;

        for edge in brep.edges() {
            let Some((concavity_sign, dihedral_deg, is_vertical_corner)) =
                edge_concavity_and_dihedral(brep, &edge)
            else {
                continue;
            };
            if concavity_sign <= CONVEXITY_EPS {
                continue;
            }
            record_edge_bounds(&edge, &mut concave_min, &mut concave_max, &mut has_concave_pts);

            // On a 3-axis mill with a flat end-mill, horizontal floor-to-wall
            // pocket edges are naturally cut at 90°. Only steep / Z-aligned
            // internal concave corners require a tool corner radius >= minToolRadius.
            if is_vertical_corner && dihedral_deg < SHARP_INTERNAL_DIHEDRAL_DEG {
                let edge_radius = match edge.shape() {
                    EdgeShape::Curve { curve: Curve::Circle(circle), .. } => circle.radius().mm(),
                    _ => 0.0,
                };
                if edge_radius < min_tool_radius - 1.0e-6 {
                    body_sharp += 1;
                }
            }
        }

        if body_sharp > 0 {
            sharp_internal_edges += body_sharp;
            issues.push(format!(
                "Body #{body_num}: {body_sharp} sharp concave internal edge(s) below minToolRadius ({min_tool_radius:.2} mm)"
            ));
        }

        // (b) Thin minimum bounding-box dimension < min_wall.
        if let Some((lo, hi)) = brep.bounds() {
            let dx = (hi[0] - lo[0]).max(0.0);
            let dy = (hi[1] - lo[1]).max(0.0);
            let dz = (hi[2] - lo[2]).max(0.0);
            let min_dim = dx.min(dy).min(dz);
            if min_dim < min_wall - 1.0e-6 {
                thin_bbox_warning = true;
                issues.push(format!(
                    "Body #{body_num}: minimum thickness {min_dim:.2} mm is below minWall ({min_wall:.2} mm)"
                ));
            }
        }

        // (c) Deep narrow pocket / internal bore aspect ratios > max_depth_ratio.
        if max_depth_ratio > 0.0 {
            let mut reported_bore = false;
            for face in brep.faces() {
                let Surface::Cylinder(cyl) = face.surface() else {
                    continue;
                };
                // Negative outward sense means the surface normal points toward
                // the cylinder axis (an internal bore / circular pocket).
                if face_outward_sense(face) >= 0.0 {
                    continue;
                }
                let diameter = 2.0 * cyl.radius().mm();
                if diameter <= 1.0e-6 {
                    continue;
                }
                let f = cyl.frame();
                let o = f.origin();
                let origin = [o.x, o.y, o.z];
                let z = f.z().as_vec();
                let axis = [z.x, z.y, z.z];
                if let Some(depth) = face_axial_span(face, origin, axis) {
                    let ratio = depth / diameter;
                    if ratio > max_depth_ratio + 1.0e-6 {
                        reported_bore = true;
                        issues.push(format!(
                            "Body #{body_num}: deep internal bore depth:width ratio {ratio:.2} exceeds maxDepthRatio ({max_depth_ratio:.2})"
                        ));
                    }
                }
            }

            if !reported_bore && has_concave_pts {
                let cx = (concave_max[0] - concave_min[0]).max(0.0);
                let cy = (concave_max[1] - concave_min[1]).max(0.0);
                let cz = (concave_max[2] - concave_min[2]).max(0.0);
                let min_xy = cx.min(cy);
                if min_xy > 1.0e-6 && cz > 1.0e-6 {
                    let ratio = cz / min_xy;
                    if ratio > max_depth_ratio + 1.0e-6 {
                        issues.push(format!(
                            "Body #{body_num}: deep narrow pocket depth:width ratio {ratio:.2} exceeds maxDepthRatio ({max_depth_ratio:.2})"
                        ));
                    }
                }
            }
        }
    }

    let passed = issues.is_empty();
    DfmReport { passed, issues, sharp_internal_edges, thin_bbox_warning }
}

/// Returns `(concavity_sign, interior_dihedral_deg)` at the edge midpoint:
/// - `concavity_sign > 0` => concave (internal corner)
/// - `concavity_sign < 0` => convex (external corner)
/// - `interior_dihedral_deg` is `180°` for a smooth tangent join and `90°` for
///   a right-angle corner.
fn edge_concavity_and_dihedral(brep: &Brep, edge: &Edge<'_>) -> Option<(f64, f64, bool)> {
    let mut distinct_faces: Vec<FaceId> = Vec::with_capacity(2);
    for fin in edge.fins() {
        if !distinct_faces.contains(&fin.face) {
            distinct_faces.push(fin.face);
        }
    }
    if distinct_faces.len() != 2 {
        return None;
    }

    let face_a = brep.face(distinct_faces[0])?;
    let face_b = brep.face(distinct_faces[1])?;

    let EdgeShape::Curve { curve, interval } = edge.shape() else {
        return None;
    };
    let t0 = interval.min();
    let t1 = interval.max();
    let t_mid = 0.5 * (t0 + t1);
    let dt = (t1 - t0) * 1.0e-4;
    if !(dt > 0.0) {
        return None;
    }
    let pm = curve.point(t_mid);
    let mid = [pm.x, pm.y, pm.z];
    let pa = curve.point((t_mid - dt).max(t0));
    let pb = curve.point((t_mid + dt).min(t1));
    let forward_tangent = normalize3([pb.x - pa.x, pb.y - pa.y, pb.z - pa.z])?;

    let sense_in_a = edge_sense_in_face(face_a, edge.id())?;
    let loop_tangent = match sense_in_a {
        Sense::Forward => forward_tangent,
        Sense::Reversed => [-forward_tangent[0], -forward_tangent[1], -forward_tangent[2]],
    };

    let (_, outward_a, _) =
        super::plane::surface_point_and_normal(face_a, Some(mid), 0.0, 0.0).ok()?;
    let (_, outward_b, _) =
        super::plane::surface_point_and_normal(face_b, Some(mid), 0.0, 0.0).ok()?;

    let sense_a = face_outward_sense(face_a);
    let raw_n_a = [outward_a[0] * sense_a, outward_a[1] * sense_a, outward_a[2] * sense_a];
    let into_a = normalize3(cross3(raw_n_a, loop_tangent))?;

    let concavity_sign = dot3(into_a, outward_b);
    let cos_angle = dot3(outward_a, outward_b).clamp(-1.0, 1.0);
    let dihedral_deg = 180.0 - cos_angle.acos().to_degrees();
    let is_vertical_corner = forward_tangent[2].abs() > 0.25;
    Some((concavity_sign, dihedral_deg, is_vertical_corner))
}

fn record_edge_bounds(edge: &Edge<'_>, min: &mut [f64; 3], max: &mut [f64; 3], has_pts: &mut bool) {
    match edge.shape() {
        EdgeShape::Curve { curve, interval } => {
            let t0 = interval.min();
            let t1 = interval.max();
            for i in 0..=4 {
                let t = t0 + (t1 - t0) * (i as f64 / 4.0);
                let p = curve.point(t);
                let pt = [p.x, p.y, p.z];
                *has_pts = true;
                for axis in 0..3 {
                    min[axis] = min[axis].min(pt[axis]);
                    max[axis] = max[axis].max(pt[axis]);
                }
            }
        }
        _ => {
            let p = edge.start().point();
            let pt = [p.x, p.y, p.z];
            *has_pts = true;
            for axis in 0..3 {
                min[axis] = min[axis].min(pt[axis]);
                max[axis] = max[axis].max(pt[axis]);
            }
        }
    }
}

fn face_axial_span(face: Face<'_>, origin: [f64; 3], axis: [f64; 3]) -> Option<f64> {
    let mut min_h = f64::INFINITY;
    let mut max_h = f64::NEG_INFINITY;
    let mut found = false;
    for face_loop in face.loops() {
        for edge_use in face_loop.uses() {
            let edge = edge_use.edge();
            match edge.shape() {
                EdgeShape::Curve { curve, interval } => {
                    let t0 = interval.min();
                    let t1 = interval.max();
                    for i in 0..=4 {
                        let t = t0 + (t1 - t0) * (i as f64 / 4.0);
                        let p = curve.point(t);
                        let h = dot3([p.x - origin[0], p.y - origin[1], p.z - origin[2]], axis);
                        min_h = min_h.min(h);
                        max_h = max_h.max(h);
                        found = true;
                    }
                }
                _ => {
                    let p = edge.start().point();
                    let h = dot3([p.x - origin[0], p.y - origin[1], p.z - origin[2]], axis);
                    min_h = min_h.min(h);
                    max_h = max_h.max(h);
                    found = true;
                }
            }
        }
    }
    found.then_some((max_h - min_h).max(0.0))
}

fn edge_sense_in_face(face: Face<'_>, target: EdgeId) -> Option<Sense> {
    for face_loop in face.loops() {
        for edge_use in face_loop.uses() {
            if edge_use.edge().id() == target {
                return Some(edge_use.sense());
            }
        }
    }
    None
}

fn face_outward_sense(face: Face<'_>) -> f64 {
    let front_solid = face.shell(FaceSide::Front).region().is_solid();
    let back_solid = face.shell(FaceSide::Back).region().is_solid();
    if front_solid && !back_solid { -1.0 } else { 1.0 }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize3(a: [f64; 3]) -> Option<[f64; 3]> {
    let l = dot3(a, a).sqrt();
    if l > 1.0e-12 && l.is_finite() { Some([a[0] / l, a[1] / l, a[2] / l]) } else { None }
}

/// Registered for the `dfmcnc` contract id.
pub(crate) struct DfmCncNode;

impl BuiltinNode for DfmCncNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["dfmcnc"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape", "a"])? else {
            return Err("CNC DFM Check has no shape input".into());
        };
        let min_tool_radius = contract_number("dfmcnc", node.values, "minToolRadius");
        let min_wall = contract_number("dfmcnc", node.values, "minWall");
        let max_depth_ratio = contract_number("dfmcnc", node.values, "maxDepthRatio");

        let report = analyze_cnc_dfm(source.as_ref(), min_tool_radius, min_wall, max_depth_ratio);
        if !report.issues.is_empty() {
            ctx.warn(report.issues);
        }

        Ok((*source).clone())
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        2
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "a"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }

    fn data_outputs(
        &self,
        node: NodeView<'_>,
        part: &Part,
        _ctx: &mut dyn PartEval,
    ) -> Result<super::DataOutputs, String> {
        use crate::data_eval::DataValue::{Bool, List, Text};
        let min_tool_radius = contract_number("dfmcnc", node.values, "minToolRadius");
        let min_wall = contract_number("dfmcnc", node.values, "minWall");
        let max_depth_ratio = contract_number("dfmcnc", node.values, "maxDepthRatio");
        let report = analyze_cnc_dfm(part, min_tool_radius, min_wall, max_depth_ratio);
        Ok(super::DataOutputs::from([
            ("passed".into(), Bool(report.passed)),
            ("issues".into(), List(report.issues.into_iter().map(Text).collect())),
        ]))
    }

    fn node_report(
        &self,
        node: NodeView<'_>,
        part: &Part,
    ) -> Option<std::collections::BTreeMap<String, serde_json::Value>> {
        let min_tool_radius = contract_number("dfmcnc", node.values, "minToolRadius");
        let min_wall = contract_number("dfmcnc", node.values, "minWall");
        let max_depth_ratio = contract_number("dfmcnc", node.values, "maxDepthRatio");
        let r = analyze_cnc_dfm(part, min_tool_radius, min_wall, max_depth_ratio);
        let mut out = std::collections::BTreeMap::new();
        out.insert("passed".into(), serde_json::json!(r.passed));
        out.insert("issue_count".into(), serde_json::json!(r.issues.len()));
        if !r.issues.is_empty() {
            out.insert("issues".into(), serde_json::json!(r.issues.join("\n")));
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use nodecraft_solidcore::scx_make;
    use nodecraft_solidcore::scx_num::frame::Frame;
    use nodecraft_solidcore::scx_num::units::Length;
    use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestDfmEval {
        shape: Option<Arc<Part>>,
        warnings: Vec<String>,
    }

    impl PartEval for TestDfmEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"shape") || ports.contains(&"a") {
                Ok(self.shape.clone())
            } else {
                Ok(None)
            }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in DfmCncNode tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            if matches!(port, "shape" | "a") && self.shape.is_some() {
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
            crate::node_task::execute_exact(task, "dfm-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, warnings: Vec<String>) {
            self.warnings.extend(warnings);
        }

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn test_cylinder(radius: f64, height: f64) -> Brep {
        let frame = Frame::new(Point3::new(0.0, 0.0, 0.0), Vec3::Z, Vec3::X).expect("cyl frame");
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::cylinder(&frame, Length::from_mm(radius), Length::from_mm(height), cx)
        })
        .expect("cylinder");
        Brep::new(made.body)
    }

    #[test]
    fn clean_cylinder_passes_cnc_dfm_check() {
        let part = Part::from_brep(test_cylinder(10.0, 20.0));
        let report = analyze_cnc_dfm(&part, 1.5, 1.2, 4.0);
        assert!(report.passed, "expected clean cylinder to pass: {report:?}");
        assert!(report.issues.is_empty());
        assert_eq!(report.sharp_internal_edges, 0);
        assert!(!report.thin_bbox_warning);
    }

    #[test]
    fn thin_plate_triggers_min_wall_warning_and_passes_shape_through() {
        let plate = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [40.0, 40.0, 0.5]));
        let report = analyze_cnc_dfm(&plate, 1.5, 1.2, 4.0);
        assert!(!report.passed, "expected 0.5 mm plate to fail minWall=1.2");
        assert!(report.thin_bbox_warning);
        assert!(
            report.issues.iter().any(|msg| msg.contains("minWall")),
            "expected minWall issue, got {:?}",
            report.issues
        );

        let mut ctx = TestDfmEval { shape: Some(Arc::new(plate)), warnings: Vec::new() };
        let values =
            serde_json::json!({ "minToolRadius": 1.5, "minWall": 1.2, "maxDepthRatio": 4.0 });
        let view = NodeView::new("dfm-1", "dfmcnc", &values, false);
        let out = DfmCncNode.evaluate(view, &mut ctx).expect("dfmcnc evaluate");
        assert_eq!(out.bodies.len(), 1);
        assert!(!ctx.warnings.is_empty(), "expected warnings emitted via ctx.warn");
        assert!(ctx.warnings.iter().any(|w| w.contains("minWall")), "{:?}", ctx.warnings);
    }

    #[test]
    fn sharp_pocket_reports_concave_internal_edges() {
        let block = crate::scx_test_box([0.0, 0.0, 0.0], [30.0, 30.0, 20.0]);
        let pocket = crate::scx_test_box([5.0, 5.0, 10.0], [20.0, 20.0, 15.0]);
        let cut = nodecraft_solidcore::with_cx(|cx| {
            scx_boolean::boolean(
                block.inner(),
                pocket.inner(),
                scx_boolean::BooleanOp::Subtract,
                cx,
            )
        })
        .expect("pocket cut");
        let part = Part::from_brep(Brep::new(cut.body));

        let report = analyze_cnc_dfm(&part, 1.5, 1.2, 4.0);
        assert!(!report.passed, "expected sharp-cornered pocket to fail");
        assert!(
            report.sharp_internal_edges > 0,
            "expected sharp concave edges in rectangular pocket: {report:?}"
        );
    }
}
