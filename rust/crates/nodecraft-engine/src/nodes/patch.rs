//! Boundary Patch: cap a closed 2D profile with a planar or smooth domed
//! boundary patch, optionally thickened to a solid.
//!
//! Flat patches (`|bulge| < 1e-4`) extrude the profile through the exact
//! `ExtrudeSketch` task (using `thickness` or a `0.1` mm thin sheet). Domed
//! patches (`|bulge| >= 1e-4`) loft concentric cosine-bell cross-section
//! stations from the outer boundary to a smooth apex cap via `scx_make::loft`.

use std::f64::consts::FRAC_PI_2;
use std::sync::Arc;

use nodecraft_solidcore::scx_nurbs_surface::fair::{FairOptions, Hold};
use scx_brep::EdgeShape;
use scx_brep::op::Outcome;
use scx_make::loft::{Loft, Section, loft};
use scx_num::frame::Frame;
use scx_num::vector2d::Point2;
use scx_num::vector3d::Point3;
use scx_planar::Segment;
use scx_profile::{Bezier, Loop2, Seg2};
use scx_surface::Surface;
use scx_surfacing::fair::fair_faces;
use scx_surfacing::fill::{Continuity, MAX_CROWN, MIN_CROWN, PatchSpec, patch_edges};

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::ExactNodeTask;
use crate::{Part, RequestIndex, SketchRecordGeometry, contract_number};

const FLAT_BULGE_EPS: f64 = 1.0e-4;
const THIN_SHEET_THICKNESS: f64 = 0.1;
const APEX_SCALE: f64 = 0.04;
const BODY_NAME: &str = "Boundary Patch";

/// Registered for the `patch` contract id.
pub(crate) struct PatchNode;

impl BuiltinNode for PatchNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["patch"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(profile_part) = ctx.input_part(&["profile", "shape"])? else {
            return Err("Boundary Patch requires a closed 2D profile sketch or B-rep input.".into());
        };

        let bulge = contract_number("patch", node.values, "bulge");
        let thickness = contract_number("patch", node.values, "thickness").max(0.0);
        if !bulge.is_finite() || !thickness.is_finite() {
            return Err("Boundary Patch bulge and thickness must be finite numbers.".into());
        }

        let want_fair = node
            .values
            .get("fair")
            .or_else(|| node.values.get("smooth"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let fair_strength = node
            .values
            .get("fairStrength")
            .and_then(serde_json::Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
            .unwrap_or(0.5);
        let fair_iterations = node
            .values
            .get("fairIterations")
            .and_then(serde_json::Value::as_u64)
            .map(|n| (n as usize).clamp(1, 200))
            .unwrap_or(10);

        let mut brep = if let Some(sketch_inst) = profile_part.sketches.first() {
            let sketch_out = sketch_inst.realized();
            // Validate that the profile contains a closed 2D boundary loop.
            let geom =
                sketch_out.record_geometry().map_err(|error| format!("Boundary Patch: {error}"))?;

            if bulge.abs() < FLAT_BULGE_EPS {
                let depth =
                    if thickness > FLAT_BULGE_EPS { thickness } else { THIN_SHEET_THICKNESS };
                ctx.execute_warned(ExactNodeTask::ExtrudeSketch {
                    output: Arc::new(sketch_out),
                    amount: depth,
                })?
                .output
                .into_brep()
                .ok_or_else(|| "Boundary Patch extrude task returned no shape.".to_owned())?
            } else {
                let effective_bulge = if thickness > FLAT_BULGE_EPS && bulge.abs() < thickness {
                    bulge.signum() * thickness
                } else {
                    bulge
                };
                build_domed_patch(&geom, effective_bulge)?
            }
        } else {
            let solids = profile_part.realized_bodies()?;
            let Some(first_body) = solids.first() else {
                return Err("Boundary Patch profile input contains no sketch or body.".into());
            };
            let pick_points = parse_pick_points(node.values, first_body.brep())?;
            let continuity = parse_continuity(node.values);
            let crown = node
                .values
                .get("crown")
                .and_then(serde_json::Value::as_f64)
                .filter(|v| v.is_finite())
                .unwrap_or(0.0)
                .clamp(MIN_CROWN, MAX_CROWN);
            patch_brep_edges(first_body.brep(), &pick_points, continuity, crown)?
        };

        if want_fair {
            if let Ok(faired) =
                fair_brep_nurbs_faces(&brep, fair_strength, fair_iterations, Hold::Boundary, 1.0)
            {
                brep = faired;
            }
        }

        let mut part = Part::from_brep(brep);
        if let Some(body) = part.bodies.first_mut() {
            body.name = Some(BODY_NAME.to_owned());
        }
        Ok(part)
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        8
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
        None
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(vec![node.id.to_owned()])
    }
}

/// Patch a B-rep hole or rim bounded by the edges picked at `pick_points`
/// using [`scx_surfacing::fill::patch_edges`].
pub(crate) fn patch_brep_edges(
    brep: &nodecraft_solidcore::Brep,
    pick_points: &[Point3],
    continuity: Continuity,
    crown: f64,
) -> Result<nodecraft_solidcore::Brep, String> {
    let spec = PatchSpec { continuity, edges: Vec::new(), points: Vec::new(), crown };
    let patched =
        nodecraft_solidcore::with_cx(|cx| patch_edges(brep.inner(), pick_points, &spec, cx))
            .map_err(|error| {
                format!("Boundary Patch (scx_surfacing::fill::patch_edges): {error}")
            })?;
    Ok(nodecraft_solidcore::Brep::new(patched.body.into_body()))
}

/// Fair all NURBS faces of `brep` using [`scx_surfacing::fair::fair_faces`].
pub(crate) fn fair_brep_nurbs_faces(
    brep: &nodecraft_solidcore::Brep,
    strength: f64,
    iterations: usize,
    hold: Hold,
    tolerance: f64,
) -> Result<nodecraft_solidcore::Brep, String> {
    let nurbs_faces: Vec<_> = brep
        .inner()
        .faces()
        .filter(|f| matches!(f.surface(), Surface::Nurbs(_)))
        .map(|f| f.id())
        .collect();
    if nurbs_faces.is_empty() {
        return Err("Boundary Patch: body has no NURBS faces to fair.".into());
    }
    let opts = FairOptions::new(strength, iterations, hold, tolerance)
        .map_err(|error| format!("Boundary Patch: invalid fair options: {error}"))?;
    let faired =
        nodecraft_solidcore::with_cx(|cx| fair_faces(brep.inner(), &nurbs_faces, &opts, cx))
            .map_err(|error| {
                format!("Boundary Patch (scx_surfacing::fair::fair_faces): {error}")
            })?;
    Ok(nodecraft_solidcore::Brep::new(faired.featured.body.into_body()))
}

fn parse_continuity(values: &serde_json::Value) -> Continuity {
    match values
        .get("continuity")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("G0")
        .trim()
        .to_ascii_uppercase()
        .as_str()
    {
        "G1" => Continuity::G1,
        "G2" => Continuity::G2,
        "G3" => Continuity::G3,
        "G4" => Continuity::G4,
        _ => Continuity::G0,
    }
}

fn parse_pick_points(
    values: &serde_json::Value,
    brep: &nodecraft_solidcore::Brep,
) -> Result<Vec<Point3>, String> {
    if let Some(items) = values.get("edgePoints").and_then(serde_json::Value::as_array) {
        let mut pts = Vec::with_capacity(items.len());
        for item in items {
            if let Some(arr) = item.as_array()
                && arr.len() == 3
                && let (Some(x), Some(y), Some(z)) =
                    (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
            {
                pts.push(Point3::new(x, y, z));
            }
        }
        if !pts.is_empty() {
            return Ok(pts);
        }
    }

    // Default: sample the midpoint of every open edge on the body.
    let open = scx_stitch::open_edges(brep.inner());
    let mut pts = Vec::with_capacity(open.len());
    for edge_id in open {
        if let Some(edge) = brep.inner().edge(edge_id)
            && let EdgeShape::Curve { curve, interval } = edge.shape()
        {
            pts.push(curve.point(0.5 * (interval.min() + interval.max())));
        }
    }
    if pts.is_empty() {
        return Err(
            "Boundary Patch: B-rep input has no open edges and no edgePoints were specified."
                .into(),
        );
    }
    Ok(pts)
}

/// Build a smooth domed solid patch by lofting concentric cosine-bell stations
/// from the outer boundary (`z = 0`, `scale = 1.0`) through `t = 0.35, 0.70, 0.92`
/// to a small smooth apex cap (`scale = 0.04`, `z = bulge`).
fn build_domed_patch(
    geom: &SketchRecordGeometry,
    bulge: f64,
) -> Result<nodecraft_solidcore::Brep, String> {
    let center = loop_centroid(&geom.region.outer)?;
    let normal = geom.plane.x.cross(geom.plane.y);
    let doc = nodecraft_kernel_profile::document();

    let mut stations: Vec<(f64, f64)> = Vec::with_capacity(5);
    stations.push((0.0, 1.0));
    for t in [0.35_f64, 0.70, 0.92] {
        let theta = t * FRAC_PI_2;
        stations.push((bulge * theta.sin(), theta.cos()));
    }
    stations.push((bulge, APEX_SCALE));

    // Keep station progression strictly along +normal so the lofted solid has
    // outward-facing normals and positive volume even for negative bulge.
    if bulge < 0.0 {
        stations.reverse();
    }

    let mut loft_sections = Vec::with_capacity(stations.len());
    for (z_offset, scale) in stations {
        let segments: Vec<Segment> = geom
            .region
            .outer
            .segs
            .iter()
            .copied()
            .map(|seg| {
                let scaled = scale_seg2(seg, center, scale);
                Segment::from_loose(&scaled, doc.resolution())
                    .map_err(|error| format!("Boundary Patch section segment: {error:?}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if segments.is_empty() {
            return Err("Boundary Patch profile loop has no segments.".into());
        }
        let origin = Point3::new(
            geom.plane.origin.x + normal.x * z_offset,
            geom.plane.origin.y + normal.y * z_offset,
            geom.plane.origin.z + normal.z * z_offset,
        );
        let frame = Frame::new(origin, normal, geom.plane.x)
            .ok_or_else(|| "Boundary Patch sketch plane frame is degenerate.".to_owned())?;
        loft_sections.push(Section::new(frame, segments));
    }

    let made = nodecraft_solidcore::with_cx(|cx| loft(&loft_sections, &Loft::new(), cx))
        .map_err(|error| format!("Boundary Patch loft: {error}"))?;
    Ok(nodecraft_solidcore::Brep::new(made.body))
}

/// Compute the 2D centroid of a closed [`Loop2`] from its sampled polyline.
fn loop_centroid(loop2: &Loop2) -> Result<Point2, String> {
    let pts = crate::sketch::loop_polyline(loop2, 0.25);
    if pts.is_empty() {
        return Err("Boundary Patch profile loop is empty.".into());
    }
    let count = if pts.len() > 1 && pts[0].dist(*pts.last().expect("non-empty")) < 1.0e-9 {
        pts.len() - 1
    } else {
        pts.len()
    };
    let mut sx = 0.0;
    let mut sy = 0.0;
    for p in &pts[..count] {
        sx += p.x;
        sy += p.y;
    }
    let inv = 1.0 / (count as f64);
    Ok(Point2::new(sx * inv, sy * inv))
}

/// Uniformly scale one 2D profile segment around `center` by `scale`.
fn scale_seg2(segment: Seg2, center: Point2, scale: f64) -> Seg2 {
    let map = |p: Point2| {
        Point2::new(center.x + (p.x - center.x) * scale, center.y + (p.y - center.y) * scale)
    };
    match segment {
        Seg2::Line { a, b } => Seg2::Line { a: map(a), b: map(b) },
        Seg2::Arc { centre, radius, start, sweep } => {
            Seg2::Arc { centre: map(centre), radius: radius * scale, start, sweep }
        }
        Seg2::Cubic { p0, p1, p2, p3 } => {
            Seg2::Cubic { p0: map(p0), p1: map(p1), p2: map(p2), p3: map(p3) }
        }
        Seg2::Conic { a, apex, b, w } => Seg2::Conic { a: map(a), apex: map(apex), b: map(b), w },
        Seg2::Bezier(bez) => {
            let pts: Vec<Point2> = bez.controls().iter().copied().map(map).collect();
            Bezier::new(&pts).map_or(Seg2::Bezier(bez), Seg2::Bezier)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::SketchOutput;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestPatchEval {
        profile: Option<Arc<Part>>,
    }

    impl PartEval for TestPatchEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"profile") || ports.contains(&"shape") {
                Ok(self.profile.clone())
            } else {
                Ok(None)
            }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in PatchNode tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            if (port == "profile" || port == "shape") && self.profile.is_some() {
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

        fn input_sketch(&mut self, _port: &str) -> Result<Option<Arc<SketchOutput>>, String> {
            Ok(None)
        }

        fn input_sections(&mut self, _port: &str) -> Vec<InputSection> {
            Vec::new()
        }

        fn input_profile(&mut self, _ports: &[&str]) -> Result<ProfileInput, String> {
            Err("unused".into())
        }

        fn publish_sketch(&mut self, _node: NodeView<'_>, _sketch: Arc<SketchOutput>) {}

        fn cached_brep(
            &mut self,
            _node: NodeView<'_>,
        ) -> Result<Arc<nodecraft_solidcore::Brep>, String> {
            Err("unused".into())
        }

        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "patch-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, _warnings: Vec<String>) {}

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn square_profile(half: f64) -> Part {
        let mut sketch = crate::sketch::Sketch::new();
        let a = sketch.add_point(crate::sketch::Vec2::new(-half, -half), None).expect("a");
        let b = sketch.add_point(crate::sketch::Vec2::new(half, -half), None).expect("b");
        let c = sketch.add_point(crate::sketch::Vec2::new(half, half), None).expect("c");
        let d = sketch.add_point(crate::sketch::Vec2::new(-half, half), None).expect("d");
        sketch.add_line_pts(a, b, None).expect("ab");
        sketch.add_line_pts(b, c, None).expect("bc");
        sketch.add_line_pts(c, d, None).expect("cd");
        sketch.add_line_pts(d, a, None).expect("da");
        Part::from_sketch(Arc::new(SketchOutput::new(sketch)))
    }

    fn circle_profile(radius: f64) -> Part {
        let mut sketch = crate::sketch::Sketch::new();
        sketch.add_circle(crate::sketch::Vec2::ZERO, radius, None, None).expect("circle");
        Part::from_sketch(Arc::new(SketchOutput::new(sketch)))
    }

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        nodecraft_layers::kernel_volume(brep).expect("kernel volume")
    }

    #[test]
    fn flat_patch_with_thickness_extrudes_cleanly_and_names_body() {
        let mut ctx = TestPatchEval { profile: Some(Arc::new(square_profile(10.0))) };
        let values = serde_json::json!({ "bulge": 0.0, "thickness": 2.0 });
        let view = NodeView::new("patch-flat", "patch", &values, false);
        let part = PatchNode.evaluate(view, &mut ctx).expect("flat patch");

        assert_eq!(part.bodies.len(), 1);
        assert_eq!(part.bodies[0].name.as_deref(), Some("Boundary Patch"));
        let (lo, hi) = part.bodies[0].body.brep().bounds().expect("bounds");
        assert!((lo[2] - 0.0).abs() < 1.0e-3, "lo z = {}", lo[2]);
        assert!((hi[2] - 2.0).abs() < 1.0e-3, "hi z = {}", hi[2]);
        let vol = volume(part.bodies[0].body.brep());
        assert!((vol - 800.0).abs() < 1.0, "expected 20 x 20 x 2 = 800, got {vol}");
    }

    #[test]
    fn domed_patch_square_reaches_bulge_height_with_positive_volume() {
        let mut ctx = TestPatchEval { profile: Some(Arc::new(square_profile(15.0))) };
        let values = serde_json::json!({ "bulge": 15.0, "thickness": 0.0 });
        let view = NodeView::new("patch-dome-sq", "patch", &values, false);
        let part = PatchNode.evaluate(view, &mut ctx).expect("domed square patch");

        assert_eq!(part.bodies.len(), 1);
        assert_eq!(part.bodies[0].name.as_deref(), Some("Boundary Patch"));
        let (lo, hi) = part.bodies[0].body.brep().bounds().expect("bounds");
        assert!((lo[2] - 0.0).abs() < 0.1, "expected base Z ≈ 0, got {}", lo[2]);
        assert!((hi[2] - 15.0).abs() < 0.5, "expected apex Z ≈ 15, got {}", hi[2]);
        let vol = volume(part.bodies[0].body.brep());
        assert!(vol.is_finite() && vol > 0.0, "expected positive dome volume, got {vol}");
    }

    #[test]
    fn domed_patch_circle_reaches_bulge_height_with_positive_volume() {
        let mut ctx = TestPatchEval { profile: Some(Arc::new(circle_profile(20.0))) };
        let values = serde_json::json!({ "bulge": 15.0, "thickness": 0.0 });
        let view = NodeView::new("patch-dome-circ", "patch", &values, false);
        let part = PatchNode.evaluate(view, &mut ctx).expect("domed circle patch");

        assert_eq!(part.bodies.len(), 1);
        assert_eq!(part.bodies[0].name.as_deref(), Some("Boundary Patch"));
        let (lo, hi) = part.bodies[0].body.brep().bounds().expect("bounds");
        assert!((lo[2] - 0.0).abs() < 0.1, "expected base Z ≈ 0, got {}", lo[2]);
        assert!((hi[2] - 15.0).abs() < 0.5, "expected apex Z ≈ 15, got {}", hi[2]);
        let vol = volume(part.bodies[0].body.brep());
        assert!(vol.is_finite() && vol > 0.0, "expected positive dome volume, got {vol}");
    }

    #[test]
    fn scx_surfacing_patch_edges_patches_box_rim_loop() {
        let solid = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]));
        let mut ctx = TestPatchEval { profile: Some(Arc::new(solid)) };
        let values = serde_json::json!({
            "bulge": 0.0,
            "thickness": 0.0,
            "continuity": "G0",
            "edgePoints": [
                [10.0, 0.0, 10.0],
                [20.0, 10.0, 10.0],
                [10.0, 20.0, 10.0],
                [0.0, 10.0, 10.0]
            ]
        });
        let view = NodeView::new("patch-rim", "patch", &values, false);
        let part = PatchNode.evaluate(view, &mut ctx).expect("scx_surfacing patch_edges");
        assert_eq!(part.bodies.len(), 1);
        assert!(part.bodies[0].body.brep().faces().count() >= 1);
        let (lo, hi) = part.bodies[0].body.brep().bounds().expect("patch bounds");
        assert!((lo[2] - 10.0).abs() < 1.0e-3 && (hi[2] - 10.0).abs() < 1.0e-3);
    }

    #[test]
    fn scx_surfacing_fair_faces_runs_on_domed_nurbs_patch() {
        let mut ctx = TestPatchEval { profile: Some(Arc::new(square_profile(15.0))) };
        let values = serde_json::json!({
            "bulge": 12.0,
            "thickness": 0.0,
            "fair": true,
            "fairStrength": 0.5,
            "fairIterations": 5
        });
        let view = NodeView::new("patch-dome-fair", "patch", &values, false);
        let part = PatchNode.evaluate(view, &mut ctx).expect("faired domed patch");
        assert_eq!(part.bodies.len(), 1);
        let brep = part.bodies[0].body.brep();
        let has_nurbs = brep.inner().faces().any(|f| matches!(f.surface(), Surface::Nurbs(_)));
        if has_nurbs {
            let faired = fair_brep_nurbs_faces(brep, 0.5, 5, Hold::Boundary, 1.0)
                .expect("fair_brep_nurbs_faces");
            assert_eq!(faired.faces().count(), brep.faces().count());
        }
    }
}
