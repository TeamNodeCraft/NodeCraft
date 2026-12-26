//! Boundary Patch: cap a closed 2D profile with a planar or smooth domed
//! boundary patch, optionally thickened to a solid.
//!
//! Flat patches (`|bulge| < 1e-4`) extrude the profile through the exact
//! `ExtrudeSketch` task when `thickness` is set, and otherwise make the flat
//! sheet of the profile itself via `scx_make::sheet`. Domed patches
//! (`|bulge| >= 1e-4`) loft concentric cosine-bell cross-section stations from
//! the outer boundary to a smooth apex cap via `scx_make::loft`.

use std::f64::consts::FRAC_PI_2;
use std::sync::Arc;

use nodecraft_solidcore::scx_make;
use nodecraft_solidcore::scx_nurbs_surface::fair::{FairOptions, Hold};
use scx_brep::EdgeId;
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

use super::{BuiltinNode, NodeView, PartEval, open_rims};
use crate::exact_curves::CurveSpan;
use crate::node_task::ExactNodeTask;
use crate::{
    Part, RequestIndex, SketchOutput, SketchRecordGeometry, contract_number, contract_text,
};

const FLAT_BULGE_EPS: f64 = 1.0e-4;
/// Sides of the Coons patch, the one kernel patch that takes exactly four.
const COONS_SIDES: usize = 4;
/// The ports the outline, curve or body to patch comes in on.
const PROFILE_PORTS: [&str; 2] = ["profile", "shape"];
const APEX_SCALE: f64 = 0.04;
const BODY_NAME: &str = "Boundary Patch";

/// Registered for the `patch` contract id.
pub(crate) struct PatchNode;

impl BuiltinNode for PatchNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["patch"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(profile_part) = ctx.input_part(&PROFILE_PORTS)? else {
            return Err("Boundary Patch requires a closed 2D profile sketch or B-rep input.".into());
        };

        let bulge = contract_number("patch", node.values, "bulge");
        let thickness = contract_number("patch", node.values, "thickness").max(0.0);
        if !bulge.is_finite() || !thickness.is_finite() {
            return Err("Boundary Patch bulge and thickness must be finite numbers.".into());
        }

        let continuity = parse_continuity(node.values)?;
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
            if continuity != Continuity::G0 {
                ctx.warn(vec![
                    "Boundary Patch: continuity is used only for the rims of a body; a sketch \
                     is patched at G0."
                        .to_owned(),
                ]);
            }
            // A sketch with no flat outline is a 3D curve: fill its closed loop with a surface.
            if sketch_out.profiles.is_empty() {
                if bulge.abs() >= FLAT_BULGE_EPS || thickness > FLAT_BULGE_EPS {
                    ctx.warn(vec![
                        "Boundary Patch: bulge and thickness are not used for a 3D curve; \
                         Thicken gives a surface thickness."
                            .to_owned(),
                    ]);
                }
                fill_closed_curve(&sketch_out)?
            } else {
                // Validate that the profile contains a closed 2D boundary loop.
                let geom = sketch_out
                    .record_geometry()
                    .map_err(|error| format!("Boundary Patch: {error}"))?;

                let flat = bulge.abs() < FLAT_BULGE_EPS;
                let outlines = sketch_out.profiles.len();
                if outlines > 1 && !(flat && thickness <= FLAT_BULGE_EPS) {
                    ctx.warn(vec![format!(
                        "Boundary Patch: the sketch has {outlines} separate outlines and only the \
                         largest is domed or thickened; give each its own Boundary Patch."
                    )]);
                }
                if flat {
                    if thickness > FLAT_BULGE_EPS {
                        ctx.execute_warned(ExactNodeTask::ExtrudeSketch {
                            output: Arc::new(sketch_out),
                            span: [0.0, thickness],
                        })?
                        .output
                        .into_brep()
                        .ok_or_else(|| {
                            "Boundary Patch extrude task returned no shape.".to_owned()
                        })?
                    } else {
                        flat_sheet(&sketch_out)?
                    }
                } else {
                    let effective_bulge = if thickness > FLAT_BULGE_EPS && bulge.abs() < thickness {
                        bulge.signum() * thickness
                    } else {
                        bulge
                    };
                    build_domed_patch(&geom, effective_bulge)?
                }
            }
        } else {
            let solids = profile_part.realized_bodies()?;
            let Some(first_body) = solids.first() else {
                return Err("Boundary Patch profile input contains no sketch or body.".into());
            };
            let crown = node
                .values
                .get("crown")
                .and_then(serde_json::Value::as_f64)
                .filter(|v| v.is_finite())
                .unwrap_or(0.0)
                .clamp(MIN_CROWN, MAX_CROWN);
            patch_rims(first_body.brep(), ctx, node.values, continuity, crown)?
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
    Ok(nodecraft_solidcore::Brep::new(faired.body.into_body()))
}

/// The `continuity` setting: how a patch meets the faces beside its rims. Read through the
/// contract, without regard to case. G3 and G4 from older files are still accepted.
fn parse_continuity(values: &serde_json::Value) -> Result<Continuity, String> {
    let raw = contract_text("patch", values, "continuity");
    match raw.trim().to_ascii_uppercase().as_str() {
        "G0" => Ok(Continuity::G0),
        "G1" => Ok(Continuity::G1),
        "G2" => Ok(Continuity::G2),
        "G3" => Ok(Continuity::G3),
        "G4" => Ok(Continuity::G4),
        other => Err(format!("Boundary Patch continuity must be G0, G1 or G2; got {other}.")),
    }
}

/// Close every selected rim of `brep` in turn, each with one patch. A rim's picks are
/// points on its own edges, which stay on the body after the rims before it are closed.
fn patch_rims(
    brep: &nodecraft_solidcore::Brep,
    ctx: &dyn PartEval,
    values: &serde_json::Value,
    continuity: Continuity,
    crown: f64,
) -> Result<nodecraft_solidcore::Brep, String> {
    let pick_sets = pick_sets(values, ctx, brep)?;
    let mut patched: Option<nodecraft_solidcore::Brep> = None;
    for picks in &pick_sets {
        let input = patched.as_ref().unwrap_or(brep);
        let next = patch_brep_edges(input, picks, continuity, crown).map_err(|error| {
            format!(
                "Boundary Patch could not close the rim centred at {}: {error}",
                centre_text(picks)
            )
        })?;
        patched = Some(next);
    }
    patched.ok_or_else(|| "Boundary Patch: no rim was selected to close.".to_owned())
}

/// The picks of each rim to close: the rims the wired edge selection lies on, else every open
/// rim. Points saved on the node name one loop, open or not, and go to the kernel as given.
fn pick_sets(
    values: &serde_json::Value,
    ctx: &dyn PartEval,
    brep: &nodecraft_solidcore::Brep,
) -> Result<Vec<Vec<Point3>>, String> {
    let picked = parse_edge_points(values);
    if !picked.is_empty() {
        return Ok(vec![picked]);
    }
    let mut rims = open_rims(brep);
    if rims.is_empty() {
        return Err("Boundary Patch: the body has no open edges to close.".into());
    }
    let selected = PROFILE_PORTS.iter().find_map(|port| ctx.upstream_selected_edges_at(port, brep));
    if let Some(ordinals) = selected {
        let selected: Vec<EdgeId> = brep
            .edges()
            .enumerate()
            .filter(|(ordinal, _)| ordinals.contains(ordinal))
            .map(|(_, edge)| edge.id())
            .collect();
        rims.retain(|rim| rim.iter().any(|edge| selected.contains(edge)));
        if rims.is_empty() {
            return Err("Boundary Patch: the selected edges lie on no open rim of the body.".into());
        }
    }
    rims.iter().map(|rim| rim_picks(brep, rim)).collect()
}

/// The midpoint of each edge of `rim`, the picks that name the rim to the kernel.
fn rim_picks(brep: &nodecraft_solidcore::Brep, rim: &[EdgeId]) -> Result<Vec<Point3>, String> {
    rim.iter()
        .map(|&edge| {
            CurveSpan::of_edge(brep, edge)
                .map(|span| span.at(0.5))
                .ok_or_else(|| "Boundary Patch: an open edge has no curve.".to_owned())
        })
        .collect()
}

/// The `edgePoints` setting: the points picked on the edges, as given.
fn parse_edge_points(values: &serde_json::Value) -> Vec<Point3> {
    let Some(items) = values.get("edgePoints").and_then(serde_json::Value::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| {
            let arr = item.as_array()?;
            let [x, y, z] = arr.as_slice() else { return None };
            Some(Point3::new(x.as_f64()?, y.as_f64()?, z.as_f64()?))
        })
        .collect()
}

/// A point list as `(x, y, z)`, for error messages.
fn centre_text(points: &[Point3]) -> String {
    let count = points.len().max(1) as f64;
    let sum = points.iter().fold(Point3::new(0.0, 0.0, 0.0), |acc, p| {
        Point3::new(acc.x + p.x, acc.y + p.y, acc.z + p.z)
    });
    format!("({:.3}, {:.3}, {:.3})", sum.x / count, sum.y / count, sum.z / count)
}

/// Fill a closed 3D curve with the surface it bounds: four sides as a Coons patch,
/// three or more as an n-sided patch (the kernel refuses more than 64 sides). One or two curves are first split
/// by parameter into four, each curve in turn, since the kernel's patches take four sides
/// or more.
fn fill_closed_curve(output: &SketchOutput) -> Result<nodecraft_solidcore::Brep, String> {
    let chain = output.exact_path(BODY_NAME)?;
    if !chain.closed {
        return Err("Boundary Patch needs a closed curve; Join Curves closes gaps.".into());
    }
    let mut spans = chain.spans;
    let mut next = 0;
    while spans.len() < COONS_SIDES {
        let [first, second] =
            spans[next].halves().ok_or("Boundary Patch: a curve has no length to split.")?;
        spans[next] = first;
        spans.insert(next + 1, second);
        next += 2;
        if next >= spans.len() {
            next = 0;
        }
    }
    let sides: Vec<_> = spans.iter().map(CurveSpan::side).collect();
    let body = nodecraft_solidcore::with_cx(|cx| {
        if let Ok(four) = <[_; 4]>::try_from(sides.clone()) {
            scx_make::coons(&four, cx).map(|made| made.body).map_err(|error| error.to_string())
        } else {
            scx_make::n_sided(&sides, cx).map(|made| made.body).map_err(|error| error.to_string())
        }
    })
    .map_err(|error| format!("Boundary Patch could not fill this closed curve: {error}"))?;
    Ok(nodecraft_solidcore::Brep::new(body))
}

/// The flat faces of a sketch's outlines: a real sheet (area, no volume) in the sketch's
/// plane, one face an outline, holes kept as holes.
fn flat_sheet(output: &SketchOutput) -> Result<nodecraft_solidcore::Brep, String> {
    let outlines = output
        .profiles
        .iter()
        .map(|profile| {
            SketchOutput { profiles: vec![profile.clone()], ..output.clone() }.record_geometry()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let first = outlines.first().ok_or("Boundary Patch needs a closed outline.")?;
    let frame = crate::record_plane_to_frame(&first.plane)?;
    let regions = outlines
        .iter()
        .map(|outline| crate::record_region_to_scx(&outline.region))
        .collect::<Result<Vec<_>, _>>()?;
    let made = nodecraft_solidcore::with_cx(|cx| scx_make::sheet(&regions, &frame, cx))
        .map_err(|error| format!("Boundary Patch sheet: {error}"))?;
    Ok(nodecraft_solidcore::Brep::new(made.body))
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
    use crate::exact_curves::{chains, point3, touching};
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::testing::{area, body, close, run, run_selected};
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

    /// The sketch value of a part made by a sketch node.
    fn output(part: &Part) -> SketchOutput {
        part.sketches[0].realized()
    }

    /// Run the patch node on one sketch `profile` with `values`.
    fn evaluate_patch(profile: Part, values: serde_json::Value) -> Part {
        let mut ctx = TestPatchEval { profile: Some(Arc::new(profile)) };
        let view = NodeView::new("patch-test", "patch", &values, false);
        PatchNode.evaluate(view, &mut ctx).expect("patch")
    }

    /// A sketch built by `build`, for profiles with holes or several outlines.
    fn profile_of(build: impl FnOnce(&mut crate::sketch::Sketch)) -> Part {
        let mut sketch = crate::sketch::Sketch::new();
        build(&mut sketch);
        Part::from_sketch(Arc::new(SketchOutput::new(sketch)))
    }

    /// Add the closed square of half-width `half` centred at (`cx`, `cy`).
    fn add_square(sketch: &mut crate::sketch::Sketch, cx: f64, cy: f64, half: f64) {
        let corners = [(-half, -half), (half, -half), (half, half), (-half, half)].map(|(x, y)| {
            sketch.add_point(crate::sketch::Vec2::new(cx + x, cy + y), None).expect("corner")
        });
        for index in 0..4 {
            sketch.add_line_pts(corners[index], corners[(index + 1) % 4], None).expect("edge");
        }
    }

    #[test]
    fn flat_outline_without_thickness_is_a_sheet_of_its_area() {
        let part = evaluate_patch(square_profile(20.0), serde_json::json!({}));
        let brep = part.bodies[0].body.brep();
        assert_eq!(brep.faces().count(), 1, "one flat face");
        assert!((area(brep) - 1600.0).abs() < 1.0e-6, "area {}", area(brep));
        // Vertices, not `bounds()`: the bounds box is padded by the kernel's resolution.
        for vertex in brep.vertices() {
            assert!(vertex.point().z.abs() < 1.0e-9, "vertex off the plane: {:?}", vertex.point());
        }
        assert!(volume(brep).abs() < 1.0e-9, "a sheet encloses no volume");
        assert_eq!(part.bodies[0].name.as_deref(), Some("Boundary Patch"));
    }

    #[test]
    fn flat_circle_without_thickness_is_a_sheet_of_its_area() {
        let part = evaluate_patch(circle_profile(5.0), serde_json::json!({}));
        let brep = part.bodies[0].body.brep();
        assert_eq!(brep.faces().count(), 1);
        let expected = 25.0 * std::f64::consts::PI;
        assert!((area(brep) - expected).abs() < 1.0e-6, "area {}", area(brep));
        assert!(volume(brep).abs() < 1.0e-9);
    }

    #[test]
    fn flat_outline_with_thickness_still_extrudes_to_a_solid() {
        let part = evaluate_patch(square_profile(20.0), serde_json::json!({ "thickness": 2.0 }));
        assert!((volume(part.bodies[0].body.brep()) - 3200.0).abs() < 1.0, "40 x 40 x 2");
    }

    #[test]
    fn flat_outline_with_a_hole_keeps_the_hole() {
        let profile = profile_of(|s| {
            add_square(s, 0.0, 0.0, 20.0);
            add_square(s, 0.0, 0.0, 5.0);
        });
        let part = evaluate_patch(profile, serde_json::json!({}));
        let brep = part.bodies[0].body.brep();
        assert_eq!(brep.faces().count(), 1, "one face with a hole");
        assert!((area(brep) - (1600.0 - 100.0)).abs() < 1.0e-6, "area {}", area(brep));
    }

    /// The volume of a 40 mm square domed 5 mm high. Measured after the flat-sheet change:
    /// the dome branch is the same code as before it, and only flat patches changed.
    const DOMED_SQUARE_VOLUME_BULGE_5: f64 = 5311.851957852535;

    /// The closed loop of four straight lines through (0,0,0), (10,0,0), (10,10,5) and
    /// (0,10,0), as a sketch carrying those exact curves. It is not flat.
    fn skew_loop_profile() -> Part {
        let corners = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 5.0], [0.0, 10.0, 0.0]];
        let spans: Vec<CurveSpan> = (0..4)
            .map(|index| {
                CurveSpan::line(point3(corners[index]), point3(corners[(index + 1) % 4]))
                    .expect("edge")
            })
            .collect();
        let chain = chains(spans, touching()).remove(0);
        Part::from_sketch(Arc::new(SketchOutput::from_chain(&chain).expect("chain output")))
    }

    #[test]
    fn closed_3d_loop_is_filled_by_one_surface_through_its_corners() {
        let part = evaluate_patch(skew_loop_profile(), serde_json::json!({}));
        let brep = part.bodies[0].body.brep();
        assert_eq!(brep.faces().count(), 1, "one face");
        for corner in [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 5.0], [0.0, 10.0, 0.0]] {
            let found = brep.vertices().any(|v| point3(corner).distance(v.point()) < 1.0e-6);
            assert!(found, "no corner of the loop at {corner:?}");
        }
        // The four straight sides make the bilinear patch z = 5 u v, so the middle of the
        // parameter square is the middle of the loop's square.
        let face = brep.faces().next().expect("face");
        let middle = face.surface().point(Point2::new(0.5, 0.5));
        assert!((middle.x - 5.0).abs() < 1.0e-6 && (middle.y - 5.0).abs() < 1.0e-6);
        assert!((middle.z - 1.25).abs() < 1.0e-6, "z at the middle {}", middle.z);
    }

    /// A primitive made from `values` with its planar caps removed, so the body has an open
    /// rim at each end.
    fn open_primitive(values: serde_json::Value) -> Part {
        let made = run("primitive", values, &[]);
        let solid = body(&made.part.expect("cylinder"));
        let caps: Vec<_> = solid
            .faces()
            .filter(|face| matches!(face.surface(), Surface::Plane(_)))
            .map(|face| face.id())
            .collect();
        assert_eq!(caps.len(), 2, "two caps");
        let removed = nodecraft_solidcore::with_cx(|cx| {
            nodecraft_solidcore::scx_local::remove_faces(solid.inner(), &caps, cx)
        })
        .expect("remove caps");
        Part::from_brep(solid.carry_changes(removed.done.body, &removed.done.changes, &[]))
    }

    /// A cylinder of `radius` and `height`, centred on z, with both caps removed.
    fn open_tube(radius: f64, height: f64) -> Part {
        open_primitive(
            serde_json::json!({"primitiveType": "cylinder", "radius": radius, "height": height}),
        )
    }

    #[test]
    fn open_tube_is_closed_at_both_rims_into_a_solid_of_the_cylinder_volume() {
        let part = evaluate_patch(open_tube(5.0, 20.0), serde_json::json!({}));
        let brep = part.bodies[0].body.brep();
        assert!(scx_stitch::open_edges(brep.inner()).is_empty(), "no rim left open");
        let expected = std::f64::consts::PI * 5.0 * 5.0 * 20.0;
        assert!((volume(brep) - expected).abs() < 1.0e-2, "volume {} vs {expected}", volume(brep));
    }

    /// The rim a wired Select Edges picks is closed, by a cap of its own area, and the other
    /// stays open; so does a rim named by a saved point.
    #[test]
    fn one_picked_rim_of_a_tube_is_closed_and_the_other_stays_open() {
        let tube = Arc::new(open_tube(5.0, 20.0));
        let wires = [("profile", &tube)];
        let topmost = [(0, "selectedges", serde_json::json!({"mode": "topmost"}))];
        let point = serde_json::json!({"edgePoints": [[0.0, 5.0, 10.0]]});
        for made in [
            run_selected("patch", serde_json::json!({}), &wires, &topmost),
            run("patch", point, &wires),
        ] {
            let brep = body(&made.part.expect("one rim closed"));
            close(area(&brep), std::f64::consts::PI * (2.0 * 5.0 * 20.0 + 25.0), 1.0e-6);
            let open = scx_stitch::open_edges(brep.inner());
            assert!(!open.is_empty(), "the other rim is still open");
            for edge in open {
                let mid = CurveSpan::of_edge(&brep, edge).expect("open edge curve").at(0.5);
                close(mid.z, -10.0, 1.0e-6);
            }
        }
    }

    #[test]
    fn g1_on_a_leaning_wall_differs_from_g0_and_closes_both_rims() {
        let cone = || {
            open_primitive(serde_json::json!({
                "primitiveType": "cone", "bottomRadius": 12.0, "topRadius": 4.0, "height": 25.0
            }))
        };
        let g0 = evaluate_patch(cone(), serde_json::json!({ "continuity": "g0" }));
        let g1 = evaluate_patch(cone(), serde_json::json!({ "continuity": "g1" }));
        for part in [&g0, &g1] {
            assert!(scx_stitch::open_edges(part.bodies[0].body.brep().inner()).is_empty());
        }
        let (area_g0, area_g1) = (area(g0.bodies[0].body.brep()), area(g1.bodies[0].body.brep()));
        assert!(
            (area_g0 - area_g1).abs() > 1.0e-3 * area_g0,
            "G1 should change the patch: G0 {area_g0}, G1 {area_g1}"
        );
    }

    #[test]
    fn continuity_is_read_without_regard_to_case() {
        let cone = || {
            open_primitive(serde_json::json!({
                "primitiveType": "cone", "bottomRadius": 12.0, "topRadius": 4.0, "height": 25.0
            }))
        };
        let upper = evaluate_patch(cone(), serde_json::json!({ "continuity": "G1" }));
        let lower = evaluate_patch(cone(), serde_json::json!({ "continuity": "g1" }));
        let (a, b) = (area(upper.bodies[0].body.brep()), area(lower.bodies[0].body.brep()));
        assert!((a - b).abs() < 1.0e-9, "G1 and g1 differ: {a} vs {b}");
    }

    #[test]
    fn an_unknown_continuity_is_refused() {
        let mut ctx = TestPatchEval { profile: Some(Arc::new(open_tube(5.0, 20.0))) };
        let values = serde_json::json!({ "continuity": "g7" });
        let view = NodeView::new("patch-bad-continuity", "patch", &values, false);
        let error = PatchNode.evaluate(view, &mut ctx).expect_err("g7 is not a continuity");
        assert!(error.contains("must be G0, G1 or G2"), "{error}");
    }

    #[test]
    fn continuity_on_a_sketch_warns_that_it_is_not_used() {
        let square = Arc::new(square_profile(20.0));
        let made = run("patch", serde_json::json!({ "continuity": "g1" }), &[("profile", &square)]);
        assert!(made.part.is_ok(), "the sketch still patches");
        assert!(made.warnings.iter().any(|w| w.contains("continuity")), "{:?}", made.warnings);
    }

    /// The distance from `point` to the nearest of `samples` points along `spans`.
    fn distance_to_curve(point: Point3, spans: &[CurveSpan]) -> f64 {
        const SAMPLES: usize = 100_000;
        let mut best = f64::INFINITY;
        for span in spans {
            for index in 0..=SAMPLES {
                best = best.min(point.distance(span.at(index as f64 / SAMPLES as f64)));
            }
        }
        best
    }

    #[test]
    fn closed_3d_spline_loop_is_filled_with_a_face_on_its_loop() {
        let points: Vec<[f64; 3]> = (0..8)
            .map(|index| {
                let angle = std::f64::consts::TAU * index as f64 / 8.0;
                let sign = if index % 2 == 0 { 1.0 } else { -1.0 };
                [10.0 * angle.cos(), 10.0 * angle.sin(), 2.0 * sign]
            })
            .collect();
        let values = serde_json::json!({ "points": points, "periodic": true });
        let loop_output = crate::spline_output_from_values(&values).expect("closed spline");
        let loop_part = Part::from_sketch(Arc::new(loop_output));
        let source = output(&loop_part).exact_spans().expect("spline spans");

        let part = evaluate_patch(loop_part, serde_json::json!({}));
        let brep = part.bodies[0].body.brep();
        assert_eq!(brep.faces().count(), 1, "one face");
        // A sheet's boundary is its open edges: they must run along the spline.
        let boundary = scx_stitch::open_edges(brep.inner());
        assert_eq!(boundary.len(), brep.edges().count(), "the sheet's edges are all its boundary");
        for edge in boundary {
            let mid = CurveSpan::of_edge(brep, edge).expect("boundary curve").at(0.5);
            let gap = distance_to_curve(mid, &source);
            assert!(gap < 1.0e-3, "a boundary edge's midpoint {gap} off the spline");
        }
        for vertex in brep.vertices() {
            let gap = distance_to_curve(vertex.point(), &source);
            assert!(gap < 1.0e-3, "a boundary corner {gap} off the spline");
        }
    }

    #[test]
    fn domed_square_volume_is_unchanged_by_the_flat_sheet_change() {
        let part = evaluate_patch(square_profile(20.0), serde_json::json!({ "bulge": 5.0 }));
        let vol = volume(part.bodies[0].body.brep());
        assert!((vol - DOMED_SQUARE_VOLUME_BULGE_5).abs() < 1.0e-3, "dome volume {vol}");
    }

    #[test]
    fn open_3d_curve_is_refused_with_the_join_hint() {
        let corners = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 5.0], [0.0, 10.0, 0.0]];
        let spans: Vec<CurveSpan> = (0..3)
            .map(|index| {
                CurveSpan::line(point3(corners[index]), point3(corners[index + 1])).expect("edge")
            })
            .collect();
        let chain = chains(spans, touching()).remove(0);
        let profile = Part::from_sketch(Arc::new(SketchOutput::from_chain(&chain).expect("chain")));
        let mut ctx = TestPatchEval { profile: Some(Arc::new(profile)) };
        let values = serde_json::json!({});
        let view = NodeView::new("patch-open", "patch", &values, false);
        let error = PatchNode.evaluate(view, &mut ctx).expect_err("an open curve");
        assert!(error.contains("needs a closed curve; Join Curves closes gaps"), "{error}");
    }

    #[test]
    fn closed_3d_triangle_is_filled_by_one_face_on_its_three_sides() {
        let corners = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 10.0, 3.0]];
        let spans: Vec<CurveSpan> = (0..3)
            .map(|index| {
                CurveSpan::line(point3(corners[index]), point3(corners[(index + 1) % 3]))
                    .expect("edge")
            })
            .collect();
        let chain = chains(spans, touching()).remove(0);
        let profile = Part::from_sketch(Arc::new(SketchOutput::from_chain(&chain).expect("chain")));
        let part = evaluate_patch(profile, serde_json::json!({}));
        let brep = part.bodies[0].body.brep();
        // Measured: the three-sided patch is one face bounded by the three sides.
        assert_eq!(brep.faces().count(), 1, "one face");
        assert_eq!(scx_stitch::open_edges(brep.inner()).len(), 3, "bounded by the three sides");
        for corner in corners {
            let found = brep.vertices().any(|v| point3(corner).distance(v.point()) < 1.0e-6);
            assert!(found, "no corner at {corner:?}");
        }
    }

    #[test]
    fn bulge_on_a_closed_3d_loop_warns_that_it_is_not_used() {
        let loop_part = Arc::new(skew_loop_profile());
        let made = run("patch", serde_json::json!({ "bulge": 5.0 }), &[("profile", &loop_part)]);
        assert!(made.part.is_ok(), "the loop still fills");
        assert!(made.warnings.iter().any(|w| w.contains("Thicken")), "{:?}", made.warnings);
    }

    /// Every outline of a flat sketch is filled; a dome takes one, and says so.
    #[test]
    fn several_outlines_in_one_sketch_are_all_filled() {
        let profile = Arc::new(profile_of(|s| {
            add_square(s, 0.0, 0.0, 5.0);
            add_square(s, 50.0, 0.0, 3.0);
        }));
        let flat = run("patch", serde_json::json!({}), &[("profile", &profile)]);
        assert!(flat.warnings.is_empty(), "{:?}", flat.warnings);
        let sheet = body(&flat.part.expect("flat patch"));
        assert_eq!(sheet.faces().count(), 2);
        close(area(&sheet), 136.0, 1.0e-6);

        let domed = run("patch", serde_json::json!({"bulge": 2.0}), &[("profile", &profile)]);
        assert!(domed.part.is_ok());
        assert!(domed.warnings[0].contains("2 separate outlines"), "{:?}", domed.warnings);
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
