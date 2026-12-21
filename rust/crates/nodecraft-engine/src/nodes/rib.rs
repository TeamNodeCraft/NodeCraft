//! Rib: builds a structural stiffening rib from a 2D curve profile and fuses
//! it to an optional target solid.
//!
//! For closed profile loops, offsets outward and inward by `±thickness * 0.5`
//! and extrudes the resulting wall to `height`. For open curves (lines, arcs,
//! splines), thickens each curve in 2D by `±thickness * 0.5` into a closed
//! strip and extrudes to `height`. If `shape` is connected, unions the rib
//! with `shape`, falling back to combining when disjoint.

use std::sync::Arc;

use nodecraft_solidcore::scx_num::math::Affine;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::{Brep, SolidBody};
use scx_boolean::BooleanOp;

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::ExactNodeTask;
use crate::sketch::{CurveKind, Sketch, Vec2, sample_curve};
use crate::{Part, RequestIndex, SketchOutput, contract_number};

/// Registered for the `rib` contract id.
pub(crate) struct RibNode;

impl BuiltinNode for RibNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["rib"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(profile_sketch) = ctx.input_sketch("profile")? else {
            return Err("Rib requires a profile sketch input".into());
        };
        let shape_part = ctx.input_part(&["shape"])?;

        let thickness = contract_number("rib", node.values, "thickness");
        let height = contract_number("rib", node.values, "height");

        if !thickness.is_finite() || thickness <= 1.0e-4 {
            return Err("Rib: thickness must be positive.".into());
        }
        if !height.is_finite() || height <= 1.0e-4 {
            return Err("Rib: height must be positive.".into());
        }

        let rib_bodies = build_rib_bodies(&profile_sketch, thickness, height, ctx)?;
        if rib_bodies.is_empty() {
            return Err("Rib: profile sketch produced no valid rib geometry.".into());
        }

        // Fuse overlapping/touching rib segments with each other first.
        let mut iter = rib_bodies.into_iter();
        let first_rib = iter.next().expect("non-empty rib bodies");
        let fused_ribs = union_or_combine(vec![first_rib], iter.collect());

        if let Some(shape) = shape_part {
            let base_bodies = shape.realized_bodies()?;
            let combined = if base_bodies.is_empty() {
                fused_ribs
            } else {
                union_or_combine(base_bodies, fused_ribs)
            };
            let mut result = Part::from_bodies(combined);
            result.sketches = shape.sketches.clone();
            result.datums = shape.datums.clone();
            Ok(result)
        } else {
            Ok(Part::from_bodies(fused_ribs))
        }
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        6
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "profile"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape")
            .map(<[String]>::to_vec)
            .or_else(|| Some(vec![node.id.to_owned()]))
    }
}

fn build_rib_bodies(
    profile_sketch: &SketchOutput,
    thickness: f64,
    height: f64,
    ctx: &mut dyn PartEval,
) -> Result<Vec<SolidBody>, String> {
    let half_t = thickness * 0.5;
    let mut bodies = Vec::new();

    if !profile_sketch.profiles.is_empty() {
        // Closed loops: offset outward by +half_t and subtract inward offset (-half_t).
        let outer_vals = serde_json::json!({ "distance": half_t, "cornerRadius": 0.0 });
        let inner_vals = serde_json::json!({ "distance": -half_t, "cornerRadius": 0.0 });
        let outer_sketch = super::offsetcurve::evaluate_offset_sketch(profile_sketch, &outer_vals)?;
        let inner_sketch = super::offsetcurve::evaluate_offset_sketch(profile_sketch, &inner_vals)?;

        let mut outer_bodies = extrude_all_profiles(&outer_sketch, height, ctx)?;
        let inner_bodies = extrude_all_profiles(&inner_sketch, height + 2.0, ctx)?;

        if inner_bodies.is_empty() {
            bodies.extend(outer_bodies);
        } else {
            let shifted_inners: Vec<SolidBody> = inner_bodies
                .into_iter()
                .map(|b| translate_brep_z(b.brep().clone(), -1.0).map(SolidBody::new))
                .collect::<Result<Vec<_>, _>>()?;
            for outer in &mut outer_bodies {
                let mut current = outer.clone();
                for inner in &shifted_inners {
                    if !aabb_touches(&current, inner, 1.0e-3) {
                        continue;
                    }
                    let done = nodecraft_solidcore::with_cx(|cx| {
                        scx_boolean::boolean(
                            current.brep().inner(),
                            inner.brep().inner(),
                            BooleanOp::Subtract,
                            cx,
                        )
                    })
                    .map_err(|error| format!("Rib closed-loop wall subtract failed: {error}"))?;
                    if done.body.faces().len() > 0 {
                        let carried =
                            current.brep().carry_changes(done.body, &done.changes, &[inner.brep()]);
                        current = SolidBody::new(carried);
                    }
                }
                bodies.push(current);
            }
        }
        return Ok(bodies);
    }

    // Open curves: thicken each non-construction curve by ±half_t into a closed 2D strip.
    let sketch = &profile_sketch.sketch;
    let matrix = profile_sketch.matrix();

    for (curve_idx, curve) in sketch.curves.iter().enumerate() {
        if curve.construction || curve.centerline {
            continue;
        }
        match &curve.kind {
            CurveKind::Circle { c, r } => {
                let Some(center) = sketch.point(*c) else {
                    continue;
                };
                let mut s = Sketch::new();
                s.add_circle(center, r + half_t, None, None)
                    .map_err(|e| format!("Rib outer circle: {e}"))?;
                if *r > half_t + 1.0e-3 {
                    s.add_circle(center, r - half_t, None, None)
                        .map_err(|e| format!("Rib inner circle: {e}"))?;
                }
                let out = SketchOutput::new(s).with_affine(matrix);
                bodies.extend(extrude_all_profiles(&out, height, ctx)?);
            }
            CurveKind::Line { a, b } => {
                let (Some(pa), Some(pb)) = (sketch.point(*a), sketch.point(*b)) else {
                    continue;
                };
                if let Some(strip) = ribbon_sketch_from_polyline(&[pa, pb], half_t) {
                    let out = SketchOutput::new(strip).with_affine(matrix);
                    bodies.extend(extrude_all_profiles(&out, height, ctx)?);
                }
            }
            CurveKind::Arc { .. } | CurveKind::Spline { .. } | CurveKind::Ellipse { .. } => {
                let pts = sample_curve(sketch, curve_idx, 24);
                if let Some(strip) = ribbon_sketch_from_polyline(&pts, half_t) {
                    let out = SketchOutput::new(strip).with_affine(matrix);
                    bodies.extend(extrude_all_profiles(&out, height, ctx)?);
                }
            }
        }
    }

    Ok(bodies)
}

fn extrude_all_profiles(
    sketch: &SketchOutput,
    height: f64,
    ctx: &mut dyn PartEval,
) -> Result<Vec<SolidBody>, String> {
    let mut out = Vec::with_capacity(sketch.profiles.len());
    for profile in &sketch.profiles {
        let mut single = sketch.clone();
        single.profiles = vec![profile.clone()];
        let brep = ctx
            .execute_warned(ExactNodeTask::ExtrudeSketch {
                output: Arc::new(single),
                amount: height,
            })?
            .output
            .into_brep()
            .ok_or_else(|| "Rib: sketch extrude returned no shape".to_owned())?;
        out.push(SolidBody::new(brep));
    }
    Ok(out)
}

/// Thicken an open polyline by `±half_t` into a closed CCW 2D polygon `Sketch`.
fn ribbon_sketch_from_polyline(raw_pts: &[Vec2], half_t: f64) -> Option<Sketch> {
    // Drop consecutive near-duplicate points.
    let mut pts: Vec<Vec2> = Vec::with_capacity(raw_pts.len());
    for &p in raw_pts {
        if pts.last().is_none_or(|prev| prev.dist(p) > 1.0e-6) {
            pts.push(p);
        }
    }
    if pts.len() < 2 {
        return None;
    }

    // Unit left normal for each segment.
    let seg_count = pts.len() - 1;
    let mut seg_normals: Vec<Vec2> = Vec::with_capacity(seg_count);
    for i in 0..seg_count {
        let d = pts[i + 1] - pts[i];
        let len = d.length();
        if len <= 1.0e-9 {
            return None;
        }
        seg_normals.push(Vec2::new(-d.y / len, d.x / len));
    }

    let miter_cap = half_t * 2.5;
    let mut offsets: Vec<Vec2> = Vec::with_capacity(pts.len());
    offsets.push(seg_normals[0] * half_t);
    for i in 1..(pts.len() - 1) {
        let n0 = seg_normals[i - 1];
        let n1 = seg_normals[i];
        let bisector = n0 + n1;
        let b_len = bisector.length();
        if b_len > 1.0e-6 {
            let unit_b = Vec2::new(bisector.x / b_len, bisector.y / b_len);
            let denom = (unit_b.x * n1.x + unit_b.y * n1.y).max(0.25);
            let mag = (half_t / denom).min(miter_cap);
            offsets.push(unit_b * mag);
        } else {
            offsets.push(n1 * half_t);
        }
    }
    offsets.push(seg_normals[seg_count - 1] * half_t);

    // Build CCW closed polygon: right side forward, then left side backward.
    let mut poly: Vec<Vec2> = Vec::with_capacity(pts.len() * 2);
    for (p, off) in pts.iter().zip(&offsets) {
        poly.push(*p - *off);
    }
    for (p, off) in pts.iter().zip(&offsets).rev() {
        poly.push(*p + *off);
    }

    if poly.len() < 3 {
        return None;
    }

    let mut sketch = Sketch::new();
    let mut ids = Vec::with_capacity(poly.len());
    for p in &poly {
        ids.push(sketch.add_point(*p, None).ok()?);
    }
    for i in 0..ids.len() {
        let next = (i + 1) % ids.len();
        sketch.add_line_pts(ids[i], ids[next], None).ok()?;
    }
    Some(sketch)
}

fn aabb_touches(a: &SolidBody, b: &SolidBody, tol: f64) -> bool {
    let (Some((alo, ahi)), Some((blo, bhi))) = (a.brep().bounds(), b.brep().bounds()) else {
        return true;
    };
    alo[0] - tol <= bhi[0]
        && blo[0] - tol <= ahi[0]
        && alo[1] - tol <= bhi[1]
        && blo[1] - tol <= ahi[1]
        && alo[2] - tol <= bhi[2]
        && blo[2] - tol <= ahi[2]
}

fn union_or_combine(mut targets: Vec<SolidBody>, additions: Vec<SolidBody>) -> Vec<SolidBody> {
    for add in additions {
        let mut merged = false;
        for target in &mut targets {
            if !aabb_touches(target, &add, 1.0e-3) {
                continue;
            }
            let result = nodecraft_solidcore::with_cx(|cx| {
                scx_boolean::boolean(
                    target.brep().inner(),
                    add.brep().inner(),
                    BooleanOp::Union,
                    cx,
                )
            });
            if let Ok(done) = result
                && done.body.faces().len() > 0
            {
                let carried = target.brep().carry_changes(done.body, &done.changes, &[add.brep()]);
                *target = SolidBody::new(carried);
                merged = true;
                break;
            }
        }
        if !merged {
            targets.push(add);
        }
    }
    targets
}

fn translate_brep_z(brep: Brep, dz: f64) -> Result<Brep, String> {
    if dz.abs() <= 1.0e-12 {
        return Ok(brep);
    }
    let doc = nodecraft_kernel_profile::document();
    let affine = Affine::from_axes(Vec3::X, Vec3::Y, Vec3::Z, Point3::new(0.0, 0.0, dz));
    let mut draft = brep.inner().edit();
    draft.transform(&affine, &doc).map_err(|error| error.to_string())?;
    let (shifted, _) = draft.finish(&doc).map_err(|error| error.to_string())?;
    Ok(brep.with_inner(shifted))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestRibEval {
        shape: Option<Arc<Part>>,
        profile: Option<Arc<SketchOutput>>,
        warnings: Vec<String>,
    }

    impl PartEval for TestRibEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"shape") { Ok(self.shape.clone()) } else { Ok(None) }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in RibNode tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            match port {
                "shape" if self.shape.is_some() => InputState::Active,
                "profile" if self.profile.is_some() => InputState::Active,
                _ => InputState::Unconnected,
            }
        }

        fn union_run(&mut self, _node: NodeView<'_>) -> Option<UnionRun> {
            None
        }

        fn input_parts(&mut self, _port: &str) -> Vec<Result<Arc<Part>, String>> {
            Vec::new()
        }

        fn input_sketch(&mut self, port: &str) -> Result<Option<Arc<SketchOutput>>, String> {
            if port == "profile" { Ok(self.profile.clone()) } else { Ok(None) }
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
            crate::node_task::execute_exact(task, "rib-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, warnings: Vec<String>) {
            self.warnings.extend(warnings);
        }

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn line_sketch(x0: f64, y0: f64, x1: f64, y1: f64) -> SketchOutput {
        let mut s = Sketch::new();
        let a = s.add_point(Vec2::new(x0, y0), None).expect("a");
        let b = s.add_point(Vec2::new(x1, y1), None).expect("b");
        s.add_line_pts(a, b, None).expect("ab");
        SketchOutput::new(s)
    }

    fn part_volume(part: &Part) -> f64 {
        part.realized_bodies()
            .expect("realized bodies")
            .iter()
            .map(|b| nodecraft_layers::kernel_volume(b.brep()).expect("volume"))
            .sum()
    }

    #[test]
    fn rib_builds_expected_thickness_and_height_and_fuses_onto_base_plate() {
        let profile = Arc::new(line_sketch(-15.0, 0.0, 15.0, 0.0));
        let values = serde_json::json!({ "thickness": 3.0, "height": 10.0 });
        let view = NodeView::new("rib-1", "rib", &values, false);

        // Standalone rib: 30 x 3 x 10 = 900 mm^3.
        let mut ctx_solo =
            TestRibEval { shape: None, profile: Some(profile.clone()), warnings: Vec::new() };
        let solo = RibNode.evaluate(view, &mut ctx_solo).expect("standalone rib");
        assert_eq!(solo.bodies.len(), 1);
        let (lo, hi) = solo.bodies[0].body.brep().bounds().expect("rib bounds");
        assert!((hi[0] - lo[0] - 30.0).abs() < 1.0e-4, "length = {}", hi[0] - lo[0]);
        assert!((hi[1] - lo[1] - 3.0).abs() < 1.0e-4, "thickness = {}", hi[1] - lo[1]);
        assert!((hi[2] - lo[2] - 10.0).abs() < 1.0e-4, "height = {}", hi[2] - lo[2]);
        let solo_vol = part_volume(&solo);
        assert!((solo_vol - 900.0).abs() < 1.0, "solo rib volume = {solo_vol}");

        // Fuse onto a 40 x 40 x 4 base plate at z = [0, 4] (rib spans z = [0, 10],
        // overlapping z = [0, 4] and protruding 6 mm above).
        let plate = Part::from_brep(crate::scx_test_box([-20.0, -20.0, 0.0], [40.0, 40.0, 4.0]));
        let mut ctx_fused = TestRibEval {
            shape: Some(Arc::new(plate)),
            profile: Some(profile),
            warnings: Vec::new(),
        };
        let fused = RibNode.evaluate(view, &mut ctx_fused).expect("fused rib");
        assert_eq!(fused.bodies.len(), 1, "rib should fuse cleanly into one solid with base plate");
        let expected_vol = 40.0 * 40.0 * 4.0 + 30.0 * 3.0 * 6.0;
        let fused_vol = part_volume(&fused);
        assert!(
            (fused_vol - expected_vol).abs() < 2.0,
            "fused volume = {fused_vol}, expected ~{expected_vol}"
        );
    }
}
