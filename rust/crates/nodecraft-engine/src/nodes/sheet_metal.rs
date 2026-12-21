//! Sheet Metal: base plate extrusion, bent edge flanges with K-factor bend
//! allowance, and unfolded 2D flat pattern generation with DXF export.
//!
//! Bend allowance follows the standard neutral-axis arc length formula:
//! `BA = (π / 180) * |bendAngle| * (bendRadius + kFactor * thickness)`.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

use nodecraft_solidcore::scx_make;
use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::units::Length;
use nodecraft_solidcore::scx_num::vector2d::Point2;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::{Brep, SolidBody};
use scx_boolean::BooleanOp;
use scx_dxf::{FileModel, Units, Version, WriteOptions, WrittenDxf, write_dxf};
use scx_planar::{Loop2, PlanarPath, Seg2};
use scx_sheetmetal::{BendRule, BodyFlat, FlatEdge, flatten, flatten_faces};
use scx_surface::Surface;

use super::{BuiltinNode, NodeView, PartEval};
use crate::data_eval::DataValue;
use crate::node_task::ExactNodeTask;
use crate::sketch::{Sketch, Vec2};
use crate::{Part, RequestIndex, SketchInstance, SketchOutput, contract_number, contract_text};

/// Summary report of a sheet-metal evaluation, including bend allowance and
/// unfolded flat-pattern dimensions / 2D loops for data-port consumers.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SheetMetalReport {
    pub mode: String,
    pub bend_allowance: f64,
    pub flat_width: Option<f64>,
    pub flat_height: Option<f64>,
    pub flat_loops: Vec<Vec<[f64; 2]>>,
}

impl SheetMetalReport {
    /// Convert computed sheet-metal metrics into typed data-port outputs
    /// (`"bendAllowance"` and `"flat"`).
    #[must_use]
    pub(crate) fn data_outputs(&self) -> HashMap<String, DataValue> {
        let mut out = HashMap::new();
        out.insert("bendAllowance".to_owned(), DataValue::Number(self.bend_allowance));
        if let (Some(w), Some(h)) = (self.flat_width, self.flat_height) {
            out.insert(
                "flat".to_owned(),
                DataValue::List(vec![DataValue::Number(w), DataValue::Number(h)]),
            );
        }
        out
    }
}

/// Compute sheet-metal bend allowance (mm):
/// `BA = (π / 180) * |bendAngle| * (bendRadius + kFactor * thickness)`.
///
/// Validates the K-factor through [`scx_sheetmetal::BendRule`] when in `[0, 1]`.
#[must_use]
pub(crate) fn compute_bend_allowance(
    bend_angle_deg: f64,
    bend_radius: f64,
    k_factor: f64,
    thickness: f64,
) -> f64 {
    let k = BendRule::new(k_factor).map_or(k_factor, BendRule::k);
    (PI / 180.0) * bend_angle_deg.abs() * (bend_radius + k * thickness)
}

/// Export closed 2D flat-pattern loops using [`scx_dxf::write_dxf`] (R2000,
/// layer `FLAT_PATTERN`, millimetre units `$INSUNITS = 4`).
pub(crate) fn flat_pattern_to_dxf_scx(loops: &[Vec<[f64; 2]>]) -> Result<WrittenDxf, String> {
    let mut built_loops: Vec<Loop2> = Vec::with_capacity(loops.len());
    for poly in loops {
        if poly.len() < 2 {
            continue;
        }
        let mut segs = Vec::with_capacity(poly.len());
        for idx in 0..poly.len() {
            let a = poly[idx];
            let b = poly[(idx + 1) % poly.len()];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            if dx * dx + dy * dy <= 1.0e-18 {
                continue;
            }
            segs.push(Seg2::Line { a: Point2::new(a[0], a[1]), b: Point2::new(b[0], b[1]) });
        }
        if !segs.is_empty() {
            built_loops.push(Loop2 { segs });
        }
    }
    let paths: Vec<PlanarPath<'_>> = built_loops.iter().map(PlanarPath::Closed).collect();
    let options = WriteOptions {
        version: Version::R2000,
        layer: "FLAT_PATTERN",
        file: FileModel::Complete,
        units: Units::from_code(4),
        ..WriteOptions::default()
    };
    write_dxf(&paths, &options).map_err(|error| format!("Sheet Metal DXF export failed: {error}"))
}

/// Export closed 2D flat-pattern loops to an ASCII DXF string (`LWPOLYLINE`
/// entities on layer `FLAT_PATTERN`).
#[must_use]
pub(crate) fn flat_pattern_to_dxf(loops: &[Vec<[f64; 2]>]) -> String {
    let mut dxf = String::new();
    dxf.push_str("0\nSECTION\n2\nHEADER\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n");
    dxf.push_str("0\nSECTION\n2\nENTITIES\n");
    for poly in loops {
        if poly.len() < 2 {
            continue;
        }
        dxf.push_str("0\nLWPOLYLINE\n8\nFLAT_PATTERN\n");
        dxf.push_str(&format!("90\n{}\n70\n1\n", poly.len()));
        for pt in poly {
            dxf.push_str(&format!("10\n{:.6}\n20\n{:.6}\n", pt[0], pt[1]));
        }
    }
    dxf.push_str("0\nENDSEC\n0\nEOF\n");
    dxf
}

const FLAT_DEVELOP_TARGET: f64 = 1.0e-3;

/// Flatten a sheet-metal B-rep using [`scx_sheetmetal::flatten`] /
/// [`scx_sheetmetal::flatten_faces`] with the neutral surface offset determined
/// by [`BendRule::new`] (`k_factor`) and `thickness`.
///
/// Returns the unfolded 2D boundary loops on success, or an error if the B-rep
/// is not a developable sheet-metal body (e.g., an unbent planar box).
pub(crate) fn flatten_sheet_brep(
    brep: &scx_brep::Brep,
    k_factor: f64,
    thickness: f64,
) -> Result<Vec<Vec<[f64; 2]>>, String> {
    let rule = BendRule::new(k_factor)
        .map_err(|error| format!("Sheet Metal: invalid K-factor {k_factor}: {error}"))?;
    if !thickness.is_finite() || thickness <= 0.0 {
        return Err("Sheet Metal: thickness must be positive and finite.".into());
    }
    let neutral_depth = -rule.k() * thickness;
    let is_open_sheet = !scx_stitch::open_edges(brep).is_empty();

    let all_faces: Vec<_> = brep.faces().collect();
    if all_faces.is_empty() {
        return Err("Sheet Metal: B-rep has no faces to flatten.".into());
    }

    let developed: Vec<BodyFlat> = if is_open_sheet {
        let face_ids: Vec<_> = all_faces.iter().map(|f| f.id()).collect();
        if face_ids.len() == 1 {
            vec![
                flatten(brep, face_ids[0], neutral_depth, FLAT_DEVELOP_TARGET).map_err(
                    |error| format!("Sheet Metal: scx_sheetmetal flatten failed: {error}"),
                )?,
            ]
        } else {
            flatten_faces(brep, &face_ids, neutral_depth, FLAT_DEVELOP_TARGET).map_err(|error| {
                format!("Sheet Metal: scx_sheetmetal flatten_faces failed: {error}")
            })?
        }
    } else {
        // For a closed solid, only attempt scx_sheetmetal flattening when curved
        // developable faces (cylinders, cones, or NURBS bends) are present; plain
        // planar boxes fall back to the parametric flange projection.
        let curved_faces: Vec<_> = all_faces
            .iter()
            .filter(|f| {
                matches!(f.surface(), Surface::Cylinder(_) | Surface::Cone(_) | Surface::Nurbs(_))
            })
            .map(|f| f.id())
            .collect();
        if curved_faces.is_empty() {
            return Err("Sheet Metal: solid has no developable bend faces.".into());
        }
        if curved_faces.len() == 1 {
            vec![
                flatten(brep, curved_faces[0], neutral_depth, FLAT_DEVELOP_TARGET).map_err(
                    |error| format!("Sheet Metal: scx_sheetmetal flatten failed: {error}"),
                )?,
            ]
        } else {
            flatten_faces(brep, &curved_faces, neutral_depth, FLAT_DEVELOP_TARGET)
                .or_else(|_| {
                    flatten(brep, curved_faces[0], neutral_depth, FLAT_DEVELOP_TARGET)
                        .map(|single| vec![single])
                })
                .map_err(|error| {
                    format!("Sheet Metal: scx_sheetmetal flatten_faces failed: {error}")
                })?
        }
    };

    let loops = extract_flat_loops(&developed);
    if loops.is_empty() {
        return Err("Sheet Metal: scx_sheetmetal produced no 2D flat loops.".into());
    }
    Ok(loops)
}

fn extract_flat_loops(flats: &[BodyFlat]) -> Vec<Vec<[f64; 2]>> {
    let mut loops = Vec::new();
    for body_flat in flats {
        for edge_loop in &body_flat.flat.loops {
            let mut pts: Vec<[f64; 2]> = Vec::new();
            for edge in edge_loop {
                append_flat_edge_points(edge, &mut pts);
            }
            if pts.len() >= 3 {
                // Drop closing duplicate if it matches the first vertex.
                if let (Some(&first), Some(&last)) = (pts.first(), pts.last()) {
                    let dx = first[0] - last[0];
                    let dy = first[1] - last[1];
                    if dx * dx + dy * dy <= 1.0e-14 {
                        pts.pop();
                    }
                }
                if pts.len() >= 3 {
                    loops.push(pts);
                }
            }
        }
    }
    loops
}

fn push_point_dedup(pts: &mut Vec<[f64; 2]>, p: Point2) {
    if !p.x.is_finite() || !p.y.is_finite() {
        return;
    }
    if let Some(&prev) = pts.last() {
        let dx = p.x - prev[0];
        let dy = p.y - prev[1];
        if dx * dx + dy * dy <= 1.0e-14 {
            return;
        }
    }
    pts.push([p.x, p.y]);
}

fn append_flat_edge_points(edge: &FlatEdge, pts: &mut Vec<[f64; 2]>) {
    match edge {
        FlatEdge::Line { start, end, .. } => {
            push_point_dedup(pts, *start);
            push_point_dedup(pts, *end);
        }
        FlatEdge::Arc { centre, start, end, sense, .. } => {
            let r = ((start.x - centre.x).hypot(start.y - centre.y)).max(1.0e-9);
            let a0 = (start.y - centre.y).atan2(start.x - centre.x);
            let a1 = (end.y - centre.y).atan2(end.x - centre.x);
            let mut sweep = a1 - a0;
            match sense {
                scx_num::frame::Sense::Forward => {
                    if sweep <= 0.0 {
                        sweep += std::f64::consts::TAU;
                    }
                }
                scx_num::frame::Sense::Reversed => {
                    if sweep >= 0.0 {
                        sweep -= std::f64::consts::TAU;
                    }
                }
            }
            let steps = ((sweep.abs() / (PI / 16.0)).ceil() as usize).clamp(2, 64);
            push_point_dedup(pts, *start);
            for i in 1..steps {
                let a = a0 + sweep * (i as f64) / (steps as f64);
                let (s, c) = a.sin_cos();
                push_point_dedup(pts, Point2::new(centre.x + r * c, centre.y + r * s));
            }
            push_point_dedup(pts, *end);
        }
        FlatEdge::Curve { curve, .. } => {
            let dom = curve.domain();
            let steps = 16usize;
            for i in 0..=steps {
                let t = dom.min() + (dom.max() - dom.min()) * (i as f64) / (steps as f64);
                if let Ok([x, y]) = curve.point(t, nodecraft_solidcore::scx_nurbs::Approach::Above)
                {
                    push_point_dedup(pts, Point2::new(x, y));
                }
            }
        }
        FlatEdge::Spans { spans, .. } => {
            for span in spans {
                push_point_dedup(pts, span.p[0]);
                push_point_dedup(pts, span.p[1]);
            }
        }
    }
}

fn loops_bounds(loops: &[Vec<[f64; 2]>]) -> Option<([f64; 2], [f64; 2])> {
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    let mut found = false;
    for poly in loops {
        for pt in poly {
            if pt[0].is_finite() && pt[1].is_finite() {
                lo[0] = lo[0].min(pt[0]);
                lo[1] = lo[1].min(pt[1]);
                hi[0] = hi[0].max(pt[0]);
                hi[1] = hi[1].max(pt[1]);
                found = true;
            }
        }
    }
    found.then_some((lo, hi))
}

fn try_flatten_part_with_scx(
    shape: Option<&Part>,
    k_factor: f64,
    thickness: f64,
) -> Option<(Vec<Vec<[f64; 2]>>, [f64; 2], [f64; 2])> {
    let part = shape?;
    let solids = part.realized_bodies().ok()?;
    let mut all_loops = Vec::new();
    for body in &solids {
        if let Ok(loops) = flatten_sheet_brep(body.brep().inner(), k_factor, thickness) {
            all_loops.extend(loops);
        }
    }
    let (lo, hi) = loops_bounds(&all_loops)?;
    Some((all_loops, lo, hi))
}

/// Analyze sheet-metal parameters and optional base geometry / profile to
/// produce a [`SheetMetalReport`] (used for data outputs and flat-pattern DXF).
pub(crate) fn analyze_sheet_metal(
    values: &serde_json::Value,
    shape: Option<&Part>,
    profile: Option<&SketchOutput>,
) -> Result<SheetMetalReport, String> {
    let mode = contract_text("sheetmetal", values, "mode").into_owned();
    let thickness = contract_number("sheetmetal", values, "thickness");
    let bend_radius = contract_number("sheetmetal", values, "bendRadius");
    let k_factor = contract_number("sheetmetal", values, "kFactor");
    let flange_length = contract_number("sheetmetal", values, "flangeLength");
    let bend_angle = contract_number("sheetmetal", values, "bendAngle");
    let edge_index = edge_slot(contract_number("sheetmetal", values, "edgeIndex"));

    let bend_allowance = compute_bend_allowance(bend_angle, bend_radius, k_factor, thickness);

    if mode == "flat" {
        if let Some((flat_loops, flat_min, flat_max)) =
            try_flatten_part_with_scx(shape, k_factor, thickness)
        {
            let flat_width = (flat_max[0] - flat_min[0]).max(0.0);
            let flat_height = (flat_max[1] - flat_min[1]).max(0.0);
            return Ok(SheetMetalReport {
                mode,
                bend_allowance,
                flat_width: Some(flat_width),
                flat_height: Some(flat_height),
                flat_loops,
            });
        }
        let footprint = footprint_xy(shape, profile)?;
        let (flat_min, flat_max) =
            unfolded_bounds(footprint, edge_index, flange_length + bend_allowance);
        let flat_width = (flat_max[0] - flat_min[0]).max(0.0);
        let flat_height = (flat_max[1] - flat_min[1]).max(0.0);
        let rect_loop = vec![
            [flat_min[0], flat_min[1]],
            [flat_max[0], flat_min[1]],
            [flat_max[0], flat_max[1]],
            [flat_min[0], flat_max[1]],
        ];
        Ok(SheetMetalReport {
            mode,
            bend_allowance,
            flat_width: Some(flat_width),
            flat_height: Some(flat_height),
            flat_loops: vec![rect_loop],
        })
    } else {
        Ok(SheetMetalReport {
            mode,
            bend_allowance,
            flat_width: None,
            flat_height: None,
            flat_loops: Vec::new(),
        })
    }
}

/// Registered for the `sheetmetal` contract id.
pub(crate) struct SheetMetalNode;

impl BuiltinNode for SheetMetalNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["sheetmetal"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let mode = contract_text("sheetmetal", node.values, "mode");
        let thickness = contract_number("sheetmetal", node.values, "thickness");
        let bend_radius = contract_number("sheetmetal", node.values, "bendRadius");
        let k_factor = contract_number("sheetmetal", node.values, "kFactor");
        let flange_length = contract_number("sheetmetal", node.values, "flangeLength");
        let bend_angle = contract_number("sheetmetal", node.values, "bendAngle");
        let edge_idx = edge_slot(contract_number("sheetmetal", node.values, "edgeIndex"));

        if !thickness.is_finite() || thickness <= 1.0e-4 {
            return Err("Sheet Metal: thickness must be positive and finite.".into());
        }
        if !bend_radius.is_finite() || bend_radius < 0.0 {
            return Err("Sheet Metal: bendRadius must be non-negative and finite.".into());
        }
        if !k_factor.is_finite() || !(0.0..=1.0).contains(&k_factor) {
            return Err("Sheet Metal: kFactor must be between 0 and 1.".into());
        }
        if !flange_length.is_finite() || flange_length <= 1.0e-4 {
            return Err("Sheet Metal: flangeLength must be positive and finite.".into());
        }
        if !bend_angle.is_finite() {
            return Err("Sheet Metal: bendAngle must be finite.".into());
        }

        let bend_allowance = compute_bend_allowance(bend_angle, bend_radius, k_factor, thickness);

        match mode.as_ref() {
            "base" => evaluate_base(thickness, ctx),
            "flange" => {
                evaluate_flange(thickness, bend_radius, flange_length, bend_angle, edge_idx, ctx)
            }
            "flat" => evaluate_flat(
                node,
                thickness,
                k_factor,
                flange_length,
                bend_allowance,
                edge_idx,
                ctx,
            ),
            other => Err(format!(
                "Sheet Metal: unsupported mode {other:?}; expected \"base\", \"flange\", or \"flat\"."
            )),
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

fn edge_slot(raw: f64) -> usize {
    if !raw.is_finite() || raw <= 0.0 { 0 } else { (raw.round() as usize) % 4 }
}

fn evaluate_base(thickness: f64, ctx: &mut dyn PartEval) -> Result<Part, String> {
    let Some(profile) = ctx.input_sketch("profile")? else {
        return Err("Sheet Metal (base): requires a connected profile sketch.".into());
    };

    let mut bodies = Vec::new();
    if profile.profiles.len() <= 1 {
        let brep = ctx
            .execute_warned(ExactNodeTask::ExtrudeSketch { output: profile, amount: thickness })?
            .output
            .into_brep()
            .ok_or_else(|| "Sheet Metal (base): sketch extrude returned no shape".to_owned())?;
        bodies.push(SolidBody::new(brep));
    } else {
        for sub_profile in &profile.profiles {
            let mut single = (*profile).clone();
            single.profiles = vec![sub_profile.clone()];
            let brep = ctx
                .execute_warned(ExactNodeTask::ExtrudeSketch {
                    output: Arc::new(single),
                    amount: thickness,
                })?
                .output
                .into_brep()
                .ok_or_else(|| "Sheet Metal (base): sketch extrude returned no shape".to_owned())?;
            bodies.push(SolidBody::new(brep));
        }
    }

    let mut part = Part::from_bodies(bodies);
    for inst in &mut part.bodies {
        inst.name = Some("Sheet Metal Base".to_owned());
    }
    Ok(part)
}

fn evaluate_flange(
    thickness: f64,
    bend_radius: f64,
    flange_length: f64,
    bend_angle_deg: f64,
    edge_idx: usize,
    ctx: &mut dyn PartEval,
) -> Result<Part, String> {
    let Some(shape_part) = ctx.input_part(&["shape"])? else {
        return Err("Sheet Metal (flange): requires a connected shape input.".into());
    };
    let solids = shape_part.realized_bodies()?;
    if solids.is_empty() {
        return Err("Sheet Metal (flange): shape input has no solid geometry.".into());
    }

    let (lo, hi) = bodies_bounds(&solids)
        .ok_or_else(|| "Sheet Metal (flange): shape input has no finite bounds.".to_owned())?;

    let dx = (hi[0] - lo[0]).max(0.0);
    let dy = (hi[1] - lo[1]).max(0.0);
    if dx <= 1.0e-5 || dy <= 1.0e-5 {
        return Err("Sheet Metal (flange): base shape has degenerate XY footprint.".into());
    }

    // Select one of the 4 outer perimeter edges:
    // 0 => +X, 1 => -X, 2 => +Y, 3 => -Y.
    // Right-handed local basis (u = outward, v = along edge, w = +Z) satisfies u × v = w.
    let (edge_start, u, _v, edge_span) = match edge_idx % 4 {
        0 => (Point3::new(hi[0], lo[1], lo[2]), Vec3::X, Vec3::Y, dy),
        1 => (Point3::new(lo[0], hi[1], lo[2]), -Vec3::X, -Vec3::Y, dy),
        2 => (Point3::new(hi[0], hi[1], lo[2]), Vec3::Y, -Vec3::X, dx),
        _ => (Point3::new(lo[0], lo[1], lo[2]), -Vec3::Y, Vec3::X, dx),
    };
    let w = Vec3::Z;

    let overlap = (thickness * 0.25).clamp(0.05, 0.25);
    let bend_zone = bend_radius.max(thickness * 0.5);

    // 1. Bend transition block extending from -overlap inside the base to +bend_zone.
    let trans_origin = edge_start - u * overlap;
    let trans_frame = Frame::new(trans_origin, w, u)
        .ok_or_else(|| "Sheet Metal (flange): degenerate transition frame.".to_owned())?;
    let trans_made = nodecraft_solidcore::with_cx(|cx| {
        scx_make::block(
            &trans_frame,
            [
                Length::from_mm(bend_zone + overlap),
                Length::from_mm(edge_span),
                Length::from_mm(thickness),
            ],
            cx,
        )
    })
    .map_err(|error| format!("Sheet Metal (flange): bend transition failed: {error}"))?;
    let trans_body = SolidBody::new(Brep::new(trans_made.body));

    // 2. Rotated flange plate pivoted around the mid-thickness bend hinge line.
    let theta = bend_angle_deg.to_radians();
    let (sin_t, cos_t) = theta.sin_cos();
    let u_flange = u * cos_t + w * sin_t;
    let w_flange = -u * sin_t + w * cos_t;

    let mid_hinge = edge_start + u * bend_zone + w * (thickness * 0.5);
    let flange_origin = mid_hinge - u_flange * overlap - w_flange * (thickness * 0.5);
    let flange_frame = Frame::new(flange_origin, w_flange, u_flange)
        .ok_or_else(|| "Sheet Metal (flange): degenerate flange frame.".to_owned())?;
    let flange_made = nodecraft_solidcore::with_cx(|cx| {
        scx_make::block(
            &flange_frame,
            [
                Length::from_mm(flange_length + overlap),
                Length::from_mm(edge_span),
                Length::from_mm(thickness),
            ],
            cx,
        )
    })
    .map_err(|error| format!("Sheet Metal (flange): flange plate failed: {error}"))?;
    let flange_body = SolidBody::new(Brep::new(flange_made.body));

    // Fuse transition + flange, then fuse onto base bodies (graceful fallback on union failure).
    let flange_assembly = try_union_pair(trans_body, flange_body);
    let combined = union_or_combine(solids, flange_assembly);

    let mut part = Part::from_bodies(combined);
    part.sketches = shape_part.sketches.clone();
    part.datums = shape_part.datums.clone();
    Ok(part)
}

fn evaluate_flat(
    node: NodeView<'_>,
    thickness: f64,
    k_factor: f64,
    flange_length: f64,
    bend_allowance: f64,
    edge_idx: usize,
    ctx: &mut dyn PartEval,
) -> Result<Part, String> {
    let shape_part = ctx.input_part(&["shape"])?;
    let profile_sketch = ctx.input_sketch("profile")?;
    if shape_part.is_none() && profile_sketch.is_none() {
        return Err(
            "Sheet Metal (flat): requires either a connected shape or profile sketch input.".into(),
        );
    }

    let (flat_loops, flat_min, flat_max) = if let Some(scx_flat) =
        try_flatten_part_with_scx(shape_part.as_deref(), k_factor, thickness)
    {
        scx_flat
    } else {
        let footprint = footprint_xy(shape_part.as_deref(), profile_sketch.as_deref())?;
        let (lo, hi) = unfolded_bounds(footprint, edge_idx, flange_length + bend_allowance);
        let rect = vec![[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]];
        (vec![rect], lo, hi)
    };
    let flat_w = (flat_max[0] - flat_min[0]).max(1.0e-4);
    let flat_h = (flat_max[1] - flat_min[1]).max(1.0e-4);

    // Build closed 2D flat-pattern sketch loop(s).
    let mut sketch = Sketch::new();
    for poly in &flat_loops {
        if poly.len() < 3 {
            continue;
        }
        let mut pt_ids = Vec::with_capacity(poly.len());
        for pt in poly {
            let id = sketch
                .add_point(Vec2::new(pt[0], pt[1]), None)
                .map_err(|e| format!("Sheet Metal (flat): sketch point: {e}"))?;
            pt_ids.push(id);
        }
        for i in 0..pt_ids.len() {
            let a = pt_ids[i];
            let b = pt_ids[(i + 1) % pt_ids.len()];
            sketch
                .add_line_pts(a, b, None)
                .map_err(|e| format!("Sheet Metal (flat): sketch line: {e}"))?;
        }
    }

    let flat_sketch = Arc::new(SketchOutput::new(sketch));
    ctx.publish_sketch(node, flat_sketch.clone());

    // Build a thin 2D preview solid of thickness `thickness.max(0.2)` on Z = [0, preview_t].
    let preview_t = thickness.max(0.2);
    let frame = Frame::new(Point3::new(flat_min[0], flat_min[1], 0.0), Vec3::Z, Vec3::X)
        .ok_or_else(|| "Sheet Metal (flat): degenerate preview frame.".to_owned())?;
    let made = nodecraft_solidcore::with_cx(|cx| {
        scx_make::block(
            &frame,
            [Length::from_mm(flat_w), Length::from_mm(flat_h), Length::from_mm(preview_t)],
            cx,
        )
    })
    .map_err(|error| format!("Sheet Metal (flat): preview solid failed: {error}"))?;

    let mut part = Part::from_bodies([SolidBody::new(Brep::new(made.body))]);
    if let Some(inst) = part.bodies.first_mut() {
        inst.name = Some("Sheet Metal Flat Pattern".to_owned());
    }
    part.sketches.push(SketchInstance {
        placement: nodecraft_exact::Placement::identity(),
        output: flat_sketch,
    });
    Ok(part)
}

fn bodies_bounds(bodies: &[SolidBody]) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut found = false;
    for body in bodies {
        if let Some((b_lo, b_hi)) = body.brep().bounds() {
            found = true;
            for axis in 0..3 {
                lo[axis] = lo[axis].min(b_lo[axis]);
                hi[axis] = hi[axis].max(b_hi[axis]);
            }
        }
    }
    if found && lo.iter().all(|v| v.is_finite()) && hi.iter().all(|v| v.is_finite()) {
        Some((lo, hi))
    } else {
        None
    }
}

fn footprint_xy(
    shape: Option<&Part>,
    profile: Option<&SketchOutput>,
) -> Result<([f64; 2], [f64; 2]), String> {
    if let Some(part) = shape {
        let solids = part.realized_bodies()?;
        if let Some((lo, hi)) = bodies_bounds(&solids) {
            return Ok(([lo[0], lo[1]], [hi[0], hi[1]]));
        }
    }
    if let Some(sketch_out) = profile {
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        let mut found = false;
        for (idx, curve) in sketch_out.sketch.curves.iter().enumerate() {
            if curve.construction || curve.centerline {
                continue;
            }
            for pt in sketch_out.sketch.polyline(idx) {
                let world = sketch_out.point(pt.x, pt.y);
                lo[0] = lo[0].min(world[0]);
                lo[1] = lo[1].min(world[1]);
                hi[0] = hi[0].max(world[0]);
                hi[1] = hi[1].max(world[1]);
                found = true;
            }
        }
        if found {
            return Ok((lo, hi));
        }
    }
    Err("Sheet Metal (flat): could not determine 2D base footprint from shape or profile.".into())
}

fn unfolded_bounds(
    (mut lo, mut hi): ([f64; 2], [f64; 2]),
    edge_idx: usize,
    extension: f64,
) -> ([f64; 2], [f64; 2]) {
    match edge_idx % 4 {
        0 => hi[0] += extension,
        1 => lo[0] -= extension,
        2 => hi[1] += extension,
        _ => lo[1] -= extension,
    }
    (lo, hi)
}

fn try_union_pair(a: SolidBody, b: SolidBody) -> Vec<SolidBody> {
    let outcome = nodecraft_solidcore::with_cx(|cx| {
        scx_boolean::boolean(a.brep().inner(), b.brep().inner(), BooleanOp::Union, cx)
    });
    match outcome {
        Ok(done) if done.body.faces().len() > 0 => {
            let carried = a.brep().carry_changes(done.body, &done.changes, &[b.brep()]);
            vec![SolidBody::new(carried)]
        }
        _ => vec![a, b],
    }
}

fn union_or_combine(mut base: Vec<SolidBody>, additions: Vec<SolidBody>) -> Vec<SolidBody> {
    for add in additions {
        let mut merged = false;
        for existing in &mut base {
            let outcome = nodecraft_solidcore::with_cx(|cx| {
                scx_boolean::boolean(
                    existing.brep().inner(),
                    add.brep().inner(),
                    BooleanOp::Union,
                    cx,
                )
            });
            if let Ok(done) = outcome
                && done.body.faces().len() > 0
            {
                let carried =
                    existing.brep().carry_changes(done.body, &done.changes, &[add.brep()]);
                *existing = SolidBody::new(carried);
                merged = true;
                break;
            }
        }
        if !merged {
            base.push(add);
        }
    }
    base
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestSheetMetalEval {
        shape: Option<Arc<Part>>,
        profile: Option<Arc<SketchOutput>>,
        published_sketch: Option<Arc<SketchOutput>>,
        warnings: Vec<String>,
    }

    impl PartEval for TestSheetMetalEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"shape") { Ok(self.shape.clone()) } else { Ok(None) }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in SheetMetalNode tests")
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

        fn publish_sketch(&mut self, _node: NodeView<'_>, sketch: Arc<SketchOutput>) {
            self.published_sketch = Some(sketch);
        }

        fn cached_brep(&mut self, _node: NodeView<'_>) -> Result<Arc<Brep>, String> {
            Err("unused".into())
        }

        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "sheetmetal-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, warnings: Vec<String>) {
            self.warnings.extend(warnings);
        }

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn rect_sketch(w: f64, h: f64) -> SketchOutput {
        let mut s = Sketch::new();
        let a = s.add_point(Vec2::new(0.0, 0.0), None).expect("a");
        let b = s.add_point(Vec2::new(w, 0.0), None).expect("b");
        let c = s.add_point(Vec2::new(w, h), None).expect("c");
        let d = s.add_point(Vec2::new(0.0, h), None).expect("d");
        s.add_line_pts(a, b, None).expect("ab");
        s.add_line_pts(b, c, None).expect("bc");
        s.add_line_pts(c, d, None).expect("cd");
        s.add_line_pts(d, a, None).expect("da");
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
    fn bend_allowance_formula_matches_neutral_axis_arc_length() {
        // BA = (pi/180) * 90 * (2.0 + 0.40 * 2.0) = (pi/2) * 2.8
        let ba = compute_bend_allowance(90.0, 2.0, 0.40, 2.0);
        let expected = (PI / 2.0) * 2.8;
        assert!((ba - expected).abs() < 1.0e-12, "ba={ba}, expected={expected}");

        // Negative bend angle uses absolute magnitude.
        let ba_neg = compute_bend_allowance(-90.0, 2.0, 0.40, 2.0);
        assert!((ba_neg - expected).abs() < 1.0e-12);
    }

    #[test]
    fn base_mode_extrudes_profile_by_thickness() {
        let profile = Arc::new(rect_sketch(60.0, 40.0));
        let mut ctx = TestSheetMetalEval {
            shape: None,
            profile: Some(profile),
            published_sketch: None,
            warnings: Vec::new(),
        };
        let values = serde_json::json!({
            "mode": "base",
            "thickness": 2.0,
            "bendRadius": 2.0,
            "kFactor": 0.40,
            "flangeLength": 25.0,
            "bendAngle": 90.0,
            "edgeIndex": 0.0
        });
        let view = NodeView::new("sm-base", "sheetmetal", &values, false);
        let part = SheetMetalNode.evaluate(view, &mut ctx).expect("base evaluate");
        assert_eq!(part.bodies.len(), 1);
        let vol = part_volume(&part);
        assert!((vol - 4_800.0).abs() < 5.0, "60x40x2 = 4800, got {vol}");
    }

    #[test]
    fn flange_mode_adds_bent_flange_and_increases_height_and_volume() {
        let base = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [60.0, 40.0, 2.0]));
        let base_vol = part_volume(&base);

        let mut ctx = TestSheetMetalEval {
            shape: Some(Arc::new(base)),
            profile: None,
            published_sketch: None,
            warnings: Vec::new(),
        };
        let values = serde_json::json!({
            "mode": "flange",
            "thickness": 2.0,
            "bendRadius": 2.0,
            "kFactor": 0.40,
            "flangeLength": 25.0,
            "bendAngle": 90.0,
            "edgeIndex": 0.0
        });
        let view = NodeView::new("sm-flange", "sheetmetal", &values, false);
        let flanged = SheetMetalNode.evaluate(view, &mut ctx).expect("flange evaluate");
        assert!(!flanged.bodies.is_empty());

        let flanged_vol = part_volume(&flanged);
        assert!(
            flanged_vol > base_vol + 1_500.0,
            "expected flange to add significant volume: base={base_vol}, flanged={flanged_vol}"
        );
        let solids = flanged.realized_bodies().expect("solids");
        let (_, hi) = bodies_bounds(&solids).expect("bounds");
        assert!(hi[2] > 20.0, "90° upward flange should raise Z max above 20 mm, got {}", hi[2]);
    }

    #[test]
    fn flat_mode_unfolds_footprint_with_bend_allowance_and_publishes_sketch() {
        let base = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [60.0, 40.0, 2.0]));
        let values = serde_json::json!({
            "mode": "flat",
            "thickness": 2.0,
            "bendRadius": 2.0,
            "kFactor": 0.40,
            "flangeLength": 25.0,
            "bendAngle": 90.0,
            "edgeIndex": 0.0
        });
        let ba = compute_bend_allowance(90.0, 2.0, 0.40, 2.0);
        let expected_w = 60.0 + 25.0 + ba;
        let expected_h = 40.0;

        let report = analyze_sheet_metal(&values, Some(&base), None).expect("flat report");
        assert!((report.bend_allowance - ba).abs() < 1.0e-9);
        assert!((report.flat_width.expect("width") - expected_w).abs() < 1.0e-3);
        assert!((report.flat_height.expect("height") - expected_h).abs() < 1.0e-3);
        let data = report.data_outputs();
        assert_eq!(data.get("bendAllowance"), Some(&DataValue::Number(ba)));
        assert_eq!(
            data.get("flat"),
            Some(&DataValue::List(vec![
                DataValue::Number(report.flat_width.unwrap()),
                DataValue::Number(report.flat_height.unwrap()),
            ]))
        );

        let mut ctx = TestSheetMetalEval {
            shape: Some(Arc::new(base)),
            profile: None,
            published_sketch: None,
            warnings: Vec::new(),
        };
        let view = NodeView::new("sm-flat", "sheetmetal", &values, false);
        let flat_part = SheetMetalNode.evaluate(view, &mut ctx).expect("flat evaluate");
        assert_eq!(flat_part.bodies.len(), 1);
        assert_eq!(flat_part.sketches.len(), 1);
        assert!(ctx.published_sketch.is_some());

        let solids = flat_part.realized_bodies().expect("flat solids");
        let (lo, hi) = bodies_bounds(&solids).expect("flat bounds");
        assert!(((hi[0] - lo[0]) - expected_w).abs() < 1.0e-4);
        assert!(((hi[1] - lo[1]) - expected_h).abs() < 1.0e-4);
    }

    #[test]
    fn flat_pattern_dxf_export_contains_header_polyline_and_eof() {
        let loops = vec![vec![[0.0, 0.0], [89.398224, 0.0], [89.398224, 40.0], [0.0, 40.0]]];
        let dxf = flat_pattern_to_dxf(&loops);
        assert!(dxf.contains("SECTION\n2\nHEADER"));
        assert!(dxf.contains("SECTION\n2\nENTITIES"));
        assert!(dxf.contains("LWPOLYLINE\n8\nFLAT_PATTERN"));
        assert!(dxf.contains("89.398224"));
        assert!(dxf.ends_with("0\nEOF\n"));
    }

    #[test]
    fn scx_sheetmetal_flattens_cylindrical_sheet_with_k_factor_and_writes_scx_dxf() {
        let radius = 20.0;
        let height = 30.0;
        let thickness = 2.0;
        let k_factor = 0.40;
        let cyl = nodecraft_solidcore::with_cx(|cx| {
            scx_make::cylinder(&Frame::WORLD, Length::from_mm(radius), Length::from_mm(height), cx)
        })
        .expect("cylinder");
        let part = Part::from_brep(Brep::new(cyl.body));

        let values = serde_json::json!({
            "mode": "flat",
            "thickness": thickness,
            "bendRadius": 2.0,
            "kFactor": k_factor,
            "flangeLength": 25.0,
            "bendAngle": 90.0,
            "edgeIndex": 0.0
        });
        let report = analyze_sheet_metal(&values, Some(&part), None).expect("scx flat report");
        let expected_circumference = 2.0 * PI * (radius - k_factor * thickness);
        let w = report.flat_width.expect("flat width");
        let h = report.flat_height.expect("flat height");
        assert!(
            (w - expected_circumference).abs() < 1.0e-2,
            "expected neutral circumference ≈ {expected_circumference}, got {w}"
        );
        assert!((h - height).abs() < 1.0e-2, "expected height ≈ {height}, got {h}");
        assert!(!report.flat_loops.is_empty());

        let written = flat_pattern_to_dxf_scx(&report.flat_loops).expect("scx_dxf write");
        assert_eq!(written.counts.polylines, 1);
        assert!(written.text.contains("AC1015"));
        assert!(written.text.contains("FLAT_PATTERN"));
        assert!(written.text.contains("LWPOLYLINE"));
        assert!(written.text.contains("$INSUNITS"));
    }
}
