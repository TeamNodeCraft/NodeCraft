//! Tube Bend: sweeps a hollow or solid circular tube along a 3D path (sketch,
//! spline, or helix), computes centerline cut length and LRA (Length, Rotation,
//! Angle) bend records, and validates minimum centerline bend radius (CLR).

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

/// Minimum turn angle (degrees) at an interior vertex to register as a bend.
const MIN_BEND_ANGLE_DEG: f64 = 1.0;

/// One detected bend along a bent tube centerline in LRA (Length, Rotation,
/// Angle) format.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct BendRecord {
    /// Straight feed length (mm) from the start or previous bend.
    pub length: f64,
    /// Dihedral rotation (degrees) relative to the previous bend plane.
    pub rotation_deg: f64,
    /// Bend turn angle (degrees).
    pub angle_deg: f64,
    /// Estimated local centerline bend radius (mm).
    pub radius: f64,
    /// True when `radius < minBendRadius`.
    pub violates_min_clr: bool,
}

/// Complete centerline and bend-table analysis for a [`TubeBendNode`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TubeBendAnalysis {
    pub cut_length: f64,
    pub bends: Vec<BendRecord>,
    pub min_detected_radius: f64,
    pub valid: bool,
    pub warnings: Vec<String>,
}

impl TubeBendAnalysis {
    /// Convert computed tube-bend metrics into typed data-port outputs
    /// (`"cutLength"`, `"bends"`, and `"valid"`).
    #[must_use]
    pub(crate) fn data_outputs(&self) -> HashMap<String, DataValue> {
        let mut out = HashMap::new();
        out.insert("cutLength".to_owned(), DataValue::Number(self.cut_length));
        out.insert(
            "bends".to_owned(),
            DataValue::List(self.bends.iter().map(|b| DataValue::Number(b.angle_deg)).collect()),
        );
        out.insert("valid".to_owned(), DataValue::Bool(self.valid));
        out
    }
}

/// Registered for the `tubebend` contract id.
pub(crate) struct TubeBendNode;

impl BuiltinNode for TubeBendNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["tubebend"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let path = ctx
            .input_sketch("path")?
            .ok_or_else(|| format!("Tube Bend {}: requires a connected path sketch.", node.id))?;

        let outer_diameter = contract_number("tubebend", node.values, "outerDiameter");
        let wall_thickness = contract_number("tubebend", node.values, "wallThickness");
        let min_bend_radius = contract_number("tubebend", node.values, "minBendRadius");

        if !outer_diameter.is_finite() || outer_diameter <= 1.0e-4 {
            return Err("Tube Bend: outerDiameter must be positive and finite.".into());
        }
        if !wall_thickness.is_finite() || wall_thickness < 0.0 {
            return Err("Tube Bend: wallThickness must be non-negative and finite.".into());
        }
        if !min_bend_radius.is_finite() || min_bend_radius < 0.0 {
            return Err("Tube Bend: minBendRadius must be non-negative and finite.".into());
        }

        let pts = extract_path_polyline_3d(&path)?;
        let analysis = analyze_tube_bends(&pts, min_bend_radius);
        if !analysis.warnings.is_empty() {
            ctx.warn(analysis.warnings.clone());
        }

        let outer_radius = outer_diameter * 0.5;
        let effective_wall =
            if wall_thickness > 1.0e-6 && wall_thickness * 2.0 < outer_diameter - 1.0e-6 {
                wall_thickness
            } else {
                0.0
            };

        let pts_for_task = pts.clone();
        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let body = build_tube_solid(kernel, &pts_for_task, outer_radius, effective_wall)?;
            Ok(TaskResult::from(NodeOutput::Shape(body)))
        }))?;
        if !result.warnings.is_empty() {
            ctx.warn(result.warnings);
        }
        let body = result
            .output
            .into_shape()
            .ok_or_else(|| "Tube Bend task returned no shape".to_owned())?;

        let mut part = Part::from_bodies([body]);
        if let Some(inst) = part.bodies.first_mut() {
            inst.name = Some("Bent Tube".to_owned());
        }
        Ok(part)
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        6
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
        return Err("Tube Bend path contains no curve geometry.".into());
    }

    let chained = chain_polylines(segments);
    if chained.len() < 2 {
        return Err("Tube Bend path has fewer than two distinct points.".into());
    }
    Ok(chained)
}

/// Analyze centerline cut length, interior bends (LRA records), and minimum
/// bend radius compliance against `min_bend_radius`.
#[must_use]
pub(crate) fn analyze_tube_bends(pts: &[[f64; 3]], min_bend_radius: f64) -> TubeBendAnalysis {
    let mut cut_length = 0.0_f64;
    for pair in pts.windows(2) {
        cut_length += dist3(pair[0], pair[1]);
    }

    let mut bends = Vec::new();
    let mut min_detected_radius = f64::INFINITY;
    let mut feed_since_last = 0.0_f64;
    let mut prev_bend_normal: Option<[f64; 3]> = None;

    if pts.len() >= 2 {
        feed_since_last = dist3(pts[0], pts[1]);
    }

    for i in 1..pts.len().saturating_sub(1) {
        let p0 = pts[i - 1];
        let p1 = pts[i];
        let p2 = pts[i + 1];

        let v_in = sub3(p1, p0);
        let v_out = sub3(p2, p1);
        let l_in = len3(v_in);
        let l_out = len3(v_out);
        if l_in <= 1.0e-7 || l_out <= 1.0e-7 {
            feed_since_last += l_out;
            continue;
        }

        let d_in = scale3(v_in, 1.0 / l_in);
        let d_out = scale3(v_out, 1.0 / l_out);
        let cos_theta = dot3(d_in, d_out).clamp(-1.0, 1.0);
        let theta_rad = cos_theta.acos();
        let theta_deg = theta_rad.to_degrees();

        if theta_deg > MIN_BEND_ANGLE_DEG {
            let radius = local_bend_radius(p0, p1, p2, l_in, l_out, theta_rad);
            min_detected_radius = min_detected_radius.min(radius);

            let bend_normal = normalize3(cross3(d_in, d_out));
            let rotation_deg = match (prev_bend_normal, bend_normal) {
                (Some(n_prev), Some(n_curr)) => {
                    let cos_rot = dot3(n_prev, n_curr).clamp(-1.0, 1.0);
                    let sin_rot = dot3(cross3(n_prev, n_curr), d_in);
                    sin_rot.atan2(cos_rot).to_degrees()
                }
                _ => 0.0,
            };
            if let Some(n_curr) = bend_normal {
                prev_bend_normal = Some(n_curr);
            }

            let violates = radius < min_bend_radius - 1.0e-6;
            bends.push(BendRecord {
                length: feed_since_last,
                rotation_deg,
                angle_deg: theta_deg,
                radius,
                violates_min_clr: violates,
            });
            feed_since_last = l_out;
        } else {
            feed_since_last += l_out;
        }
    }

    let valid = bends.iter().all(|b| !b.violates_min_clr);
    let mut warnings = Vec::new();
    if !valid {
        warnings.push(format!(
            "Tube Bend: minimum bend radius {min_detected_radius:.2} mm is below minBendRadius ({min_bend_radius:.2} mm)."
        ));
    }

    TubeBendAnalysis { cut_length, bends, min_detected_radius, valid, warnings }
}

fn local_bend_radius(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    a: f64,
    b: f64,
    theta_rad: f64,
) -> f64 {
    let c = dist3(p0, p2);
    let area = 0.5 * len3(cross3(sub3(p1, p0), sub3(p2, p0)));
    if area > 1.0e-9 * a * b {
        (a * b * c) / (4.0 * area)
    } else {
        let half_tan = (0.5 * theta_rad).tan().max(1.0e-6);
        0.5 * a.min(b) / half_tan
    }
}

fn build_tube_solid(
    kernel: &mut crate::kernel_pool::Kernel,
    pts: &[[f64; 3]],
    outer_radius: f64,
    wall_thickness: f64,
) -> Result<SolidBody, String> {
    if pts.len() < 2 {
        return Err("Tube Bend: path requires at least two distinct points.".into());
    }

    let max_turn = max_turn_angle_deg(pts);
    // Sharp polylines with few segments use exact segment cylinders + corner spheres;
    // smooth curves use parallel-transport circular lofting.
    if pts.len() <= 16 && (max_turn > 20.0 || pts.len() == 2) {
        build_segmented_tube(pts, outer_radius, wall_thickness)
    } else {
        build_swept_tube(kernel, pts, outer_radius, wall_thickness)
    }
}

fn build_segmented_tube(
    pts: &[[f64; 3]],
    outer_radius: f64,
    wall_thickness: f64,
) -> Result<SolidBody, String> {
    let outer = build_polyline_cylinders_and_elbows(pts, outer_radius, 0.0)?;
    if wall_thickness <= 1.0e-6 {
        return Ok(outer);
    }

    let inner_radius = (outer_radius - wall_thickness).max(1.0e-4);
    let end_ext = (outer_radius * 0.5).clamp(0.5, 2.0);
    let inner = build_polyline_cylinders_and_elbows(pts, inner_radius, end_ext)?;

    let cut = nodecraft_solidcore::with_cx(|cx| {
        scx_boolean::boolean(outer.brep().inner(), inner.brep().inner(), BooleanOp::Subtract, cx)
    });
    match cut {
        Ok(done) if done.body.faces().len() > 0 => {
            let carried = outer.brep().carry_changes(done.body, &done.changes, &[inner.brep()]);
            Ok(SolidBody::new(carried))
        }
        // Graceful fallback to solid outer tube if hollow subtract fails on a tight elbow.
        _ => Ok(outer),
    }
}

fn build_polyline_cylinders_and_elbows(
    pts: &[[f64; 3]],
    radius: f64,
    end_extension: f64,
) -> Result<SolidBody, String> {
    let mut work = pts.to_vec();
    if end_extension > 1.0e-6 && work.len() >= 2 {
        if let Some(d0) = normalize3(sub3(work[1], work[0])) {
            work[0] = sub3(work[0], scale3(d0, end_extension));
        }
        let last = work.len() - 1;
        if let Some(d1) = normalize3(sub3(work[last], work[last - 1])) {
            work[last] = add3(work[last], scale3(d1, end_extension));
        }
    }

    let mut acc: Option<SolidBody> = None;

    for pair in work.windows(2) {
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
            .ok_or_else(|| "Tube Bend: degenerate cylinder frame.".to_owned())?
            .as_vec();
        let frame = Frame::new(Point3::new(pair[0][0], pair[0][1], pair[0][2]), dir, x_axis)
            .ok_or_else(|| "Tube Bend: invalid cylinder frame.".to_owned())?;
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::cylinder(&frame, Length::from_mm(radius), Length::from_mm(seg_len), cx)
        })
        .map_err(|e| format!("Tube Bend cylinder failed: {e}"))?;
        let cyl = SolidBody::new(Brep::new(made.body));
        acc = Some(match acc {
            None => cyl,
            Some(prev) => union_solids(prev, cyl),
        });
    }

    // Add elbow spheres at interior vertices to bridge turns cleanly.
    for p in &work[1..work.len().saturating_sub(1)] {
        let frame = Frame::new(Point3::new(p[0], p[1], p[2]), Vec3::Z, Vec3::X)
            .ok_or_else(|| "Tube Bend: invalid elbow sphere frame.".to_owned())?;
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::sphere(&frame, Length::from_mm(radius), cx)
        })
        .map_err(|e| format!("Tube Bend elbow sphere failed: {e}"))?;
        let elbow = SolidBody::new(Brep::new(made.body));
        acc = Some(match acc {
            None => elbow,
            Some(prev) => union_solids(prev, elbow),
        });
    }

    acc.ok_or_else(|| "Tube Bend: path produced no solid segments.".to_owned())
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

fn build_swept_tube(
    kernel: &mut crate::kernel_pool::Kernel,
    pts: &[[f64; 3]],
    outer_radius: f64,
    wall_thickness: f64,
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

    let outer_stations: Vec<Affine> =
        frames.iter().map(|&f| station_affine(f, outer_radius)).collect();
    let outer_brep = crate::scx_ops::sweep_profile_stations(kernel, &unit_circle, &outer_stations)
        .map_err(|error| format!("Tube Bend outer sweep: {error}"))?;
    let outer_body = SolidBody::new(outer_brep);

    if wall_thickness <= 1.0e-6 {
        return Ok(outer_body);
    }

    let mut inner_pts = resampled;
    if inner_pts.len() >= 2 {
        let ext = (outer_radius * 0.25).clamp(0.25, 2.0);
        if let Some(d0) = (inner_pts[1] - inner_pts[0]).normalized() {
            inner_pts[0] = inner_pts[0] - d0.as_vec() * ext;
        }
        let last = inner_pts.len() - 1;
        if let Some(d1) = (inner_pts[last] - inner_pts[last - 1]).normalized() {
            inner_pts[last] = inner_pts[last] + d1.as_vec() * ext;
        }
    }
    let inner_r = (outer_radius - wall_thickness).max(1.0e-4);
    let inner_frames = parallel_transport_frames(&inner_pts)?;
    let inner_stations: Vec<Affine> =
        inner_frames.iter().map(|&f| station_affine(f, inner_r)).collect();

    let Ok(inner_brep) =
        crate::scx_ops::sweep_profile_stations(kernel, &unit_circle, &inner_stations)
    else {
        return Ok(outer_body);
    };
    let inner_body = SolidBody::new(inner_brep);

    match crate::scx_ops::boolean_outcome(kernel, &outer_body, &inner_body, BooleanOp::Subtract) {
        Ok(Some(hollow)) => Ok(hollow),
        _ => Ok(outer_body),
    }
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
        return Err("Tube Bend: path needs at least 2 distinct points.".to_owned());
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
            .ok_or_else(|| "Tube Bend: degenerate path tangent.".to_owned())?
            .as_vec();
        tangents.push(t);
    }

    let t0 = tangents[0];
    let ref_up = if t0.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let mut x_axis = ref_up
        .cross(t0)
        .normalized()
        .ok_or_else(|| "Tube Bend: degenerate start frame.".to_owned())?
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
                .ok_or_else(|| "Tube Bend: transport frame became degenerate.".to_owned())?
                .as_vec();
        }
        let frame = Frame::new(pts[i], ti, x_axis)
            .ok_or_else(|| "Tube Bend: degenerate station frame.".to_owned())?;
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

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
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
    use std::sync::Arc;

    use super::*;
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };
    use crate::sketch::{Sketch, Vec2};

    struct TestTubeEval {
        path: Option<Arc<SketchOutput>>,
        warnings: Vec<String>,
    }

    impl PartEval for TestTubeEval {
        fn input_part(&mut self, _ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            Ok(None)
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in TubeBendNode tests")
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
            crate::node_task::execute_exact(task, "tubebend-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, warnings: Vec<String>) {
            self.warnings.extend(warnings);
        }

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn l_bend_sketch(leg_a: f64, leg_b: f64) -> SketchOutput {
        let mut s = Sketch::new();
        let p0 = s.add_point(Vec2::new(0.0, 0.0), None).expect("p0");
        let p1 = s.add_point(Vec2::new(leg_a, 0.0), None).expect("p1");
        let p2 = s.add_point(Vec2::new(leg_a, leg_b), None).expect("p2");
        s.add_line_pts(p0, p1, None).expect("l1");
        s.add_line_pts(p1, p2, None).expect("l2");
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
    fn analyzes_cut_length_and_detects_90_degree_bend() {
        let pts = vec![[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [100.0, 60.0, 0.0]];
        let analysis = analyze_tube_bends(&pts, 30.0);
        assert!((analysis.cut_length - 160.0).abs() < 1.0e-6, "cut={}", analysis.cut_length);
        assert_eq!(analysis.bends.len(), 1);
        assert!((analysis.bends[0].angle_deg - 90.0).abs() < 1.0e-6);
        assert!((analysis.bends[0].length - 100.0).abs() < 1.0e-6);
        assert!(analysis.valid, "large L-bend circumradius should exceed 30 mm CLR");

        let data = analysis.data_outputs();
        assert_eq!(data.get("cutLength"), Some(&DataValue::Number(160.0)));
        assert_eq!(data.get("valid"), Some(&DataValue::Bool(true)));
    }

    #[test]
    fn flags_tight_bend_below_min_bend_radius() {
        // Short 10mm legs with a 90° turn give circumradius ~7.07mm < 30mm.
        let pts = vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0]];
        let analysis = analyze_tube_bends(&pts, 30.0);
        assert!(!analysis.valid);
        assert!(!analysis.warnings.is_empty());
        assert!(analysis.bends[0].violates_min_clr);
    }

    #[test]
    fn hollow_tube_has_strictly_less_volume_than_solid_tube() {
        let path = Arc::new(l_bend_sketch(60.0, 50.0));

        let mut ctx_solid = TestTubeEval { path: Some(path.clone()), warnings: Vec::new() };
        let solid_vals = serde_json::json!({
            "outerDiameter": 20.0,
            "wallThickness": 0.0,
            "minBendRadius": 20.0
        });
        let solid_part = TubeBendNode
            .evaluate(NodeView::new("tb-solid", "tubebend", &solid_vals, false), &mut ctx_solid)
            .expect("solid tube");
        let solid_vol = part_volume(&solid_part);

        let mut ctx_hollow = TestTubeEval { path: Some(path), warnings: Vec::new() };
        let hollow_vals = serde_json::json!({
            "outerDiameter": 20.0,
            "wallThickness": 2.0,
            "minBendRadius": 20.0
        });
        let hollow_part = TubeBendNode
            .evaluate(NodeView::new("tb-hollow", "tubebend", &hollow_vals, false), &mut ctx_hollow)
            .expect("hollow tube");
        let hollow_vol = part_volume(&hollow_part);

        assert!(solid_vol > 10_000.0, "expected substantial solid volume, got {solid_vol}");
        assert!(
            hollow_vol > 0.0 && hollow_vol < solid_vol * 0.65,
            "hollow tube volume ({hollow_vol}) should be strictly smaller than solid volume ({solid_vol})"
        );
    }
}
