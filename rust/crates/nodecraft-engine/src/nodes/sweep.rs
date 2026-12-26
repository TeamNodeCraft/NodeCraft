//! Sweep: sweep a sketch profile along a path curve.

use nodecraft_solidcore::scx_num::budget::Budget;
use nodecraft_solidcore::scx_num::vector3d::{Point3, UnitVec3, Vec3};
use nodecraft_solidcore::scx_paths::{self, PathPiece, PathSeg, PointPath};
use nodecraft_solidcore::{Brep, SolidBody, scx_make};

use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::sketch::CurveKind;
use crate::{Part, RequestIndex, SketchOutput, contract_bool, contract_number, contract_text};

use super::{BuiltinNode, NodeView, PartEval};

/// Registered for the `sweep` contract id.
pub(crate) struct Sweep;

impl BuiltinNode for Sweep {
    fn node_types(&self) -> &'static [&'static str] {
        &["sweep"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let profile = ctx
            .input_sketch("profile")?
            .ok_or_else(|| format!("Sweep {}: requires a connected profile sketch.", node.id))?;
        let path = ctx
            .input_sketch("path")?
            .ok_or_else(|| format!("Sweep {}: requires a connected path sketch.", node.id))?;

        let orientation_name = contract_text("sweep", node.values, "orientation");
        let align_profile = contract_bool("sweep", node.values, "alignProfile");
        let twist_deg = contract_number("sweep", node.values, "twist");
        let end_scale = contract_number("sweep", node.values, "endScale");

        if !twist_deg.is_finite() {
            return Err("Sweep twist must be finite.".into());
        }
        if !end_scale.is_finite() || end_scale <= 0.0 {
            return Err("Sweep end scale must be positive and finite.".into());
        }

        let orientation = match orientation_name.as_ref() {
            "perpendicular" => scx_make::Orientation::Perpendicular,
            "parallel" => scx_make::Orientation::Parallel { least_crossing: 0.05 },
            other => {
                return Err(format!(
                    "Sweep: unsupported orientation {other:?}; expected \"perpendicular\" or \"parallel\"."
                ));
            }
        };

        let shape = scx_make::Shape { orientation, twist: twist_deg.to_radians(), end_scale };

        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let body = sweep_sketches(kernel, &profile, &path, shape, align_profile)?;
            Ok(TaskResult::from(NodeOutput::Shape(body)))
        }))?;
        if !result.warnings.is_empty() {
            ctx.warn(result.warnings);
        }
        let body =
            result.output.into_shape().ok_or_else(|| "Sweep task returned no shape".to_owned())?;
        Ok(Part::from_bodies([body]))
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        4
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

/// Registered for the `pipe` contract id. Sweeps a solid or hollow circular
/// cross-section directly along any path curve (`Sketch`, `Spline`, `Helix`)
/// without requiring a separate profile sketch or construction plane.
pub(crate) struct Pipe;

impl BuiltinNode for Pipe {
    fn node_types(&self) -> &'static [&'static str] {
        &["pipe"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let path = ctx
            .input_sketch("path")?
            .ok_or_else(|| format!("Pipe {}: requires a connected path curve.", node.id))?;
        let diameter = contract_number("pipe", node.values, "diameter");
        let wall = contract_number("pipe", node.values, "wallThickness");
        let end_scale = contract_number("pipe", node.values, "endScale");

        if !diameter.is_finite() || diameter <= 1.0e-6 {
            return Err("Pipe diameter must be positive and finite.".into());
        }
        if !wall.is_finite() || wall < 0.0 {
            return Err("Pipe wall thickness must be non-negative and finite.".into());
        }
        let min_diameter = diameter * end_scale.min(1.0);
        if wall > 0.0 && wall * 2.0 >= min_diameter - 1.0e-6 {
            return Err(format!(
                "Pipe wall thickness ({wall}) must be less than half the minimum diameter ({min_diameter:.3})."
            ));
        }
        if !end_scale.is_finite() || end_scale <= 0.0 {
            return Err("Pipe end scale must be positive and finite.".into());
        }

        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let body = pipe_along_path(kernel, &path, diameter * 0.5, wall, end_scale)?;
            Ok(TaskResult::from(NodeOutput::Shape(body)))
        }))?;
        if !result.warnings.is_empty() {
            ctx.warn(result.warnings);
        }
        let body =
            result.output.into_shape().ok_or_else(|| "Pipe task returned no shape".to_owned())?;
        Ok(Part::from_bodies([body]))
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

fn pt3(coords: [f64; 3]) -> Point3 {
    Point3::new(coords[0], coords[1], coords[2])
}

/// If the path sketch has uniform scale and orthogonal X/Y axes, return its
/// right-handed plane normal `normalize(X × Y)` for exact 3D circular arcs.
fn sketch_arc_axis(path: &SketchOutput) -> Option<UnitVec3> {
    let x = Vec3::new(path.rotation[0][0], path.rotation[1][0], path.rotation[2][0]);
    let y = Vec3::new(path.rotation[0][1], path.rotation[1][1], path.rotation[2][1]);
    let sx = x.length();
    let sy = y.length();
    if !sx.is_finite() || !sy.is_finite() || sx <= 1.0e-12 || sy <= 1.0e-12 {
        return None;
    }
    let tol = 1.0e-6 * sx.max(1.0);
    if (sx - sy).abs() > tol || x.dot(y).abs() > tol * sx {
        return None;
    }
    x.cross(y).normalized()
}

fn push_polyline_lines(path: &SketchOutput, curve_index: usize, pieces: &mut Vec<scx_make::Piece>) {
    let pts = path.sketch.polyline(curve_index);
    for pair in pts.windows(2) {
        let from = pt3(path.point(pair[0].x, pair[0].y));
        let to = pt3(path.point(pair[1].x, pair[1].y));
        if (to - from).length() > 1.0e-7 {
            pieces.push(scx_make::Piece::Line { from, to });
        }
    }
}

fn sketch_to_pieces(path: &SketchOutput) -> Result<Vec<scx_make::Piece>, String> {
    if path.curves.is_some() && path.path_3d_fit.is_none() {
        return exact_pieces(path);
    }
    if let Some(pts) = path.path_3d_world() {
        let mut pieces = Vec::new();
        for pair in pts.windows(2) {
            let from = pt3(pair[0]);
            let to = pt3(pair[1]);
            if (to - from).length() > 1.0e-7 {
                pieces.push(scx_make::Piece::Line { from, to });
            }
        }
        if pieces.is_empty() {
            return Err("Sweep path curve contains no geometry.".into());
        }
        return Ok(chain_pieces(pieces));
    }

    let arc_axis = sketch_arc_axis(path);
    let mut pieces = Vec::new();

    for (index, curve) in path.sketch.curves.iter().enumerate() {
        if curve.construction || curve.centerline {
            continue;
        }
        match &curve.kind {
            CurveKind::Line { a, b } => {
                let (Some(pa), Some(pb)) = (path.sketch.point(*a), path.sketch.point(*b)) else {
                    continue;
                };
                let from = pt3(path.point(pa.x, pa.y));
                let to = pt3(path.point(pb.x, pb.y));
                if (to - from).length() > 1.0e-7 {
                    pieces.push(scx_make::Piece::Line { from, to });
                }
            }
            CurveKind::Arc { c, a, b } => {
                if let (Some(axis), Some(pc), Some(pa), Some(pb)) =
                    (arc_axis, path.sketch.point(*c), path.sketch.point(*a), path.sketch.point(*b))
                {
                    let a_ang = (pa.y - pc.y).atan2(pa.x - pc.x);
                    let b_ang = (pb.y - pc.y).atan2(pb.x - pc.x);
                    let mut angle = b_ang - a_ang;
                    if angle <= 0.0 {
                        angle += std::f64::consts::TAU;
                    }
                    let centre = pt3(path.point(pc.x, pc.y));
                    let start = pt3(path.point(pa.x, pa.y));
                    if (start - centre).length() > 1.0e-7 && angle.abs() > 1.0e-7 {
                        pieces.push(scx_make::Piece::Arc { centre, axis, start, angle });
                    }
                } else {
                    push_polyline_lines(path, index, &mut pieces);
                }
            }
            CurveKind::Circle { c, r } => {
                if let (Some(axis), Some(pc)) = (arc_axis, path.sketch.point(*c)) {
                    if *r > 1.0e-7 {
                        let centre = pt3(path.point(pc.x, pc.y));
                        let start = pt3(path.point(pc.x + *r, pc.y));
                        pieces.push(scx_make::Piece::Arc {
                            centre,
                            axis,
                            start,
                            angle: std::f64::consts::TAU,
                        });
                    }
                } else {
                    push_polyline_lines(path, index, &mut pieces);
                }
            }
            _ => {
                push_polyline_lines(path, index, &mut pieces);
            }
        }
    }

    if pieces.is_empty() {
        return Err("Sweep path sketch contains no curve geometry.".into());
    }
    Ok(chain_pieces(pieces))
}

/// The pieces of a path that carries exact curves: its lines and arcs as they are, and
/// free-form curves as chords.
fn exact_pieces(path: &SketchOutput) -> Result<Vec<scx_make::Piece>, String> {
    let mut pieces = Vec::new();
    for span in path.exact_path("Sweep path")?.spans {
        for seg in span.path_segs()? {
            match seg {
                PathSeg::Line { a, b } => pieces.push(scx_make::Piece::Line { from: a, to: b }),
                PathSeg::Arc { a, centre, axis, angle } => {
                    let axis = axis.normalized().ok_or("Sweep path arc has no axis.")?;
                    pieces.push(scx_make::Piece::Arc { centre, axis, start: a, angle });
                }
                free => {
                    let mut from = free.start();
                    for to in free.points_after_start(1.0e-2) {
                        if (to - from).length() > 1.0e-7 {
                            pieces.push(scx_make::Piece::Line { from, to });
                        }
                        from = to;
                    }
                }
            }
        }
    }
    Ok(pieces)
}

fn rotate_about(point: Point3, centre: Point3, axis: UnitVec3, angle: f64) -> Point3 {
    let v = point - centre;
    let k = axis.as_vec();
    let cos_a = angle.cos();
    let sin_a = angle.sin();
    let rotated = v * cos_a + k.cross(v) * sin_a + k * (k.dot(v) * (1.0 - cos_a));
    centre + rotated
}

fn piece_endpoints(piece: &scx_make::Piece) -> (Point3, Point3) {
    match *piece {
        scx_make::Piece::Line { from, to } => (from, to),
        scx_make::Piece::Arc { centre, axis, start, angle } => {
            (start, rotate_about(start, centre, axis, angle))
        }
        scx_make::Piece::Helix { centre, axis, start, angle, rise } => {
            let end = rotate_about(start, centre, axis, angle) + axis.as_vec() * rise;
            (start, end)
        }
    }
}

fn reverse_piece(piece: scx_make::Piece) -> scx_make::Piece {
    match piece {
        scx_make::Piece::Line { from, to } => scx_make::Piece::Line { from: to, to: from },
        scx_make::Piece::Arc { centre, axis, start, angle } => {
            let end = rotate_about(start, centre, axis, angle);
            scx_make::Piece::Arc { centre, axis, start: end, angle: -angle }
        }
        scx_make::Piece::Helix { centre, axis, start, angle, rise } => {
            let end = rotate_about(start, centre, axis, angle) + axis.as_vec() * rise;
            scx_make::Piece::Helix { centre, axis, start: end, angle: -angle, rise: -rise }
        }
    }
}

fn chain_pieces(pieces: Vec<scx_make::Piece>) -> Vec<scx_make::Piece> {
    if pieces.len() <= 1 {
        return pieces;
    }
    let tol = 1.0e-4;
    let already_chained = pieces.windows(2).all(|pair| {
        let (_, end_a) = piece_endpoints(&pair[0]);
        let (start_b, _) = piece_endpoints(&pair[1]);
        (end_a - start_b).length() <= tol
    });
    if already_chained {
        return pieces;
    }

    let endpoints: Vec<(Point3, Point3)> = pieces.iter().map(piece_endpoints).collect();
    let touches_other = |idx: usize, pt: Point3| -> bool {
        endpoints.iter().enumerate().any(|(other, (s, e))| {
            other != idx && ((pt - *s).length() <= tol || (pt - *e).length() <= tol)
        })
    };

    // Start from an open endpoint if one exists, otherwise keep piece 0.
    let mut start_idx = 0usize;
    let mut flip_start = false;
    for (idx, (s, e)) in endpoints.iter().enumerate() {
        let s_connected = touches_other(idx, *s);
        let e_connected = touches_other(idx, *e);
        if !s_connected && e_connected {
            start_idx = idx;
            flip_start = false;
            break;
        }
        if s_connected && !e_connected {
            start_idx = idx;
            flip_start = true;
            break;
        }
    }

    let mut used = vec![false; pieces.len()];
    let mut ordered = Vec::with_capacity(pieces.len());
    let first = if flip_start { reverse_piece(pieces[start_idx]) } else { pieces[start_idx] };
    used[start_idx] = true;
    let mut current_end = piece_endpoints(&first).1;
    ordered.push(first);

    while ordered.len() < pieces.len() {
        let mut next_match: Option<(usize, bool)> = None;
        for (idx, (s, e)) in endpoints.iter().enumerate() {
            if used[idx] {
                continue;
            }
            if (current_end - *s).length() <= tol {
                next_match = Some((idx, false));
                break;
            }
            if (current_end - *e).length() <= tol {
                next_match = Some((idx, true));
                break;
            }
        }
        let Some((idx, flip)) = next_match else {
            // Append any remaining pieces as-is so `sweep_path` can report the exact gap error.
            for (rem_idx, piece) in pieces.iter().enumerate() {
                if !used[rem_idx] {
                    ordered.push(*piece);
                }
            }
            break;
        };
        used[idx] = true;
        let next_piece = if flip { reverse_piece(pieces[idx]) } else { pieces[idx] };
        current_end = piece_endpoints(&next_piece).1;
        ordered.push(next_piece);
    }

    ordered
}

fn sample_piece_points(piece: &scx_make::Piece, out: &mut Vec<Point3>) {
    let push_pt = |out: &mut Vec<Point3>, p: Point3| {
        if out.last().is_none_or(|prev| (*prev - p).length() > 1.0e-5) {
            out.push(p);
        }
    };
    match *piece {
        scx_make::Piece::Line { from, to } => {
            push_pt(out, from);
            push_pt(out, to);
        }
        scx_make::Piece::Arc { centre, axis, start, angle } => {
            let steps =
                ((angle.abs() / (std::f64::consts::PI / 12.0)).ceil() as usize).clamp(4, 48);
            for i in 0..=steps {
                let t = i as f64 / steps as f64;
                push_pt(out, rotate_about(start, centre, axis, angle * t));
            }
        }
        scx_make::Piece::Helix { centre, axis, start, angle, rise } => {
            let steps =
                ((angle.abs() / (std::f64::consts::PI / 12.0)).ceil() as usize).clamp(8, 96);
            for i in 0..=steps {
                let t = i as f64 / steps as f64;
                let p = rotate_about(start, centre, axis, angle * t) + axis.as_vec() * (rise * t);
                push_pt(out, p);
            }
        }
    }
}

/// Resample a 3D polyline to at most `max_stations` arc-length-spaced points,
/// always preserving endpoints and keeping at least 2 stations.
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

/// Compute smooth parallel-transport (Bishop) frames along `pts` with `+Z`
/// aligned to the curve tangent and minimal twist across 3D bends.
///
/// NOTE (upstream `scx` debt): rotation-minimizing / parallel-transport
/// sweeping belongs in `scx` (`scx-make` / `procedural_sweep` surface kind),
/// not in `nodecraft-engine`. This helper and [`loft_pipe_fallback`] exist only
/// as a temporary fallback when `scx_make::sweep` returns
/// `"this needs the procedural_sweep surface kind, not built yet"` (e.g. 3D
/// splines, tapered arcs, or twisted curved sweeps). Both `Pipe` and `Sweep`
/// always attempt `scx_make::sweep` first; remove this fallback once `scx`
/// implements `procedural_sweep` and the pin is updated.
fn parallel_transport_frames(
    pts: &[Point3],
    twist_rad: f64,
) -> Result<Vec<(nodecraft_solidcore::scx_num::frame::Frame, f64)>, String> {
    use nodecraft_solidcore::scx_num::frame::Frame;
    if pts.len() < 2 {
        return Err("Path needs at least 2 distinct points.".to_owned());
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
        let t =
            raw.normalized().ok_or_else(|| "Path has a degenerate segment.".to_owned())?.as_vec();
        tangents.push(t);
    }

    let mut cum = Vec::with_capacity(n);
    cum.push(0.0_f64);
    for pair in pts.windows(2) {
        cum.push(cum.last().copied().unwrap_or(0.0) + (pair[1] - pair[0]).length());
    }
    let total = (*cum.last().unwrap_or(&1.0)).max(1.0e-9);

    let t0 = tangents[0];
    let ref_up = if t0.z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
    let mut x_axis = ref_up
        .cross(t0)
        .normalized()
        .ok_or_else(|| "Path start frame is degenerate.".to_owned())?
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
            // Re-orthogonalize against ti.
            x_axis = (x_axis - ti * x_axis.dot(ti))
                .normalized()
                .ok_or_else(|| "Path transport frame became degenerate.".to_owned())?
                .as_vec();
        }
        let u = cum[i] / total;
        let x_twisted = if twist_rad.abs() > 1.0e-9 {
            let a = twist_rad * u;
            let y_axis = ti.cross(x_axis);
            x_axis * a.cos() + y_axis * a.sin()
        } else {
            x_axis
        };
        let frame = Frame::new(pts[i], ti, x_twisted)
            .ok_or_else(|| "Path station frame is degenerate.".to_owned())?;
        out.push((frame, u));
    }
    Ok(out)
}

/// Evaluate a smooth rotation-minimizing [`nodecraft_exact::DatumPlane`] at
/// normalized arc-length `fraction ∈ [0, 1]` along a sketch/spline/helix path,
/// with `normal` aligned to the path tangent. Also returns the total path
/// arc length in mm.
pub(crate) fn path_frame_at(
    path: &SketchOutput,
    fraction: f64,
) -> Result<(nodecraft_exact::DatumPlane, f64), String> {
    let pieces = sketch_to_pieces(path)?;
    let mut raw_pts = Vec::new();
    for piece in &pieces {
        sample_piece_points(piece, &mut raw_pts);
    }
    let pts = resample_polyline(&raw_pts, 128);
    let total_len: f64 = pts.windows(2).map(|w| (w[1] - w[0]).length()).sum();
    if total_len <= 1.0e-7 {
        return Err("Plane on Path: path has zero length.".to_owned());
    }
    let stations = parallel_transport_frames(&pts, 0.0)?;
    let target = fraction.clamp(0.0, 1.0);
    let mut idx = 0usize;
    while idx + 1 < stations.len() - 1 && stations[idx + 1].1 < target {
        idx += 1;
    }
    let (f0, u0) = stations[idx];
    let (f1, u1) = stations[(idx + 1).min(stations.len() - 1)];
    let span = (u1 - u0).max(1.0e-12);
    let alpha = ((target - u0) / span).clamp(0.0, 1.0);
    let origin = f0.origin() + (f1.origin() - f0.origin()) * alpha;
    let normal = (f0.z().as_vec() * (1.0 - alpha) + f1.z().as_vec() * alpha)
        .normalized()
        .unwrap_or(f0.z())
        .as_vec();
    let x_raw = f0.x().as_vec() * (1.0 - alpha) + f1.x().as_vec() * alpha;
    let x = (x_raw - normal * x_raw.dot(normal)).normalized().unwrap_or(f0.x()).as_vec();
    let y = normal.cross(x);
    let plane = nodecraft_exact::DatumPlane {
        origin: [origin.x, origin.y, origin.z],
        normal: [normal.x, normal.y, normal.z],
        x: [x.x, x.y, x.z],
        y: [y.x, y.y, y.z],
    };
    Ok((plane, total_len))
}

fn station_affine(
    frame: nodecraft_solidcore::scx_num::frame::Frame,
    scale: f64,
) -> nodecraft_solidcore::scx_num::math::Affine {
    nodecraft_solidcore::scx_num::math::Affine::from_axes(
        frame.x().as_vec() * scale,
        frame.y().as_vec() * scale,
        frame.z().as_vec(),
        frame.origin(),
    )
}

fn unit_circle_seg() -> scx_profile::Seg2 {
    scx_profile::Seg2::Arc {
        centre: nodecraft_solidcore::scx_num::vector2d::Point2::new(0.0, 0.0),
        radius: 1.0,
        start: 0.0,
        sweep: std::f64::consts::TAU,
    }
}

fn loft_pipe_fallback(
    kernel: &mut crate::kernel_pool::Kernel,
    pieces: &[scx_make::Piece],
    outer_radius: f64,
    wall_thickness: f64,
    end_scale: f64,
) -> Result<SolidBody, String> {
    let mut raw = Vec::new();
    for piece in pieces {
        sample_piece_points(piece, &mut raw);
    }
    let pts = resample_polyline(&raw, 28);
    let frames = parallel_transport_frames(&pts, 0.0)?;
    let unit_circle = [unit_circle_seg()];

    let outer_stations: Vec<_> = frames
        .iter()
        .map(|&(frame, t)| {
            let r = (outer_radius * (1.0 + (end_scale - 1.0) * t)).max(1.0e-4);
            station_affine(frame, r)
        })
        .collect();
    let outer_brep = crate::scx_ops::sweep_profile_stations(kernel, &unit_circle, &outer_stations)
        .map_err(|error| format!("Pipe sweep: {error}"))?;
    let outer_body = SolidBody::new(outer_brep);

    if wall_thickness <= 1.0e-6 {
        return Ok(outer_body);
    }

    // Extend inner bore slightly past both ends so the subtraction cleanly opens both ends.
    let mut inner_pts = pts.clone();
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
    let inner_frames = parallel_transport_frames(&inner_pts, 0.0)?;
    let inner_stations: Vec<_> = inner_frames
        .iter()
        .map(|&(frame, t)| {
            let r_out = outer_radius * (1.0 + (end_scale - 1.0) * t);
            // Keep wall thickness uniform along tapered pipes instead of scaling it by `end_scale`.
            let r_in = (r_out - wall_thickness).max(1.0e-4);
            station_affine(frame, r_in)
        })
        .collect();
    let inner_brep = crate::scx_ops::sweep_profile_stations(kernel, &unit_circle, &inner_stations)
        .map_err(|error| format!("Pipe inner sweep: {error}"))?;
    let inner_body = SolidBody::new(inner_brep);

    crate::scx_ops::boolean_outcome(
        kernel,
        &outer_body,
        &inner_body,
        nodecraft_solidcore::scx_boolean::BooleanOp::Subtract,
    )
    .map_err(|error| format!("Pipe hollow cut: {error}"))?
    .ok_or_else(|| "Pipe hollow cut produced an empty solid.".to_owned())
}

fn sweep_region_stations(
    kernel: &mut crate::kernel_pool::Kernel,
    region: &scx_profile::Region2,
    pieces: &[scx_make::Piece],
    shape: scx_make::Shape,
) -> Result<SolidBody, String> {
    let mut raw = Vec::new();
    for piece in pieces {
        sample_piece_points(piece, &mut raw);
    }
    let pts = resample_polyline(&raw, 28);
    let frames = parallel_transport_frames(&pts, shape.twist)?;
    let stations: Vec<_> = frames
        .iter()
        .map(|&(frame, t)| {
            let scale = (1.0 + (shape.end_scale - 1.0) * t).max(1.0e-4);
            station_affine(frame, scale)
        })
        .collect();
    let outer_brep = crate::scx_ops::sweep_profile_stations(kernel, &region.outer.segs, &stations)
        .map_err(|err| format!("Sweep stations: {err}"))?;
    let mut body = SolidBody::new(outer_brep);

    if region.holes.is_empty() {
        return Ok(body);
    }

    // Extend hole paths slightly past both ends so boolean subtraction cleanly opens both caps.
    let mut hole_pts = pts;
    if hole_pts.len() >= 2 {
        let ext = 1.0_f64;
        if let Some(d0) = (hole_pts[1] - hole_pts[0]).normalized() {
            hole_pts[0] = hole_pts[0] - d0.as_vec() * ext;
        }
        let last = hole_pts.len() - 1;
        if let Some(d1) = (hole_pts[last] - hole_pts[last - 1]).normalized() {
            hole_pts[last] = hole_pts[last] + d1.as_vec() * ext;
        }
    }
    let hole_frames = parallel_transport_frames(&hole_pts, shape.twist)?;
    let hole_stations: Vec<_> = hole_frames
        .iter()
        .map(|&(frame, t)| {
            let scale = (1.0 + (shape.end_scale - 1.0) * t).max(1.0e-4);
            station_affine(frame, scale)
        })
        .collect();
    for hole in &region.holes {
        let hole_brep = crate::scx_ops::sweep_profile_stations(kernel, &hole.segs, &hole_stations)
            .map_err(|err| format!("Sweep hole stations: {err}"))?;
        let hole_body = SolidBody::new(hole_brep);
        body = crate::scx_ops::boolean_outcome(
            kernel,
            &body,
            &hole_body,
            nodecraft_solidcore::scx_boolean::BooleanOp::Subtract,
        )
        .map_err(|err| format!("Sweep hollow cut: {err}"))?
        .ok_or_else(|| "Sweep hollow cut produced an empty solid.".to_owned())?;
    }
    Ok(body)
}

/// Push `fit` as an exact `PathSeg::Line` when it has 2 points or all points
/// are collinear, otherwise as `PathPiece::Spline`.
///
/// `scx_paths::sweep_point_path` treats any `PointPath` whose `segs()` contain
/// no `PathSeg::Bezier` spans as an exact analytic path and calls
/// `PointPath::pieces()`, which refuses `PathPiece::Spline` with
/// `PathCause::Spline`. Emitting collinear / 2-point splines as `PathSeg::Line`
/// both satisfies that invariant and gives exact cylindrical walls.
fn push_spline_or_line(fit: Vec<Point3>, pieces: &mut Vec<PathPiece>) {
    if fit.len() < 2 {
        return;
    }
    let a = fit[0];
    let b = *fit.last().expect("fit has at least 2 points");
    let chord = b - a;
    let len = chord.length();
    if len <= 1.0e-7 {
        return;
    }
    let is_collinear = fit.len() == 2 || {
        let dir = chord * (1.0 / len);
        let tol = (1.0e-6 * len).max(1.0e-7);
        fit[1..fit.len() - 1].iter().all(|&p| {
            let v = p - a;
            let perp = v - dir * v.dot(dir);
            perp.length() <= tol
        })
    };
    if is_collinear {
        pieces.push(PathPiece::Segs(vec![PathSeg::Line { a, b }]));
    } else {
        pieces.push(PathPiece::Spline { fit, reversed: false });
    }
}

pub(super) fn sketch_to_point_path(path: &SketchOutput) -> Result<PointPath, String> {
    if let Some(fit) = path.path_3d_fit_world() {
        let fit3: Vec<Point3> = fit.into_iter().map(pt3).collect();
        if fit3.len() < 2 {
            return Err("Path curve contains fewer than two points.".into());
        }
        let mut pieces = Vec::new();
        push_spline_or_line(fit3, &mut pieces);
        if pieces.is_empty() {
            return Err("Path curve contains no geometry.".into());
        }
        return Ok(PointPath { pieces });
    }
    if path.curves.is_some() {
        let mut segs = Vec::new();
        for span in path.exact_path("Sweep path")?.spans {
            segs.extend(span.path_segs()?);
        }
        return Ok(PointPath { pieces: vec![PathPiece::Segs(segs)] });
    }
    if let Some(pts) = path.path_3d_world() {
        let pts3: Vec<Point3> = pts.into_iter().map(pt3).collect();
        if pts3.len() < 2 {
            return Err("Path curve contains fewer than two points.".into());
        }
        let fit = resample_polyline(&pts3, 32);
        let mut pieces = Vec::new();
        push_spline_or_line(fit, &mut pieces);
        if pieces.is_empty() {
            return Err("Path curve contains no geometry.".into());
        }
        return Ok(PointPath { pieces });
    }

    let arc_axis = sketch_arc_axis(path);
    let mut pieces: Vec<PathPiece> = Vec::new();
    let mut seg_buf: Vec<PathSeg> = Vec::new();
    let flush_segs = |seg_buf: &mut Vec<PathSeg>, pieces: &mut Vec<PathPiece>| {
        if !seg_buf.is_empty() {
            pieces.push(PathPiece::Segs(std::mem::take(seg_buf)));
        }
    };

    for (index, curve) in path.sketch.curves.iter().enumerate() {
        if curve.construction || curve.centerline {
            continue;
        }
        match &curve.kind {
            CurveKind::Line { a, b } => {
                let (Some(pa), Some(pb)) = (path.sketch.point(*a), path.sketch.point(*b)) else {
                    continue;
                };
                let from = pt3(path.point(pa.x, pa.y));
                let to = pt3(path.point(pb.x, pb.y));
                if (to - from).length() > 1.0e-7 {
                    seg_buf.push(PathSeg::Line { a: from, b: to });
                }
            }
            CurveKind::Arc { c, a, b } => {
                if let (Some(axis), Some(pc), Some(pa), Some(pb)) =
                    (arc_axis, path.sketch.point(*c), path.sketch.point(*a), path.sketch.point(*b))
                {
                    let a_ang = (pa.y - pc.y).atan2(pa.x - pc.x);
                    let b_ang = (pb.y - pc.y).atan2(pb.x - pc.x);
                    let mut angle = b_ang - a_ang;
                    if angle <= 0.0 {
                        angle += std::f64::consts::TAU;
                    }
                    let centre = pt3(path.point(pc.x, pc.y));
                    let start = pt3(path.point(pa.x, pa.y));
                    if (start - centre).length() > 1.0e-7 && angle.abs() > 1.0e-7 {
                        seg_buf.push(PathSeg::Arc { a: start, centre, axis: axis.as_vec(), angle });
                    }
                } else {
                    flush_segs(&mut seg_buf, &mut pieces);
                    let pts: Vec<Point3> = path
                        .sketch
                        .polyline(index)
                        .into_iter()
                        .map(|p| pt3(path.point(p.x, p.y)))
                        .collect();
                    if pts.len() >= 2 {
                        push_spline_or_line(resample_polyline(&pts, 32), &mut pieces);
                    }
                }
            }
            CurveKind::Circle { c, r } => {
                if let (Some(axis), Some(pc)) = (arc_axis, path.sketch.point(*c)) {
                    if *r > 1.0e-7 {
                        let centre = pt3(path.point(pc.x, pc.y));
                        let start = pt3(path.point(pc.x + *r, pc.y));
                        seg_buf.push(PathSeg::Arc {
                            a: start,
                            centre,
                            axis: axis.as_vec(),
                            angle: std::f64::consts::TAU,
                        });
                    }
                }
            }
            CurveKind::Spline { pts, control, periodic, .. } => {
                flush_segs(&mut seg_buf, &mut pieces);
                if !control && !periodic && pts.len() >= 2 {
                    let fit: Vec<Point3> = pts
                        .iter()
                        .filter_map(|id| path.sketch.point(*id))
                        .map(|p| pt3(path.point(p.x, p.y)))
                        .collect();
                    push_spline_or_line(fit, &mut pieces);
                } else {
                    let poly: Vec<Point3> = path
                        .sketch
                        .polyline(index)
                        .into_iter()
                        .map(|p| pt3(path.point(p.x, p.y)))
                        .collect();
                    if poly.len() >= 2 {
                        push_spline_or_line(resample_polyline(&poly, 32), &mut pieces);
                    }
                }
            }
            _ => {
                flush_segs(&mut seg_buf, &mut pieces);
                let poly: Vec<Point3> = path
                    .sketch
                    .polyline(index)
                    .into_iter()
                    .map(|p| pt3(path.point(p.x, p.y)))
                    .collect();
                if poly.len() >= 2 {
                    push_spline_or_line(resample_polyline(&poly, 32), &mut pieces);
                }
            }
        }
    }
    flush_segs(&mut seg_buf, &mut pieces);
    if pieces.is_empty() {
        return Err("Sweep path sketch contains no curve geometry.".into());
    }
    Ok(PointPath { pieces })
}

pub(super) fn point_path_start_frame(
    point_path: &PointPath,
) -> Result<nodecraft_solidcore::scx_num::frame::Frame, String> {
    use nodecraft_solidcore::scx_num::frame::Frame;
    let segs = point_path.segs().map_err(|e| format!("Path segs: {e:?}"))?;
    let (origin, tangent) =
        scx_paths::along_segs(&segs, 0.0).map_err(|e| format!("Path start: {e:?}"))?;
    let z = tangent.normalized().ok_or_else(|| "Path start tangent is degenerate.".to_owned())?;
    let ref_up =
        if z.as_vec().z.abs() < 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.0) };
    let x = ref_up
        .cross(z.as_vec())
        .normalized()
        .ok_or_else(|| "Path start frame is degenerate.".to_owned())?;
    Frame::new(origin, z.as_vec(), x.as_vec())
        .ok_or_else(|| "Path start frame is degenerate.".to_owned())
}

/// Try sweeping `region` along an exact analytic `HelixSpec` via
/// `scx_paths::sweep_helix` (powered by `scx_make::screw`), avoiding slow
/// multi-turn spline resampling.
fn try_sweep_analytic_helix(
    kernel: &mut crate::kernel_pool::Kernel,
    region: &nodecraft_solidcore::scx_planar::Region,
    path: &SketchOutput,
    end_scale: f64,
    twist_rad: f64,
    custom_plane: Option<nodecraft_solidcore::scx_num::frame::Frame>,
) -> Option<Result<SolidBody, String>> {
    use nodecraft_solidcore::scx_num::frame::Frame;
    let spec = path.helix?;
    if (end_scale - 1.0).abs() > 1.0e-6 || twist_rad.abs() > 1.0e-6 {
        return None;
    }
    // Check that `path`'s transform is a rigid / uniform-scale right-handed frame.
    let x = Vec3::new(path.rotation[0][0], path.rotation[1][0], path.rotation[2][0]);
    let y = Vec3::new(path.rotation[0][1], path.rotation[1][1], path.rotation[2][1]);
    let z = Vec3::new(path.rotation[0][2], path.rotation[1][2], path.rotation[2][2]);
    let sx = x.length();
    let sy = y.length();
    let sz = z.length();
    if sx <= 1.0e-9 || (sx - sy).abs() > 1.0e-5 * sx || (sx - sz).abs() > 1.0e-5 * sx {
        return None;
    }
    let scale = sx;
    let det = x.cross(y).dot(z);
    if det.abs() <= 1.0e-9 {
        return None;
    }
    let mirrored = det < 0.0;
    let effective_cw = spec.clockwise ^ mirrored;

    let ux = x * (1.0 / scale);
    let uy = y * (1.0 / scale);
    let uz = z * (1.0 / scale);
    let axis_origin = pt3(path.offset);
    let pitch_mag = (spec.height * scale) / spec.turns;
    let (axis, pitch) = if effective_cw { (-uz, -pitch_mag) } else { (uz, pitch_mag) };

    let dr = (spec.top_radius - spec.radius) * scale;
    let law_buf = [(0.0, 0.0), (spec.turns, dr)];
    let law: &[(f64, f64)] = if dr.abs() > 1.0e-6 { &law_buf } else { &[] };
    let helix = scx_paths::Helix { pitch, turns: spec.turns, law };

    let sign = if spec.clockwise { -1.0 } else { 1.0 };
    let start_pt = pt3(path.point_3d([spec.radius, 0.0, 0.0]));

    // When `custom_plane` is provided, use it directly. Otherwise:
    // - For cylindrical helices (`dr == 0`), try the tangent-normal frame first
    //   for an exact perpendicular cross-section.
    // - If coils overlap (`Screw(Coils)`) or the helix is conical (`dr != 0`),
    //   use the meridian plane (containing the helix axis) so `scx_make::screw`
    //   builds the exact analytic union of overlapping turns (`meeting.rs`) and
    //   supports radial `law` in milliseconds.
    let res = match custom_plane {
        Some(plane) => kernel
            .with_cx(|cx| scx_paths::sweep_helix(region, &plane, axis_origin, axis, &helix, cx)),
        None => {
            let meridian_plane = Frame::new(start_pt, uy * sign, ux)?;
            if dr.abs() > 1.0e-6 {
                kernel.with_cx(|cx| {
                    scx_paths::sweep_helix(region, &meridian_plane, axis_origin, axis, &helix, cx)
                })
            } else {
                let tan_local = uy * (sign * spec.radius * std::f64::consts::TAU)
                    + uz * (spec.height / spec.turns);
                let tan = tan_local.normalized()?;
                let tangent_plane = Frame::new(start_pt, tan.as_vec(), ux)?;
                match kernel.with_cx(|cx| {
                    scx_paths::sweep_helix(region, &tangent_plane, axis_origin, axis, &helix, cx)
                }) {
                    Ok(made) => Ok(made),
                    Err(first_err) => {
                        // Retry in the meridian plane so `scx_make::screw::meeting`
                        // can build the exact solid union of overlapping coils.
                        kernel
                            .with_cx(|cx| {
                                scx_paths::sweep_helix(
                                    region,
                                    &meridian_plane,
                                    axis_origin,
                                    axis,
                                    &helix,
                                    cx,
                                )
                            })
                            .map_err(|_| first_err)
                    }
                }
            }
        }
    };

    match res {
        Ok(made) => Some(Ok(SolidBody::new(Brep::new(made.body)))),
        Err(err) => {
            let msg = format!("{err:?}");
            Some(Err(format!(
                "Helix sweep refused ({msg}); pitch is {pitch_mag:.2} mm ({} turns over {:.2} mm height)",
                spec.turns,
                spec.height * scale
            )))
        }
    }
}

fn pipe_along_path(
    kernel: &mut crate::kernel_pool::Kernel,
    path: &SketchOutput,
    outer_radius: f64,
    wall_thickness: f64,
    end_scale: f64,
) -> Result<SolidBody, String> {
    // Tapered hollow pipes preserve uniform wall thickness along the path
    // (`r_in(s) = r_out(s) - wall_thickness`) until `scx_paths::pipe` lands.
    if wall_thickness > 1.0e-6 && (end_scale - 1.0).abs() > 1.0e-6 {
        let pieces = sketch_to_pieces(path)?;
        return loft_pipe_fallback(kernel, &pieces, outer_radius, wall_thickness, end_scale);
    }

    let mut sketch = crate::sketch::Sketch::new();
    let c = sketch
        .add_point(crate::sketch::Vec2::new(0.0, 0.0), None)
        .map_err(|e| format!("Pipe center: {e}"))?;
    sketch
        .add_curve(CurveKind::Circle { c, r: outer_radius }, None)
        .map_err(|e| format!("Pipe outer circle: {e}"))?;
    if wall_thickness > 1.0e-6 {
        let inner_radius = outer_radius - wall_thickness;
        sketch
            .add_curve(CurveKind::Circle { c, r: inner_radius }, None)
            .map_err(|e| format!("Pipe inner circle: {e}"))?;
    }
    let profile = SketchOutput::new(sketch);
    let geometry = profile.record_geometry()?;
    let region = crate::record_region_to_scx(&geometry.region)?;

    if let Some(helix_result) =
        try_sweep_analytic_helix(kernel, &region, path, end_scale, 0.0, None)
    {
        return helix_result;
    }

    let point_path = sketch_to_point_path(path)?;
    let frame = point_path_start_frame(&point_path)?;

    let shape = scx_make::Shape {
        orientation: scx_make::Orientation::Perpendicular,
        twist: 0.0,
        end_scale,
    };
    let path_frame = scx_make::PathFrame::Shaped(shape);

    let mut budget = Budget::unlimited();
    // Workaround for upstream `scx-paths` (`path_sweep.rs:992-998`): for a
    // hollow region along a free-form spline path, `scx_paths::sweep_point_path`
    // samples dense `pin_stations` NURBS skins with coplanar end caps and runs
    // `BooleanOp::Subtract`, which can stall for 13+ seconds on tight 3D bends.
    // Routing hollow free-form pipes through `loft_pipe_fallback` (smooth
    // 28-station parallel-transport skin + end-extended bore cut) produces the
    // same ring-free B-Rep in ~0.8s (~16x faster).
    let has_freeform = point_path.pieces.iter().any(|p| matches!(p, PathPiece::Spline { .. }));
    if wall_thickness > 1.0e-6 && has_freeform {
        let pieces = sketch_to_pieces(path)?;
        return loft_pipe_fallback(kernel, &pieces, outer_radius, wall_thickness, end_scale);
    }

    let made = kernel
        .with_cx(|cx| {
            scx_paths::sweep_point_path_with(
                &region,
                &[],
                &frame,
                &point_path,
                &path_frame,
                scx_paths::SweepFold::Allow,
                cx,
                &mut budget,
            )
        })
        .map_err(|error| format!("Pipe: {error:?}"))?;
    Ok(SolidBody::new(Brep::new(made.body)))
}

/// Whether a refused sweep is built by the station sweep instead. The profile leans into a bend
/// it cannot follow: the kernel refuses it as a law that crosses (`Crossing`, `LeastCrossing`)
/// or, for a tighter bend, a law that folds (`Folds`, which the newer kernel reports where it
/// used to report `Crossing`), or as mitred corners that meet (`MitreCrossing`). Matched by
/// type, not by the error's text.
pub(super) fn takes_station_sweep(error: &scx_paths::PathSweepCause) -> bool {
    matches!(
        error,
        scx_paths::PathSweepCause::Make(scx_make::MakeError::Refused(
            scx_make::Refusal::Law(
                scx_make::LawFault::Crossing { .. }
                    | scx_make::LawFault::LeastCrossing(_)
                    | scx_make::LawFault::Folds { .. }
            ) | scx_make::Refusal::MitreCrossing { .. },
        ))
    )
}

fn sweep_sketches(
    kernel: &mut crate::kernel_pool::Kernel,
    profile: &SketchOutput,
    path: &SketchOutput,
    shape: scx_make::Shape,
    align_profile: bool,
) -> Result<SolidBody, String> {
    let geometry = profile.record_geometry()?;
    let region = crate::record_region_to_scx(&geometry.region)?;

    if shape.orientation == scx_make::Orientation::Perpendicular {
        let custom_plane =
            if align_profile { None } else { Some(crate::record_plane_to_frame(&geometry.plane)?) };
        if let Some(helix_result) = try_sweep_analytic_helix(
            kernel,
            &region,
            path,
            shape.end_scale,
            shape.twist,
            custom_plane,
        ) {
            return helix_result;
        }
    }

    let point_path = sketch_to_point_path(path)?;
    let plane = if align_profile {
        point_path_start_frame(&point_path)?
    } else {
        crate::record_plane_to_frame(&geometry.plane)?
    };
    let path_frame = scx_make::PathFrame::Shaped(shape);

    let mut budget = Budget::unlimited();
    match kernel.with_cx(|cx| {
        scx_paths::sweep_point_path(&region, &plane, &point_path, &path_frame, cx, &mut budget)
    }) {
        Ok(made) => Ok(SolidBody::new(Brep::new(made.body))),
        Err(error) if takes_station_sweep(&error) => {
            let pieces = sketch_to_pieces(path)?;
            sweep_region_stations(kernel, &geometry.region, &pieces, shape)
        }
        Err(error) => Err(format!("Sweep: {error:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_protocol::Request;

    fn square_sketch(half: f64) -> crate::sketch::Sketch {
        let mut sketch = crate::sketch::Sketch::new();
        let a = sketch.add_point(crate::sketch::Vec2::new(-half, -half), None).expect("a");
        let b = sketch.add_point(crate::sketch::Vec2::new(half, -half), None).expect("b");
        let c = sketch.add_point(crate::sketch::Vec2::new(half, half), None).expect("c");
        let d = sketch.add_point(crate::sketch::Vec2::new(-half, half), None).expect("d");
        sketch.add_line_pts(a, b, None).expect("ab");
        sketch.add_line_pts(b, c, None).expect("bc");
        sketch.add_line_pts(c, d, None).expect("cd");
        sketch.add_line_pts(d, a, None).expect("da");
        sketch
    }

    fn line_sketch(x0: f64, y0: f64, x1: f64, y1: f64) -> crate::sketch::Sketch {
        let mut sketch = crate::sketch::Sketch::new();
        let a = sketch.add_point(crate::sketch::Vec2::new(x0, y0), None).expect("a");
        let b = sketch.add_point(crate::sketch::Vec2::new(x1, y1), None).expect("b");
        sketch.add_line_pts(a, b, None).expect("ab");
        sketch
    }

    fn arc_sketch(radius: f64) -> crate::sketch::Sketch {
        // 90° CCW arc in XY plane: center (radius, 0), from (0, 0) to (radius, radius) — wait:
        // center (0, 0), start (radius, 0) to end (0, radius) has tangent +Y at start!
        let mut sketch = crate::sketch::Sketch::new();
        let c = sketch.add_point(crate::sketch::Vec2::new(0.0, 0.0), None).expect("c");
        let a = sketch.add_point(crate::sketch::Vec2::new(radius, 0.0), None).expect("a");
        let b = sketch.add_point(crate::sketch::Vec2::new(0.0, radius), None).expect("b");
        sketch.add_curve(CurveKind::Arc { c, a, b }, None).expect("arc");
        sketch
    }

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("record");
        nodecraft_step::record_volume(&record).expect("volume")
    }

    #[test]
    fn registry_routes_sweep() {
        let builtin = crate::nodes::find("sweep").expect("sweep registered");
        assert_eq!(builtin.node_types(), &["sweep"]);
        let values = serde_json::json!({});
        let view = NodeView::new("sw", "sweep", &values, false);
        assert_eq!(builtin.body_layout(view, &[]), Some(vec!["sw".to_owned()]));
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "nodes": [{"id": "sw", "type": "sweep", "values": {}}],
            "connections": [
                {"from": "prof", "to": "sw", "in": "profile", "out": "sketch"},
                {"from": "path", "to": "sw", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("sweep registry request");
        let index = RequestIndex::new(&request);
        assert_eq!(builtin.suppression_source(view, &index), Some("prof".into()));
    }

    #[test]
    fn sweep_straight_line_volume() {
        // 10x10 square profile in XY plane ([-5..5] x [-5..5]), swept along a 20mm line
        // running along +Z (line (0,0)->(0,20) rotated +90° about X so +Y becomes +Z).
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "profile", "type": "sketch", "values": {"sketch": serde_json::to_value(square_sketch(5.0)).unwrap()}, "cache": {"key": "profile"}},
                {"id": "path_raw", "type": "sketch", "values": {"sketch": serde_json::to_value(line_sketch(0.0, 0.0, 0.0, 20.0)).unwrap()}, "cache": {"key": "path_raw"}},
                {"id": "path", "type": "translate", "values": {"rx": 90.0}, "cache": {"key": "path"}},
                {"id": "sweep", "type": "sweep", "values": {}, "cache": {"key": "sweep"}}
            ],
            "connections": [
                {"from": "path_raw", "to": "path", "in": "shape", "out": "sketch"},
                {"from": "profile", "to": "sweep", "in": "profile", "out": "sketch"},
                {"from": "path", "to": "sweep", "in": "path", "out": "shape"}
            ]
        }))
        .expect("straight sweep request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("sweep").expect("sweep exact part");
        assert_eq!(part.bodies.len(), 1);
        let actual = volume(&part.bodies[0].brep);
        assert!((actual - 2_000.0).abs() < 1.0, "expected 10x10x20 = 2000, got {actual}");
    }

    #[test]
    fn sweep_quarter_arc_volume() {
        // 10x10 square profile in XZ plane centered at (30, 0, 0) (rotated rx=90 then translated x=30),
        // swept along a 90° arc of radius 30 in XY plane from (30, 0, 0) to (0, 30, 0).
        // By Pappus's theorem, V = area * arc_length = 100 * (pi/2 * 30) = 1500 * pi.
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "prof_raw", "type": "sketch", "values": {"sketch": serde_json::to_value(square_sketch(5.0)).unwrap()}, "cache": {"key": "prof_raw"}},
                {"id": "profile", "type": "translate", "values": {"x": 30.0, "rx": 90.0}, "cache": {"key": "profile"}},
                {"id": "path", "type": "sketch", "values": {"sketch": serde_json::to_value(arc_sketch(30.0)).unwrap()}, "cache": {"key": "path"}},
                {"id": "sweep", "type": "sweep", "values": {}, "cache": {"key": "sweep"}}
            ],
            "connections": [
                {"from": "prof_raw", "to": "profile", "in": "shape", "out": "sketch"},
                {"from": "profile", "to": "sweep", "in": "profile", "out": "shape"},
                {"from": "path", "to": "sweep", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("arc sweep request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("sweep").expect("sweep exact part");
        assert_eq!(part.bodies.len(), 1);
        let expected = 100.0 * (std::f64::consts::FRAC_PI_2 * 30.0);
        let actual = volume(&part.bodies[0].brep);
        assert!(
            (actual - expected).abs() < 2.0,
            "expected quarter-torus volume ~{expected}, got {actual}"
        );
    }

    #[test]
    fn sweep_suppression_passes_through_profile() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "profile", "type": "sketch", "values": {"sketch": serde_json::to_value(square_sketch(5.0)).unwrap()}, "cache": {"key": "profile"}},
                {"id": "path", "type": "sketch", "values": {"sketch": serde_json::to_value(line_sketch(0.0, 0.0, 0.0, 20.0)).unwrap()}, "cache": {"key": "path"}},
                {"id": "sweep", "type": "sweep", "suppressed": true, "values": {}, "cache": {"key": "sweep"}}
            ],
            "connections": [
                {"from": "profile", "to": "sweep", "in": "profile", "out": "sketch"},
                {"from": "path", "to": "sweep", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("suppressed sweep request");
        let mut eval = crate::Eval::new(&request, None);
        let part = eval.evaluate_part("sweep").expect("suppressed sweep part");
        assert!(part.bodies.is_empty());
        assert_eq!(part.sketches.len(), 1);
    }

    #[test]
    fn sweep_errors_on_missing_profile_or_path() {
        let missing_profile: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "path", "type": "sketch", "values": {"sketch": serde_json::to_value(line_sketch(0.0, 0.0, 0.0, 20.0)).unwrap()}, "cache": {"key": "path"}},
                {"id": "sweep", "type": "sweep", "values": {}, "cache": {"key": "sweep"}}
            ],
            "connections": [
                {"from": "path", "to": "sweep", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("missing profile request");
        let out1 = crate::evaluate_exact(missing_profile, crate::EngineCache::new(), None);
        assert!(
            out1.response.node_errors.contains_key("sweep"),
            "expected error on missing profile"
        );

        let missing_path: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "profile", "type": "sketch", "values": {"sketch": serde_json::to_value(square_sketch(5.0)).unwrap()}, "cache": {"key": "profile"}},
                {"id": "sweep", "type": "sweep", "values": {}, "cache": {"key": "sweep"}}
            ],
            "connections": [
                {"from": "profile", "to": "sweep", "in": "profile", "out": "sketch"}
            ]
        }))
        .expect("missing path request");
        let out2 = crate::evaluate_exact(missing_path, crate::EngineCache::new(), None);
        assert!(out2.response.node_errors.contains_key("sweep"), "expected error on missing path");
    }

    #[test]
    fn sweep_tapered_end_scale_volume() {
        // 10x10 square (area 100) swept 20mm along +Z with endScale=0.5 (end 5x5, area 25):
        // Frustum volume = h/3 * (A1 + A2 + sqrt(A1*A2)) = 20/3 * (100 + 25 + 50) = 3500/3.
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "profile", "type": "sketch", "values": {"sketch": serde_json::to_value(square_sketch(5.0)).unwrap()}, "cache": {"key": "profile"}},
                {"id": "path_raw", "type": "sketch", "values": {"sketch": serde_json::to_value(line_sketch(0.0, 0.0, 0.0, 20.0)).unwrap()}, "cache": {"key": "path_raw"}},
                {"id": "path", "type": "translate", "values": {"rx": 90.0}, "cache": {"key": "path"}},
                {"id": "sweep", "type": "sweep", "values": {"endScale": 0.5}, "cache": {"key": "sweep"}}
            ],
            "connections": [
                {"from": "path_raw", "to": "path", "in": "shape", "out": "sketch"},
                {"from": "profile", "to": "sweep", "in": "profile", "out": "sketch"},
                {"from": "path", "to": "sweep", "in": "path", "out": "shape"}
            ]
        }))
        .expect("tapered sweep request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("sweep").expect("tapered sweep exact part");
        assert_eq!(part.bodies.len(), 1);
        let expected = (20.0 / 3.0) * (100.0 + 25.0 + 50.0);
        let actual = volume(&part.bodies[0].brep);
        assert!(
            (actual - expected).abs() < 2.0,
            "expected frustum volume ~{expected}, got {actual}"
        );
    }

    #[test]
    fn pipe_solid_and_hollow_match_exact_brep_volumes() {
        // Solid pipe: diameter 10 (r=5), length 40 -> V = pi * 25 * 40
        let req_solid: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["pipe"], "meshTargets": [],
            "nodes": [
                {"id": "path", "type": "sketch", "values": {"sketch": serde_json::to_value(line_sketch(0.0, 0.0, 40.0, 0.0)).unwrap()}, "cache": {"key": "path"}},
                {"id": "pipe", "type": "pipe", "values": {"diameter": 10.0, "wallThickness": 0.0}, "cache": {"key": "pipe_solid"}}
            ],
            "connections": [
                {"from": "path", "to": "pipe", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("solid pipe request");
        let out_solid = crate::evaluate_exact(req_solid, crate::EngineCache::new(), None);
        assert!(out_solid.response.node_errors.is_empty(), "{:?}", out_solid.response.node_errors);
        let solid_vol = volume(&out_solid.exact_parts["pipe"].bodies[0].brep);
        let expected_solid = std::f64::consts::PI * 25.0 * 40.0;
        assert!(
            (solid_vol - expected_solid).abs() < 5.0,
            "expected solid pipe volume ~{expected_solid}, got {solid_vol}"
        );

        // Hollow pipe: diameter 10 (R=5), wall 2 (r=3), length 40 -> V = pi * (25 - 9) * 40
        let req_hollow: Request = serde_json::from_value(serde_json::json!({
            "requestId": 2, "targets": ["pipe"], "meshTargets": [],
            "nodes": [
                {"id": "path", "type": "sketch", "values": {"sketch": serde_json::to_value(line_sketch(0.0, 0.0, 40.0, 0.0)).unwrap()}, "cache": {"key": "path"}},
                {"id": "pipe", "type": "pipe", "values": {"diameter": 10.0, "wallThickness": 2.0}, "cache": {"key": "pipe_hollow"}}
            ],
            "connections": [
                {"from": "path", "to": "pipe", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("hollow pipe request");
        let out_hollow = crate::evaluate_exact(req_hollow, crate::EngineCache::new(), None);
        assert!(
            out_hollow.response.node_errors.is_empty(),
            "{:?}",
            out_hollow.response.node_errors
        );
        let hollow_vol = volume(&out_hollow.exact_parts["pipe"].bodies[0].brep);
        let expected_hollow = std::f64::consts::PI * (25.0 - 9.0) * 40.0;
        assert!(
            (hollow_vol - expected_hollow).abs() < 5.0,
            "expected hollow pipe volume ~{expected_hollow}, got {hollow_vol}"
        );
    }

    #[test]
    fn pipe_along_arc_and_helix_builds_valid_solids() {
        // 90° arc of radius 30, diameter 8 (r=4) -> V = (pi * 16) * (pi/2 * 30)
        let req_arc: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["pipe"], "meshTargets": [],
            "nodes": [
                {"id": "arc", "type": "sketch", "values": {"sketch": serde_json::to_value(arc_sketch(30.0)).unwrap()}, "cache": {"key": "arc"}},
                {"id": "pipe", "type": "pipe", "values": {"diameter": 8.0, "wallThickness": 0.0}, "cache": {"key": "pipe_arc"}}
            ],
            "connections": [
                {"from": "arc", "to": "pipe", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("arc pipe request");
        let out_arc = crate::evaluate_exact(req_arc, crate::EngineCache::new(), None);
        assert!(out_arc.response.node_errors.is_empty(), "{:?}", out_arc.response.node_errors);
        let arc_vol = volume(&out_arc.exact_parts["pipe"].bodies[0].brep);
        let expected_arc = (std::f64::consts::PI * 16.0) * (std::f64::consts::FRAC_PI_2 * 30.0);
        assert!(
            (arc_vol - expected_arc).abs() < 15.0,
            "expected arc pipe volume ~{expected_arc}, got {arc_vol}"
        );

        // 3D Helix -> Pipe
        let req_helix: Request = serde_json::from_value(serde_json::json!({
            "requestId": 2, "targets": ["pipe"], "meshTargets": [],
            "nodes": [
                {"id": "helix", "type": "helix", "values": {"radius": 15.0, "pitch": 12.0, "turns": 1.0, "segmentsPerTurn": 24.0}, "cache": {"key": "helix"}},
                {"id": "pipe", "type": "pipe", "values": {"diameter": 4.0}, "cache": {"key": "pipe_helix"}}
            ],
            "connections": [
                {"from": "helix", "to": "pipe", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("helix pipe request");
        let out_helix = crate::evaluate_exact(req_helix, crate::EngineCache::new(), None);
        assert!(out_helix.response.node_errors.is_empty(), "{:?}", out_helix.response.node_errors);
        let helix_vol = volume(&out_helix.exact_parts["pipe"].bodies[0].brep);
        assert!(helix_vol > 500.0, "expected positive helix pipe volume, got {helix_vol}");
    }

    #[test]
    fn sweep_align_profile_sweeps_xy_sketch_along_horizontal_line() {
        // Profile is a 10x10 square on XY at origin; path is along +X (in XY plane!).
        // With alignProfile: true, Sweep automatically places the profile perpendicular to +X.
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sweep"], "meshTargets": [],
            "nodes": [
                {"id": "profile", "type": "sketch", "values": {"sketch": serde_json::to_value(square_sketch(5.0)).unwrap()}, "cache": {"key": "profile"}},
                {"id": "path", "type": "sketch", "values": {"sketch": serde_json::to_value(line_sketch(0.0, 0.0, 30.0, 0.0)).unwrap()}, "cache": {"key": "path"}},
                {"id": "sweep", "type": "sweep", "values": {"alignProfile": true}, "cache": {"key": "sweep_aligned"}}
            ],
            "connections": [
                {"from": "profile", "to": "sweep", "in": "profile", "out": "sketch"},
                {"from": "path", "to": "sweep", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("aligned sweep request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let actual = volume(&output.exact_parts["sweep"].bodies[0].brep);
        assert!(
            (actual - 3000.0).abs() < 2.0,
            "expected aligned sweep volume ~3000.0, got {actual}"
        );
    }

    #[test]
    fn pipe_tapered_arc_and_spline_fallback_to_smooth_loft() {
        // Tapered arc (endScale != 1 on an arc triggers scx_make's procedural_sweep error)
        let req_tapered_arc: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["pipe"], "meshTargets": [],
            "nodes": [
                {"id": "arc", "type": "sketch", "values": {"sketch": serde_json::to_value(arc_sketch(30.0)).unwrap()}, "cache": {"key": "arc"}},
                {"id": "pipe", "type": "pipe", "values": {"diameter": 10.0, "wallThickness": 2.0, "endScale": 0.6}, "cache": {"key": "pipe_tapered_arc"}}
            ],
            "connections": [
                {"from": "arc", "to": "pipe", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("tapered arc pipe request");
        let out_tapered = crate::evaluate_exact(req_tapered_arc, crate::EngineCache::new(), None);
        assert!(
            out_tapered.response.node_errors.is_empty(),
            "{:?}",
            out_tapered.response.node_errors
        );
        let vol_tapered = volume(&out_tapered.exact_parts["pipe"].bodies[0].brep);
        assert!(
            vol_tapered > 500.0,
            "expected positive tapered hollow arc pipe volume, got {vol_tapered}"
        );

        // 2D/3D Spline -> Pipe
        let req_spline: Request = serde_json::from_value(serde_json::json!({
            "requestId": 2, "targets": ["pipe"], "meshTargets": [],
            "nodes": [
                {"id": "sp", "type": "spline", "values": {
                    "points": [
                        {"x": 0.0, "y": 0.0, "z": 0.0},
                        {"x": 20.0, "y": 15.0, "z": 10.0},
                        {"x": 45.0, "y": -10.0, "z": 25.0},
                        {"x": 70.0, "y": 5.0, "z": 35.0}
                    ]
                }, "cache": {"key": "sp"}},
                {"id": "pipe", "type": "pipe", "values": {"diameter": 8.0, "wallThickness": 1.5}, "cache": {"key": "pipe_spline"}}
            ],
            "connections": [
                {"from": "sp", "to": "pipe", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("spline pipe request");
        let out_spline = crate::evaluate_exact(req_spline, crate::EngineCache::new(), None);
        assert!(
            out_spline.response.node_errors.is_empty(),
            "{:?}",
            out_spline.response.node_errors
        );
        let spline_brep = &out_spline.exact_parts["pipe"].bodies[0].brep;
        let vol_spline = volume(spline_brep);
        assert!(
            vol_spline > 500.0,
            "expected positive hollow spline pipe volume, got {vol_spline}"
        );
        let spline_faces = spline_brep.faces().count();
        assert!(
            spline_faces <= 8,
            "hollow 3D spline pipe should have <= 8 continuous faces (no chord rings), got {spline_faces}"
        );
    }

    #[test]
    fn sweep_two_arc_sketch_on_plane_along_spline() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["sweep"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "spline",
                    "type": "spline",
                    "cache": {"key": "spline"},
                    "values": {
                        "control": false,
                        "degree": 3,
                        "periodic": false,
                        "points": [
                            {"x": -80.0, "y": 0.0},
                            {"x": -25.0, "y": 45.0},
                            {"x": 25.0, "y": -45.0},
                            {"x": 80.0, "y": 0.0}
                        ]
                    }
                },
                {
                    "id": "plane",
                    "type": "plane",
                    "cache": {"key": "plane"},
                    "values": {"distance": 0.8039421875762515, "mode": "along-path"}
                },
                {
                    "id": "sketch",
                    "type": "sketch",
                    "cache": {"key": "sketch"},
                    "values": {
                        "sketch": {
                            "constraints": [],
                            "curves": [
                                {"centerline": false, "construction": false, "id": "c2", "infinite": false, "kind": {"a": 3, "b": 4, "c": 2, "type": "arc"}},
                                {"centerline": false, "construction": false, "id": "c3", "infinite": false, "kind": {"a": 4, "b": 3, "c": 1, "type": "arc"}}
                            ],
                            "points": [
                                {"fixed": true, "id": "origin", "pos": {"x": 0.0, "y": 0.0}},
                                {"fixed": false, "id": "p2", "pos": {"x": 0.0, "y": 0.0}},
                                {"fixed": false, "id": "p3", "pos": {"x": 13.0, "y": -11.0}},
                                {"fixed": false, "id": "p4", "pos": {"x": 0.4296635217107969, "y": -13.446761292523602}},
                                {"fixed": false, "id": "p5", "pos": {"x": 13.332405443806445, "y": 1.8019337063167082}}
                            ],
                            "view": {"hide_constraints": false, "hide_construction": false, "hide_dimensions": false, "hide_points": false, "hide_projected": false, "no_snap": false, "slice": false, "three_d": false}
                        }
                    }
                },
                {
                    "id": "sweep",
                    "type": "sweep",
                    "cache": {"key": "sweep"},
                    "values": {}
                }
            ],
            "connections": [
                {"from": "spline", "to": "plane", "in": "shape", "out": "sketch"},
                {"from": "plane", "to": "sketch", "in": "plane", "out": "shape"},
                {"from": "spline", "to": "sweep", "in": "path", "out": "sketch"},
                {"from": "sketch", "to": "sweep", "in": "profile", "out": "sketch"}
            ]
        }))
        .expect("request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
        let brep = &out.exact_parts["sweep"].bodies[0].brep;
        let vol = volume(brep);
        assert!(vol > 100.0, "expected positive sweep volume, got {vol}");
        let face_count = brep.faces().count();
        assert!(
            face_count <= 4,
            "sweep_stations should emit 1 continuous face per profile edge + 2 caps (no station edge rings), got {face_count} faces"
        );
    }

    /// Regression: the two-arc sketch scaled to 0.2 on the same cubic spline, with its plane
    /// at 0.4. The kernel refuses this sweep as a law fold (`LawFault::Folds`), which the
    /// station sweep must still build.
    #[test]
    fn sweep_two_arc_sketch_scaled_by_fifth_builds_by_station_fallback() {
        const S: f64 = 0.2;
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["sweep"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "spline",
                    "type": "spline",
                    "cache": {"key": "spline"},
                    "values": {
                        "control": false,
                        "degree": 3,
                        "periodic": false,
                        "points": [
                            {"x": -80.0, "y": 0.0},
                            {"x": -25.0, "y": 45.0},
                            {"x": 25.0, "y": -45.0},
                            {"x": 80.0, "y": 0.0}
                        ]
                    }
                },
                {
                    "id": "plane",
                    "type": "plane",
                    "cache": {"key": "plane"},
                    "values": {"distance": 0.4, "mode": "along-path"}
                },
                {
                    "id": "sketch",
                    "type": "sketch",
                    "cache": {"key": "sketch"},
                    "values": {
                        "sketch": {
                            "constraints": [],
                            "curves": [
                                {"centerline": false, "construction": false, "id": "c2", "infinite": false, "kind": {"a": 3, "b": 4, "c": 2, "type": "arc"}},
                                {"centerline": false, "construction": false, "id": "c3", "infinite": false, "kind": {"a": 4, "b": 3, "c": 1, "type": "arc"}}
                            ],
                            "points": [
                                {"fixed": true, "id": "origin", "pos": {"x": 0.0, "y": 0.0}},
                                {"fixed": false, "id": "p2", "pos": {"x": 0.0, "y": 0.0}},
                                {"fixed": false, "id": "p3", "pos": {"x": 13.0 * S, "y": -11.0 * S}},
                                {"fixed": false, "id": "p4", "pos": {"x": 0.4296635217107969 * S, "y": -13.446761292523602 * S}},
                                {"fixed": false, "id": "p5", "pos": {"x": 13.332405443806445 * S, "y": 1.8019337063167082 * S}}
                            ],
                            "view": {"hide_constraints": false, "hide_construction": false, "hide_dimensions": false, "hide_points": false, "hide_projected": false, "no_snap": false, "slice": false, "three_d": false}
                        }
                    }
                },
                {
                    "id": "sweep",
                    "type": "sweep",
                    "cache": {"key": "sweep"},
                    "values": {}
                }
            ],
            "connections": [
                {"from": "spline", "to": "plane", "in": "shape", "out": "sketch"},
                {"from": "plane", "to": "sketch", "in": "plane", "out": "shape"},
                {"from": "spline", "to": "sweep", "in": "path", "out": "sketch"},
                {"from": "sketch", "to": "sweep", "in": "profile", "out": "sketch"}
            ]
        }))
        .expect("request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
        let part = &out.exact_parts["sweep"];
        assert_eq!(part.bodies.len(), 1, "expected exactly one swept body");
        let brep = &part.bodies[0].brep;
        let vol = volume(brep);
        let expected = 9642.437;
        assert!(
            (vol - expected).abs() <= expected * 0.001,
            "expected sweep volume {expected} mm³ within 0.1%, got {vol} mm³"
        );
        let face_count = brep.faces().count();
        assert!(
            face_count <= 4,
            "sweep_stations should emit 1 continuous face per profile edge + 2 caps (no station edge rings), got {face_count} faces"
        );
    }

    #[test]
    fn pipe_along_two_point_3d_spline_builds_analytic_tube() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["outlet_pipe"],
            "nodes": [
                {
                    "id": "outlet_path",
                    "type": "spline",
                    "cache": {"key": "outlet_path"},
                    "values": {
                        "control": false,
                        "degree": 3,
                        "periodic": false,
                        "points": [
                            {"x": 340.0, "y": -125.0, "z": 115.0},
                            {"x": 415.0, "y": -125.0, "z": 115.0}
                        ]
                    }
                },
                {
                    "id": "outlet_pipe",
                    "type": "pipe",
                    "cache": {"key": "outlet_pipe"},
                    "values": {
                        "diameter": 69.0,
                        "wallThickness": 2.5,
                        "endScale": 1.0
                    }
                }
            ],
            "connections": [
                {"from": "outlet_path", "to": "outlet_pipe", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
        let brep = &out.exact_parts["outlet_pipe"].bodies[0].brep;
        let expected = std::f64::consts::PI * (34.5_f64.powi(2) - 32.0_f64.powi(2)) * 75.0;
        let vol = volume(brep);
        assert!(
            (vol - expected).abs() / expected < 0.02,
            "expected hollow tube volume ~{expected:.1}, got {vol:.1}"
        );
    }

    #[test]
    fn helix_nine_turns_pipe_uses_analytic_sweep_helix() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["pipe"],
            "nodes": [
                {
                    "id": "helix",
                    "type": "helix",
                    "cache": {"key": "helix"},
                    "values": {"turns": 9.0, "height": 120.0}
                },
                {
                    "id": "pipe",
                    "type": "pipe",
                    "cache": {"key": "pipe"},
                    "values": {"diameter": 9.0}
                }
            ],
            "connections": [
                {"from": "helix", "to": "pipe", "in": "path", "out": "shape"}
            ]
        }))
        .expect("request");
        let started = std::time::Instant::now();
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        let elapsed = started.elapsed();
        assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
        let brep = &out.exact_parts["pipe"].bodies[0].brep;
        let vol = volume(brep);
        assert!(vol > 1000.0, "expected positive 9-turn helix pipe volume, got {vol}");
        // Analytic `scx_paths::sweep_helix` produces 1 continuous helical wall + 2 caps = 3 faces.
        let faces = brep.faces().count();
        assert!(faces <= 4, "expected analytic helix pipe (<=4 faces), got {faces} faces");
        assert!(
            elapsed.as_secs_f64() < 2.0,
            "analytic 9-turn helix pipe should be fast, took {elapsed:?}"
        );
    }

    #[test]
    fn helix_overlapping_coils_unions_fast_via_meridian_plane() {
        // Default helix height is 20 mm; 9 turns gives pitch 2.22 mm < 9 mm pipe diameter.
        // Retrying in the meridian plane lets `scx_make::screw::meeting` build the exact
        // solid union of overlapping coils quickly instead of refusing or stalling.
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["pipe"],
            "nodes": [
                {
                    "id": "helix",
                    "type": "helix",
                    "cache": {"key": "helix"},
                    "values": {"turns": 9.0}
                },
                {
                    "id": "pipe",
                    "type": "pipe",
                    "cache": {"key": "pipe"},
                    "values": {"diameter": 9.0}
                }
            ],
            "connections": [
                {"from": "helix", "to": "pipe", "in": "path", "out": "shape"}
            ]
        }))
        .expect("request");
        let started = std::time::Instant::now();
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        let elapsed = started.elapsed();
        assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
        let brep = &out.exact_parts["pipe"].bodies[0].brep;
        let vol = volume(brep);
        assert!(vol > 1000.0, "expected positive overlapping-coil volume, got {vol}");
        assert!(
            elapsed.as_secs_f64() < 2.0,
            "overlapping-coil analytic helix union should be fast, took {elapsed:?}"
        );
    }
}
