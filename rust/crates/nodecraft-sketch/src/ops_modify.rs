//! Tier-1 sketch modification operations: extend, break, chamfer, offset,
//! mirror, and rectangular / circular patterns.

use crate::model::{ConstraintKind, CurveKind, Sketch, Vec2};
use crate::nurbs::{Nurbs, catmull_rom_to_nurbs};
use crate::ops::{
    ANGLE_DEDUP_TOL, EllipseFrame, PARAM_DEDUP_TOL, PREVIEW_STEPS, SNAP_TOL, SplineRep,
    apply_style, ccw_sweep, circle_circle_intersections, circle_curve_intersections,
    circle_curve_intersections_curve, dedup_cyclic_angles, ellipse_curve_intersections,
    emit_nurbs_spline, find_cyclic_gap, find_interval, infinite_line_curve_intersections,
    line_circle_intersections, line_curve_intersections, norm_angle, seg_seg_intersect,
    spline_curve_intersections,
};
use std::collections::{HashMap, HashSet};
use std::f64::consts::{PI, TAU};

// ---------------------------------------------------------------------------
// 1. Extend & Break
// ---------------------------------------------------------------------------

enum ExtendPlan {
    Line {
        extend_start: bool,
        from: Vec2,
        target: Vec2,
    },
    Arc {
        extend_start: bool,
        pc: Vec2,
        r: f64,
        preview_start: f64,
        preview_sweep: f64,
        target: Vec2,
    },
}

fn compute_extend_plan(sketch: &Sketch, curve_idx: usize, click: Vec2) -> Option<ExtendPlan> {
    let curve = sketch.curves.get(curve_idx)?;
    match curve.kind {
        CurveKind::Line { a, b } => {
            let pa = sketch.points.get(a)?.pos;
            let pb = sketch.points.get(b)?.pos;
            let d = pb - pa;
            if d.length_sq() < 1.0e-12 {
                return None;
            }
            let extend_start = click.dist(pa) < click.dist(pb);
            let mut best_t: Option<f64> = None;
            for (other_idx, other) in sketch.curves.iter().enumerate() {
                if other_idx == curve_idx {
                    continue;
                }
                for t in infinite_line_curve_intersections(sketch, pa, pb, other) {
                    if !t.is_finite() {
                        continue;
                    }
                    if extend_start {
                        if t < -PARAM_DEDUP_TOL && best_t.is_none_or(|cur| t > cur) {
                            best_t = Some(t);
                        }
                    } else if t > 1.0 + PARAM_DEDUP_TOL && best_t.is_none_or(|cur| t < cur) {
                        best_t = Some(t);
                    }
                }
            }
            let t = best_t?;
            let target = pa + d * t;
            let from = if extend_start { pa } else { pb };
            Some(ExtendPlan::Line { extend_start, from, target })
        }
        CurveKind::Arc { c, a, b } => {
            let pc = sketch.points.get(c)?.pos;
            let pa = sketch.points.get(a)?.pos;
            let pb = sketch.points.get(b)?.pos;
            let r = pc.dist(pa);
            if r < 1.0e-9 {
                return None;
            }
            let start = norm_angle((pa.y - pc.y).atan2(pa.x - pc.x));
            let end = norm_angle((pb.y - pc.y).atan2(pb.x - pc.x));
            let sweep = ccw_sweep(start, end);
            let max_ext = TAU - sweep - ANGLE_DEDUP_TOL;
            if max_ext <= ANGLE_DEDUP_TOL {
                return None;
            }
            let extend_start = click.dist(pa) < click.dist(pb);
            let mut best_delta: Option<f64> = None;
            for (other_idx, other) in sketch.curves.iter().enumerate() {
                if other_idx == curve_idx {
                    continue;
                }
                for pt in circle_curve_intersections_curve(sketch, pc, r, other) {
                    let ang = norm_angle((pt.y - pc.y).atan2(pt.x - pc.x));
                    let delta =
                        if extend_start { norm_angle(start - ang) } else { norm_angle(ang - end) };
                    if delta > ANGLE_DEDUP_TOL
                        && delta < max_ext
                        && best_delta.is_none_or(|cur| delta < cur)
                    {
                        best_delta = Some(delta);
                    }
                }
            }
            let delta = best_delta?;
            let (preview_start, target_ang) = if extend_start {
                let target_ang = norm_angle(start - delta);
                (target_ang, target_ang)
            } else {
                let target_ang = norm_angle(end + delta);
                (end, target_ang)
            };
            let target = Vec2::new(pc.x + r * target_ang.cos(), pc.y + r * target_ang.sin());
            Some(ExtendPlan::Arc {
                extend_start,
                pc,
                r,
                preview_start,
                preview_sweep: delta,
                target,
            })
        }
        _ => None,
    }
}

/// Return a 2D polyline preview of the extension that [`extend_curve`] would
/// add to `curve_idx` near `cursor`.
#[must_use]
pub fn extend_preview_points(sketch: &Sketch, curve_idx: usize, cursor: Vec2) -> Option<Vec<Vec2>> {
    match compute_extend_plan(sketch, curve_idx, cursor)? {
        ExtendPlan::Line { from, target, .. } => Some(vec![from, target]),
        ExtendPlan::Arc { pc, r, preview_start, preview_sweep, .. } => {
            let pts: Vec<Vec2> = (0..=PREVIEW_STEPS)
                .map(|i| {
                    let ang = preview_start + preview_sweep * (i as f64) / (PREVIEW_STEPS as f64);
                    Vec2::new(pc.x + r * ang.cos(), pc.y + r * ang.sin())
                })
                .collect();
            (pts.len() >= 2).then_some(pts)
        }
    }
}

/// Extend a line or arc past the endpoint nearer `click` until it meets the
/// nearest intersection with another curve in `sketch`.
pub fn extend_curve(sketch: &mut Sketch, curve_idx: usize, click: Vec2) -> Result<bool, String> {
    if curve_idx >= sketch.curves.len() {
        return Err(format!("unknown curve index {curve_idx}"));
    }
    let Some(plan) = compute_extend_plan(sketch, curve_idx, click) else {
        return Ok(false);
    };
    match plan {
        ExtendPlan::Line { extend_start, target, .. } => {
            let new_pt = sketch.add_or_snap_point(target, SNAP_TOL).map_err(|e| e.to_string())?;
            if let CurveKind::Line { a, b } = &mut sketch.curves[curve_idx].kind {
                if extend_start {
                    *a = new_pt;
                } else {
                    *b = new_pt;
                }
            }
            Ok(true)
        }
        ExtendPlan::Arc { extend_start, target, .. } => {
            let new_pt = sketch.add_or_snap_point(target, SNAP_TOL).map_err(|e| e.to_string())?;
            if let CurveKind::Arc { a, b, .. } = &mut sketch.curves[curve_idx].kind {
                if extend_start {
                    *a = new_pt;
                } else {
                    *b = new_pt;
                }
            }
            Ok(true)
        }
    }
}

/// Split `curve_idx` at its bounding intersections around `click` (or at
/// `click` projected onto the curve if no intersections exist), keeping all
/// resulting sub-segments as separate curves sharing the split point(s).
pub fn break_curve(sketch: &mut Sketch, curve_idx: usize, click: Vec2) -> Result<bool, String> {
    let curve =
        sketch.curves.get(curve_idx).ok_or_else(|| format!("unknown curve index {curve_idx}"))?;
    let style = (curve.construction, curve.centerline, false);
    match curve.kind.clone() {
        CurveKind::Line { a, b } => {
            let pa = sketch.points[a].pos;
            let pb = sketch.points[b].pos;
            let d = pb - pa;
            let len_sq = d.length_sq();
            if len_sq < 1.0e-12 {
                return Ok(false);
            }
            let t_click = ((click - pa).dot(d) / len_sq).clamp(0.0, 1.0);
            let mut splits = vec![0.0_f64, 1.0_f64];
            for (other_idx, other) in sketch.curves.iter().enumerate() {
                if other_idx == curve_idx {
                    continue;
                }
                for t in line_curve_intersections(sketch, pa, pb, &other.kind) {
                    if t > PARAM_DEDUP_TOL && t < 1.0 - PARAM_DEDUP_TOL {
                        splits.push(t);
                    }
                }
            }
            splits.sort_by(|x, y| x.total_cmp(y));
            splits.dedup_by(|x, y| (*x - *y).abs() < PARAM_DEDUP_TOL);

            let cuts = select_open_break_cuts(&splits, t_click, 1.0, PARAM_DEDUP_TOL);
            if cuts.is_empty() {
                return Ok(false);
            }
            sketch.remove_curve(curve_idx);
            let mut pts = Vec::with_capacity(cuts.len() + 2);
            pts.push(a);
            for t in cuts {
                let p =
                    sketch.add_or_snap_point(pa + d * t, SNAP_TOL).map_err(|e| e.to_string())?;
                pts.push(p);
            }
            pts.push(b);
            for w in pts.windows(2) {
                if w[0] != w[1] {
                    let idx = sketch.add_line_pts(w[0], w[1], None).map_err(|e| e.to_string())?;
                    apply_style(sketch, idx, style);
                }
            }
            Ok(true)
        }
        CurveKind::Arc { c, a, b } => {
            let pc = sketch.points[c].pos;
            let pa = sketch.points[a].pos;
            let pb = sketch.points[b].pos;
            let r = pc.dist(pa);
            if r < 1.0e-9 {
                return Ok(false);
            }
            let start = norm_angle((pa.y - pc.y).atan2(pa.x - pc.x));
            let end = norm_angle((pb.y - pc.y).atan2(pb.x - pc.x));
            let sweep = ccw_sweep(start, end);
            let click_delta =
                norm_angle(norm_angle((click.y - pc.y).atan2(click.x - pc.x)) - start);

            let mut splits = vec![0.0_f64, sweep];
            for (other_idx, other) in sketch.curves.iter().enumerate() {
                if other_idx == curve_idx {
                    continue;
                }
                for pt in circle_curve_intersections(sketch, pc, r, &other.kind) {
                    let delta = norm_angle(norm_angle((pt.y - pc.y).atan2(pt.x - pc.x)) - start);
                    if delta > ANGLE_DEDUP_TOL && delta < sweep - ANGLE_DEDUP_TOL {
                        splits.push(delta);
                    }
                }
            }
            splits.sort_by(|x, y| x.total_cmp(y));
            splits.dedup_by(|x, y| (*x - *y).abs() < ANGLE_DEDUP_TOL);

            let cuts = select_open_break_cuts(&splits, click_delta, sweep, ANGLE_DEDUP_TOL);
            if cuts.is_empty() {
                return Ok(false);
            }
            sketch.remove_curve(curve_idx);
            let mut pts = Vec::with_capacity(cuts.len() + 2);
            pts.push(a);
            for delta in cuts {
                let ang = start + delta;
                let pos = Vec2::new(pc.x + r * ang.cos(), pc.y + r * ang.sin());
                let p = sketch.add_or_snap_point(pos, SNAP_TOL).map_err(|e| e.to_string())?;
                pts.push(p);
            }
            pts.push(b);
            for w in pts.windows(2) {
                if w[0] != w[1] {
                    let idx = sketch
                        .add_curve(CurveKind::Arc { c, a: w[0], b: w[1] }, None)
                        .map_err(|e| e.to_string())?;
                    apply_style(sketch, idx, style);
                }
            }
            Ok(true)
        }
        CurveKind::Circle { c, r } => {
            let pc = sketch.points[c].pos;
            let mut angles = Vec::new();
            for (other_idx, other) in sketch.curves.iter().enumerate() {
                if other_idx == curve_idx {
                    continue;
                }
                for pt in circle_curve_intersections(sketch, pc, r, &other.kind) {
                    angles.push(norm_angle((pt.y - pc.y).atan2(pt.x - pc.x)));
                }
            }
            dedup_cyclic_angles(&mut angles);
            let click_angle = norm_angle((click.y - pc.y).atan2(click.x - pc.x));
            let (a0, a1) = select_closed_break_pair(&angles, click_angle);
            let p0_pos = Vec2::new(pc.x + r * a0.cos(), pc.y + r * a0.sin());
            let p1_pos = Vec2::new(pc.x + r * a1.cos(), pc.y + r * a1.sin());
            sketch.remove_curve(curve_idx);
            let p0 = sketch.add_or_snap_point(p0_pos, SNAP_TOL).map_err(|e| e.to_string())?;
            let p1 = sketch.add_or_snap_point(p1_pos, SNAP_TOL).map_err(|e| e.to_string())?;
            let idx1 = sketch
                .add_curve(CurveKind::Arc { c, a: p0, b: p1 }, None)
                .map_err(|e| e.to_string())?;
            apply_style(sketch, idx1, style);
            let idx2 = sketch
                .add_curve(CurveKind::Arc { c, a: p1, b: p0 }, None)
                .map_err(|e| e.to_string())?;
            apply_style(sketch, idx2, style);
            Ok(true)
        }
        CurveKind::Ellipse { c, m, r } => {
            let Some(frame) = EllipseFrame::from_sketch(sketch, c, m, r) else {
                return Ok(false);
            };
            let mut angles = Vec::new();
            for (other_idx, other) in sketch.curves.iter().enumerate() {
                if other_idx == curve_idx {
                    continue;
                }
                for pt in ellipse_curve_intersections(sketch, frame, &other.kind) {
                    angles.push(frame.angle_of(pt));
                }
            }
            dedup_cyclic_angles(&mut angles);
            let click_angle = frame.closest_angle(click);
            let (a0, a1) = select_closed_break_pair(&angles, click_angle);
            let s1 = ccw_sweep(a0, a1);
            let s2 = ccw_sweep(a1, a0);
            let (ctrl1, n1) = frame.arc_to_nurbs(a0, s1);
            let (ctrl2, n2) = frame.arc_to_nurbs(a1, s2);
            sketch.remove_curve(curve_idx);
            emit_nurbs_spline(sketch, &ctrl1, 2, n1, style).map_err(|e| e.to_string())?;
            emit_nurbs_spline(sketch, &ctrl2, 2, n2, style).map_err(|e| e.to_string())?;
            Ok(true)
        }
        CurveKind::Spline { pts, degree, periodic, nurbs, .. } => {
            let Some(rep) = SplineRep::from_kind(sketch, &pts, degree, periodic, nurbs.as_ref())
            else {
                return Ok(false);
            };
            let t_click = rep.closest_param(click);
            let mut ts = Vec::new();
            for (other_idx, other) in sketch.curves.iter().enumerate() {
                if other_idx == curve_idx {
                    continue;
                }
                ts.extend(spline_curve_intersections(sketch, &rep, &other.kind));
            }
            if rep.periodic {
                let mut angles: Vec<f64> = ts.into_iter().map(|t| norm_angle(t * TAU)).collect();
                dedup_cyclic_angles(&mut angles);
                let (a0, a1) = select_closed_break_pair(&angles, norm_angle(t_click * TAU));
                let t0 = (a0 / TAU).clamp(0.0, 1.0);
                let t1 = (a1 / TAU).clamp(0.0, 1.0);
                let (lo, hi) = if t0 < t1 { (t0, t1) } else { (t1, t0) };
                sketch.remove_curve(curve_idx);
                if let Some((c1, n1)) =
                    rep.nurbs.extract_subcurve_unit(&rep.ctrl, rep.degree, lo, hi)
                {
                    emit_nurbs_spline(sketch, &c1, rep.degree, n1, style)
                        .map_err(|e| e.to_string())?;
                }
                if lo > PARAM_DEDUP_TOL
                    && let Some((c2, n2)) =
                        rep.nurbs.extract_subcurve_unit(&rep.ctrl, rep.degree, 0.0, lo)
                {
                    emit_nurbs_spline(sketch, &c2, rep.degree, n2, style)
                        .map_err(|e| e.to_string())?;
                }
                if hi < 1.0 - PARAM_DEDUP_TOL
                    && let Some((c3, n3)) =
                        rep.nurbs.extract_subcurve_unit(&rep.ctrl, rep.degree, hi, 1.0)
                {
                    emit_nurbs_spline(sketch, &c3, rep.degree, n3, style)
                        .map_err(|e| e.to_string())?;
                }
                Ok(true)
            } else {
                let mut splits = vec![0.0_f64, 1.0_f64];
                for t in ts {
                    if t > PARAM_DEDUP_TOL && t < 1.0 - PARAM_DEDUP_TOL {
                        splits.push(t);
                    }
                }
                splits.sort_by(|x, y| x.total_cmp(y));
                splits.dedup_by(|x, y| (*x - *y).abs() < PARAM_DEDUP_TOL);
                let cuts = select_open_break_cuts(&splits, t_click, 1.0, PARAM_DEDUP_TOL);
                if cuts.is_empty() {
                    return Ok(false);
                }
                let mut bounds = Vec::with_capacity(cuts.len() + 2);
                bounds.push(0.0);
                bounds.extend(cuts);
                bounds.push(1.0);
                sketch.remove_curve(curve_idx);
                for w in bounds.windows(2) {
                    if let Some((ctrl, n)) =
                        rep.nurbs.extract_subcurve_unit(&rep.ctrl, rep.degree, w[0], w[1])
                    {
                        emit_nurbs_spline(sketch, &ctrl, rep.degree, n, style)
                            .map_err(|e| e.to_string())?;
                    }
                }
                Ok(true)
            }
        }
    }
}

fn select_open_break_cuts(splits: &[f64], t_click: f64, span_end: f64, tol: f64) -> Vec<f64> {
    if splits.len() <= 2 {
        if t_click > tol && t_click < span_end - tol {
            return vec![t_click];
        }
        return Vec::new();
    }
    let seg_i = find_interval(splits, t_click);
    let mut cuts = Vec::new();
    if splits[seg_i] > tol && splits[seg_i] < span_end - tol {
        cuts.push(splits[seg_i]);
    }
    if splits[seg_i + 1] > tol && splits[seg_i + 1] < span_end - tol {
        cuts.push(splits[seg_i + 1]);
    }
    cuts
}

fn select_closed_break_pair(angles: &[f64], click_angle: f64) -> (f64, f64) {
    if angles.len() >= 2 {
        let gap = find_cyclic_gap(angles, click_angle);
        (angles[gap], angles[(gap + 1) % angles.len()])
    } else if angles.len() == 1 {
        let a0 = angles[0];
        let a1 = if norm_angle(click_angle - a0) > ANGLE_DEDUP_TOL
            && norm_angle(a0 - click_angle) > ANGLE_DEDUP_TOL
        {
            click_angle
        } else {
            norm_angle(a0 + PI)
        };
        (a0, a1)
    } else {
        (click_angle, norm_angle(click_angle + PI))
    }
}

// ---------------------------------------------------------------------------
// 2. Chamfer
// ---------------------------------------------------------------------------

/// Specification for a corner chamfer between two meeting lines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ChamferSpec {
    Equal(f64),
    TwoDistance(f64, f64),
    DistanceAngle { distance: f64, angle_deg: f64 },
}

/// Bevel the corner where `line_a` and `line_b` meet, trimming both lines back
/// and inserting the chamfer segment. Returns the new chamfer curve index.
pub fn chamfer_corner(
    sketch: &mut Sketch,
    line_a: usize,
    line_b: usize,
    spec: ChamferSpec,
) -> Result<usize, String> {
    if line_a == line_b {
        return Err("chamfer requires two distinct lines".into());
    }
    let (a0, a1) = match sketch.curves.get(line_a).map(|c| &c.kind) {
        Some(CurveKind::Line { a, b }) => (*a, *b),
        _ => return Err(format!("curve:{line_a} is not a line")),
    };
    let (b0, b1) = match sketch.curves.get(line_b).map(|c| &c.kind) {
        Some(CurveKind::Line { a, b }) => (*a, *b),
        _ => return Err(format!("curve:{line_b} is not a line")),
    };

    let pairs = [(a0, a1, b0, b1), (a0, a1, b1, b0), (a1, a0, b0, b1), (a1, a0, b1, b0)];
    let (corner_a, far_a, corner_b, far_b) = pairs
        .into_iter()
        .find(|&(ca, _, cb, _)| {
            ca == cb || sketch.points[ca].pos.dist(sketch.points[cb].pos) <= SNAP_TOL
        })
        .ok_or_else(|| "selected lines do not meet at a corner".to_owned())?;

    let p_corner = sketch.points[corner_a].pos;
    let va = sketch.points[far_a].pos - p_corner;
    let vb = sketch.points[far_b].pos - p_corner;
    let len_a = va.length();
    let len_b = vb.length();
    let (Some(ua), Some(ub)) = (va.normalized(), vb.normalized()) else {
        return Err("degenerate line at corner".into());
    };

    let theta = ua.dot(ub).clamp(-1.0, 1.0).acos();
    if theta < 1.0e-4 || (PI - theta) < 1.0e-4 {
        return Err("cannot chamfer collinear lines".into());
    }

    let (d_a, d_b) = match spec {
        ChamferSpec::Equal(d) => (d, d),
        ChamferSpec::TwoDistance(d1, d2) => (d1, d2),
        ChamferSpec::DistanceAngle { distance, angle_deg } => {
            if !(angle_deg.is_finite() && angle_deg > 1.0e-3 && angle_deg < 180.0 - 1.0e-3) {
                return Err("chamfer angle must be in (0, 180) degrees".into());
            }
            let alpha = angle_deg.to_radians();
            let beta = PI - theta - alpha;
            if beta <= 1.0e-4 {
                return Err("chamfer angle is too large for corner angle".into());
            }
            (distance, distance * alpha.sin() / beta.sin())
        }
    };

    if !(d_a.is_finite() && d_b.is_finite() && d_a > 1.0e-6 && d_b > 1.0e-6) {
        return Err("chamfer distances must be positive and finite".into());
    }
    if d_a >= len_a - 1.0e-6 || d_b >= len_b - 1.0e-6 {
        return Err("chamfer distance exceeds line length".into());
    }

    let p_cut_a = sketch.add_point(p_corner + ua * d_a, None).map_err(|e| e.to_string())?;
    let p_cut_b = sketch.add_point(p_corner + ub * d_b, None).map_err(|e| e.to_string())?;

    if let CurveKind::Line { a, b } = &mut sketch.curves[line_a].kind {
        if *a == corner_a {
            *a = p_cut_a;
        } else {
            *b = p_cut_a;
        }
    }
    if let CurveKind::Line { a, b } = &mut sketch.curves[line_b].kind {
        if *a == corner_b {
            *a = p_cut_b;
        } else {
            *b = p_cut_b;
        }
    }

    sketch.add_line_pts(p_cut_a, p_cut_b, None).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// 3. Offset
// ---------------------------------------------------------------------------

/// Options controlling [`offset_curves`] and [`offset_preview_points`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffsetOptions {
    pub distance: f64,
    pub chain: bool,
    pub symmetric: bool,
}

#[derive(Clone, Debug)]
enum OffsetGeom {
    Line {
        a: Vec2,
        b: Vec2,
    },
    Circle {
        center: Vec2,
        radius: f64,
    },
    /// Oriented arc along the offset chain. `ccw` is true if the chain travels
    /// CCW from `start` to `end`, false if CW (stored as CCW `(end, start)` when
    /// committed to the sketch).
    Arc {
        center: Vec2,
        radius: f64,
        start: Vec2,
        end: Vec2,
        ccw: bool,
    },
    Spline {
        ctrl: Vec<Vec2>,
        nurbs: Nurbs,
        degree: u8,
    },
}

impl OffsetGeom {
    fn start_pt(&self) -> Option<Vec2> {
        match self {
            Self::Line { a, .. } => Some(*a),
            Self::Arc { start, .. } => Some(*start),
            Self::Spline { ctrl, .. } => ctrl.first().copied(),
            Self::Circle { .. } => None,
        }
    }

    fn end_pt(&self) -> Option<Vec2> {
        match self {
            Self::Line { b, .. } => Some(*b),
            Self::Arc { end, .. } => Some(*end),
            Self::Spline { ctrl, .. } => ctrl.last().copied(),
            Self::Circle { .. } => None,
        }
    }

    fn sample(&self) -> Vec<Vec2> {
        match self {
            Self::Line { a, b } => vec![*a, *b],
            Self::Circle { center, radius } => (0..=PREVIEW_STEPS)
                .map(|i| {
                    let t = TAU * (i as f64) / (PREVIEW_STEPS as f64);
                    Vec2::new(center.x + radius * t.cos(), center.y + radius * t.sin())
                })
                .collect(),
            Self::Arc { center, radius, start, end, ccw } => {
                let (p0, p1) = if *ccw { (*start, *end) } else { (*end, *start) };
                let a0 = norm_angle((p0.y - center.y).atan2(p0.x - center.x));
                let a1 = norm_angle((p1.y - center.y).atan2(p1.x - center.x));
                let sw = ccw_sweep(a0, a1);
                (0..=PREVIEW_STEPS)
                    .map(|i| {
                        let ang = a0 + sw * (i as f64) / (PREVIEW_STEPS as f64);
                        Vec2::new(center.x + radius * ang.cos(), center.y + radius * ang.sin())
                    })
                    .collect()
            }
            Self::Spline { ctrl, nurbs, degree, .. } => {
                nurbs.polyline(ctrl, *degree, PREVIEW_STEPS)
            }
        }
    }
}

fn curve_endpoints(sketch: &Sketch, idx: usize) -> Option<(Vec2, Vec2)> {
    match &sketch.curves.get(idx)?.kind {
        CurveKind::Line { a, b } => Some((sketch.points.get(*a)?.pos, sketch.points.get(*b)?.pos)),
        CurveKind::Arc { a, b, .. } => {
            Some((sketch.points.get(*a)?.pos, sketch.points.get(*b)?.pos))
        }
        CurveKind::Spline { pts, periodic: false, .. } if pts.len() >= 2 => {
            Some((sketch.points.get(pts[0])?.pos, sketch.points.get(*pts.last()?)?.pos))
        }
        _ => None,
    }
}

/// Partition seeds (and connected open curves if `chain` is true) into standalone
/// closed curves and ordered chains `Vec<(curve_idx, reversed)>` with a `closed` flag.
fn collect_offset_groups(
    sketch: &Sketch,
    seed_curves: &[usize],
    chain: bool,
) -> (Vec<usize>, Vec<(Vec<(usize, bool)>, bool)>) {
    let mut standalone = Vec::new();
    let mut open_seeds = Vec::new();
    let mut seen_seed = HashSet::new();
    for &idx in seed_curves {
        if idx >= sketch.curves.len() || !seen_seed.insert(idx) {
            continue;
        }
        if curve_endpoints(sketch, idx).is_some() {
            open_seeds.push(idx);
        } else {
            standalone.push(idx);
        }
    }

    if !chain {
        let chains = open_seeds.into_iter().map(|idx| (vec![(idx, false)], false)).collect();
        return (standalone, chains);
    }

    let mut used = HashSet::new();
    let mut chains = Vec::new();
    let open_candidates: Vec<(usize, Vec2, Vec2)> = sketch
        .curves
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            if c.construction || c.centerline || c.infinite {
                return None;
            }
            let (p0, p1) = curve_endpoints(sketch, i)?;
            Some((i, p0, p1))
        })
        .collect();

    for seed in open_seeds {
        if !used.insert(seed) {
            continue;
        }
        let Some((mut chain_start, mut chain_end)) = curve_endpoints(sketch, seed) else {
            continue;
        };
        let mut ordered = vec![(seed, false)];

        // Grow forward from chain_end.
        loop {
            let next = open_candidates.iter().find_map(|&(i, p0, p1)| {
                if used.contains(&i) {
                    return None;
                }
                if p0.dist(chain_end) <= SNAP_TOL {
                    Some((i, false, p1))
                } else if p1.dist(chain_end) <= SNAP_TOL {
                    Some((i, true, p0))
                } else {
                    None
                }
            });
            let Some((ni, rev, new_end)) = next else { break };
            used.insert(ni);
            ordered.push((ni, rev));
            chain_end = new_end;
            if chain_end.dist(chain_start) <= SNAP_TOL {
                break;
            }
        }

        // Grow backward from chain_start if not already closed.
        if chain_end.dist(chain_start) > SNAP_TOL {
            loop {
                let prev = open_candidates.iter().find_map(|&(i, p0, p1)| {
                    if used.contains(&i) {
                        return None;
                    }
                    if p1.dist(chain_start) <= SNAP_TOL {
                        Some((i, false, p0))
                    } else if p0.dist(chain_start) <= SNAP_TOL {
                        Some((i, true, p1))
                    } else {
                        None
                    }
                });
                let Some((pi, rev, new_start)) = prev else { break };
                used.insert(pi);
                ordered.insert(0, (pi, rev));
                chain_start = new_start;
                if chain_end.dist(chain_start) <= SNAP_TOL {
                    break;
                }
            }
        }

        let is_closed = ordered.len() >= 2 && chain_end.dist(chain_start) <= SNAP_TOL;
        chains.push((ordered, is_closed));
    }

    (standalone, chains)
}

fn chain_side_sign(sketch: &Sketch, chain: &[(usize, bool)], side_pt: Vec2) -> f64 {
    let mut best_d2 = f64::INFINITY;
    let mut best_sign = 1.0_f64;

    for &(idx, rev) in chain {
        match &sketch.curves[idx].kind {
            CurveKind::Line { a, b } => {
                let (p0, p1) = if rev {
                    (sketch.points[*b].pos, sketch.points[*a].pos)
                } else {
                    (sketch.points[*a].pos, sketch.points[*b].pos)
                };
                let d = p1 - p0;
                let len_sq = d.length_sq();
                if len_sq < 1.0e-12 {
                    continue;
                }
                let t = ((side_pt - p0).dot(d) / len_sq).clamp(0.0, 1.0);
                let q = p0 + d * t;
                let d2 = (side_pt - q).length_sq();
                if d2 < best_d2 {
                    best_d2 = d2;
                    let n = Vec2::new(-d.y, d.x);
                    best_sign = if (side_pt - q).dot(n) >= 0.0 { 1.0 } else { -1.0 };
                }
            }
            CurveKind::Arc { c, a, b } => {
                let pc = sketch.points[*c].pos;
                let pa = sketch.points[*a].pos;
                let pb = sketch.points[*b].pos;
                let r = pc.dist(pa);
                let start = norm_angle((pa.y - pc.y).atan2(pa.x - pc.x));
                let sweep = ccw_sweep(start, norm_angle((pb.y - pc.y).atan2(pb.x - pc.x)));
                let click_ang = norm_angle((side_pt.y - pc.y).atan2(side_pt.x - pc.x));
                let delta = norm_angle(click_ang - start);
                let clamped_ang = if delta <= sweep {
                    click_ang
                } else if (TAU - delta) < (delta - sweep) {
                    start
                } else {
                    start + sweep
                };
                let q = Vec2::new(pc.x + r * clamped_ang.cos(), pc.y + r * clamped_ang.sin());
                let d2 = (side_pt - q).length_sq();
                if d2 < best_d2 {
                    best_d2 = d2;
                    // For CCW arc (rev=false), left normal points inward (toward pc).
                    let outward = (side_pt.dist(pc) - r) >= 0.0;
                    best_sign = match (rev, outward) {
                        (false, false) | (true, true) => 1.0,
                        (false, true) | (true, false) => -1.0,
                    };
                }
            }
            CurveKind::Spline { pts, degree, periodic, nurbs, .. } => {
                if let Some(rep) =
                    SplineRep::from_kind(sketch, pts, *degree, *periodic, nurbs.as_ref())
                {
                    let t = rep.closest_param(side_pt);
                    if let Some(q) = rep.eval_unit(t) {
                        let d2 = (side_pt - q).length_sq();
                        if d2 < best_d2 {
                            best_d2 = d2;
                            let h = 1.0e-4;
                            let p_lo = rep.eval_unit((t - h).max(0.0)).unwrap_or(q);
                            let p_hi = rep.eval_unit((t + h).min(1.0)).unwrap_or(q);
                            let tan = if rev { p_lo - p_hi } else { p_hi - p_lo };
                            let n = Vec2::new(-tan.y, tan.x);
                            best_sign = if (side_pt - q).dot(n) >= 0.0 { 1.0 } else { -1.0 };
                        }
                    }
                }
            }
            _ => {}
        }
    }
    best_sign
}

fn offset_single_open(
    sketch: &Sketch,
    idx: usize,
    rev: bool,
    signed_d: f64,
) -> Result<OffsetGeom, String> {
    match &sketch.curves[idx].kind {
        CurveKind::Line { a, b } => {
            let (p0, p1) = if rev {
                (sketch.points[*b].pos, sketch.points[*a].pos)
            } else {
                (sketch.points[*a].pos, sketch.points[*b].pos)
            };
            let dir =
                (p1 - p0).normalized().ok_or_else(|| "degenerate line in offset".to_owned())?;
            let n = Vec2::new(-dir.y, dir.x);
            Ok(OffsetGeom::Line { a: p0 + n * signed_d, b: p1 + n * signed_d })
        }
        CurveKind::Arc { c, a, b } => {
            let pc = sketch.points[*c].pos;
            let pa = sketch.points[*a].pos;
            let pb = sketch.points[*b].pos;
            let r = pc.dist(pa);
            let new_r = if rev { r + signed_d } else { r - signed_d };
            if !(new_r.is_finite() && new_r > 1.0e-6) {
                return Err("offset distance collapses arc radius".into());
            }
            let (p0, p1) = if rev { (pb, pa) } else { (pa, pb) };
            let u0 = (p0 - pc).normalized().ok_or_else(|| "degenerate arc in offset".to_owned())?;
            let u1 = (p1 - pc).normalized().ok_or_else(|| "degenerate arc in offset".to_owned())?;
            Ok(OffsetGeom::Arc {
                center: pc,
                radius: new_r,
                start: pc + u0 * new_r,
                end: pc + u1 * new_r,
                ccw: !rev,
            })
        }
        CurveKind::Spline { pts, degree, periodic, nurbs, .. } => {
            if let Some(g2) = detect_g2_fillet(sketch, idx)
                && pts.len() == 6
            {
                let b0 = sketch.points[pts[0]].pos;
                let b5 = sketch.points[pts[5]].pos;
                let far_a = match sketch.curves[g2.line_a].kind {
                    CurveKind::Line { a, b } if a == pts[0] => b,
                    CurveKind::Line { a, b } if b == pts[0] => a,
                    _ => pts[0],
                };
                let far_b = match sketch.curves[g2.line_b].kind {
                    CurveKind::Line { a, b } if a == pts[5] => b,
                    CurveKind::Line { a, b } if b == pts[5] => a,
                    _ => pts[5],
                };
                let p_far_a = sketch.points[far_a].pos;
                let p_far_b = sketch.points[far_b].pos;
                let da = b0 - p_far_a;
                let db = b5 - p_far_b;
                let denom = da.cross(db);
                if denom.abs() > 1.0e-9 {
                    let t = (p_far_b - p_far_a).cross(db) / denom;
                    let corner = p_far_a + da * t;
                    if let (Some(ua), Some(ub)) =
                        ((p_far_a - corner).normalized(), (p_far_b - corner).normalized())
                        && let Some(bisector) = (ua + ub).normalized()
                    {
                        let theta = ua.dot(ub).clamp(-1.0, 1.0).acos();
                        let half_sin = (theta * 0.5).sin();
                        let half_tan = (theta * 0.5).tan();
                        if half_sin > 1.0e-6 && half_tan > 1.0e-6 {
                            // Determine whether `signed_d` (along the curve's left normal)
                            // moves outward (away from interior bisector, increasing radius)
                            // or inward (toward interior bisector, decreasing radius).
                            let chord = if rev { b0 - b5 } else { b5 - b0 };
                            let left_n =
                                Vec2::new(-chord.y, chord.x).normalized().unwrap_or(bisector);
                            let outward_sign = if left_n.dot(bisector) < 0.0 { 1.0 } else { -1.0 };
                            let outward_d = signed_d * outward_sign;
                            let new_r = g2.radius + outward_d;
                            if new_r <= 1.0e-4 {
                                return Err("offset distance collapses G2 fillet radius".into());
                            }
                            let new_corner = corner - bisector * (outward_d / half_sin);
                            let (pullback_mult, alpha, beta) = g2_control_ratios(g2.smoothness);
                            let pullback = (new_r / half_tan) * pullback_mult;
                            let mut ctrl = vec![
                                new_corner + ua * pullback,
                                new_corner + ua * (pullback * alpha),
                                new_corner + ua * (pullback * beta),
                                new_corner + ub * (pullback * beta),
                                new_corner + ub * (pullback * alpha),
                                new_corner + ub * pullback,
                            ];
                            if rev {
                                ctrl.reverse();
                            }
                            let nurbs = Nurbs {
                                knots: vec![
                                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                                ],
                                weights: vec![1.0; 6],
                            };
                            return Ok(OffsetGeom::Spline { ctrl, nurbs, degree: 5 });
                        }
                    }
                }
            }
            let rep = SplineRep::from_kind(sketch, pts, *degree, *periodic, nurbs.as_ref())
                .ok_or_else(|| "invalid spline for offset".to_owned())?;
            let samples = 24usize;
            let mut offset_pts = Vec::with_capacity(samples + 1);
            for i in 0..=samples {
                let raw_t = (i as f64) / (samples as f64);
                let t = if rev { 1.0 - raw_t } else { raw_t };
                let p = rep.eval_unit(t).ok_or_else(|| "spline eval failed".to_owned())?;
                let h = 1.0e-4;
                let p_lo = rep.eval_unit((t - h).max(0.0)).unwrap_or(p);
                let p_hi = rep.eval_unit((t + h).min(1.0)).unwrap_or(p);
                let tan = if rev { p_lo - p_hi } else { p_hi - p_lo };
                let u = tan.normalized().unwrap_or(Vec2::new(1.0, 0.0));
                let n = Vec2::new(-u.y, u.x);
                offset_pts.push(p + n * signed_d);
            }
            let (ctrl, n) = catmull_rom_to_nurbs(&offset_pts, false)
                .ok_or_else(|| "failed to build offset spline".to_owned())?;
            Ok(OffsetGeom::Spline { ctrl, nurbs: n, degree: 3 })
        }
        _ => Err("unsupported curve in open offset chain".into()),
    }
}

fn offset_standalone_closed(
    sketch: &Sketch,
    idx: usize,
    side_pt: Vec2,
    distance: f64,
    flip: bool,
) -> Result<OffsetGeom, String> {
    let dir_mult = if flip { -1.0 } else { 1.0 };
    match &sketch.curves[idx].kind {
        CurveKind::Circle { c, r } => {
            let pc = sketch.points[*c].pos;
            let base_sign = if side_pt.dist(pc) >= *r { 1.0 } else { -1.0 };
            let new_r = *r + base_sign * dir_mult * distance;
            if !(new_r.is_finite() && new_r > 1.0e-6) {
                return Err("offset distance collapses circle radius".into());
            }
            Ok(OffsetGeom::Circle { center: pc, radius: new_r })
        }
        CurveKind::Ellipse { c, m, r } => {
            let frame = EllipseFrame::from_sketch(sketch, *c, *m, *r)
                .ok_or_else(|| "invalid ellipse for offset".to_owned())?;
            let base_sign = if frame.to_unit(side_pt).length() >= 1.0 { 1.0 } else { -1.0 };
            let signed_d = base_sign * dir_mult * distance;
            let samples = 36usize;
            let mut pts = Vec::with_capacity(samples);
            for i in 0..samples {
                let theta = TAU * (i as f64) / (samples as f64);
                let p = frame.point_at(theta);
                let tan = frame.tangent_at(theta);
                // Outward normal for CCW ellipse is right-hand normal (tan.y, -tan.x).
                let out_n = Vec2::new(tan.y, -tan.x).normalized().unwrap_or(Vec2::new(1.0, 0.0));
                pts.push(p + out_n * signed_d);
            }
            let (ctrl, n) = catmull_rom_to_nurbs(&pts, true)
                .ok_or_else(|| "failed to build offset ellipse spline".to_owned())?;
            Ok(OffsetGeom::Spline { ctrl, nurbs: n, degree: 3 })
        }
        CurveKind::Spline { pts, degree, periodic: true, nurbs, .. } => {
            let rep = SplineRep::from_kind(sketch, pts, *degree, true, nurbs.as_ref())
                .ok_or_else(|| "invalid periodic spline for offset".to_owned())?;
            let t_near = rep.closest_param(side_pt);
            let q = rep.eval_unit(t_near).unwrap_or(Vec2::ZERO);
            let h = 1.0e-4;
            let tan = rep.eval_unit((t_near + h) % 1.0).unwrap_or(q)
                - rep.eval_unit((t_near + 1.0 - h) % 1.0).unwrap_or(q);
            let n_near = Vec2::new(-tan.y, tan.x);
            let base_sign = if (side_pt - q).dot(n_near) >= 0.0 { 1.0 } else { -1.0 };
            let signed_d = base_sign * dir_mult * distance;
            let samples = 36usize;
            let mut offset_pts = Vec::with_capacity(samples);
            for i in 0..samples {
                let t = (i as f64) / (samples as f64);
                let p = rep.eval_unit(t).ok_or_else(|| "spline eval failed".to_owned())?;
                let dt = rep.eval_unit((t + h) % 1.0).unwrap_or(p)
                    - rep.eval_unit((t + 1.0 - h) % 1.0).unwrap_or(p);
                let u = dt.normalized().unwrap_or(Vec2::new(1.0, 0.0));
                let n = Vec2::new(-u.y, u.x);
                offset_pts.push(p + n * signed_d);
            }
            let (ctrl, n) = catmull_rom_to_nurbs(&offset_pts, true)
                .ok_or_else(|| "failed to build offset periodic spline".to_owned())?;
            Ok(OffsetGeom::Spline { ctrl, nurbs: n, degree: 3 })
        }
        _ => Err("unsupported curve kind for standalone offset".into()),
    }
}

fn miter_adjacent(prev: &mut OffsetGeom, next: &mut OffsetGeom, max_miter: f64) {
    let (Some(p_end), Some(n_start)) = (prev.end_pt(), next.start_pt()) else {
        return;
    };
    if p_end.dist(n_start) <= SNAP_TOL {
        return;
    }
    let hint = (p_end + n_start) * 0.5;

    let joint = match (&*prev, &*next) {
        (OffsetGeom::Line { a: a0, b: b0 }, OffsetGeom::Line { a: a1, b: b1 }) => {
            seg_seg_intersect(*a0, *b0, *a1, *b1).map(|(t, _)| *a0 + (*b0 - *a0) * t)
        }
        (OffsetGeom::Line { a, b }, OffsetGeom::Arc { center, radius, .. })
        | (OffsetGeom::Arc { center, radius, .. }, OffsetGeom::Line { a, b }) => {
            line_circle_intersections(*a, *b, *center, *radius)
                .into_iter()
                .map(|t| *a + (*b - *a) * t)
                .min_by(|p, q| p.dist(hint).total_cmp(&q.dist(hint)))
        }
        (
            OffsetGeom::Arc { center: c1, radius: r1, .. },
            OffsetGeom::Arc { center: c2, radius: r2, .. },
        ) => circle_circle_intersections(*c1, *r1, *c2, *r2)
            .into_iter()
            .min_by(|p, q| p.dist(hint).total_cmp(&q.dist(hint))),
        (OffsetGeom::Line { .. }, OffsetGeom::Spline { .. }) => Some(n_start),
        (OffsetGeom::Spline { .. }, OffsetGeom::Line { .. }) => Some(p_end),
        _ => None,
    };

    let Some(pt) = joint else { return };
    if pt.dist(hint) > max_miter {
        return;
    }

    match prev {
        OffsetGeom::Line { b, .. } => *b = pt,
        OffsetGeom::Arc { end, .. } => *end = pt,
        _ => {}
    }
    match next {
        OffsetGeom::Line { a, .. } => *a = pt,
        OffsetGeom::Arc { start, .. } => *start = pt,
        _ => {}
    }
}

fn compute_offset_geoms(
    sketch: &Sketch,
    seed_curves: &[usize],
    side_pt: Vec2,
    opts: OffsetOptions,
) -> Result<Vec<OffsetGeom>, String> {
    if !(opts.distance.is_finite() && opts.distance > 1.0e-6) {
        return Err("offset distance must be positive and finite".into());
    }
    if seed_curves.is_empty() {
        return Err("offset requires at least one curve".into());
    }
    for &idx in seed_curves {
        if idx >= sketch.curves.len() {
            return Err(format!("unknown curve index {idx}"));
        }
    }

    let (standalone, chains) = collect_offset_groups(sketch, seed_curves, opts.chain);
    let flips: &[bool] = if opts.symmetric { &[false, true] } else { &[false] };
    let mut out = Vec::new();

    for &flip in flips {
        for &idx in &standalone {
            out.push(offset_standalone_closed(sketch, idx, side_pt, opts.distance, flip)?);
        }
        for (chain, is_closed) in &chains {
            let base_sign = chain_side_sign(sketch, chain, side_pt);
            let signed_d = base_sign * if flip { -opts.distance } else { opts.distance };
            let mut geoms = Vec::with_capacity(chain.len());
            for &(idx, rev) in chain {
                geoms.push(offset_single_open(sketch, idx, rev, signed_d)?);
            }
            let max_miter = opts.distance * 10.0;
            let n = geoms.len();
            if n >= 2 {
                for i in 0..(n - 1) {
                    let (left, right) = geoms.split_at_mut(i + 1);
                    miter_adjacent(&mut left[i], &mut right[0], max_miter);
                }
                if *is_closed {
                    let (first_slice, rest) = geoms.split_at_mut(1);
                    let last_idx = rest.len() - 1;
                    miter_adjacent(&mut rest[last_idx], &mut first_slice[0], max_miter);
                }
            }
            out.extend(geoms);
        }
    }

    Ok(out)
}

/// Preview polylines for [`offset_curves`]. Returns one polyline per offset
/// curve that would be created.
#[must_use]
pub fn offset_preview_points(
    sketch: &Sketch,
    seed_curves: &[usize],
    side_pt: Vec2,
    opts: OffsetOptions,
) -> Vec<Vec<Vec2>> {
    let Ok(geoms) = compute_offset_geoms(sketch, seed_curves, side_pt, opts) else {
        return Vec::new();
    };
    geoms.into_iter().map(|g| g.sample()).filter(|poly| poly.len() >= 2).collect()
}

/// Offset `seed_curves` (and any connected chain when `opts.chain` is true) to
/// the side of `side_pt` by `opts.distance` (and optionally both sides when
/// `opts.symmetric` is true). Returns the indices of newly created curves.
pub fn offset_curves(
    sketch: &mut Sketch,
    seed_curves: &[usize],
    side_pt: Vec2,
    opts: OffsetOptions,
) -> Result<Vec<usize>, String> {
    let geoms = compute_offset_geoms(sketch, seed_curves, side_pt, opts)?;
    let mut created = Vec::with_capacity(geoms.len());
    for g in geoms {
        let idx = match g {
            OffsetGeom::Line { a, b } => {
                let pa = sketch.add_or_snap_point(a, SNAP_TOL).map_err(|e| e.to_string())?;
                let pb = sketch.add_or_snap_point(b, SNAP_TOL).map_err(|e| e.to_string())?;
                if pa == pb {
                    continue;
                }
                sketch.add_line_pts(pa, pb, None).map_err(|e| e.to_string())?
            }
            OffsetGeom::Circle { center, radius } => {
                sketch.add_circle(center, radius, None, None).map_err(|e| e.to_string())?
            }
            OffsetGeom::Arc { center, start, end, ccw, .. } => {
                let (p0, p1) = if ccw { (start, end) } else { (end, start) };
                let pc = sketch.add_or_snap_point(center, SNAP_TOL).map_err(|e| e.to_string())?;
                let pa = sketch.add_or_snap_point(p0, SNAP_TOL).map_err(|e| e.to_string())?;
                let pb = sketch.add_or_snap_point(p1, SNAP_TOL).map_err(|e| e.to_string())?;
                sketch
                    .add_curve(CurveKind::Arc { c: pc, a: pa, b: pb }, None)
                    .map_err(|e| e.to_string())?
            }
            OffsetGeom::Spline { ctrl, nurbs, degree, .. } => {
                emit_nurbs_spline(sketch, &ctrl, degree, nurbs, (false, false, false))
                    .map_err(|e| e.to_string())?
            }
        };
        created.push(idx);
    }
    Ok(created)
}

// ---------------------------------------------------------------------------
// 4. Mirror & Pattern
// ---------------------------------------------------------------------------

fn clone_curves_with_transform<F>(
    sketch: &mut Sketch,
    curves: &[usize],
    swap_arc_ends: bool,
    mut transform: F,
    mut on_point_cloned: impl FnMut(&mut Sketch, usize, usize),
) -> Result<Vec<usize>, String>
where
    F: FnMut(Vec2) -> Vec2,
{
    let mut pt_map: HashMap<usize, usize> = HashMap::new();
    let mut created = Vec::with_capacity(curves.len());

    // Snapshot source curves up front so indices stay valid as we append.
    let mut sources = Vec::with_capacity(curves.len());
    for &ci in curves {
        let c = sketch.curves.get(ci).ok_or_else(|| format!("unknown curve index {ci}"))?.clone();
        sources.push(c);
    }

    let mut map_pt = |sketch: &mut Sketch, orig: usize| -> Result<usize, String> {
        if let Some(&mapped) = pt_map.get(&orig) {
            return Ok(mapped);
        }
        let pos = sketch.points.get(orig).ok_or_else(|| format!("unknown point index {orig}"))?.pos;
        let new_pos = transform(pos);
        let new_id = sketch.add_point(new_pos, None).map_err(|e| e.to_string())?;
        pt_map.insert(orig, new_id);
        on_point_cloned(sketch, orig, new_id);
        Ok(new_id)
    };

    for src in sources {
        let new_kind = match src.kind {
            CurveKind::Line { a, b } => {
                let ma = map_pt(sketch, a)?;
                let mb = map_pt(sketch, b)?;
                CurveKind::Line { a: ma, b: mb }
            }
            CurveKind::Circle { c, r } => {
                let mc = map_pt(sketch, c)?;
                CurveKind::Circle { c: mc, r }
            }
            CurveKind::Arc { c, a, b } => {
                let mc = map_pt(sketch, c)?;
                let ma = map_pt(sketch, a)?;
                let mb = map_pt(sketch, b)?;
                if swap_arc_ends {
                    CurveKind::Arc { c: mc, a: mb, b: ma }
                } else {
                    CurveKind::Arc { c: mc, a: ma, b: mb }
                }
            }
            CurveKind::Ellipse { c, m, r } => {
                let mc = map_pt(sketch, c)?;
                let mm = map_pt(sketch, m)?;
                CurveKind::Ellipse { c: mc, m: mm, r }
            }
            CurveKind::Spline { pts, control, degree, periodic, nurbs } => {
                let mut mapped_pts = Vec::with_capacity(pts.len());
                for p in pts {
                    mapped_pts.push(map_pt(sketch, p)?);
                }
                CurveKind::Spline { pts: mapped_pts, control, degree, periodic, nurbs }
            }
        };
        let idx = sketch.add_curve(new_kind, None).map_err(|e| e.to_string())?;
        apply_style(sketch, idx, (src.construction, src.centerline, src.infinite));
        created.push(idx);
    }

    Ok(created)
}

/// Mirror `curves` across `axis_line`, preserving shared endpoints, swapping
/// arc start/end to maintain CCW orientation, and optionally adding
/// [`ConstraintKind::Symmetric`] constraints for every mirrored point pair.
pub fn mirror_entities(
    sketch: &mut Sketch,
    curves: &[usize],
    axis_line: usize,
    constrain_symmetric: bool,
) -> Result<Vec<usize>, String> {
    let (ax_a, ax_b) = match sketch.curves.get(axis_line).map(|c| &c.kind) {
        Some(CurveKind::Line { a, b }) => (*a, *b),
        _ => return Err(format!("axis curve:{axis_line} must be a line")),
    };
    let pa = sketch.points[ax_a].pos;
    let pb = sketch.points[ax_b].pos;
    let dir =
        (pb - pa).normalized().ok_or_else(|| "mirror axis line has zero length".to_owned())?;

    let filtered: Vec<usize> = curves.iter().copied().filter(|&ci| ci != axis_line).collect();
    clone_curves_with_transform(
        sketch,
        &filtered,
        true,
        |p| {
            let proj = pa + dir * (p - pa).dot(dir);
            proj * 2.0 - p
        },
        |sketch, orig, mirrored| {
            if constrain_symmetric {
                let _ = sketch.add_constraint(
                    ConstraintKind::Symmetric { a: orig, b: mirrored, line: axis_line },
                    None,
                );
            }
        },
    )
}

/// Create a rectangular pattern of `curves` with `count1` instances along `dir1`
/// spaced by `spacing1` and `count2` instances along `dir2` spaced by `spacing2`.
/// The original curves occupy `(0, 0)` and are not duplicated; returns newly
/// created curve indices.
#[allow(clippy::too_many_arguments)]
pub fn rectangular_pattern(
    sketch: &mut Sketch,
    curves: &[usize],
    dir1: Vec2,
    count1: usize,
    spacing1: f64,
    dir2: Vec2,
    count2: usize,
    spacing2: f64,
) -> Result<Vec<usize>, String> {
    if count1 == 0 || count2 == 0 {
        return Err("pattern counts must be at least 1".into());
    }
    if !spacing1.is_finite() || !spacing2.is_finite() {
        return Err("pattern spacings must be finite".into());
    }
    let u1 = if count1 > 1 {
        dir1.normalized().ok_or_else(|| "dir1 must be non-zero when count1 > 1".to_owned())?
    } else {
        Vec2::ZERO
    };
    let u2 = if count2 > 1 {
        dir2.normalized().ok_or_else(|| "dir2 must be non-zero when count2 > 1".to_owned())?
    } else {
        Vec2::ZERO
    };

    let mut created = Vec::new();
    for i in 0..count1 {
        for j in 0..count2 {
            if i == 0 && j == 0 {
                continue;
            }
            let delta = u1 * ((i as f64) * spacing1) + u2 * ((j as f64) * spacing2);
            let copy =
                clone_curves_with_transform(sketch, curves, false, |p| p + delta, |_, _, _| {})?;
            created.extend(copy);
        }
    }
    Ok(created)
}

/// Create a circular pattern of `curves` with `count` total instances around
/// `center` spanning `total_angle_deg` degrees (CCW). For a full 360° pattern,
/// instances are spaced by `360° / count`; for partial angles, by
/// `total_angle_deg / (count - 1)`. Returns newly created curve indices.
pub fn circular_pattern(
    sketch: &mut Sketch,
    curves: &[usize],
    center: Vec2,
    count: usize,
    total_angle_deg: f64,
) -> Result<Vec<usize>, String> {
    if count == 0 {
        return Err("circular pattern count must be at least 1".into());
    }
    if !total_angle_deg.is_finite() {
        return Err("total_angle_deg must be finite".into());
    }
    if count == 1 {
        return Ok(Vec::new());
    }
    let full_circle = (total_angle_deg.abs() - 360.0).abs() < 1.0e-6;
    let step_rad = if full_circle {
        total_angle_deg.to_radians() / (count as f64)
    } else {
        total_angle_deg.to_radians() / ((count - 1) as f64)
    };

    let mut created = Vec::new();
    for i in 1..count {
        let theta = step_rad * (i as f64);
        let (sin_t, cos_t) = theta.sin_cos();
        let copy = clone_curves_with_transform(
            sketch,
            curves,
            false,
            |p| {
                let d = p - center;
                center + Vec2::new(d.x * cos_t - d.y * sin_t, d.x * sin_t + d.y * cos_t)
            },
            |_, _, _| {},
        )?;
        created.extend(copy);
    }
    Ok(created)
}

// ---------------------------------------------------------------------------
// 5. G2 Curvature-Continuous Corner Fillet (Degree-5 Bezier / Squircle)
// ---------------------------------------------------------------------------

/// Default smoothness for a G2 corner fillet (0.25..=1.0).
/// `0.60` matches the classic industrial-design / squircle G2 transition.
pub const DEFAULT_G2_SMOOTHNESS: f64 = 0.60;

/// Metadata reconstructed from an existing G2 fillet spline in a sketch so it
/// can be edited post-creation without requiring extra schema fields.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct G2FilletInfo {
    pub spline_idx: usize,
    pub line_a: usize,
    pub line_b: usize,
    pub radius: f64,
    pub smoothness: f64,
    pub max_radius: f64,
}

fn g2_control_ratios(smoothness: f64) -> (f64, f64, f64) {
    let s = smoothness.clamp(0.25, 1.0);
    // Pullback multiplier relative to circular arc tangent distance d_arc = R / tan(theta/2).
    // Higher smoothness pulls the join further back along each line for a gentler curvature ramp.
    let pullback_mult = 1.0 + 0.85 * s;
    // B1 = C + alpha * L * u, B2 = C + beta * L * u (collinear on line_a -> exact kappa(0) = 0).
    let alpha = 0.60;
    let beta = (0.35 - 0.17 * s).clamp(0.15, 0.35);
    (pullback_mult, alpha, beta)
}

fn find_corner_for_lines(
    sketch: &Sketch,
    line_a: usize,
    line_b: usize,
) -> Result<(usize, usize, usize, usize, Vec2), String> {
    if line_a == line_b {
        return Err("fillet requires two distinct lines".into());
    }
    let (a0, a1) = match sketch.curves.get(line_a).map(|c| &c.kind) {
        Some(CurveKind::Line { a, b }) => (*a, *b),
        _ => return Err(format!("curve:{line_a} is not a line")),
    };
    let (b0, b1) = match sketch.curves.get(line_b).map(|c| &c.kind) {
        Some(CurveKind::Line { a, b }) => (*a, *b),
        _ => return Err(format!("curve:{line_b} is not a line")),
    };

    let pairs = [(a0, a1, b0, b1), (a0, a1, b1, b0), (a1, a0, b0, b1), (a1, a0, b1, b0)];
    if let Some((ca, fa, cb, fb)) = pairs.into_iter().find(|&(ca, _, cb, _)| {
        ca == cb || sketch.points[ca].pos.dist(sketch.points[cb].pos) <= SNAP_TOL
    }) {
        return Ok((ca, fa, cb, fb, sketch.points[ca].pos));
    }

    // Fallback: lines that cross cleanly inside both segments.
    let p1 = sketch.points[a0].pos;
    let p2 = sketch.points[a1].pos;
    let q1 = sketch.points[b0].pos;
    let q2 = sketch.points[b1].pos;
    let d1 = p2 - p1;
    let d2 = q2 - q1;
    let denom = d1.cross(d2);
    if denom.abs() <= 1.0e-9 {
        return Err("selected lines are parallel and do not meet".into());
    }
    let off = q1 - p1;
    let t = off.cross(d2) / denom;
    let s = off.cross(d1) / denom;
    if !(-SNAP_TOL..=1.0 + SNAP_TOL).contains(&t) || !(-SNAP_TOL..=1.0 + SNAP_TOL).contains(&s) {
        return Err("selected lines do not meet at a corner".into());
    }
    let corner = p1 + d1 * t;
    let (ca, fa) = if p1.dist(corner) <= p2.dist(corner) { (a0, a1) } else { (a1, a0) };
    let (cb, fb) = if q1.dist(corner) <= q2.dist(corner) { (b0, b1) } else { (b1, b0) };
    Ok((ca, fa, cb, fb, corner))
}

/// Round the corner between two lines with an exact G2 curvature-continuous
/// degree-5 Bezier (`CurveKind::Spline` with clamped quintic `Nurbs`).
///
/// Control points `B0, B1, B2` lie strictly along `line_a` and `B3, B4, B5` lie
/// strictly along `line_b`, guaranteeing `kappa(0) = kappa(1) = 0` and exact
/// tangent + curvature continuity with both straight segments.
pub fn g2_fillet_corner(
    sketch: &mut Sketch,
    line_a: usize,
    line_b: usize,
    radius: f64,
    smoothness: f64,
) -> Result<usize, String> {
    if !(radius.is_finite() && radius > 1.0e-6) {
        return Err("fillet radius must be positive".into());
    }
    let (corner_a, far_a, corner_b, far_b, p_corner) =
        find_corner_for_lines(sketch, line_a, line_b)?;

    let p_far_a = sketch.points[far_a].pos;
    let p_far_b = sketch.points[far_b].pos;
    let va = p_far_a - p_corner;
    let vb = p_far_b - p_corner;
    let len_a = va.length();
    let len_b = vb.length();
    let (Some(ua), Some(ub)) = (va.normalized(), vb.normalized()) else {
        return Err("degenerate line at corner".into());
    };

    let theta = ua.dot(ub).clamp(-1.0, 1.0).acos();
    if theta < 1.0e-4 || (PI - theta) < 1.0e-4 {
        return Err("cannot fillet collinear lines".into());
    }

    let (pullback_mult, alpha, beta) = g2_control_ratios(smoothness);
    let d_arc = radius / (theta * 0.5).tan();
    let pullback = d_arc * pullback_mult;
    if pullback >= len_a - 1.0e-6 || pullback >= len_b - 1.0e-6 {
        return Err("G2 fillet radius is too large for the selected line lengths".into());
    }

    let b0 = p_corner + ua * pullback;
    let b1 = p_corner + ua * (pullback * alpha);
    let b2 = p_corner + ua * (pullback * beta);
    let b3 = p_corner + ub * (pullback * beta);
    let b4 = p_corner + ub * (pullback * alpha);
    let b5 = p_corner + ub * pullback;

    let p0 = sketch.add_point(b0, None).map_err(|e| e.to_string())?;
    let p1 = sketch.add_point(b1, None).map_err(|e| e.to_string())?;
    let p2 = sketch.add_point(b2, None).map_err(|e| e.to_string())?;
    let p3 = sketch.add_point(b3, None).map_err(|e| e.to_string())?;
    let p4 = sketch.add_point(b4, None).map_err(|e| e.to_string())?;
    let p5 = sketch.add_point(b5, None).map_err(|e| e.to_string())?;

    if let CurveKind::Line { a, b } = &mut sketch.curves[line_a].kind {
        if *a == corner_a {
            *a = p0;
        } else {
            *b = p0;
        }
    }
    if let CurveKind::Line { a, b } = &mut sketch.curves[line_b].kind {
        if *a == corner_b {
            *a = p5;
        } else {
            *b = p5;
        }
    }

    let nurbs = Nurbs {
        knots: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        weights: vec![1.0; 6],
    };
    let spline_idx = sketch
        .add_curve(
            CurveKind::Spline {
                pts: vec![p0, p1, p2, p3, p4, p5],
                control: true,
                degree: 5,
                periodic: false,
                nurbs: Some(nurbs),
            },
            None,
        )
        .map_err(|e| e.to_string())?;
    Ok(spline_idx)
}

/// Detect whether `curve_idx` is a degree-5 G2 corner fillet joining two lines,
/// returning its reconstructed `radius`, `smoothness`, and `max_radius` for
/// live post-creation editing.
pub fn detect_g2_fillet(sketch: &Sketch, curve_idx: usize) -> Option<G2FilletInfo> {
    let curve = sketch.curves.get(curve_idx)?;
    let CurveKind::Spline { pts, control: true, degree: 5, periodic: false, nurbs: Some(_) } =
        &curve.kind
    else {
        return None;
    };
    if pts.len() != 6 {
        return None;
    }
    let p0 = pts[0];
    let p5 = pts[5];
    let b0 = sketch.points.get(p0)?.pos;
    let b1 = sketch.points.get(pts[1])?.pos;
    let b2 = sketch.points.get(pts[2])?.pos;
    let b3 = sketch.points.get(pts[3])?.pos;
    let b4 = sketch.points.get(pts[4])?.pos;
    let b5 = sketch.points.get(p5)?.pos;

    // Find the unique line attached to p0 and the unique line attached to p5.
    let find_attached_line = |endpoint: usize, exclude: Option<usize>| -> Option<(usize, usize)> {
        sketch.curves.iter().enumerate().find_map(|(ci, c)| {
            if ci == curve_idx || Some(ci) == exclude {
                return None;
            }
            if let CurveKind::Line { a, b } = c.kind {
                if a == endpoint {
                    return Some((ci, b));
                }
                if b == endpoint {
                    return Some((ci, a));
                }
            }
            None
        })
    };
    let (line_a, far_a) = find_attached_line(p0, None)?;
    let (line_b, far_b) = find_attached_line(p5, Some(line_a))?;

    let p_far_a = sketch.points.get(far_a)?.pos;
    let p_far_b = sketch.points.get(far_b)?.pos;
    let da = b0 - p_far_a;
    let db = b5 - p_far_b;
    let denom = da.cross(db);
    if denom.abs() <= 1.0e-9 {
        return None;
    }
    let t = (p_far_b - p_far_a).cross(db) / denom;
    let corner = p_far_a + da * t;

    let va = p_far_a - corner;
    let vb = p_far_b - corner;
    let len_a = va.length();
    let len_b = vb.length();
    let ua = va.normalized()?;
    let ub = vb.normalized()?;

    let pullback_a = (b0 - corner).dot(ua);
    let pullback_b = (b5 - corner).dot(ub);
    if pullback_a <= 1.0e-5 || pullback_b <= 1.0e-5 {
        return None;
    }
    let pullback = 0.5 * (pullback_a + pullback_b);
    if (pullback_a - pullback_b).abs() > pullback.max(1.0) * 1.0e-2 {
        return None;
    }

    // Verify B1, B2 lie along line_a (ua) and B3, B4 lie along line_b (ub).
    let tol = pullback.max(1.0) * 1.0e-2;
    if (b1 - corner).cross(ua).abs() > tol
        || (b2 - corner).cross(ua).abs() > tol
        || (b3 - corner).cross(ub).abs() > tol
        || (b4 - corner).cross(ub).abs() > tol
    {
        return None;
    }

    let theta = ua.dot(ub).clamp(-1.0, 1.0).acos();
    if theta < 1.0e-4 || (PI - theta) < 1.0e-4 {
        return None;
    }

    let beta_measured = ((b2 - corner).dot(ua) / pullback).clamp(0.15, 0.35);
    let smoothness = ((0.35 - beta_measured) / 0.17).clamp(0.25, 1.0);
    let (pullback_mult, _, _) = g2_control_ratios(smoothness);
    let half_tan = (theta * 0.5).tan();
    let radius = (pullback / pullback_mult) * half_tan;
    let max_pullback = (len_a.min(len_b) * 0.98).max(1.0e-4);
    let max_radius = (max_pullback / pullback_mult) * half_tan;

    Some(G2FilletInfo { spline_idx: curve_idx, line_a, line_b, radius, smoothness, max_radius })
}

/// Update an existing G2 corner fillet spline's `radius` and `smoothness` in place,
/// moving its 6 control points (and the attached endpoints of both lines) along the
/// original corner rays.
pub fn update_g2_fillet(
    sketch: &mut Sketch,
    curve_idx: usize,
    radius: f64,
    smoothness: f64,
) -> Result<(), String> {
    if !(radius.is_finite() && radius > 1.0e-6) {
        return Err("fillet radius must be positive".into());
    }
    let info = detect_g2_fillet(sketch, curve_idx)
        .ok_or_else(|| "selected curve is not an editable G2 fillet".to_string())?;
    let pts = match &sketch.curves[curve_idx].kind {
        CurveKind::Spline { pts, .. } => pts.clone(),
        _ => return Err("curve is not a spline".into()),
    };
    let p0 = pts[0];
    let p5 = pts[5];
    let far_a = match sketch.curves[info.line_a].kind {
        CurveKind::Line { a, b } if a == p0 => b,
        CurveKind::Line { a, b } if b == p0 => a,
        _ => return Err("attached line A missing".into()),
    };
    let far_b = match sketch.curves[info.line_b].kind {
        CurveKind::Line { a, b } if a == p5 => b,
        CurveKind::Line { a, b } if b == p5 => a,
        _ => return Err("attached line B missing".into()),
    };

    let p_far_a = sketch.points[far_a].pos;
    let p_far_b = sketch.points[far_b].pos;
    let da = sketch.points[p0].pos - p_far_a;
    let db = sketch.points[p5].pos - p_far_b;
    let denom = da.cross(db);
    if denom.abs() <= 1.0e-9 {
        return Err("degenerate corner".into());
    }
    let t = (p_far_b - p_far_a).cross(db) / denom;
    let corner = p_far_a + da * t;

    let va = p_far_a - corner;
    let vb = p_far_b - corner;
    let len_a = va.length();
    let len_b = vb.length();
    let (Some(ua), Some(ub)) = (va.normalized(), vb.normalized()) else {
        return Err("degenerate line".into());
    };
    let theta = ua.dot(ub).clamp(-1.0, 1.0).acos();
    let (pullback_mult, alpha, beta) = g2_control_ratios(smoothness);
    let pullback = (radius / (theta * 0.5).tan()) * pullback_mult;
    if pullback >= len_a - 1.0e-5 || pullback >= len_b - 1.0e-5 {
        return Err("G2 fillet radius exceeds available line length".into());
    }

    sketch.points[pts[0]].pos = corner + ua * pullback;
    sketch.points[pts[1]].pos = corner + ua * (pullback * alpha);
    sketch.points[pts[2]].pos = corner + ua * (pullback * beta);
    sketch.points[pts[3]].pos = corner + ub * (pullback * beta);
    sketch.points[pts[4]].pos = corner + ub * (pullback * alpha);
    sketch.points[pts[5]].pos = corner + ub * pullback;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{find_profiles, solve};

    #[test]
    fn g2_fillet_creates_exact_zero_end_curvature_and_edits_post_creation() {
        let mut s = Sketch::new();
        let p0 = s.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let p1 = s.add_point(Vec2::new(40.0, 0.0), None).unwrap();
        let p2 = s.add_point(Vec2::new(40.0, 40.0), None).unwrap();
        let p3 = s.add_point(Vec2::new(0.0, 40.0), None).unwrap();
        let l0 = s.add_line_pts(p0, p1, None).unwrap();
        let l1 = s.add_line_pts(p1, p2, None).unwrap();
        let _l2 = s.add_line_pts(p2, p3, None).unwrap();
        let _l3 = s.add_line_pts(p3, p0, None).unwrap();

        let sp = g2_fillet_corner(&mut s, l0, l1, 8.0, DEFAULT_G2_SMOOTHNESS).unwrap();
        // Verify closed profile is still valid for 3D extrusion.
        let profiles = find_profiles(&s);
        assert_eq!(profiles.len(), 1, "G2 filleted square must form one closed profile");

        // Verify exact G2 condition: B0, B1, B2 collinear on y=0 and B3, B4, B5 collinear on x=40.
        let CurveKind::Spline { pts, degree, nurbs: Some(_), .. } = &s.curves[sp].kind else {
            panic!("expected quintic NURBS spline");
        };
        assert_eq!(*degree, 5);
        assert_eq!(pts.len(), 6);
        for &pi in &pts[0..3] {
            assert!(s.points[pi].pos.y.abs() < 1.0e-9, "B0..B2 must lie on line A (y=0)");
        }
        for &pi in &pts[3..6] {
            assert!((s.points[pi].pos.x - 40.0).abs() < 1.0e-9, "B3..B5 must lie on line B (x=40)");
        }

        // Detect and edit post-creation.
        let info = detect_g2_fillet(&s, sp).expect("detect_g2_fillet");
        assert!((info.radius - 8.0).abs() < 1.0e-5);
        assert!((info.smoothness - DEFAULT_G2_SMOOTHNESS).abs() < 1.0e-5);

        update_g2_fillet(&mut s, sp, 12.0, 0.85).expect("update_g2_fillet");
        let info2 = detect_g2_fillet(&s, sp).expect("detect_g2_fillet after edit");
        assert!((info2.radius - 12.0).abs() < 1.0e-4);
        assert!((info2.smoothness - 0.85).abs() < 1.0e-4);
        assert_eq!(find_profiles(&s).len(), 1);
    }

    #[test]
    fn offset_of_g2_fillet_preserves_single_span_degree5_bezier() {
        let mut s = Sketch::new();
        let p0 = s.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let p1 = s.add_point(Vec2::new(40.0, 0.0), None).unwrap();
        let p2 = s.add_point(Vec2::new(40.0, 40.0), None).unwrap();
        let p3 = s.add_point(Vec2::new(0.0, 40.0), None).unwrap();
        let l0 = s.add_line_pts(p0, p1, None).unwrap();
        let l1 = s.add_line_pts(p1, p2, None).unwrap();
        let _l2 = s.add_line_pts(p2, p3, None).unwrap();
        let _l3 = s.add_line_pts(p3, p0, None).unwrap();
        let sp = g2_fillet_corner(&mut s, l0, l1, 8.0, DEFAULT_G2_SMOOTHNESS).unwrap();

        let created = offset_curves(
            &mut s,
            &[sp],
            Vec2::new(50.0, -10.0),
            OffsetOptions { distance: 5.0, chain: true, symmetric: false },
        )
        .expect("offset G2 filleted chain");

        let offset_splines: Vec<usize> = created
            .iter()
            .copied()
            .filter(|&ci| matches!(s.curves[ci].kind, CurveKind::Spline { .. }))
            .collect();
        assert_eq!(offset_splines.len(), 1);
        let CurveKind::Spline { pts, degree, nurbs: Some(n), .. } =
            &s.curves[offset_splines[0]].kind
        else {
            panic!("expected degree-5 NURBS G2 offset");
        };
        assert_eq!(*degree, 5, "offset of G2 fillet must remain degree 5");
        assert_eq!(pts.len(), 6, "offset of G2 fillet must have 6 control points, not 25");
        let coords: Vec<Vec2> = pts.iter().map(|&pi| s.points[pi].pos).collect();
        let segs = n.to_segs(&coords, *degree).expect("exact Bezier seg");
        assert_eq!(segs.len(), 1, "offset of G2 fillet must emit 1 single exact Bezier span");

        let g2_out =
            detect_g2_fillet(&s, offset_splines[0]).expect("offset G2 fillet stays editable");
        assert!((g2_out.radius - 13.0).abs() < 1.0e-3, "expected R=13.0, got {}", g2_out.radius);
        assert_eq!(find_profiles(&s).len(), 1, "outer + inner hole form 1 hollow profile");
    }

    #[test]
    fn extend_line_to_line_infinite_line_circle_and_arc() {
        let mut sketch = Sketch::new();
        let l1 =
            sketch.add_line(Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), None, None, None).unwrap();
        let wall =
            sketch.add_line(Vec2::new(20.0, -5.0), Vec2::new(20.0, 5.0), None, None, None).unwrap();
        let _ = wall;
        // Preview near right endpoint extends from (10,0) to (20,0).
        let prev = extend_preview_points(&sketch, l1, Vec2::new(9.0, 0.0)).expect("preview");
        assert!((prev[0].x - 10.0).abs() < 1.0e-6);
        assert!((prev[1].x - 20.0).abs() < 1.0e-6);

        assert!(extend_curve(&mut sketch, l1, Vec2::new(9.0, 0.0)).unwrap());
        if let CurveKind::Line { b, .. } = sketch.curves[l1].kind {
            assert!((sketch.points[b].pos.x - 20.0).abs() < 1.0e-6);
        }

        // Extend left end to an infinite vertical line at x = -15 (segment only at y in [10, 20]).
        let inf = sketch
            .add_line(Vec2::new(-15.0, 10.0), Vec2::new(-15.0, 20.0), None, None, None)
            .unwrap();
        sketch.curves[inf].infinite = true;
        assert!(extend_curve(&mut sketch, l1, Vec2::new(1.0, 0.0)).unwrap());
        if let CurveKind::Line { a, .. } = sketch.curves[l1].kind {
            assert!((sketch.points[a].pos.x + 15.0).abs() < 1.0e-6);
        }

        // Extend an arc past its end to a vertical line.
        let mut s2 = Sketch::new();
        let c = s2.add_point(Vec2::ZERO, None).unwrap();
        let a = s2.add_point(Vec2::new(10.0, 0.0), None).unwrap();
        let b = s2.add_point(Vec2::new(0.0, 10.0), None).unwrap();
        let arc = s2.add_curve(CurveKind::Arc { c, a, b }, None).unwrap();
        s2.add_line(Vec2::new(-10.0, -5.0), Vec2::new(-10.0, 5.0), None, None, None).unwrap();
        let aprev = extend_preview_points(&s2, arc, Vec2::new(0.0, 10.0)).expect("arc preview");
        assert!(aprev.len() >= 10);
        assert!(extend_curve(&mut s2, arc, Vec2::new(0.0, 10.0)).unwrap());
        if let CurveKind::Arc { b: nb, .. } = s2.curves[arc].kind {
            assert!((s2.points[nb].pos.x + 10.0).abs() < 1.0e-5);
            assert!(s2.points[nb].pos.y.abs() < 1.0e-5);
        }
    }

    #[test]
    fn break_curve_splits_line_with_and_without_intersections_and_circle() {
        // Line without intersections -> splits at projected click into 2 lines sharing split point.
        let mut s1 = Sketch::new();
        let l = s1.add_line(Vec2::new(0.0, 0.0), Vec2::new(20.0, 0.0), None, None, None).unwrap();
        assert!(break_curve(&mut s1, l, Vec2::new(8.0, 3.0)).unwrap());
        assert_eq!(s1.curves.len(), 2);

        // Line with 2 intersections -> splits at both bounding intersections into 3 segments.
        let mut s2 = Sketch::new();
        let main =
            s2.add_line(Vec2::new(0.0, 0.0), Vec2::new(30.0, 0.0), None, None, None).unwrap();
        s2.add_line(Vec2::new(10.0, -5.0), Vec2::new(10.0, 5.0), None, None, None).unwrap();
        s2.add_line(Vec2::new(20.0, -5.0), Vec2::new(20.0, 5.0), None, None, None).unwrap();
        assert!(break_curve(&mut s2, main, Vec2::new(15.0, 0.0)).unwrap());
        assert_eq!(s2.curves.len(), 5); // 2 cutters + 3 pieces of main

        // Circle with 2 intersections -> 2 arcs forming one closed profile.
        let mut s3 = Sketch::new();
        let circ = s3.add_circle(Vec2::ZERO, 10.0, None, None).unwrap();
        s3.add_line(Vec2::new(-15.0, 0.0), Vec2::new(15.0, 0.0), None, None, None).unwrap();
        assert!(break_curve(&mut s3, circ, Vec2::new(0.0, 10.0)).unwrap());
        let arcs = s3.curves.iter().filter(|c| matches!(c.kind, CurveKind::Arc { .. })).count();
        assert_eq!(arcs, 2);
    }

    #[test]
    fn chamfer_corner_supports_all_three_specs() {
        let make_corner = || {
            let mut s = Sketch::new();
            let a = s.add_point(Vec2::new(20.0, 0.0), None).unwrap();
            let o = s.add_point(Vec2::new(0.0, 0.0), None).unwrap();
            let b = s.add_point(Vec2::new(0.0, 20.0), None).unwrap();
            let l1 = s.add_line_pts(a, o, None).unwrap();
            let l2 = s.add_line_pts(o, b, None).unwrap();
            (s, l1, l2)
        };

        let (mut s1, l1, l2) = make_corner();
        let ch = chamfer_corner(&mut s1, l1, l2, ChamferSpec::Equal(5.0)).unwrap();
        if let CurveKind::Line { a, b } = s1.curves[ch].kind {
            assert!((s1.points[a].pos.dist(Vec2::new(5.0, 0.0))).abs() < 1.0e-6);
            assert!((s1.points[b].pos.dist(Vec2::new(0.0, 5.0))).abs() < 1.0e-6);
        }

        let (mut s2, l1, l2) = make_corner();
        let ch = chamfer_corner(&mut s2, l1, l2, ChamferSpec::TwoDistance(4.0, 8.0)).unwrap();
        if let CurveKind::Line { a, b } = s2.curves[ch].kind {
            assert!((s2.points[a].pos.dist(Vec2::new(4.0, 0.0))).abs() < 1.0e-6);
            assert!((s2.points[b].pos.dist(Vec2::new(0.0, 8.0))).abs() < 1.0e-6);
        }

        let (mut s3, l1, l2) = make_corner();
        let ch = chamfer_corner(
            &mut s3,
            l1,
            l2,
            ChamferSpec::DistanceAngle { distance: 6.0, angle_deg: 30.0 },
        )
        .unwrap();
        if let CurveKind::Line { a, b } = s3.curves[ch].kind {
            let expected_b = 6.0 * (30.0_f64.to_radians()).tan();
            assert!((s3.points[a].pos.x - 6.0).abs() < 1.0e-6);
            assert!((s3.points[b].pos.y - expected_b).abs() < 1.0e-6);
        }
    }

    #[test]
    fn offset_curves_chain_rectangle_symmetric_circle_and_ellipse() {
        // Closed 10x10 square offset outward by 2 -> 14x14 square (area 196).
        let mut s = Sketch::new();
        let p0 = s.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let p1 = s.add_point(Vec2::new(10.0, 0.0), None).unwrap();
        let p2 = s.add_point(Vec2::new(10.0, 10.0), None).unwrap();
        let p3 = s.add_point(Vec2::new(0.0, 10.0), None).unwrap();
        let l0 = s.add_line_pts(p0, p1, None).unwrap();
        let _l1 = s.add_line_pts(p1, p2, None).unwrap();
        let _l2 = s.add_line_pts(p2, p3, None).unwrap();
        let _l3 = s.add_line_pts(p3, p0, None).unwrap();

        let opts = OffsetOptions { distance: 2.0, chain: true, symmetric: false };
        let prev = offset_preview_points(&s, &[l0], Vec2::new(5.0, -5.0), opts);
        assert_eq!(prev.len(), 4);
        let created = offset_curves(&mut s, &[l0], Vec2::new(5.0, -5.0), opts).unwrap();
        assert_eq!(created.len(), 4);
        let profiles = find_profiles(&s);
        // Outer 14x14 with 10x10 hole -> area = 196 - 100 = 96.
        assert_eq!(profiles.len(), 1);
        assert!((profiles[0].area - 96.0).abs() < 1.0e-3, "area {}", profiles[0].area);

        // Symmetric circle offset: r=10 by 2 -> r=12 and r=8.
        let mut sc = Sketch::new();
        let c = sc.add_circle(Vec2::ZERO, 10.0, None, None).unwrap();
        let res = offset_curves(
            &mut sc,
            &[c],
            Vec2::new(15.0, 0.0),
            OffsetOptions { distance: 2.0, chain: false, symmetric: true },
        )
        .unwrap();
        assert_eq!(res.len(), 2);
        let mut radii: Vec<f64> = res
            .iter()
            .filter_map(|&ci| match sc.curves[ci].kind {
                CurveKind::Circle { r, .. } => Some(r),
                _ => None,
            })
            .collect();
        radii.sort_by(|a, b| a.total_cmp(b));
        assert!((radii[0] - 8.0).abs() < 1.0e-6);
        assert!((radii[1] - 12.0).abs() < 1.0e-6);

        // Ellipse offset produces valid NURBS spline.
        let mut se = Sketch::new();
        let ell = se.add_ellipse(Vec2::ZERO, Vec2::new(10.0, 0.0), 5.0, None).unwrap();
        let e_off = offset_curves(
            &mut se,
            &[ell],
            Vec2::new(15.0, 0.0),
            OffsetOptions { distance: 2.0, chain: false, symmetric: false },
        )
        .unwrap();
        assert_eq!(e_off.len(), 1);
        assert!(matches!(se.curves[e_off[0]].kind, CurveKind::Spline { nurbs: Some(_), .. }));
    }

    #[test]
    fn mirror_preserves_shared_points_ccw_arcs_and_symmetric_constraints() {
        let mut s = Sketch::new();
        let ax = s.add_line(Vec2::new(0.0, -10.0), Vec2::new(0.0, 10.0), None, None, None).unwrap();
        let p0 = s.add_point(Vec2::new(5.0, 0.0), None).unwrap();
        let p1 = s.add_point(Vec2::new(15.0, 0.0), None).unwrap();
        let p2 = s.add_point(Vec2::new(10.0, 5.0), None).unwrap();
        let pc = s.add_point(Vec2::new(10.0, 0.0), None).unwrap();
        let l = s.add_line_pts(p0, p1, None).unwrap();
        let arc = s.add_curve(CurveKind::Arc { c: pc, a: p1, b: p2 }, None).unwrap();

        let mirrored = mirror_entities(&mut s, &[l, arc], ax, true).unwrap();
        assert_eq!(mirrored.len(), 2);
        // Check shared endpoint between mirrored line and mirrored arc.
        let (_, m_l_b) = match s.curves[mirrored[0]].kind {
            CurveKind::Line { a, b } => (a, b),
            _ => unreachable!(),
        };
        let (m_c, m_a, m_b) = match s.curves[mirrored[1]].kind {
            CurveKind::Arc { c, a, b } => (c, a, b),
            _ => unreachable!(),
        };
        // Arc endpoints were swapped to stay CCW, so original p1 (now -15,0) is m_b!
        assert_eq!(m_l_b, m_b);
        assert!((s.points[m_c].pos.x + 10.0).abs() < 1.0e-6);
        assert!((s.points[m_a].pos - Vec2::new(-10.0, 5.0)).length() < 1.0e-6);
        assert!((s.points[m_b].pos - Vec2::new(-15.0, 0.0)).length() < 1.0e-6);

        let report = solve(&mut s);
        assert_ne!(report.status, crate::SolveStatus::Failed);
    }

    #[test]
    fn rectangular_and_circular_patterns_create_expected_instances() {
        let mut s = Sketch::new();
        let c = s.add_circle(Vec2::new(10.0, 0.0), 2.0, None, None).unwrap();
        let rect = rectangular_pattern(
            &mut s,
            &[c],
            Vec2::new(1.0, 0.0),
            3,
            5.0,
            Vec2::new(0.0, 1.0),
            2,
            4.0,
        )
        .unwrap();
        assert_eq!(rect.len(), 5); // 3*2 - 1

        let mut s2 = Sketch::new();
        let c2 = s2.add_circle(Vec2::new(10.0, 0.0), 2.0, None, None).unwrap();
        let circ = circular_pattern(&mut s2, &[c2], Vec2::ZERO, 4, 360.0).unwrap();
        assert_eq!(circ.len(), 3);
        let centers: Vec<Vec2> = circ
            .iter()
            .filter_map(|&ci| match s2.curves[ci].kind {
                CurveKind::Circle { c, .. } => Some(s2.points[c].pos),
                _ => None,
            })
            .collect();
        assert!((centers[0] - Vec2::new(0.0, 10.0)).length() < 1.0e-6);
        assert!((centers[1] - Vec2::new(-10.0, 0.0)).length() < 1.0e-6);
        assert!((centers[2] - Vec2::new(0.0, -10.0)).length() < 1.0e-6);
    }
}
