//! Tier-1 sketch shape creation and subdivision operations: midpoint line,
//! rounded rectangle, straight & arc slots, circumscribed & edge polygons,
//! and equal arc-length curve division.

use crate::model::{ConstraintKind, CurveKind, Sketch, Vec2, radius_in_range};
use crate::ops::{EllipseFrame, SplineRep, ccw_sweep, norm_angle};
use std::f64::consts::{PI, TAU};

/// Add a line centered at `center` extending to `half_end` on one side and
/// `2 * center - half_end` on the opposite side, with a midpoint point and
/// [`ConstraintKind::Midpoint`] constraint. Returns the new line curve index.
pub fn add_midpoint_line(sketch: &mut Sketch, center: Vec2, half_end: Vec2) -> usize {
    let start = center * 2.0 - half_end;
    let pa = sketch.add_point(start, None).expect("valid midpoint line start");
    let pb = sketch.add_point(half_end, None).expect("valid midpoint line end");
    let pm = sketch.add_point(center, None).expect("valid midpoint center");
    let line = sketch.add_line_pts(pa, pb, None).expect("valid midpoint line");
    let _ = sketch.add_constraint(ConstraintKind::Midpoint { p: pm, l: line }, None);
    line
}

/// Add an axis-aligned rectangle between corners `a` and `b` with circular
/// corner fillets of `corner_radius`. Returns the created curve indices in CCW
/// order (4 lines + 4 arcs, or 4 lines when `corner_radius == 0`).
pub fn add_rounded_rectangle(
    sketch: &mut Sketch,
    a: Vec2,
    b: Vec2,
    corner_radius: f64,
) -> Result<Vec<usize>, String> {
    if !(a.is_finite() && b.is_finite() && corner_radius.is_finite() && corner_radius >= 0.0) {
        return Err("rounded rectangle inputs must be finite and non-negative".into());
    }
    let x0 = a.x.min(b.x);
    let x1 = a.x.max(b.x);
    let y0 = a.y.min(b.y);
    let y1 = a.y.max(b.y);
    let w = x1 - x0;
    let h = y1 - y0;
    if w <= 1.0e-6 || h <= 1.0e-6 {
        return Err("rectangle width and height must be positive".into());
    }
    if corner_radius <= 1.0e-9 {
        let p0 = sketch.add_point(Vec2::new(x0, y0), None).map_err(|e| e.to_string())?;
        let p1 = sketch.add_point(Vec2::new(x1, y0), None).map_err(|e| e.to_string())?;
        let p2 = sketch.add_point(Vec2::new(x1, y1), None).map_err(|e| e.to_string())?;
        let p3 = sketch.add_point(Vec2::new(x0, y1), None).map_err(|e| e.to_string())?;
        let l0 = sketch.add_line_pts(p0, p1, None).map_err(|e| e.to_string())?;
        let l1 = sketch.add_line_pts(p1, p2, None).map_err(|e| e.to_string())?;
        let l2 = sketch.add_line_pts(p2, p3, None).map_err(|e| e.to_string())?;
        let l3 = sketch.add_line_pts(p3, p0, None).map_err(|e| e.to_string())?;
        let _ = sketch.add_constraint(ConstraintKind::Horizontal { l: l0 }, None);
        let _ = sketch.add_constraint(ConstraintKind::Vertical { l: l1 }, None);
        let _ = sketch.add_constraint(ConstraintKind::Horizontal { l: l2 }, None);
        let _ = sketch.add_constraint(ConstraintKind::Vertical { l: l3 }, None);
        return Ok(vec![l0, l1, l2, l3]);
    }
    let r = corner_radius;
    if r >= 0.5 * w.min(h) - 1.0e-6 {
        return Err("corner_radius must be strictly less than half the shorter side".into());
    }

    let p_bl_h = sketch.add_point(Vec2::new(x0 + r, y0), None).map_err(|e| e.to_string())?;
    let p_br_h = sketch.add_point(Vec2::new(x1 - r, y0), None).map_err(|e| e.to_string())?;
    let p_br_v = sketch.add_point(Vec2::new(x1, y0 + r), None).map_err(|e| e.to_string())?;
    let p_tr_v = sketch.add_point(Vec2::new(x1, y1 - r), None).map_err(|e| e.to_string())?;
    let p_tr_h = sketch.add_point(Vec2::new(x1 - r, y1), None).map_err(|e| e.to_string())?;
    let p_tl_h = sketch.add_point(Vec2::new(x0 + r, y1), None).map_err(|e| e.to_string())?;
    let p_tl_v = sketch.add_point(Vec2::new(x0, y1 - r), None).map_err(|e| e.to_string())?;
    let p_bl_v = sketch.add_point(Vec2::new(x0, y0 + r), None).map_err(|e| e.to_string())?;

    let c_br = sketch.add_point(Vec2::new(x1 - r, y0 + r), None).map_err(|e| e.to_string())?;
    let c_tr = sketch.add_point(Vec2::new(x1 - r, y1 - r), None).map_err(|e| e.to_string())?;
    let c_tl = sketch.add_point(Vec2::new(x0 + r, y1 - r), None).map_err(|e| e.to_string())?;
    let c_bl = sketch.add_point(Vec2::new(x0 + r, y0 + r), None).map_err(|e| e.to_string())?;

    let l_bot = sketch.add_line_pts(p_bl_h, p_br_h, None).map_err(|e| e.to_string())?;
    let a_br = sketch
        .add_curve(CurveKind::Arc { c: c_br, a: p_br_h, b: p_br_v }, None)
        .map_err(|e| e.to_string())?;
    let l_right = sketch.add_line_pts(p_br_v, p_tr_v, None).map_err(|e| e.to_string())?;
    let a_tr = sketch
        .add_curve(CurveKind::Arc { c: c_tr, a: p_tr_v, b: p_tr_h }, None)
        .map_err(|e| e.to_string())?;
    let l_top = sketch.add_line_pts(p_tr_h, p_tl_h, None).map_err(|e| e.to_string())?;
    let a_tl = sketch
        .add_curve(CurveKind::Arc { c: c_tl, a: p_tl_h, b: p_tl_v }, None)
        .map_err(|e| e.to_string())?;
    let l_left = sketch.add_line_pts(p_tl_v, p_bl_v, None).map_err(|e| e.to_string())?;
    let a_bl = sketch
        .add_curve(CurveKind::Arc { c: c_bl, a: p_bl_v, b: p_bl_h }, None)
        .map_err(|e| e.to_string())?;

    let _ = sketch.add_constraint(ConstraintKind::Horizontal { l: l_bot }, None);
    let _ = sketch.add_constraint(ConstraintKind::Vertical { l: l_right }, None);
    let _ = sketch.add_constraint(ConstraintKind::Horizontal { l: l_top }, None);
    let _ = sketch.add_constraint(ConstraintKind::Vertical { l: l_left }, None);
    let _ = sketch.add_constraint(ConstraintKind::Tangent { a: l_bot, b: a_br }, None);
    let _ = sketch.add_constraint(ConstraintKind::Tangent { a: l_right, b: a_br }, None);
    let _ = sketch.add_constraint(ConstraintKind::Tangent { a: l_right, b: a_tr }, None);
    let _ = sketch.add_constraint(ConstraintKind::Tangent { a: l_top, b: a_tr }, None);
    let _ = sketch.add_constraint(ConstraintKind::Tangent { a: l_top, b: a_tl }, None);
    let _ = sketch.add_constraint(ConstraintKind::Tangent { a: l_left, b: a_tl }, None);
    let _ = sketch.add_constraint(ConstraintKind::Tangent { a: l_left, b: a_bl }, None);
    let _ = sketch.add_constraint(ConstraintKind::Tangent { a: l_bot, b: a_bl }, None);
    let _ = sketch.add_constraint(ConstraintKind::Equal { a: a_br, b: a_tr }, None);
    let _ = sketch.add_constraint(ConstraintKind::Equal { a: a_tr, b: a_tl }, None);
    let _ = sketch.add_constraint(ConstraintKind::Equal { a: a_tl, b: a_bl }, None);

    Ok(vec![l_bot, a_br, l_right, a_tr, l_top, a_tl, l_left, a_bl])
}

/// Add a straight slot (2 parallel lines + 2 CCW semicircular end arcs +
/// Tangent/Equal/Parallel constraints).
///
/// When `overall` is `false`, `p0` and `p1` are the two end-arc centers.
/// When `overall` is `true`, `p0` and `p1` are the outer ends of the slot
/// (inset by `half_width` to locate the arc centers).
pub fn add_straight_slot(
    sketch: &mut Sketch,
    p0: Vec2,
    p1: Vec2,
    half_width: f64,
    overall: bool,
) -> Result<Vec<usize>, String> {
    if !(p0.is_finite() && p1.is_finite() && half_width.is_finite() && half_width > 1.0e-6) {
        return Err("straight slot parameters must be finite and positive".into());
    }
    let d = p1 - p0;
    let len = d.length();
    let Some(u) = d.normalized() else {
        return Err("straight slot endpoints must be distinct".into());
    };
    let (c0, c1) = if overall {
        if len <= 2.0 * half_width + 1.0e-6 {
            return Err("overall slot length must exceed 2 * half_width".into());
        }
        (p0 + u * half_width, p1 - u * half_width)
    } else {
        (p0, p1)
    };
    let n = Vec2::new(-u.y, u.x);

    let pc0 = sketch.add_point(c0, None).map_err(|e| e.to_string())?;
    let pc1 = sketch.add_point(c1, None).map_err(|e| e.to_string())?;
    let q0_r = sketch.add_point(c0 - n * half_width, None).map_err(|e| e.to_string())?;
    let q1_r = sketch.add_point(c1 - n * half_width, None).map_err(|e| e.to_string())?;
    let q1_l = sketch.add_point(c1 + n * half_width, None).map_err(|e| e.to_string())?;
    let q0_l = sketch.add_point(c0 + n * half_width, None).map_err(|e| e.to_string())?;

    let line_r = sketch.add_line_pts(q0_r, q1_r, None).map_err(|e| e.to_string())?;
    let arc1 = sketch
        .add_curve(CurveKind::Arc { c: pc1, a: q1_r, b: q1_l }, None)
        .map_err(|e| e.to_string())?;
    let line_l = sketch.add_line_pts(q1_l, q0_l, None).map_err(|e| e.to_string())?;
    let arc0 = sketch
        .add_curve(CurveKind::Arc { c: pc0, a: q0_l, b: q0_r }, None)
        .map_err(|e| e.to_string())?;

    let _ = sketch.add_constraint(ConstraintKind::Parallel { a: line_r, b: line_l }, None);
    let _ = sketch.add_constraint(ConstraintKind::Equal { a: line_r, b: line_l }, None);
    let _ = sketch.add_constraint(ConstraintKind::Equal { a: arc0, b: arc1 }, None);
    let _ = sketch.add_constraint(ConstraintKind::Tangent { a: line_r, b: arc1 }, None);
    let _ = sketch.add_constraint(ConstraintKind::Tangent { a: line_l, b: arc1 }, None);
    let _ = sketch.add_constraint(ConstraintKind::Tangent { a: line_l, b: arc0 }, None);
    let _ = sketch.add_constraint(ConstraintKind::Tangent { a: line_r, b: arc0 }, None);

    Ok(vec![line_r, arc1, line_l, arc0])
}

/// Add a curved arc slot centered at `center`, sweeping CCW from `a` to `b`
/// with half-width `half_width` (concentric inner/outer arcs + 2 end cap arcs).
pub fn add_arc_slot(
    sketch: &mut Sketch,
    center: Vec2,
    a: Vec2,
    b: Vec2,
    half_width: f64,
) -> Result<Vec<usize>, String> {
    if !(center.is_finite()
        && a.is_finite()
        && b.is_finite()
        && half_width.is_finite()
        && half_width > 1.0e-6)
    {
        return Err("arc slot parameters must be finite and positive".into());
    }
    let r = center.dist(a);
    if r <= half_width + 1.0e-6 {
        return Err("arc slot radius must exceed half_width".into());
    }
    let ang_a = norm_angle((a.y - center.y).atan2(a.x - center.x));
    let ang_b = norm_angle((b.y - center.y).atan2(b.x - center.x));
    let sweep = ccw_sweep(ang_a, ang_b);
    if sweep <= 1.0e-4 || sweep >= TAU - 1.0e-4 {
        return Err("arc slot sweep must be strictly between 0 and 360 degrees".into());
    }

    let ua = Vec2::new(ang_a.cos(), ang_a.sin());
    let ub = Vec2::new(ang_b.cos(), ang_b.sin());
    let r_out = r + half_width;
    let r_in = r - half_width;

    let pc = sketch.add_point(center, None).map_err(|e| e.to_string())?;
    let pca = sketch.add_point(center + ua * r, None).map_err(|e| e.to_string())?;
    let pcb = sketch.add_point(center + ub * r, None).map_err(|e| e.to_string())?;

    let a_out = sketch.add_point(center + ua * r_out, None).map_err(|e| e.to_string())?;
    let b_out = sketch.add_point(center + ub * r_out, None).map_err(|e| e.to_string())?;
    let b_in = sketch.add_point(center + ub * r_in, None).map_err(|e| e.to_string())?;
    let a_in = sketch.add_point(center + ua * r_in, None).map_err(|e| e.to_string())?;

    let arc_out = sketch
        .add_curve(CurveKind::Arc { c: pc, a: a_out, b: b_out }, None)
        .map_err(|e| e.to_string())?;
    let cap_b = sketch
        .add_curve(CurveKind::Arc { c: pcb, a: b_out, b: b_in }, None)
        .map_err(|e| e.to_string())?;
    let arc_in = sketch
        .add_curve(CurveKind::Arc { c: pc, a: a_in, b: b_in }, None)
        .map_err(|e| e.to_string())?;
    let cap_a = sketch
        .add_curve(CurveKind::Arc { c: pca, a: a_in, b: a_out }, None)
        .map_err(|e| e.to_string())?;

    Ok(vec![arc_out, cap_b, arc_in, cap_a])
}

/// Add a regular `sides`-gon circumscribed about the circle centered at `center`
/// with apothem (edge midpoint) at `apothem_pt`.
pub fn add_polygon_circumscribed(
    sketch: &mut Sketch,
    center: Vec2,
    apothem_pt: Vec2,
    sides: usize,
) -> Vec<usize> {
    if sides < 3 || !center.is_finite() || !apothem_pt.is_finite() {
        return Vec::new();
    }
    let apothem = center.dist(apothem_pt);
    if !radius_in_range(apothem) {
        return Vec::new();
    }
    let half_step = PI / (sides as f64);
    let circum_r = apothem / half_step.cos();
    let base_angle = (apothem_pt.y - center.y).atan2(apothem_pt.x - center.x) - half_step;
    let mut pts = Vec::with_capacity(sides);
    for i in 0..sides {
        let theta = base_angle + TAU * (i as f64) / (sides as f64);
        let pos = Vec2::new(center.x + circum_r * theta.cos(), center.y + circum_r * theta.sin());
        let Ok(pid) = sketch.add_point(pos, None) else { return Vec::new() };
        pts.push(pid);
    }
    let mut lines = Vec::with_capacity(sides);
    for i in 0..sides {
        if let Ok(li) = sketch.add_line_pts(pts[i], pts[(i + 1) % sides], None) {
            lines.push(li);
        }
    }
    lines
}

/// Add a regular `sides`-gon built CCW to the left of edge `p0 -> p1`.
pub fn add_polygon_edge(sketch: &mut Sketch, p0: Vec2, p1: Vec2, sides: usize) -> Vec<usize> {
    if sides < 3 || !p0.is_finite() || !p1.is_finite() {
        return Vec::new();
    }
    let edge = p1 - p0;
    let s = edge.length();
    let Some(u) = edge.normalized() else {
        return Vec::new();
    };
    let n = Vec2::new(-u.y, u.x);
    let half_step = PI / (sides as f64);
    let apothem = s / (2.0 * half_step.tan());
    let center = (p0 + p1) * 0.5 + n * apothem;
    let r = center.dist(p0);
    let start_angle = (p0.y - center.y).atan2(p0.x - center.x);

    let mut pts = Vec::with_capacity(sides);
    for i in 0..sides {
        let pos = if i == 0 {
            p0
        } else if i == 1 {
            p1
        } else {
            let theta = start_angle + TAU * (i as f64) / (sides as f64);
            Vec2::new(center.x + r * theta.cos(), center.y + r * theta.sin())
        };
        let Ok(pid) = sketch.add_point(pos, None) else { return Vec::new() };
        pts.push(pid);
    }
    let mut lines = Vec::with_capacity(sides);
    for i in 0..sides {
        if let Ok(li) = sketch.add_line_pts(pts[i], pts[(i + 1) % sides], None) {
            lines.push(li);
        }
    }
    lines
}

/// Place `segments - 1` equally-spaced interior points along `curve_idx` by
/// arc length. Returns the newly added point indices.
pub fn divide_curve(
    sketch: &mut Sketch,
    curve_idx: usize,
    segments: usize,
) -> Result<Vec<usize>, String> {
    if segments < 2 {
        return Err("divide_curve requires segments >= 2".into());
    }
    let curve =
        sketch.curves.get(curve_idx).ok_or_else(|| format!("unknown curve index {curve_idx}"))?;

    let positions: Vec<Vec2> = match &curve.kind {
        CurveKind::Line { a, b } => {
            let pa = sketch.points[*a].pos;
            let pb = sketch.points[*b].pos;
            (1..segments).map(|k| pa + (pb - pa) * ((k as f64) / (segments as f64))).collect()
        }
        CurveKind::Circle { c, r } => {
            let pc = sketch.points[*c].pos;
            let r = *r;
            (1..segments)
                .map(|k| {
                    let ang = TAU * (k as f64) / (segments as f64);
                    Vec2::new(pc.x + r * ang.cos(), pc.y + r * ang.sin())
                })
                .collect()
        }
        CurveKind::Arc { c, a, b } => {
            let pc = sketch.points[*c].pos;
            let pa = sketch.points[*a].pos;
            let pb = sketch.points[*b].pos;
            let r = pc.dist(pa);
            let start = norm_angle((pa.y - pc.y).atan2(pa.x - pc.x));
            let sweep = ccw_sweep(start, norm_angle((pb.y - pc.y).atan2(pb.x - pc.x)));
            (1..segments)
                .map(|k| {
                    let ang = start + sweep * ((k as f64) / (segments as f64));
                    Vec2::new(pc.x + r * ang.cos(), pc.y + r * ang.sin())
                })
                .collect()
        }
        CurveKind::Ellipse { c, m, r } => {
            let frame = EllipseFrame::from_sketch(sketch, *c, *m, *r)
                .ok_or_else(|| "invalid ellipse for divide_curve".to_owned())?;
            let n = 512usize;
            let samples: Vec<(f64, Vec2)> = (0..=n)
                .map(|i| {
                    let t = TAU * (i as f64) / (n as f64);
                    (t, frame.point_at(t))
                })
                .collect();
            sample_equal_arc_length(&samples, segments, |t| Some(frame.point_at(t)))
        }
        CurveKind::Spline { pts, degree, periodic, nurbs, .. } => {
            let rep = SplineRep::from_kind(sketch, pts, *degree, *periodic, nurbs.as_ref())
                .ok_or_else(|| "invalid spline for divide_curve".to_owned())?;
            let samples = rep.sample_with_params(512);
            sample_equal_arc_length(&samples, segments, |t| rep.eval_unit(t))
        }
    };

    let mut ids = Vec::with_capacity(positions.len());
    for pos in positions {
        ids.push(sketch.add_point(pos, None).map_err(|e| e.to_string())?);
    }
    Ok(ids)
}

fn sample_equal_arc_length(
    samples: &[(f64, Vec2)],
    segments: usize,
    eval: impl Fn(f64) -> Option<Vec2>,
) -> Vec<Vec2> {
    if samples.len() < 2 {
        return Vec::new();
    }
    let mut cum = Vec::with_capacity(samples.len());
    cum.push(0.0_f64);
    for w in samples.windows(2) {
        let prev = *cum.last().unwrap();
        cum.push(prev + w[0].1.dist(w[1].1));
    }
    let total = *cum.last().unwrap();
    if total <= 1.0e-12 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(segments - 1);
    let mut j = 0usize;
    for k in 1..segments {
        let target = total * (k as f64) / (segments as f64);
        while j + 1 < cum.len() && cum[j + 1] < target {
            j += 1;
        }
        let s0 = cum[j];
        let s1 = cum[(j + 1).min(cum.len() - 1)];
        let frac = if s1 > s0 + 1.0e-15 { (target - s0) / (s1 - s0) } else { 0.0 };
        let t0 = samples[j].0;
        let t1 = samples[(j + 1).min(samples.len() - 1)].0;
        let t = t0 + (t1 - t0) * frac;
        if let Some(p) = eval(t) {
            out.push(p);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SolveStatus, find_profiles, solve};

    #[test]
    fn midpoint_line_centers_and_solves() {
        let mut s = Sketch::new();
        let l = add_midpoint_line(&mut s, Vec2::new(5.0, 5.0), Vec2::new(10.0, 8.0));
        if let CurveKind::Line { a, b } = s.curves[l].kind {
            assert!((s.points[a].pos - Vec2::new(0.0, 2.0)).length() < 1.0e-6);
            assert!((s.points[b].pos - Vec2::new(10.0, 8.0)).length() < 1.0e-6);
        }
        assert_ne!(solve(&mut s).status, SolveStatus::Failed);
    }

    #[test]
    fn rounded_rectangle_forms_closed_profile_with_exact_area() {
        let mut s = Sketch::new();
        let curves =
            add_rounded_rectangle(&mut s, Vec2::new(0.0, 0.0), Vec2::new(20.0, 10.0), 2.0).unwrap();
        assert_eq!(curves.len(), 8);
        let profiles = find_profiles(&s);
        assert_eq!(profiles.len(), 1);
        let expected = 200.0 - (4.0 - PI) * 4.0;
        assert!((profiles[0].area - expected).abs() < 0.2, "area {}", profiles[0].area);
        assert_ne!(solve(&mut s).status, SolveStatus::Failed);
    }

    #[test]
    fn straight_and_arc_slots_form_closed_profiles() {
        let mut s1 = Sketch::new();
        let c1 = add_straight_slot(&mut s1, Vec2::new(0.0, 0.0), Vec2::new(20.0, 0.0), 3.0, false)
            .unwrap();
        assert_eq!(c1.len(), 4);
        let p1 = find_profiles(&s1);
        assert_eq!(p1.len(), 1);
        let expected1 = 20.0 * 6.0 + PI * 9.0;
        assert!((p1[0].area - expected1).abs() < 0.5, "area {}", p1[0].area);
        assert_ne!(solve(&mut s1).status, SolveStatus::Failed);

        let mut s2 = Sketch::new();
        let c2 = add_straight_slot(&mut s2, Vec2::new(0.0, 0.0), Vec2::new(20.0, 0.0), 3.0, true)
            .unwrap();
        assert_eq!(c2.len(), 4);
        let p2 = find_profiles(&s2);
        assert_eq!(p2.len(), 1);
        let expected2 = 14.0 * 6.0 + PI * 9.0;
        assert!((p2[0].area - expected2).abs() < 0.5, "area {}", p2[0].area);

        let mut s3 = Sketch::new();
        let c3 = add_arc_slot(&mut s3, Vec2::ZERO, Vec2::new(20.0, 0.0), Vec2::new(0.0, 20.0), 3.0)
            .unwrap();
        assert_eq!(c3.len(), 4);
        let p3 = find_profiles(&s3);
        assert_eq!(p3.len(), 1);
        // Quarter annulus (r_in=17, r_out=23) + full circle of r=3.
        let expected3 = 0.25 * PI * (23.0_f64.powi(2) - 17.0_f64.powi(2)) + PI * 9.0;
        assert!((p3[0].area - expected3).abs() < 1.0, "area {}", p3[0].area);
    }

    #[test]
    fn polygons_circumscribed_and_edge_produce_exact_areas() {
        let mut s1 = Sketch::new();
        let hex = add_polygon_circumscribed(&mut s1, Vec2::ZERO, Vec2::new(10.0, 0.0), 6);
        assert_eq!(hex.len(), 6);
        let p1 = find_profiles(&s1);
        assert_eq!(p1.len(), 1);
        // Area of circumscribed hexagon with apothem a = 10: 6 * a^2 * tan(pi/6).
        let expected_hex = 6.0 * 100.0 * (PI / 6.0).tan();
        assert!((p1[0].area - expected_hex).abs() < 1.0e-3);

        let mut s2 = Sketch::new();
        let sq = add_polygon_edge(&mut s2, Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), 4);
        assert_eq!(sq.len(), 4);
        let p2 = find_profiles(&s2);
        assert_eq!(p2.len(), 1);
        assert!((p2[0].area - 100.0).abs() < 1.0e-3);
    }

    #[test]
    fn divide_curve_places_equal_arc_length_points() {
        let mut s = Sketch::new();
        let l = s.add_line(Vec2::new(0.0, 0.0), Vec2::new(12.0, 0.0), None, None, None).unwrap();
        let pts = divide_curve(&mut s, l, 4).unwrap();
        assert_eq!(pts.len(), 3);
        assert!((s.points[pts[0]].pos.x - 3.0).abs() < 1.0e-6);
        assert!((s.points[pts[1]].pos.x - 6.0).abs() < 1.0e-6);
        assert!((s.points[pts[2]].pos.x - 9.0).abs() < 1.0e-6);

        let ell = s.add_ellipse(Vec2::ZERO, Vec2::new(10.0, 0.0), 5.0, None).unwrap();
        let epts = divide_curve(&mut s, ell, 4).unwrap();
        assert_eq!(epts.len(), 3);
        // Quarter-perimeter points on an axis-aligned ellipse lie at (0,5), (-10,0), (0,-5).
        assert!((s.points[epts[0]].pos - Vec2::new(0.0, 5.0)).length() < 0.05);
        assert!((s.points[epts[1]].pos - Vec2::new(-10.0, 0.0)).length() < 0.05);
        assert!((s.points[epts[2]].pos - Vec2::new(0.0, -5.0)).length() < 0.05);

        let sp = s
            .add_fit_spline(
                &[Vec2::new(0.0, 0.0), Vec2::new(5.0, 5.0), Vec2::new(10.0, 0.0)],
                false,
            )
            .unwrap();
        let spts = divide_curve(&mut s, sp, 4).unwrap();
        assert_eq!(spts.len(), 3);
        // Middle point of symmetric spline must be at x = 5.0.
        assert!((s.points[spts[1]].pos.x - 5.0).abs() < 0.05);
    }
}
