//! Sketch editing operations: corner fillet, curve trim, and trim hover preview.

use crate::model::{ConstraintKind, Curve, CurveKind, Result, Sketch, SketchError, Vec2};
use crate::nurbs::{Nurbs, catmull_rom_to_nurbs};
use std::f64::consts::{FRAC_PI_2, TAU};

pub use crate::ops_modify::{
    ChamferSpec, DEFAULT_G2_SMOOTHNESS, G2FilletInfo, OffsetOptions, break_curve, chamfer_corner,
    circular_pattern, detect_g2_fillet, extend_curve, extend_preview_points, g2_fillet_corner,
    mirror_entities, offset_curves, offset_preview_points, rectangular_pattern, update_g2_fillet,
};
pub use crate::ops_shapes::{
    add_arc_slot, add_midpoint_line, add_polygon_circumscribed, add_polygon_edge,
    add_rounded_rectangle, add_straight_slot, divide_curve,
};

pub(crate) const SNAP_TOL: f64 = 1.0e-4;
pub(crate) const PARAM_DEDUP_TOL: f64 = 1.0e-5;
pub(crate) const ANGLE_DEDUP_TOL: f64 = 1.0e-5;
const INTERSECT_RESIDUAL_TOL: f64 = 1.0e-6;
pub(crate) const CURVE_SAMPLES: usize = 160;
pub(crate) const PREVIEW_STEPS: usize = 48;

/// Round the corner where two line curves meet with a tangent circular arc of
/// `radius`. Trims both lines back to the tangent points and inserts a CCW arc.
pub fn fillet_corner(
    sketch: &mut Sketch,
    line_a: usize,
    line_b: usize,
    radius: f64,
) -> Result<usize> {
    if line_a == line_b {
        return Err(SketchError::Invalid("fillet requires two distinct lines".into()));
    }
    if !(radius.is_finite() && radius > 1.0e-6) {
        return Err(SketchError::Invalid("fillet radius must be positive".into()));
    }
    let (a0, a1) = match sketch.curves.get(line_a).map(|c| &c.kind) {
        Some(CurveKind::Line { a, b }) => (*a, *b),
        _ => return Err(SketchError::WrongKind(format!("curve:{line_a}"), "expected line".into())),
    };
    let (b0, b1) = match sketch.curves.get(line_b).map(|c| &c.kind) {
        Some(CurveKind::Line { a, b }) => (*a, *b),
        _ => return Err(SketchError::WrongKind(format!("curve:{line_b}"), "expected line".into())),
    };

    // Find shared corner vertex (exact index or coincident position).
    let eps = 1.0e-4;
    let pairs = [(a0, a1, b0, b1), (a0, a1, b1, b0), (a1, a0, b0, b1), (a1, a0, b1, b0)];
    let (corner_a, far_a, corner_b, far_b) = pairs
        .into_iter()
        .find(|&(ca, _, cb, _)| {
            ca == cb || sketch.points[ca].pos.dist(sketch.points[cb].pos) <= eps
        })
        .ok_or_else(|| SketchError::Invalid("selected lines do not meet at a corner".into()))?;

    let p_corner = sketch.points[corner_a].pos;
    let p_far_a = sketch.points[far_a].pos;
    let p_far_b = sketch.points[far_b].pos;

    let va = p_far_a - p_corner;
    let vb = p_far_b - p_corner;
    let len_a = va.length();
    let len_b = vb.length();
    let (Some(ua), Some(ub)) = (va.normalized(), vb.normalized()) else {
        return Err(SketchError::Invalid("degenerate line at corner".into()));
    };

    let cos_theta = ua.dot(ub).clamp(-1.0, 1.0);
    let theta = cos_theta.acos();
    if theta < 1.0e-4 || (std::f64::consts::PI - theta) < 1.0e-4 {
        return Err(SketchError::Invalid("cannot fillet collinear lines".into()));
    }

    let trim_dist = radius / (theta * 0.5).tan();
    if trim_dist >= len_a - 1.0e-6 || trim_dist >= len_b - 1.0e-6 {
        return Err(SketchError::Invalid(
            "fillet radius is too large for the selected line lengths".into(),
        ));
    }

    let bisector = (ua + ub)
        .normalized()
        .ok_or_else(|| SketchError::Invalid("degenerate corner bisector".into()))?;
    let center_dist = radius / (theta * 0.5).sin();
    let center_pos = p_corner + bisector * center_dist;
    let tan_a_pos = p_corner + ua * trim_dist;
    let tan_b_pos = p_corner + ub * trim_dist;

    let p_tan_a = sketch.add_point(tan_a_pos, None)?;
    let p_tan_b = sketch.add_point(tan_b_pos, None)?;
    let p_center = sketch.add_point(center_pos, None)?;

    // Update the two lines so their corner endpoints move to the tangent points.
    if let CurveKind::Line { a, b } = &mut sketch.curves[line_a].kind {
        if *a == corner_a {
            *a = p_tan_a;
        } else {
            *b = p_tan_a;
        }
    }
    if let CurveKind::Line { a, b } = &mut sketch.curves[line_b].kind {
        if *a == corner_b {
            *a = p_tan_b;
        } else {
            *b = p_tan_b;
        }
    }

    // Order arc endpoints CCW around `center_pos` along the shorter interior arc.
    let cross = (tan_a_pos - center_pos).cross(tan_b_pos - center_pos);
    let (arc_start, arc_end) = if cross >= 0.0 { (p_tan_a, p_tan_b) } else { (p_tan_b, p_tan_a) };
    let arc_idx =
        sketch.add_curve(CurveKind::Arc { c: p_center, a: arc_start, b: arc_end }, None)?;
    let _ = sketch.add_constraint(ConstraintKind::Tangent { a: line_a, b: arc_idx }, None);
    let _ = sketch.add_constraint(ConstraintKind::Tangent { a: line_b, b: arc_idx }, None);
    let _ = sketch.add_constraint(ConstraintKind::Radius { c: arc_idx, value: radius }, None);
    Ok(arc_idx)
}

/// Exact local frame for `CurveKind::Ellipse { c, m, r }`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EllipseFrame {
    pub(crate) center: Vec2,
    pub(crate) u: Vec2,
    pub(crate) v: Vec2,
    pub(crate) a: f64,
    pub(crate) b: f64,
}

impl EllipseFrame {
    pub(crate) fn from_sketch(sketch: &Sketch, c: usize, m: usize, r: f64) -> Option<Self> {
        let center = sketch.points.get(c)?.pos;
        let major_end = sketch.points.get(m)?.pos;
        let major_vec = major_end - center;
        let a = major_vec.length();
        if !(a.is_finite() && a > 1.0e-9 && r.is_finite() && r > 1.0e-9) {
            return None;
        }
        let u = Vec2::new(major_vec.x / a, major_vec.y / a);
        let v = Vec2::new(-u.y, u.x);
        Some(Self { center, u, v, a, b: r })
    }

    pub(crate) fn point_at(&self, theta: f64) -> Vec2 {
        self.center + self.u * (self.a * theta.cos()) + self.v * (self.b * theta.sin())
    }

    /// Derivative `dP/dtheta` at parameter `theta`.
    pub(crate) fn tangent_at(&self, theta: f64) -> Vec2 {
        self.u * (-self.a * theta.sin()) + self.v * (self.b * theta.cos())
    }

    pub(crate) fn to_unit(&self, p: Vec2) -> Vec2 {
        let d = p - self.center;
        Vec2::new(d.dot(self.u) / self.a, d.dot(self.v) / self.b)
    }

    pub(crate) fn angle_of(&self, p: Vec2) -> f64 {
        let q = self.to_unit(p);
        norm_angle(q.y.atan2(q.x))
    }

    /// Accurate closest-point parameter on `[0, TAU)` even for eccentric ellipses.
    pub(crate) fn closest_angle(&self, p: Vec2) -> f64 {
        let step = TAU / (CURVE_SAMPLES as f64);
        let mut best_t = 0.0;
        let mut best_d2 = f64::INFINITY;
        for i in 0..CURVE_SAMPLES {
            let t = (i as f64) * step;
            let d2 = self.point_at(t).dist(p);
            let d2 = d2 * d2;
            if d2 < best_d2 {
                best_d2 = d2;
                best_t = t;
            }
        }
        let refined = golden_section_min(
            |t| {
                let q = self.point_at(t);
                (q - p).length_sq()
            },
            best_t - step,
            best_t + step,
            44,
        );
        norm_angle(refined)
    }

    pub(crate) fn sample_arc(&self, start: f64, sweep: f64, steps: usize) -> Vec<Vec2> {
        let n = steps.max(8);
        (0..=n).map(|i| self.point_at(start + sweep * (i as f64) / (n as f64))).collect()
    }

    /// Exact degree-2 rational NURBS representation of the CCW elliptical arc
    /// starting at `start` and spanning `sweep` radians.
    pub(crate) fn arc_to_nurbs(&self, start: f64, sweep: f64) -> (Vec<Vec2>, Nurbs) {
        let k = (sweep / FRAC_PI_2).ceil().max(1.0) as usize;
        let dtheta = sweep / (k as f64);
        let half = dtheta * 0.5;
        let w = half.cos();
        let tan_half = half.tan();

        let mut pts = Vec::with_capacity(2 * k + 1);
        let mut weights = Vec::with_capacity(2 * k + 1);
        pts.push(self.point_at(start));
        weights.push(1.0);
        for i in 0..k {
            let t0 = start + (i as f64) * dtheta;
            let t1 = t0 + dtheta;
            let p_start = self.point_at(t0);
            let t_start = self.tangent_at(t0);
            let apex = p_start + t_start * tan_half;
            pts.push(apex);
            weights.push(w);
            pts.push(self.point_at(t1));
            weights.push(1.0);
        }

        let mut knots = Vec::with_capacity(2 * k + 4);
        knots.extend([0.0, 0.0, 0.0]);
        for i in 1..k {
            knots.push(i as f64);
            knots.push(i as f64);
        }
        knots.extend([k as f64, k as f64, k as f64]);

        (pts, Nurbs { knots, weights })
    }
}

/// Normalized representation of any `CurveKind::Spline` for exact evaluation,
/// intersection, and subdivision.
pub(crate) struct SplineRep {
    pub(crate) ctrl: Vec<Vec2>,
    pub(crate) nurbs: Nurbs,
    pub(crate) degree: u8,
    pub(crate) periodic: bool,
}

impl SplineRep {
    pub(crate) fn from_kind(
        sketch: &Sketch,
        pts: &[usize],
        degree: u8,
        periodic: bool,
        nurbs: Option<&Nurbs>,
    ) -> Option<Self> {
        let coords: Vec<Vec2> =
            pts.iter().filter_map(|&idx| sketch.points.get(idx).map(|p| p.pos)).collect();
        if coords.len() < 2 {
            return None;
        }
        if let Some(n) = nurbs {
            n.check(coords.len(), degree).ok()?;
            Some(Self { ctrl: coords, nurbs: n.clone(), degree, periodic: false })
        } else {
            let (ctrl, n) = catmull_rom_to_nurbs(&coords, periodic)?;
            Some(Self { ctrl, nurbs: n, degree: 3, periodic })
        }
    }

    pub(crate) fn eval_unit(&self, t: f64) -> Option<Vec2> {
        self.nurbs.eval_unit(&self.ctrl, self.degree, t)
    }

    pub(crate) fn sample_with_params(&self, min_segments: usize) -> Vec<(f64, Vec2)> {
        let Ok(()) = self.nurbs.check(self.ctrl.len(), self.degree) else {
            return Vec::new();
        };
        let Some((lo, hi)) = self.nurbs.domain(self.ctrl.len(), self.degree) else {
            return Vec::new();
        };
        let span_len = hi - lo;
        let tol = span_len.max(1.0) * 1.0e-12;
        let mut breaks = Vec::new();
        for &x in self.nurbs.knots.iter().filter(|x| **x >= lo - tol && **x <= hi + tol) {
            if breaks.last().is_none_or(|&prev: &f64| (x - prev).abs() > tol) {
                breaks.push(x.clamp(lo, hi));
            }
        }
        if breaks.len() < 2 {
            return Vec::new();
        }
        let span_count = breaks.len() - 1;
        let per_span = min_segments.div_ceil(span_count).max(32);
        let mut out = Vec::with_capacity(span_count * per_span + 1);
        for w in breaks.windows(2) {
            for i in 0..per_span {
                let u = w[0] + (w[1] - w[0]) * (i as f64) / (per_span as f64);
                let t = ((u - lo) / span_len).clamp(0.0, 1.0);
                if let Some(p) = self.nurbs.eval(&self.ctrl, self.degree, u) {
                    out.push((t, p));
                }
            }
        }
        if let Some(p) = self.nurbs.eval(&self.ctrl, self.degree, hi) {
            out.push((1.0, p));
        }
        out
    }

    pub(crate) fn closest_param(&self, p: Vec2) -> f64 {
        let samples = self.sample_with_params(CURVE_SAMPLES);
        if samples.len() < 2 {
            return 0.0;
        }
        let mut best_i = 0;
        let mut best_d2 = f64::INFINITY;
        for (i, &(_, pt)) in samples.iter().enumerate() {
            let d2 = (pt - p).length_sq();
            if d2 < best_d2 {
                best_d2 = d2;
                best_i = i;
            }
        }
        let lo = if best_i > 0 { samples[best_i - 1].0 } else { samples[0].0 };
        let hi = if best_i + 1 < samples.len() {
            samples[best_i + 1].0
        } else {
            samples[samples.len() - 1].0
        };
        golden_section_min(
            |t| self.eval_unit(t).map_or(f64::INFINITY, |q| (q - p).length_sq()),
            lo,
            hi,
            44,
        )
    }

    fn sample_interval(&self, t0: f64, t1: f64, steps: usize) -> Vec<Vec2> {
        let n = steps.max(8);
        (0..=n).filter_map(|i| self.eval_unit(t0 + (t1 - t0) * (i as f64) / (n as f64))).collect()
    }
}

/// Shared plan describing the exact segment to remove for both `trim_curve`
/// and `trim_preview_points`.
enum TrimPlan {
    RemoveWhole,
    Line {
        a: usize,
        b: usize,
        pa: Vec2,
        pb: Vec2,
        t0: f64,
        t1: f64,
    },
    Circle {
        c: usize,
        pc: Vec2,
        r: f64,
        keep_start: f64,
        keep_end: f64,
        remove_start: f64,
        remove_sweep: f64,
    },
    Arc {
        c: usize,
        a: usize,
        b: usize,
        pc: Vec2,
        r: f64,
        start: f64,
        sweep: f64,
        d0: f64,
        d1: f64,
    },
    Ellipse {
        frame: EllipseFrame,
        keep_start: f64,
        keep_sweep: f64,
        remove_start: f64,
        remove_sweep: f64,
    },
    SplineOpen {
        rep: SplineRep,
        t0: f64,
        t1: f64,
    },
    SplinePeriodic {
        rep: SplineRep,
        remove_start: f64,
        remove_end: f64,
    },
}

fn compute_trim_plan(sketch: &Sketch, curve_idx: usize, click: Vec2) -> Option<TrimPlan> {
    let curve = sketch.curves.get(curve_idx)?;
    match &curve.kind {
        CurveKind::Line { a, b } => {
            let pa = sketch.points.get(*a)?.pos;
            let pb = sketch.points.get(*b)?.pos;
            let d = pb - pa;
            let len_sq = d.length_sq();
            if len_sq < 1.0e-12 {
                return Some(TrimPlan::RemoveWhole);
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
            if splits.len() <= 2 {
                return Some(TrimPlan::RemoveWhole);
            }
            let seg_i = find_interval(&splits, t_click);
            Some(TrimPlan::Line { a: *a, b: *b, pa, pb, t0: splits[seg_i], t1: splits[seg_i + 1] })
        }
        CurveKind::Circle { c, r } => {
            let pc = sketch.points.get(*c)?.pos;
            let r = *r;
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
            if angles.len() < 2 {
                return Some(TrimPlan::RemoveWhole);
            }
            let click_angle = norm_angle((click.y - pc.y).atan2(click.x - pc.x));
            let remove_i = find_cyclic_gap(&angles, click_angle);
            let remove_start = angles[remove_i];
            let keep_start = angles[(remove_i + 1) % angles.len()];
            let keep_end = remove_start;
            let remove_sweep = ccw_sweep(remove_start, keep_start);
            Some(TrimPlan::Circle {
                c: *c,
                pc,
                r,
                keep_start,
                keep_end,
                remove_start,
                remove_sweep,
            })
        }
        CurveKind::Arc { c, a, b } => {
            let pc = sketch.points.get(*c)?.pos;
            let pa = sketch.points.get(*a)?.pos;
            let pb = sketch.points.get(*b)?.pos;
            let r = pc.dist(pa);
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
                    if delta > PARAM_DEDUP_TOL && delta < sweep - PARAM_DEDUP_TOL {
                        splits.push(delta);
                    }
                }
            }
            splits.sort_by(|x, y| x.total_cmp(y));
            splits.dedup_by(|x, y| (*x - *y).abs() < PARAM_DEDUP_TOL);
            if splits.len() <= 2 {
                return Some(TrimPlan::RemoveWhole);
            }
            let seg_i = find_interval(&splits, click_delta);
            Some(TrimPlan::Arc {
                c: *c,
                a: *a,
                b: *b,
                pc,
                r,
                start,
                sweep,
                d0: splits[seg_i],
                d1: splits[seg_i + 1],
            })
        }
        CurveKind::Ellipse { c, m, r } => {
            let Some(frame) = EllipseFrame::from_sketch(sketch, *c, *m, *r) else {
                return Some(TrimPlan::RemoveWhole);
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
            if angles.len() < 2 {
                return Some(TrimPlan::RemoveWhole);
            }
            let click_angle = frame.closest_angle(click);
            let remove_i = find_cyclic_gap(&angles, click_angle);
            let remove_start = angles[remove_i];
            let keep_start = angles[(remove_i + 1) % angles.len()];
            let keep_end = remove_start;
            let keep_sweep = ccw_sweep(keep_start, keep_end);
            let remove_sweep = ccw_sweep(remove_start, keep_start);
            Some(TrimPlan::Ellipse { frame, keep_start, keep_sweep, remove_start, remove_sweep })
        }
        CurveKind::Spline { pts, degree, periodic, nurbs, .. } => {
            let Some(rep) = SplineRep::from_kind(sketch, pts, *degree, *periodic, nurbs.as_ref())
            else {
                return Some(TrimPlan::RemoveWhole);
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
                for t in &mut ts {
                    *t = t.rem_euclid(1.0);
                    if (1.0 - *t) < PARAM_DEDUP_TOL {
                        *t = 0.0;
                    }
                }
                ts.sort_by(|x, y| x.total_cmp(y));
                ts.dedup_by(|x, y| (*x - *y).abs() < PARAM_DEDUP_TOL);
                if ts.len() >= 2 && (1.0 - (ts[ts.len() - 1] - ts[0])).abs() < PARAM_DEDUP_TOL {
                    ts.pop();
                }
                if ts.len() < 2 {
                    return Some(TrimPlan::RemoveWhole);
                }
                let remove_i = find_cyclic_gap(&ts, t_click);
                let remove_start = ts[remove_i];
                let remove_end = ts[(remove_i + 1) % ts.len()];
                Some(TrimPlan::SplinePeriodic { rep, remove_start, remove_end })
            } else {
                let mut splits = vec![0.0_f64, 1.0_f64];
                for t in ts {
                    if t > PARAM_DEDUP_TOL && t < 1.0 - PARAM_DEDUP_TOL {
                        splits.push(t);
                    }
                }
                splits.sort_by(|x, y| x.total_cmp(y));
                splits.dedup_by(|x, y| (*x - *y).abs() < PARAM_DEDUP_TOL);
                if splits.len() <= 2 {
                    return Some(TrimPlan::RemoveWhole);
                }
                let seg_i = find_interval(&splits, t_click);
                Some(TrimPlan::SplineOpen { rep, t0: splits[seg_i], t1: splits[seg_i + 1] })
            }
        }
    }
}

/// Return a 2D polyline of the exact curve segment that [`trim_curve`] would
/// remove if clicked at `click`.
#[must_use]
pub fn trim_preview_points(sketch: &Sketch, curve_idx: usize, click: Vec2) -> Option<Vec<Vec2>> {
    let plan = compute_trim_plan(sketch, curve_idx, click)?;
    let pts = match plan {
        TrimPlan::RemoveWhole => crate::profiles::sample_curve(sketch, curve_idx, 64),
        TrimPlan::Line { pa, pb, t0, t1, .. } => {
            let d = pb - pa;
            vec![pa + d * t0, pa + d * t1]
        }
        TrimPlan::Circle { pc, r, remove_start, remove_sweep, .. } => (0..=PREVIEW_STEPS)
            .map(|i| {
                let ang = remove_start + remove_sweep * (i as f64) / (PREVIEW_STEPS as f64);
                Vec2::new(pc.x + r * ang.cos(), pc.y + r * ang.sin())
            })
            .collect(),
        TrimPlan::Arc { pc, r, start, d0, d1, .. } => {
            let a0 = start + d0;
            let sw = d1 - d0;
            (0..=PREVIEW_STEPS)
                .map(|i| {
                    let ang = a0 + sw * (i as f64) / (PREVIEW_STEPS as f64);
                    Vec2::new(pc.x + r * ang.cos(), pc.y + r * ang.sin())
                })
                .collect()
        }
        TrimPlan::Ellipse { frame, remove_start, remove_sweep, .. } => {
            frame.sample_arc(remove_start, remove_sweep, PREVIEW_STEPS)
        }
        TrimPlan::SplineOpen { rep, t0, t1 } => rep.sample_interval(t0, t1, PREVIEW_STEPS),
        TrimPlan::SplinePeriodic { rep, remove_start, remove_end } => {
            if remove_start < remove_end {
                rep.sample_interval(remove_start, remove_end, PREVIEW_STEPS)
            } else {
                let mut poly = rep.sample_interval(remove_start, 1.0, PREVIEW_STEPS / 2);
                let tail = rep.sample_interval(0.0, remove_end, PREVIEW_STEPS / 2);
                poly.extend(tail.into_iter().skip(1));
                poly
            }
        }
    };
    (pts.len() >= 2).then_some(pts)
}

/// Trim the sub-segment of `curve_idx` containing `click` between its two
/// nearest intersections with other curves in the sketch. If the curve has no
/// intersections (or fewer than two on closed curves), removes the curve outright.
pub fn trim_curve(sketch: &mut Sketch, curve_idx: usize, click: Vec2) -> Result<bool> {
    let Some(plan) = compute_trim_plan(sketch, curve_idx, click) else {
        return Ok(false);
    };
    let style = (
        sketch.curves[curve_idx].construction,
        sketch.curves[curve_idx].centerline,
        sketch.curves[curve_idx].infinite,
    );
    match plan {
        TrimPlan::RemoveWhole => Ok(sketch.remove_curve(curve_idx)),
        TrimPlan::Line { a, b, pa, pb, t0, t1 } => {
            let d = pb - pa;
            sketch.remove_curve(curve_idx);
            if t0 > PARAM_DEDUP_TOL {
                let p_mid = sketch.add_or_snap_point(pa + d * t0, SNAP_TOL)?;
                let idx = sketch.add_line_pts(a, p_mid, None)?;
                apply_style(sketch, idx, style);
            }
            if t1 < 1.0 - PARAM_DEDUP_TOL {
                let p_mid = sketch.add_or_snap_point(pa + d * t1, SNAP_TOL)?;
                let idx = sketch.add_line_pts(p_mid, b, None)?;
                apply_style(sketch, idx, style);
            }
            Ok(true)
        }
        TrimPlan::Circle { c, pc, r, keep_start, keep_end, .. } => {
            let p_start = Vec2::new(pc.x + r * keep_start.cos(), pc.y + r * keep_start.sin());
            let p_end = Vec2::new(pc.x + r * keep_end.cos(), pc.y + r * keep_end.sin());
            sketch.remove_curve(curve_idx);
            let pa = sketch.add_or_snap_point(p_start, SNAP_TOL)?;
            let pb = sketch.add_or_snap_point(p_end, SNAP_TOL)?;
            let idx = sketch.add_curve(CurveKind::Arc { c, a: pa, b: pb }, None)?;
            apply_style(sketch, idx, (style.0, style.1, false));
            Ok(true)
        }
        TrimPlan::Arc { c, a, b, pc, r, start, sweep, d0, d1 } => {
            sketch.remove_curve(curve_idx);
            if d0 > PARAM_DEDUP_TOL {
                let ang = start + d0;
                let p = Vec2::new(pc.x + r * ang.cos(), pc.y + r * ang.sin());
                let pm = sketch.add_or_snap_point(p, SNAP_TOL)?;
                let idx = sketch.add_curve(CurveKind::Arc { c, a, b: pm }, None)?;
                apply_style(sketch, idx, (style.0, style.1, false));
            }
            if d1 < sweep - PARAM_DEDUP_TOL {
                let ang = start + d1;
                let p = Vec2::new(pc.x + r * ang.cos(), pc.y + r * ang.sin());
                let pm = sketch.add_or_snap_point(p, SNAP_TOL)?;
                let idx = sketch.add_curve(CurveKind::Arc { c, a: pm, b }, None)?;
                apply_style(sketch, idx, (style.0, style.1, false));
            }
            Ok(true)
        }
        TrimPlan::Ellipse { frame, keep_start, keep_sweep, .. } => {
            let (ctrl, nurbs) = frame.arc_to_nurbs(keep_start, keep_sweep);
            sketch.remove_curve(curve_idx);
            let idx = emit_nurbs_spline(sketch, &ctrl, 2, nurbs, (style.0, style.1, false))?;
            let _ = idx;
            Ok(true)
        }
        TrimPlan::SplineOpen { rep, t0, t1 } => {
            sketch.remove_curve(curve_idx);
            if t0 > PARAM_DEDUP_TOL
                && let Some((ctrl, nurbs)) =
                    rep.nurbs.extract_subcurve_unit(&rep.ctrl, rep.degree, 0.0, t0)
            {
                emit_nurbs_spline(sketch, &ctrl, rep.degree, nurbs, (style.0, style.1, false))?;
            }
            if t1 < 1.0 - PARAM_DEDUP_TOL
                && let Some((ctrl, nurbs)) =
                    rep.nurbs.extract_subcurve_unit(&rep.ctrl, rep.degree, t1, 1.0)
            {
                emit_nurbs_spline(sketch, &ctrl, rep.degree, nurbs, (style.0, style.1, false))?;
            }
            Ok(true)
        }
        TrimPlan::SplinePeriodic { rep, remove_start, remove_end } => {
            let keep_start = remove_end;
            let keep_end = remove_start;
            sketch.remove_curve(curve_idx);
            if keep_start < keep_end {
                if let Some((ctrl, nurbs)) =
                    rep.nurbs.extract_subcurve_unit(&rep.ctrl, rep.degree, keep_start, keep_end)
                {
                    emit_nurbs_spline(sketch, &ctrl, rep.degree, nurbs, (style.0, style.1, false))?;
                }
            } else {
                if keep_start < 1.0 - PARAM_DEDUP_TOL
                    && let Some((ctrl, nurbs)) =
                        rep.nurbs.extract_subcurve_unit(&rep.ctrl, rep.degree, keep_start, 1.0)
                {
                    emit_nurbs_spline(sketch, &ctrl, rep.degree, nurbs, (style.0, style.1, false))?;
                }
                if keep_end > PARAM_DEDUP_TOL
                    && let Some((ctrl, nurbs)) =
                        rep.nurbs.extract_subcurve_unit(&rep.ctrl, rep.degree, 0.0, keep_end)
                {
                    emit_nurbs_spline(sketch, &ctrl, rep.degree, nurbs, (style.0, style.1, false))?;
                }
            }
            Ok(true)
        }
    }
}

pub(crate) fn apply_style(sketch: &mut Sketch, idx: usize, style: (bool, bool, bool)) {
    if let Some(c) = sketch.curves.get_mut(idx) {
        c.construction = style.0;
        c.centerline = style.1;
        c.infinite = style.2;
    }
}

/// Insert an open clamped rational B-spline, snapping ONLY its two endpoints
/// so interior control points / conic apexes are never distorted.
pub(crate) fn emit_nurbs_spline(
    sketch: &mut Sketch,
    ctrl: &[Vec2],
    degree: u8,
    nurbs: Nurbs,
    style: (bool, bool, bool),
) -> Result<usize> {
    let mut pt_ids = Vec::with_capacity(ctrl.len());
    for (i, &pos) in ctrl.iter().enumerate() {
        let id = if i == 0 || i + 1 == ctrl.len() {
            sketch.add_or_snap_point(pos, SNAP_TOL)?
        } else {
            sketch.add_point(pos, None)?
        };
        pt_ids.push(id);
    }
    let idx = sketch.add_curve(
        CurveKind::Spline {
            pts: pt_ids,
            control: true,
            degree,
            periodic: false,
            nurbs: Some(nurbs),
        },
        None,
    )?;
    apply_style(sketch, idx, style);
    Ok(idx)
}

pub(crate) fn find_interval(splits: &[f64], t_click: f64) -> usize {
    for i in 0..splits.len().saturating_sub(1) {
        if t_click >= splits[i] && t_click <= splits[i + 1] {
            return i;
        }
    }
    0
}

pub(crate) fn find_cyclic_gap(angles: &[f64], click_angle: f64) -> usize {
    let n = angles.len();
    for i in 0..n - 1 {
        if click_angle >= angles[i] && click_angle <= angles[i + 1] {
            return i;
        }
    }
    n - 1
}

pub(crate) fn dedup_cyclic_angles(angles: &mut Vec<f64>) {
    angles.sort_by(|x, y| x.total_cmp(y));
    angles.dedup_by(|x, y| (*x - *y).abs() < ANGLE_DEDUP_TOL);
    if angles.len() >= 2 && (TAU - (angles[angles.len() - 1] - angles[0])).abs() < ANGLE_DEDUP_TOL {
        angles.pop();
    }
}

pub(crate) fn norm_angle(a: f64) -> f64 {
    let mut x = a % TAU;
    if x < 0.0 {
        x += TAU;
    }
    x
}

pub(crate) fn ccw_sweep(from: f64, to: f64) -> f64 {
    let mut d = norm_angle(to - from);
    if d <= 1.0e-9 {
        d = TAU;
    }
    d
}

/// Whether `angle` lies on the CCW arc from `start` spanning `sweep` radians,
/// inclusive of both endpoints (handling wrap-around near `0` / `TAU`).
pub(crate) fn angle_on_arc(angle: f64, start: f64, sweep: f64) -> bool {
    let d = norm_angle(angle - start);
    d <= sweep + 1.0e-4 || (TAU - d) <= 1.0e-4
}

fn golden_section_min(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64, iters: usize) -> f64 {
    const PHI: f64 = 0.618_033_988_749_895;
    let mut c = hi - PHI * (hi - lo);
    let mut d = lo + PHI * (hi - lo);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..iters {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - PHI * (hi - lo);
            fc = f(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + PHI * (hi - lo);
            fd = f(d);
        }
    }
    0.5 * (lo + hi)
}

fn parse_vec2(value: &serde_json::Value) -> std::result::Result<Vec2, String> {
    let arr = value.as_array().ok_or_else(|| "expected [x, y] point".to_owned())?;
    if arr.len() < 2 {
        return Err("expected [x, y] point".to_owned());
    }
    let x = arr[0].as_f64().ok_or_else(|| "point x must be a number".to_owned())?;
    let y = arr[1].as_f64().ok_or_else(|| "point y must be a number".to_owned())?;
    Ok(Vec2::new(x, y))
}

/// Apply high-level JSON sketch construction ops (`clear`, `line`, `polyline`,
/// `rectangle`, `circle`, `arc_3pt`, `arc_sagitta`, `fillet_corner`) using
/// `nodecraft-sketch`'s own point snapping and curve primitives.
pub fn apply_json_ops(
    sketch: &mut Sketch,
    ops: &[serde_json::Value],
) -> std::result::Result<(), String> {
    const SNAP: f64 = 1.0e-4;
    for op in ops {
        let kind = op
            .get("op")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "sketch op missing \"op\" string".to_owned())?;
        match kind {
            "clear" => {
                *sketch = Sketch::new();
            }
            "line" => {
                let a = parse_vec2(op.get("a").ok_or("line missing a")?)?;
                let b = parse_vec2(op.get("b").ok_or("line missing b")?)?;
                let pa = sketch.add_or_snap_point(a, SNAP).map_err(|e| e.to_string())?;
                let pb = sketch.add_or_snap_point(b, SNAP).map_err(|e| e.to_string())?;
                sketch.add_line_pts(pa, pb, None).map_err(|e| e.to_string())?;
            }
            "polyline" => {
                let pts_val = op
                    .get("points")
                    .and_then(serde_json::Value::as_array)
                    .ok_or("polyline missing points array")?;
                let closed = op.get("closed").and_then(serde_json::Value::as_bool).unwrap_or(false);
                let mut ids = Vec::with_capacity(pts_val.len());
                for p in pts_val {
                    let v = parse_vec2(p)?;
                    ids.push(sketch.add_or_snap_point(v, SNAP).map_err(|e| e.to_string())?);
                }
                for pair in ids.windows(2) {
                    sketch.add_line_pts(pair[0], pair[1], None).map_err(|e| e.to_string())?;
                }
                if closed && ids.len() >= 3 {
                    sketch
                        .add_line_pts(*ids.last().unwrap(), ids[0], None)
                        .map_err(|e| e.to_string())?;
                }
            }
            "rectangle" => {
                let lo = parse_vec2(op.get("min").ok_or("rectangle missing min")?)?;
                let hi = parse_vec2(op.get("max").ok_or("rectangle missing max")?)?;
                let corners = [
                    Vec2::new(lo.x, lo.y),
                    Vec2::new(hi.x, lo.y),
                    Vec2::new(hi.x, hi.y),
                    Vec2::new(lo.x, hi.y),
                ];
                let mut ids = Vec::with_capacity(4);
                for c in corners {
                    ids.push(sketch.add_or_snap_point(c, SNAP).map_err(|e| e.to_string())?);
                }
                for i in 0..4 {
                    sketch
                        .add_line_pts(ids[i], ids[(i + 1) % 4], None)
                        .map_err(|e| e.to_string())?;
                }
            }
            "circle" => {
                let center = parse_vec2(op.get("center").ok_or("circle missing center")?)?;
                let radius = op
                    .get("radius")
                    .and_then(serde_json::Value::as_f64)
                    .ok_or("circle missing radius")?;
                sketch.add_circle(center, radius, None, None).map_err(|e| e.to_string())?;
            }
            "arc_3pt" => {
                let a = parse_vec2(op.get("a").ok_or("arc_3pt missing a")?)?;
                let m = parse_vec2(op.get("mid").ok_or("arc_3pt missing mid")?)?;
                let b = parse_vec2(op.get("b").ok_or("arc_3pt missing b")?)?;
                let d = 2.0 * (a.x * (m.y - b.y) + m.x * (b.y - a.y) + b.x * (a.y - m.y));
                if d.abs() < 1.0e-9 {
                    return Err("arc_3pt points are collinear".into());
                }
                let a2 = a.x * a.x + a.y * a.y;
                let m2 = m.x * m.x + m.y * m.y;
                let b2 = b.x * b.x + b.y * b.y;
                let cx = (a2 * (m.y - b.y) + m2 * (b.y - a.y) + b2 * (a.y - m.y)) / d;
                let cy = (a2 * (b.x - m.x) + m2 * (a.x - b.x) + b2 * (m.x - a.x)) / d;
                let center = Vec2::new(cx, cy);
                let pc = sketch.add_or_snap_point(center, SNAP).map_err(|e| e.to_string())?;
                let pa = sketch.add_or_snap_point(a, SNAP).map_err(|e| e.to_string())?;
                let pb = sketch.add_or_snap_point(b, SNAP).map_err(|e| e.to_string())?;
                let ang_a = norm_angle((a.y - cy).atan2(a.x - cx));
                let ang_m = norm_angle((m.y - cy).atan2(m.x - cx));
                let ang_b = norm_angle((b.y - cy).atan2(b.x - cx));
                let (start_pt, end_pt) = if angle_on_arc(ang_m, ang_a, ccw_sweep(ang_a, ang_b)) {
                    (pa, pb)
                } else {
                    (pb, pa)
                };
                sketch
                    .add_curve(CurveKind::Arc { c: pc, a: start_pt, b: end_pt }, None)
                    .map_err(|e| e.to_string())?;
            }
            "arc_sagitta" => {
                let a = parse_vec2(op.get("a").ok_or("arc_sagitta missing a")?)?;
                let b = parse_vec2(op.get("b").ok_or("arc_sagitta missing b")?)?;
                let sag = op
                    .get("sagitta")
                    .and_then(serde_json::Value::as_f64)
                    .ok_or("arc_sagitta missing sagitta")?;
                if sag.abs() < 1.0e-7 {
                    let pa = sketch.add_or_snap_point(a, SNAP).map_err(|e| e.to_string())?;
                    let pb = sketch.add_or_snap_point(b, SNAP).map_err(|e| e.to_string())?;
                    sketch.add_line_pts(pa, pb, None).map_err(|e| e.to_string())?;
                } else {
                    let dx = b.x - a.x;
                    let dy = b.y - a.y;
                    let chord = dx.hypot(dy);
                    if chord < 1.0e-7 {
                        return Err("arc_sagitta endpoints coincide".into());
                    }
                    let nx = -dy / chord;
                    let ny = dx / chord;
                    let sign = sag.signum();
                    let h = sag.abs();
                    let radius = (chord * chord) / (8.0 * h) + h * 0.5;
                    let d = radius - h;
                    let mid = Vec2::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5);
                    let center = Vec2::new(mid.x - sign * nx * d, mid.y - sign * ny * d);
                    let apex = Vec2::new(mid.x + sign * nx * h, mid.y + sign * ny * h);
                    let pc = sketch.add_or_snap_point(center, SNAP).map_err(|e| e.to_string())?;
                    let pa = sketch.add_or_snap_point(a, SNAP).map_err(|e| e.to_string())?;
                    let pb = sketch.add_or_snap_point(b, SNAP).map_err(|e| e.to_string())?;
                    let ang_a = norm_angle((a.y - center.y).atan2(a.x - center.x));
                    let ang_m = norm_angle((apex.y - center.y).atan2(apex.x - center.x));
                    let ang_b = norm_angle((b.y - center.y).atan2(b.x - center.x));
                    let (start_pt, end_pt) = if angle_on_arc(ang_m, ang_a, ccw_sweep(ang_a, ang_b))
                    {
                        (pa, pb)
                    } else {
                        (pb, pa)
                    };
                    sketch
                        .add_curve(CurveKind::Arc { c: pc, a: start_pt, b: end_pt }, None)
                        .map_err(|e| e.to_string())?;
                }
            }
            "fillet_corner" => {
                let target = parse_vec2(op.get("point").ok_or("fillet_corner missing point")?)?;
                let radius = op
                    .get("radius")
                    .and_then(serde_json::Value::as_f64)
                    .ok_or("fillet_corner missing radius")?;
                let idx = sketch
                    .points
                    .iter()
                    .enumerate()
                    .min_by(|(_, p1), (_, p2)| p1.pos.dist(target).total_cmp(&p2.pos.dist(target)))
                    .filter(|(_, p)| p.pos.dist(target) < 0.5)
                    .map(|(i, _)| i)
                    .ok_or("fillet_corner: no vertex near point")?;
                let incident: Vec<usize> = sketch
                    .curves
                    .iter()
                    .enumerate()
                    .filter_map(|(ci, c)| match c.kind {
                        CurveKind::Line { a, b } if a == idx || b == idx => Some(ci),
                        _ => None,
                    })
                    .collect();
                if incident.len() < 2 {
                    return Err("fillet_corner: need two lines meeting at point".into());
                }
                fillet_corner(sketch, incident[0], incident[1], radius)
                    .map_err(|e| e.to_string())?;
            }
            other => return Err(format!("unknown sketch op {other:?}")),
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Curve-curve intersection helpers (exact analytic + refined polyline)
// ---------------------------------------------------------------------------

pub(crate) fn line_curve_intersections(
    sketch: &Sketch,
    a: Vec2,
    b: Vec2,
    kind: &CurveKind,
) -> Vec<f64> {
    let mut ts = Vec::new();
    match kind {
        CurveKind::Line { a: c, b: d } => {
            let (pc, pd) = (sketch.points[*c].pos, sketch.points[*d].pos);
            if let Some((t, u)) = seg_seg_intersect(a, b, pc, pd)
                && (-1.0e-6..=1.0 + 1.0e-6).contains(&u)
            {
                ts.push(t);
            }
        }
        CurveKind::Circle { c, r } => {
            let pc = sketch.points[*c].pos;
            ts.extend(line_circle_intersections(a, b, pc, *r));
        }
        CurveKind::Arc { c, a: p0, b: p1 } => {
            let (pc, pa, pb) =
                (sketch.points[*c].pos, sketch.points[*p0].pos, sketch.points[*p1].pos);
            let r = pc.dist(pa);
            let start = norm_angle((pa.y - pc.y).atan2(pa.x - pc.x));
            let sweep = ccw_sweep(start, norm_angle((pb.y - pc.y).atan2(pb.x - pc.x)));
            for t in line_circle_intersections(a, b, pc, r) {
                let pt = a + (b - a) * t;
                let ang = norm_angle((pt.y - pc.y).atan2(pt.x - pc.x));
                if pt.dist(pa) <= 1.0e-3 || pt.dist(pb) <= 1.0e-3 || angle_on_arc(ang, start, sweep)
                {
                    ts.push(t);
                }
            }
        }
        CurveKind::Ellipse { c, m, r } => {
            if let Some(ell) = EllipseFrame::from_sketch(sketch, *c, *m, *r) {
                ts.extend(line_ellipse_intersections(a, b, ell));
            }
        }
        CurveKind::Spline { pts, degree, periodic, nurbs, .. } => {
            if let Some(rep) = SplineRep::from_kind(sketch, pts, *degree, *periodic, nurbs.as_ref())
            {
                for t_s in spline_line_intersections(&rep, a, b) {
                    if let Some(pt) = rep.eval_unit(t_s) {
                        let d = b - a;
                        let len_sq = d.length_sq();
                        if len_sq > 1.0e-12 {
                            ts.push((pt - a).dot(d) / len_sq);
                        }
                    }
                }
            }
        }
    }
    ts
}

/// Intersect the infinite line through `a -> b` with `other`, respecting
/// `other.infinite` for lines and NOT restricting hits along `a -> b` to `[0, 1]`
/// even when `other` is a spline.
pub(crate) fn infinite_line_curve_intersections(
    sketch: &Sketch,
    a: Vec2,
    b: Vec2,
    other: &Curve,
) -> Vec<f64> {
    let mut ts = Vec::new();
    match &other.kind {
        CurveKind::Line { a: c, b: d } => {
            let (pc, pd) = (sketch.points[*c].pos, sketch.points[*d].pos);
            if let Some((t, u)) = seg_seg_intersect(a, b, pc, pd)
                && (other.infinite || (-1.0e-6..=1.0 + 1.0e-6).contains(&u))
            {
                ts.push(t);
            }
        }
        CurveKind::Spline { pts, degree, periodic, nurbs, .. } => {
            if let Some(rep) = SplineRep::from_kind(sketch, pts, *degree, *periodic, nurbs.as_ref())
            {
                for t_s in spline_infinite_line_intersections(&rep, a, b) {
                    if let Some(pt) = rep.eval_unit(t_s) {
                        let d = b - a;
                        let len_sq = d.length_sq();
                        if len_sq > 1.0e-12 {
                            ts.push((pt - a).dot(d) / len_sq);
                        }
                    }
                }
            }
        }
        kind => {
            ts.extend(line_curve_intersections(sketch, a, b, kind));
        }
    }
    ts
}

pub(crate) fn circle_curve_intersections_curve(
    sketch: &Sketch,
    c: Vec2,
    r: f64,
    other: &Curve,
) -> Vec<Vec2> {
    if other.infinite
        && let CurveKind::Line { a, b } = other.kind
    {
        let (pa, pb) = (sketch.points[a].pos, sketch.points[b].pos);
        return line_circle_intersections(pa, pb, c, r)
            .into_iter()
            .map(|t| pa + (pb - pa) * t)
            .collect();
    }
    circle_curve_intersections(sketch, c, r, &other.kind)
}

pub(crate) fn circle_curve_intersections(
    sketch: &Sketch,
    c: Vec2,
    r: f64,
    kind: &CurveKind,
) -> Vec<Vec2> {
    let mut pts = Vec::new();
    match kind {
        CurveKind::Line { a, b } => {
            let (pa, pb) = (sketch.points[*a].pos, sketch.points[*b].pos);
            for t in line_circle_intersections(pa, pb, c, r) {
                if (-1.0e-6..=1.0 + 1.0e-6).contains(&t) {
                    pts.push(pa + (pb - pa) * t);
                }
            }
        }
        CurveKind::Circle { c: c2, r: r2 } => {
            pts.extend(circle_circle_intersections(c, r, sketch.points[*c2].pos, *r2));
        }
        CurveKind::Arc { c: c2, a: p0, b: p1 } => {
            let (pc2, pa, pb) =
                (sketch.points[*c2].pos, sketch.points[*p0].pos, sketch.points[*p1].pos);
            let r2 = pc2.dist(pa);
            let start = norm_angle((pa.y - pc2.y).atan2(pa.x - pc2.x));
            let sweep = ccw_sweep(start, norm_angle((pb.y - pc2.y).atan2(pb.x - pc2.x)));
            for pt in circle_circle_intersections(c, r, pc2, r2) {
                let ang = norm_angle((pt.y - pc2.y).atan2(pt.x - pc2.x));
                if pt.dist(pa) <= 1.0e-3 || pt.dist(pb) <= 1.0e-3 || angle_on_arc(ang, start, sweep)
                {
                    pts.push(pt);
                }
            }
        }
        CurveKind::Ellipse { c: c2, m, r: r2 } => {
            if let Some(ell) = EllipseFrame::from_sketch(sketch, *c2, *m, *r2) {
                pts.extend(ellipse_circle_intersections(ell, c, r));
            }
        }
        CurveKind::Spline { pts: sp_pts, degree, periodic, nurbs, .. } => {
            if let Some(rep) =
                SplineRep::from_kind(sketch, sp_pts, *degree, *periodic, nurbs.as_ref())
            {
                for t_s in spline_circle_intersections(&rep, c, r) {
                    if let Some(pt) = rep.eval_unit(t_s) {
                        pts.push(pt);
                    }
                }
            }
        }
    }
    pts
}

pub(crate) fn ellipse_curve_intersections(
    sketch: &Sketch,
    ell: EllipseFrame,
    kind: &CurveKind,
) -> Vec<Vec2> {
    let mut pts = Vec::new();
    match kind {
        CurveKind::Line { a, b } => {
            let (pa, pb) = (sketch.points[*a].pos, sketch.points[*b].pos);
            for t in line_ellipse_intersections(pa, pb, ell) {
                if (-1.0e-6..=1.0 + 1.0e-6).contains(&t) {
                    pts.push(pa + (pb - pa) * t);
                }
            }
        }
        CurveKind::Circle { c, r } => {
            pts.extend(ellipse_circle_intersections(ell, sketch.points[*c].pos, *r));
        }
        CurveKind::Arc { c, a: p0, b: p1 } => {
            let (pc, pa, pb) =
                (sketch.points[*c].pos, sketch.points[*p0].pos, sketch.points[*p1].pos);
            let r = pc.dist(pa);
            let start = norm_angle((pa.y - pc.y).atan2(pa.x - pc.x));
            let sweep = ccw_sweep(start, norm_angle((pb.y - pc.y).atan2(pb.x - pc.x)));
            for pt in ellipse_circle_intersections(ell, pc, r) {
                let ang = norm_angle((pt.y - pc.y).atan2(pt.x - pc.x));
                if pt.dist(pa) <= 1.0e-3 || pt.dist(pb) <= 1.0e-3 || angle_on_arc(ang, start, sweep)
                {
                    pts.push(pt);
                }
            }
        }
        CurveKind::Ellipse { c, m, r } => {
            if let Some(ell2) = EllipseFrame::from_sketch(sketch, *c, *m, *r) {
                let s1: Vec<(f64, Vec2)> = (0..=CURVE_SAMPLES)
                    .map(|i| {
                        let t = (i as f64) / (CURVE_SAMPLES as f64);
                        (t, ell.point_at(t * TAU))
                    })
                    .collect();
                let s2: Vec<(f64, Vec2)> = (0..=CURVE_SAMPLES)
                    .map(|i| {
                        let t = (i as f64) / (CURVE_SAMPLES as f64);
                        (t, ell2.point_at(t * TAU))
                    })
                    .collect();
                for (t1, _) in refined_curve_curve_intersections(
                    |t| Some(ell.point_at(t * TAU)),
                    &s1,
                    |t| Some(ell2.point_at(t * TAU)),
                    &s2,
                    false,
                    false,
                ) {
                    pts.push(ell.point_at(t1 * TAU));
                }
            }
        }
        CurveKind::Spline { pts: sp_pts, degree, periodic, nurbs, .. } => {
            if let Some(rep) =
                SplineRep::from_kind(sketch, sp_pts, *degree, *periodic, nurbs.as_ref())
            {
                let s1: Vec<(f64, Vec2)> = (0..=CURVE_SAMPLES)
                    .map(|i| {
                        let t = (i as f64) / (CURVE_SAMPLES as f64);
                        (t, ell.point_at(t * TAU))
                    })
                    .collect();
                let s2 = rep.sample_with_params(CURVE_SAMPLES);
                for (t1, _) in refined_curve_curve_intersections(
                    |t| Some(ell.point_at(t * TAU)),
                    &s1,
                    |t| rep.eval_unit(t),
                    &s2,
                    false,
                    !rep.periodic,
                ) {
                    pts.push(ell.point_at(t1 * TAU));
                }
            }
        }
    }
    pts
}

pub(crate) fn spline_curve_intersections(
    sketch: &Sketch,
    rep: &SplineRep,
    kind: &CurveKind,
) -> Vec<f64> {
    match kind {
        CurveKind::Line { a, b } => {
            let (pa, pb) = (sketch.points[*a].pos, sketch.points[*b].pos);
            spline_line_intersections(rep, pa, pb)
        }
        CurveKind::Circle { c, r } => spline_circle_intersections(rep, sketch.points[*c].pos, *r),
        CurveKind::Arc { c, a: p0, b: p1 } => {
            let (pc, pa, pb) =
                (sketch.points[*c].pos, sketch.points[*p0].pos, sketch.points[*p1].pos);
            let r = pc.dist(pa);
            let start = norm_angle((pa.y - pc.y).atan2(pa.x - pc.x));
            let sweep = ccw_sweep(start, norm_angle((pb.y - pc.y).atan2(pb.x - pc.x)));
            spline_circle_intersections(rep, pc, r)
                .into_iter()
                .filter(|&t| {
                    let Some(pt) = rep.eval_unit(t) else { return false };
                    let ang = norm_angle((pt.y - pc.y).atan2(pt.x - pc.x));
                    pt.dist(pa) <= 1.0e-3
                        || pt.dist(pb) <= 1.0e-3
                        || angle_on_arc(ang, start, sweep)
                })
                .collect()
        }
        CurveKind::Ellipse { c, m, r } => {
            let Some(ell) = EllipseFrame::from_sketch(sketch, *c, *m, *r) else {
                return Vec::new();
            };
            let s1 = rep.sample_with_params(CURVE_SAMPLES);
            let s2: Vec<(f64, Vec2)> = (0..=CURVE_SAMPLES)
                .map(|i| {
                    let t = (i as f64) / (CURVE_SAMPLES as f64);
                    (t, ell.point_at(t * TAU))
                })
                .collect();
            refined_curve_curve_intersections(
                |t| rep.eval_unit(t),
                &s1,
                |t| Some(ell.point_at(t * TAU)),
                &s2,
                !rep.periodic,
                false,
            )
            .into_iter()
            .map(|(t1, _)| t1)
            .collect()
        }
        CurveKind::Spline { pts: sp_pts, degree, periodic, nurbs, .. } => {
            let Some(other) =
                SplineRep::from_kind(sketch, sp_pts, *degree, *periodic, nurbs.as_ref())
            else {
                return Vec::new();
            };
            let s1 = rep.sample_with_params(CURVE_SAMPLES);
            let s2 = other.sample_with_params(CURVE_SAMPLES);
            refined_curve_curve_intersections(
                |t| rep.eval_unit(t),
                &s1,
                |t| other.eval_unit(t),
                &s2,
                !rep.periodic,
                !other.periodic,
            )
            .into_iter()
            .map(|(t1, _)| t1)
            .collect()
        }
    }
}

fn line_ellipse_intersections(a: Vec2, b: Vec2, ell: EllipseFrame) -> Vec<f64> {
    line_circle_intersections(ell.to_unit(a), ell.to_unit(b), Vec2::ZERO, 1.0)
}

fn spline_infinite_line_intersections(rep: &SplineRep, a: Vec2, b: Vec2) -> Vec<f64> {
    let d = b - a;
    let len = d.length();
    if len < 1.0e-12 {
        return Vec::new();
    }
    let dir = Vec2::new(d.x / len, d.y / len);
    let n = Vec2::new(-dir.y, dir.x);
    let signed_dist = |t: f64| -> Option<f64> { Some((rep.eval_unit(t)? - a).dot(n)) };
    let samples = rep.sample_with_params(CURVE_SAMPLES);
    let mut ts = find_1d_roots(&samples, signed_dist);
    ts.sort_by(|x, y| x.total_cmp(y));
    ts.dedup_by(|x, y| (*x - *y).abs() < PARAM_DEDUP_TOL);
    ts
}

fn spline_line_intersections(rep: &SplineRep, a: Vec2, b: Vec2) -> Vec<f64> {
    let d = b - a;
    let len = d.length();
    if len < 1.0e-12 {
        return Vec::new();
    }
    let dir = Vec2::new(d.x / len, d.y / len);
    let n = Vec2::new(-dir.y, dir.x);
    let signed_dist = |t: f64| -> Option<f64> { Some((rep.eval_unit(t)? - a).dot(n)) };
    let on_seg = |t: f64| -> bool {
        let Some(p) = rep.eval_unit(t) else { return false };
        let u = (p - a).dot(dir) / len;
        (-1.0e-5..=1.0 + 1.0e-5).contains(&u)
    };
    let samples = rep.sample_with_params(CURVE_SAMPLES);
    let mut ts = find_1d_roots(&samples, signed_dist);
    // Also check line endpoints touching the spline.
    for ep in [a, b] {
        let t = rep.closest_param(ep);
        if let Some(q) = rep.eval_unit(t)
            && q.dist(ep) < 1.0e-4
        {
            ts.push(t);
        }
    }
    ts.retain(|&t| on_seg(t));
    ts.sort_by(|x, y| x.total_cmp(y));
    ts.dedup_by(|x, y| (*x - *y).abs() < PARAM_DEDUP_TOL);
    ts
}

fn spline_circle_intersections(rep: &SplineRep, c: Vec2, r: f64) -> Vec<f64> {
    let radial = |t: f64| -> Option<f64> { Some(rep.eval_unit(t)?.dist(c) - r) };
    let samples = rep.sample_with_params(CURVE_SAMPLES);
    let mut ts = find_1d_roots(&samples, radial);
    ts.sort_by(|x, y| x.total_cmp(y));
    ts.dedup_by(|x, y| (*x - *y).abs() < PARAM_DEDUP_TOL);
    ts
}

fn ellipse_circle_intersections(ell: EllipseFrame, c: Vec2, r: f64) -> Vec<Vec2> {
    let radial = |t: f64| -> Option<f64> { Some(ell.point_at(t * TAU).dist(c) - r) };
    let samples: Vec<(f64, Vec2)> = (0..=CURVE_SAMPLES)
        .map(|i| {
            let t = (i as f64) / (CURVE_SAMPLES as f64);
            (t, ell.point_at(t * TAU))
        })
        .collect();
    let mut ts = find_1d_roots(&samples, radial);
    ts.sort_by(|x, y| x.total_cmp(y));
    ts.dedup_by(|x, y| (*x - *y).abs() < PARAM_DEDUP_TOL);
    ts.into_iter().map(|t| ell.point_at(t * TAU)).collect()
}

/// Find sign-change crossings and near-tangent zeros of scalar function `f`
/// over sampled `(t, pt)` pairs, refining each root to `< 1e-10`.
fn find_1d_roots(samples: &[(f64, Vec2)], f: impl Fn(f64) -> Option<f64>) -> Vec<f64> {
    let mut roots = Vec::new();
    let vals: Vec<(f64, f64)> = samples.iter().filter_map(|&(t, _)| Some((t, f(t)?))).collect();
    if vals.len() < 2 {
        return roots;
    }
    for i in 0..vals.len() - 1 {
        let (t0, f0) = vals[i];
        let (t1, f1) = vals[i + 1];
        if f0.abs() < 1.0e-9 {
            roots.push(t0);
        } else if (f0 < 0.0 && f1 > 0.0) || (f0 > 0.0 && f1 < 0.0) {
            if let Some(root) = bisect_1d(&f, t0, t1, f0, 56) {
                roots.push(root);
            }
        }
    }
    // Check near-tangent local minima of |f|.
    for i in 1..vals.len() - 1 {
        let (tm, fm) = vals[i];
        let fp = vals[i - 1].1.abs();
        let fn_ = vals[i + 1].1.abs();
        if fm.abs() <= fp && fm.abs() <= fn_ && fm.abs() < 0.25 {
            let t_min = golden_section_min(
                |t| f(t).map_or(f64::INFINITY, f64::abs),
                vals[i - 1].0,
                vals[i + 1].0,
                44,
            );
            if f(t_min).is_some_and(|v| v.abs() < INTERSECT_RESIDUAL_TOL) {
                roots.push(t_min);
            } else {
                let _ = tm;
            }
        }
    }
    if let Some(&(t_last, f_last)) = vals.last()
        && f_last.abs() < 1.0e-9
    {
        roots.push(t_last);
    }
    roots
}

fn bisect_1d(
    f: &impl Fn(f64) -> Option<f64>,
    mut lo: f64,
    mut hi: f64,
    mut flo: f64,
    iters: usize,
) -> Option<f64> {
    for _ in 0..iters {
        let mid = 0.5 * (lo + hi);
        let fmid = f(mid)?;
        if fmid.abs() < 1.0e-12 || (hi - lo) < 1.0e-12 {
            return Some(mid);
        }
        if (flo < 0.0 && fmid < 0.0) || (flo > 0.0 && fmid > 0.0) {
            lo = mid;
            flo = fmid;
        } else {
            hi = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

fn refined_curve_curve_intersections(
    eval_a: impl Fn(f64) -> Option<Vec2>,
    samples_a: &[(f64, Vec2)],
    eval_b: impl Fn(f64) -> Option<Vec2>,
    samples_b: &[(f64, Vec2)],
    open_a: bool,
    open_b: bool,
) -> Vec<(f64, f64)> {
    let mut found = Vec::new();
    let pad = 1.0e-3;
    for wa in samples_a.windows(2) {
        let (ta0, pa0) = wa[0];
        let (ta1, pa1) = wa[1];
        let ax0 = pa0.x.min(pa1.x) - pad;
        let ax1 = pa0.x.max(pa1.x) + pad;
        let ay0 = pa0.y.min(pa1.y) - pad;
        let ay1 = pa0.y.max(pa1.y) + pad;
        for wb in samples_b.windows(2) {
            let (tb0, pb0) = wb[0];
            let (tb1, pb1) = wb[1];
            if pb0.x.max(pb1.x) < ax0
                || pb0.x.min(pb1.x) > ax1
                || pb0.y.max(pb1.y) < ay0
                || pb0.y.min(pb1.y) > ay1
            {
                continue;
            }
            if let Some((u, v)) = seg_seg_intersect(pa0, pa1, pb0, pb1)
                && (-1.0e-3..=1.0 + 1.0e-3).contains(&u)
                && (-1.0e-3..=1.0 + 1.0e-3).contains(&v)
            {
                let ta_init = (ta0 + (ta1 - ta0) * u.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                let tb_init = (tb0 + (tb1 - tb0) * v.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                if let Some((ta, tb)) = newton_2d(&eval_a, &eval_b, ta_init, tb_init) {
                    found.push((ta, tb));
                }
            }
        }
    }
    // Check open endpoints of `b` touching `a`.
    if open_b && samples_b.len() >= 2 {
        for &(tb, pb) in &[samples_b[0], samples_b[samples_b.len() - 1]] {
            if let Some(ta) = closest_sample_refined(&eval_a, samples_a, pb)
                && let Some(pa) = eval_a(ta)
                && pa.dist(pb) < 1.0e-4
            {
                found.push((ta, tb));
            }
        }
    }
    // Check open endpoints of `a` touching `b`.
    if open_a && samples_a.len() >= 2 {
        for &(ta, pa) in &[samples_a[0], samples_a[samples_a.len() - 1]] {
            if let Some(tb) = closest_sample_refined(&eval_b, samples_b, pa)
                && let Some(pb) = eval_b(tb)
                && pa.dist(pb) < 1.0e-4
            {
                found.push((ta, tb));
            }
        }
    }
    found.sort_by(|x, y| x.0.total_cmp(&y.0));
    found.dedup_by(|x, y| (x.0 - y.0).abs() < PARAM_DEDUP_TOL);
    found
}

fn closest_sample_refined(
    eval: &impl Fn(f64) -> Option<Vec2>,
    samples: &[(f64, Vec2)],
    target: Vec2,
) -> Option<f64> {
    if samples.len() < 2 {
        return None;
    }
    let mut best_i = 0;
    let mut best_d2 = f64::INFINITY;
    for (i, &(_, p)) in samples.iter().enumerate() {
        let d2 = (p - target).length_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best_i = i;
        }
    }
    let lo = if best_i > 0 { samples[best_i - 1].0 } else { samples[0].0 };
    let hi = if best_i + 1 < samples.len() {
        samples[best_i + 1].0
    } else {
        samples[samples.len() - 1].0
    };
    Some(golden_section_min(
        |t| eval(t).map_or(f64::INFINITY, |q| (q - target).length_sq()),
        lo,
        hi,
        40,
    ))
}

fn deriv(eval: &impl Fn(f64) -> Option<Vec2>, t: f64) -> Option<Vec2> {
    const H: f64 = 1.0e-6;
    if t <= H {
        let p0 = eval(0.0)?;
        let p1 = eval(H)?;
        Some((p1 - p0) * (1.0 / H))
    } else if t >= 1.0 - H {
        let p0 = eval(1.0 - H)?;
        let p1 = eval(1.0)?;
        Some((p1 - p0) * (1.0 / H))
    } else {
        let p0 = eval(t - H)?;
        let p1 = eval(t + H)?;
        Some((p1 - p0) * (0.5 / H))
    }
}

fn newton_2d(
    eval_a: &impl Fn(f64) -> Option<Vec2>,
    eval_b: &impl Fn(f64) -> Option<Vec2>,
    mut ta: f64,
    mut tb: f64,
) -> Option<(f64, f64)> {
    for _ in 0..20 {
        let pa = eval_a(ta)?;
        let pb = eval_b(tb)?;
        let f = pa - pb;
        let err = f.length();
        if err < 1.0e-10 {
            return Some((ta, tb));
        }
        let da = deriv(eval_a, ta)?;
        let db = -deriv(eval_b, tb)?;
        let det = da.cross(db);
        if det.abs() < 1.0e-14 {
            break;
        }
        let dta = -f.cross(db) / det;
        let dtb = -da.cross(f) / det;
        let mut scale = 1.0;
        let mut accepted = false;
        for _ in 0..8 {
            let nta = (ta + dta * scale).clamp(0.0, 1.0);
            let ntb = (tb + dtb * scale).clamp(0.0, 1.0);
            if let (Some(npa), Some(npb)) = (eval_a(nta), eval_b(ntb))
                && npa.dist(npb) < err
            {
                ta = nta;
                tb = ntb;
                accepted = true;
                break;
            }
            scale *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    let err = eval_a(ta)?.dist(eval_b(tb)?);
    (err < INTERSECT_RESIDUAL_TOL).then_some((ta, tb))
}

pub(crate) fn seg_seg_intersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> Option<(f64, f64)> {
    let r = b - a;
    let s = d - c;
    let denom = r.cross(s);
    if denom.abs() < 1.0e-12 {
        return None;
    }
    let qp = c - a;
    Some((qp.cross(s) / denom, qp.cross(r) / denom))
}

pub(crate) fn line_circle_intersections(a: Vec2, b: Vec2, c: Vec2, r: f64) -> Vec<f64> {
    let d = b - a;
    let f = a - c;
    let qa = d.dot(d);
    if qa < 1.0e-12 {
        return Vec::new();
    }
    let qb = 2.0 * f.dot(d);
    let qc = f.dot(f) - r * r;
    let disc = qb * qb - 4.0 * qa * qc;
    if disc < 0.0 {
        return Vec::new();
    }
    let sqrt_disc = disc.sqrt();
    let t1 = (-qb - sqrt_disc) / (2.0 * qa);
    let t2 = (-qb + sqrt_disc) / (2.0 * qa);
    if (t1 - t2).abs() < 1.0e-9 { vec![t1] } else { vec![t1, t2] }
}

pub(crate) fn circle_circle_intersections(c1: Vec2, r1: f64, c2: Vec2, r2: f64) -> Vec<Vec2> {
    let diff = c2 - c1;
    let d = diff.length();
    if d < 1.0e-9 || d > r1 + r2 + 1.0e-9 || d < (r1 - r2).abs() - 1.0e-9 {
        return Vec::new();
    }
    let a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d);
    let h_sq = (r1 * r1 - a * a).max(0.0);
    let h = h_sq.sqrt();
    let p2 = c1 + diff * (a / d);
    let perp = Vec2::new(-diff.y * h / d, diff.x * h / d);
    if h < 1.0e-9 { vec![p2] } else { vec![p2 + perp, p2 - perp] }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad_and_ellipse_sketch() -> (Sketch, usize, usize) {
        let mut sketch = Sketch::new();
        let p1 = sketch.add_point(Vec2::new(-33.896323, -50.300741), None).unwrap();
        let p2 = sketch.add_point(Vec2::new(53.0, -46.0), None).unwrap();
        let p3 = sketch.add_point(Vec2::new(53.0, 46.0), None).unwrap();
        let p4 = sketch.add_point(Vec2::new(-33.896323, 41.699259), None).unwrap();
        let _c1 = sketch.add_line_pts(p1, p2, None).unwrap();
        let _c2 = sketch.add_line_pts(p2, p3, None).unwrap();
        let _c3 = sketch.add_line_pts(p3, p4, None).unwrap();
        let c4 = sketch.add_line_pts(p4, p1, None).unwrap();
        let c5 = sketch
            .add_ellipse(Vec2::new(-59.0, -37.0), Vec2::new(-54.0, -9.0), 53.088773, None)
            .unwrap();
        (sketch, c4, c5)
    }

    #[test]
    fn fillet_corner_rounds_right_angle() {
        let mut sketch = Sketch::new();
        let a = sketch.add_point(Vec2::new(20.0, 0.0), None).unwrap();
        let o = sketch.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let b = sketch.add_point(Vec2::new(0.0, 20.0), None).unwrap();
        let l1 = sketch.add_line_pts(a, o, None).unwrap();
        let l2 = sketch.add_line_pts(o, b, None).unwrap();

        let arc = fillet_corner(&mut sketch, l1, l2, 5.0).expect("fillet corner");
        assert!(matches!(sketch.curves[arc].kind, CurveKind::Arc { .. }));
        if let CurveKind::Arc { c, a: p0, .. } = sketch.curves[arc].kind {
            assert!((sketch.points[c].pos.x - 5.0).abs() < 1.0e-6);
            assert!((sketch.points[c].pos.y - 5.0).abs() < 1.0e-6);
            assert!((sketch.points[c].pos.dist(sketch.points[p0].pos) - 5.0).abs() < 1.0e-6);
        }
    }

    #[test]
    fn trim_line_removes_overhanging_tail() {
        let mut sketch = Sketch::new();
        let l1 =
            sketch.add_line(Vec2::new(0.0, 0.0), Vec2::new(20.0, 0.0), None, None, None).unwrap();
        let _l2 =
            sketch.add_line(Vec2::new(10.0, -5.0), Vec2::new(10.0, 5.0), None, None, None).unwrap();

        assert!(trim_curve(&mut sketch, l1, Vec2::new(15.0, 0.0)).unwrap());
        let remaining = sketch
            .curves
            .iter()
            .find(|c| matches!(c.kind, CurveKind::Line { a, b } if (sketch.points[a].pos.y).abs() < 1e-6 && (sketch.points[b].pos.y).abs() < 1e-6))
            .expect("trimmed line");
        if let CurveKind::Line { a, b } = remaining.kind {
            assert!((sketch.points[a].pos.dist(sketch.points[b].pos) - 10.0).abs() < 1.0e-5);
        }
    }

    /// Regression: trimming the inside of two overlapping circles must leave
    /// two arcs forming one closed profile, never deleting the second circle.
    #[test]
    fn trim_two_overlapping_circles_leaves_closed_two_arc_profile() {
        let mut sketch = Sketch::new();
        let c1 = sketch.add_circle(Vec2::new(0.0, 0.0), 10.0, None, None).unwrap();
        let _c2 = sketch.add_circle(Vec2::new(12.0, 0.0), 10.0, None, None).unwrap();

        assert!(trim_curve(&mut sketch, c1, Vec2::new(10.0, 0.0)).unwrap());
        assert_eq!(sketch.curves.len(), 2);

        let c2_idx = sketch
            .curves
            .iter()
            .position(|c| matches!(c.kind, CurveKind::Circle { .. }))
            .expect("second circle still present");

        assert!(trim_curve(&mut sketch, c2_idx, Vec2::new(2.0, 0.0)).unwrap());
        assert_eq!(sketch.curves.len(), 2, "both outer arcs must survive");
        assert!(
            sketch.curves.iter().all(|c| matches!(c.kind, CurveKind::Arc { .. })),
            "both remaining curves should be arcs"
        );
        let profiles = crate::find_profiles(&sketch);
        assert_eq!(profiles.len(), 1, "two trimmed arcs must form one closed profile");
    }

    /// Regression: exact user bug — quad `c1..c4` intersecting ellipse `c5`.
    #[test]
    fn trim_ellipse_and_quad_inside_segments_preserve_outer_shape() {
        let (mut sketch, c4, c5) = quad_and_ellipse_sketch();
        let ell_frame = match sketch.curves[c5].kind {
            CurveKind::Ellipse { c, m, r } => EllipseFrame::from_sketch(&sketch, c, m, r).unwrap(),
            _ => unreachable!(),
        };

        // Find a point on c5 that is strictly inside the quad (x > -33.896323, y in (-49, 41)).
        let inside_ell_pt = (0..360)
            .map(|deg| ell_frame.point_at((deg as f64).to_radians()))
            .find(|p| p.x > -30.0 && p.y > -45.0 && p.y < 38.0)
            .expect("ellipse has point inside quad");
        // Find a point on c4 strictly inside the ellipse.
        let inside_line_pt = Vec2::new(-33.896323, -30.0);
        assert!(ell_frame.to_unit(inside_line_pt).length() < 1.0);

        // Preview returns non-empty polylines for both before trimming.
        let ell_preview = trim_preview_points(&sketch, c5, inside_ell_pt).expect("ellipse preview");
        assert!(ell_preview.len() >= 10);
        let line_preview = trim_preview_points(&sketch, c4, inside_line_pt).expect("c4 preview");
        assert!(line_preview.len() >= 2);

        // 1. Trim ellipse c5 inside the quad -> exact rational NURBS Spline keeping outside arc.
        assert!(trim_curve(&mut sketch, c5, inside_ell_pt).unwrap());
        let spline_idx = sketch
            .curves
            .iter()
            .position(|c| matches!(c.kind, CurveKind::Spline { .. }))
            .expect("trimmed ellipse should become a rational NURBS spline");
        let (s_start, s_end) = match &sketch.curves[spline_idx].kind {
            CurveKind::Spline { pts, control, degree, periodic, nurbs: Some(nurbs) } => {
                assert!(*control && !*periodic && *degree == 2);
                nurbs.check(pts.len(), *degree).expect("valid rational NURBS");
                assert!(!nurbs.weights.is_empty(), "rational quadratic must carry weights");
                (sketch.points[pts[0]].pos, sketch.points[*pts.last().unwrap()].pos)
            }
            other => panic!("expected rational degree-2 spline, got {other:?}"),
        };
        // Trimmed ellipse endpoints must lie on the quad boundary lines (c1 or c4).
        let on_c4 = |p: Vec2| (p.x - (-33.896323)).abs() < 1.0e-3 && p.y >= -50.31 && p.y <= 41.71;
        let on_c1 = |p: Vec2| {
            let a = Vec2::new(-33.896323, -50.300741);
            let b = Vec2::new(53.0, -46.0);
            let d = b - a;
            let t = ((p - a).dot(d) / d.length_sq()).clamp(0.0, 1.0);
            p.dist(a + d * t) < 1.0e-3
        };
        assert!(on_c1(s_start) || on_c4(s_start), "start not on quad boundary: {s_start:?}");
        assert!(on_c1(s_end) || on_c4(s_end), "end not on quad boundary: {s_end:?}");

        // Kept spline samples must stay outside the quad interior.
        let kept_poly = crate::sample_curve(&sketch, spline_idx, 64);
        assert!(kept_poly.iter().any(|p| p.x < -60.0), "outer arc of ellipse must be preserved");
        // Verify exact ellipse equation on every kept sample.
        for p in &kept_poly {
            let ulen = ell_frame.to_unit(*p).length();
            assert!((ulen - 1.0).abs() < 1.0e-6, "kept NURBS point off ellipse: {ulen}");
        }

        // 2. Trim c4 inside the ellipse (on a fresh copy so c4's index is exact).
        let (mut sketch2, c4_2, _c5_2) = quad_and_ellipse_sketch();
        assert!(trim_curve(&mut sketch2, c4_2, inside_line_pt).unwrap());
        // c4 (length 92) should be trimmed to only the portion outside the ellipse (not removed entirely!).
        let outside_segments: Vec<_> = sketch2
            .curves
            .iter()
            .filter_map(|c| match c.kind {
                CurveKind::Line { a, b } => {
                    let pa = sketch2.points[a].pos;
                    let pb = sketch2.points[b].pos;
                    ((pa.x - (-33.896323)).abs() < 1.0e-3 && (pb.x - (-33.896323)).abs() < 1.0e-3)
                        .then_some((pa, pb))
                }
                _ => None,
            })
            .collect();
        assert_eq!(outside_segments.len(), 1, "expected 1 kept outer piece of c4");
        let (ka, kb) = outside_segments[0];
        let kept_len = ka.dist(kb);
        assert!(kept_len > 1.0 && kept_len < 91.0, "unexpected kept length {kept_len}");

        // 3. Re-trimming the trimmed NURBS ellipse arc against another line works too!
        let cutter = sketch
            .add_line(Vec2::new(-120.0, -37.0), Vec2::new(0.0, -37.0), None, None, None)
            .unwrap();
        let top_left_pt = kept_poly
            .iter()
            .copied()
            .find(|p| p.y > -20.0 && p.x < -50.0)
            .expect("kept arc has upper-left point");
        let spline_now =
            sketch.curves.iter().position(|c| matches!(c.kind, CurveKind::Spline { .. })).unwrap();
        assert_ne!(cutter, spline_now);
        assert!(trim_curve(&mut sketch, spline_now, top_left_pt).unwrap());
        let after_retrim: Vec<_> = sketch
            .curves
            .iter()
            .filter(|c| matches!(c.kind, CurveKind::Spline { nurbs: Some(_), .. }))
            .collect();
        assert!(!after_retrim.is_empty(), "re-trimmed spline must keep valid NURBS subcurve");
        // Verify re-trimmed spline points STILL lie exactly on the ellipse.
        for (ci, c) in sketch.curves.iter().enumerate() {
            if matches!(c.kind, CurveKind::Spline { .. }) {
                for p in crate::sample_curve(&sketch, ci, 32) {
                    let ulen = ell_frame.to_unit(p).length();
                    assert!((ulen - 1.0).abs() < 1.0e-5, "re-trimmed point off ellipse: {ulen}");
                }
            }
        }
    }

    #[test]
    fn trim_circle_against_ellipse_works_both_ways() {
        let mut sketch = Sketch::new();
        let circ = sketch.add_circle(Vec2::new(10.0, 0.0), 12.0, None, None).unwrap();
        let ell = sketch.add_ellipse(Vec2::ZERO, Vec2::new(15.0, 0.0), 8.0, None).unwrap();

        assert!(trim_curve(&mut sketch, circ, Vec2::new(-2.0, 0.0)).unwrap());
        assert_eq!(sketch.curves.len(), 2);
        let ell_now =
            sketch.curves.iter().position(|c| matches!(c.kind, CurveKind::Ellipse { .. })).unwrap();
        assert_ne!(ell, usize::MAX);
        assert!(trim_curve(&mut sketch, ell_now, Vec2::new(15.0, 0.0)).unwrap());
        assert_eq!(sketch.curves.len(), 2);
        let profiles = crate::find_profiles(&sketch);
        assert_eq!(profiles.len(), 1, "trimmed circle + trimmed ellipse form closed profile");
    }

    #[test]
    fn trim_ellipse_against_ellipse_works() {
        let mut sketch = Sketch::new();
        let e1 = sketch.add_ellipse(Vec2::ZERO, Vec2::new(20.0, 0.0), 10.0, None).unwrap();
        let _e2 =
            sketch.add_ellipse(Vec2::new(15.0, 0.0), Vec2::new(35.0, 0.0), 10.0, None).unwrap();
        assert!(trim_curve(&mut sketch, e1, Vec2::new(20.0, 0.0)).unwrap());
        let e2_now =
            sketch.curves.iter().position(|c| matches!(c.kind, CurveKind::Ellipse { .. })).unwrap();
        assert!(trim_curve(&mut sketch, e2_now, Vec2::new(-5.0, 0.0)).unwrap());
        assert_eq!(sketch.curves.len(), 2);
        assert_eq!(crate::find_profiles(&sketch).len(), 1);
    }

    #[test]
    fn apply_json_ops_builds_closed_cambered_airfoil_profile() {
        let mut sketch = Sketch::new();
        let ops = serde_json::json!([
            {"op": "arc_sagitta", "a": [16.0, 0.7], "b": [35.5, 0.35], "sagitta": 3.8},
            {"op": "line", "a": [35.5, 0.35], "b": [35.5, -0.35]},
            {"op": "arc_sagitta", "a": [16.0, -0.7], "b": [35.5, -0.35], "sagitta": 2.0},
            {"op": "line", "a": [16.0, -0.7], "b": [16.0, 0.7]},
        ]);
        apply_json_ops(&mut sketch, ops.as_array().unwrap()).expect("apply airfoil ops");
        let profiles = crate::find_profiles(&sketch);
        assert_eq!(profiles.len(), 1, "airfoil ops must produce one closed profile");
    }
}
