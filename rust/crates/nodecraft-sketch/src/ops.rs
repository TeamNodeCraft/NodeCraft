//! Sketch editing operations: corner fillet and curve trim.

use crate::model::{ConstraintKind, CurveKind, Result, Sketch, SketchError, Vec2};
use std::f64::consts::TAU;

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

/// Trim the sub-segment of `curve_idx` containing `click` between its two
/// nearest intersections with other curves in the sketch. If the curve has no
/// intersections, removes the curve outright.
pub fn trim_curve(sketch: &mut Sketch, curve_idx: usize, click: Vec2) -> Result<bool> {
    let Some(curve) = sketch.curves.get(curve_idx).cloned() else {
        return Ok(false);
    };
    match curve.kind {
        CurveKind::Line { a, b } => trim_line(sketch, curve_idx, a, b, click),
        CurveKind::Circle { c, r } => trim_circle(sketch, curve_idx, c, r, click),
        CurveKind::Arc { c, a, b } => trim_arc(sketch, curve_idx, c, a, b, click),
        _ => Ok(sketch.remove_curve(curve_idx)),
    }
}

fn trim_line(
    sketch: &mut Sketch,
    curve_idx: usize,
    a: usize,
    b: usize,
    click: Vec2,
) -> Result<bool> {
    let pa = sketch.points[a].pos;
    let pb = sketch.points[b].pos;
    let d = pb - pa;
    let len_sq = d.length_sq();
    if len_sq < 1.0e-12 {
        return Ok(sketch.remove_curve(curve_idx));
    }
    let t_click = ((click - pa).dot(d) / len_sq).clamp(0.0, 1.0);
    let mut splits = vec![0.0_f64, 1.0_f64];

    for (other_idx, other) in sketch.curves.iter().enumerate() {
        if other_idx == curve_idx {
            continue;
        }
        for t in line_curve_intersections(sketch, pa, pb, &other.kind) {
            if t > 1.0e-5 && t < 1.0 - 1.0e-5 {
                splits.push(t);
            }
        }
    }
    splits.sort_by(|x, y| x.total_cmp(y));
    splits.dedup_by(|x, y| (*x - *y).abs() < 1.0e-5);

    if splits.len() <= 2 {
        return Ok(sketch.remove_curve(curve_idx));
    }

    // Find the interval [t0, t1] containing t_click.
    let mut seg_i = 0;
    for i in 0..splits.len() - 1 {
        if t_click >= splits[i] && t_click <= splits[i + 1] {
            seg_i = i;
            break;
        }
    }
    let t0 = splits[seg_i];
    let t1 = splits[seg_i + 1];
    let style = (
        sketch.curves[curve_idx].construction,
        sketch.curves[curve_idx].centerline,
        sketch.curves[curve_idx].infinite,
    );
    sketch.remove_curve(curve_idx);

    if t0 > 1.0e-5 {
        let p_mid = sketch.add_or_snap_point(pa + d * t0, 1.0e-4)?;
        let idx = sketch.add_line_pts(a, p_mid, None)?;
        sketch.curves[idx].construction = style.0;
        sketch.curves[idx].centerline = style.1;
        sketch.curves[idx].infinite = style.2;
    }
    if t1 < 1.0 - 1.0e-5 {
        let p_mid = sketch.add_or_snap_point(pa + d * t1, 1.0e-4)?;
        let idx = sketch.add_line_pts(p_mid, b, None)?;
        sketch.curves[idx].construction = style.0;
        sketch.curves[idx].centerline = style.1;
        sketch.curves[idx].infinite = style.2;
    }
    Ok(true)
}

fn trim_circle(
    sketch: &mut Sketch,
    curve_idx: usize,
    c: usize,
    r: f64,
    click: Vec2,
) -> Result<bool> {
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
    angles.sort_by(|x, y| x.total_cmp(y));
    angles.dedup_by(|x, y| (*x - *y).abs() < 1.0e-5);
    if angles.len() < 2 {
        return Ok(sketch.remove_curve(curve_idx));
    }

    let click_angle = norm_angle((click.y - pc.y).atan2(click.x - pc.x));
    // Find which cyclic gap [angles[i], angles[(i+1)%n]] holds click_angle.
    let n = angles.len();
    let mut remove_i = n - 1;
    for i in 0..n - 1 {
        if click_angle >= angles[i] && click_angle <= angles[i + 1] {
            remove_i = i;
            break;
        }
    }
    let keep_start = angles[(remove_i + 1) % n];
    let keep_end = angles[remove_i];
    let p_start = Vec2::new(pc.x + r * keep_start.cos(), pc.y + r * keep_start.sin());
    let p_end = Vec2::new(pc.x + r * keep_end.cos(), pc.y + r * keep_end.sin());
    sketch.remove_curve(curve_idx);
    let pa = sketch.add_or_snap_point(p_start, 1.0e-4)?;
    let pb = sketch.add_or_snap_point(p_end, 1.0e-4)?;
    sketch.add_curve(CurveKind::Arc { c, a: pa, b: pb }, None)?;
    Ok(true)
}

fn trim_arc(
    sketch: &mut Sketch,
    curve_idx: usize,
    c: usize,
    a: usize,
    b: usize,
    click: Vec2,
) -> Result<bool> {
    let pc = sketch.points[c].pos;
    let pa = sketch.points[a].pos;
    let pb = sketch.points[b].pos;
    let r = pc.dist(pa);
    let start = norm_angle((pa.y - pc.y).atan2(pa.x - pc.x));
    let end = norm_angle((pb.y - pc.y).atan2(pb.x - pc.x));
    let sweep = ccw_sweep(start, end);
    let click_delta = norm_angle(norm_angle((click.y - pc.y).atan2(click.x - pc.x)) - start);

    let mut splits = vec![0.0_f64, sweep];
    for (other_idx, other) in sketch.curves.iter().enumerate() {
        if other_idx == curve_idx {
            continue;
        }
        for pt in circle_curve_intersections(sketch, pc, r, &other.kind) {
            let delta = norm_angle(norm_angle((pt.y - pc.y).atan2(pt.x - pc.x)) - start);
            if delta > 1.0e-5 && delta < sweep - 1.0e-5 {
                splits.push(delta);
            }
        }
    }
    splits.sort_by(|x, y| x.total_cmp(y));
    splits.dedup_by(|x, y| (*x - *y).abs() < 1.0e-5);
    if splits.len() <= 2 {
        return Ok(sketch.remove_curve(curve_idx));
    }

    let mut seg_i = 0;
    for i in 0..splits.len() - 1 {
        if click_delta >= splits[i] && click_delta <= splits[i + 1] {
            seg_i = i;
            break;
        }
    }
    let d0 = splits[seg_i];
    let d1 = splits[seg_i + 1];
    sketch.remove_curve(curve_idx);

    if d0 > 1.0e-5 {
        let ang = start + d0;
        let p = Vec2::new(pc.x + r * ang.cos(), pc.y + r * ang.sin());
        let pm = sketch.add_or_snap_point(p, 1.0e-4)?;
        sketch.add_curve(CurveKind::Arc { c, a, b: pm }, None)?;
    }
    if d1 < sweep - 1.0e-5 {
        let ang = start + d1;
        let p = Vec2::new(pc.x + r * ang.cos(), pc.y + r * ang.sin());
        let pm = sketch.add_or_snap_point(p, 1.0e-4)?;
        sketch.add_curve(CurveKind::Arc { c, a: pm, b }, None)?;
    }
    Ok(true)
}

fn norm_angle(a: f64) -> f64 {
    let mut x = a % TAU;
    if x < 0.0 {
        x += TAU;
    }
    x
}

fn ccw_sweep(from: f64, to: f64) -> f64 {
    let mut d = norm_angle(to - from);
    if d <= 1.0e-9 {
        d = TAU;
    }
    d
}

/// Whether `angle` lies on the CCW arc from `start` spanning `sweep` radians,
/// inclusive of both endpoints (handling wrap-around near `0` / `TAU`).
fn angle_on_arc(angle: f64, start: f64, sweep: f64) -> bool {
    let d = norm_angle(angle - start);
    d <= sweep + 1.0e-4 || (TAU - d) <= 1.0e-4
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

fn line_curve_intersections(sketch: &Sketch, a: Vec2, b: Vec2, kind: &CurveKind) -> Vec<f64> {
    let mut ts = Vec::new();
    match *kind {
        CurveKind::Line { a: c, b: d } => {
            let (pc, pd) = (sketch.points[c].pos, sketch.points[d].pos);
            if let Some((t, u)) = seg_seg_intersect(a, b, pc, pd)
                && (-1.0e-6..=1.0 + 1.0e-6).contains(&u)
            {
                ts.push(t);
            }
        }
        CurveKind::Circle { c, r } => {
            let pc = sketch.points[c].pos;
            for t in line_circle_intersections(a, b, pc, r) {
                ts.push(t);
            }
        }
        CurveKind::Arc { c, a: p0, b: p1 } => {
            let (pc, pa, pb) = (sketch.points[c].pos, sketch.points[p0].pos, sketch.points[p1].pos);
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
        _ => {}
    }
    ts
}

fn circle_curve_intersections(sketch: &Sketch, c: Vec2, r: f64, kind: &CurveKind) -> Vec<Vec2> {
    let mut pts = Vec::new();
    match *kind {
        CurveKind::Line { a, b } => {
            let (pa, pb) = (sketch.points[a].pos, sketch.points[b].pos);
            for t in line_circle_intersections(pa, pb, c, r) {
                if (-1.0e-6..=1.0 + 1.0e-6).contains(&t) {
                    pts.push(pa + (pb - pa) * t);
                }
            }
        }
        CurveKind::Circle { c: c2, r: r2 } => {
            pts.extend(circle_circle_intersections(c, r, sketch.points[c2].pos, r2));
        }
        CurveKind::Arc { c: c2, a: p0, b: p1 } => {
            let (pc2, pa, pb) =
                (sketch.points[c2].pos, sketch.points[p0].pos, sketch.points[p1].pos);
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
        _ => {}
    }
    pts
}

fn seg_seg_intersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> Option<(f64, f64)> {
    let r = b - a;
    let s = d - c;
    let denom = r.cross(s);
    if denom.abs() < 1.0e-12 {
        return None;
    }
    let qp = c - a;
    Some((qp.cross(s) / denom, qp.cross(r) / denom))
}

fn line_circle_intersections(a: Vec2, b: Vec2, c: Vec2, r: f64) -> Vec<f64> {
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

fn circle_circle_intersections(c1: Vec2, r1: f64, c2: Vec2, r2: f64) -> Vec<Vec2> {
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
        // Remaining piece of l1 should run from (0, 0) to (10, 0).
        let remaining = sketch
            .curves
            .iter()
            .find(|c| matches!(c.kind, CurveKind::Line { a, b } if (sketch.points[a].pos.y).abs() < 1e-6 && (sketch.points[b].pos.y).abs() < 1e-6))
            .expect("trimmed line");
        if let CurveKind::Line { a, b } = remaining.kind {
            assert!((sketch.points[a].pos.dist(sketch.points[b].pos) - 10.0).abs() < 1.0e-5);
        }
    }

    /// Regression: trimming the inside of two overlapping circles (the second
    /// circle intersects the first arc right at its endpoints) must leave two
    /// arcs forming one closed profile, never deleting the second circle.
    #[test]
    fn trim_two_overlapping_circles_leaves_closed_two_arc_profile() {
        let mut sketch = Sketch::new();
        let c1 = sketch.add_circle(Vec2::new(0.0, 0.0), 10.0, None, None).unwrap();
        let c2 = sketch.add_circle(Vec2::new(12.0, 0.0), 10.0, None, None).unwrap();

        // Trim the inside of circle 1 (at x = 10, y = 0 — inside circle 2).
        assert!(trim_curve(&mut sketch, c1, Vec2::new(10.0, 0.0)).unwrap());
        assert_eq!(sketch.curves.len(), 2);

        // Circle 2 shifted to index 0 after circle 1 was removed and replaced by arc at index 1.
        let c2_idx = sketch
            .curves
            .iter()
            .position(|c| matches!(c.kind, CurveKind::Circle { .. }))
            .expect("second circle still present");
        let _ = c2;

        // Trim the inside of circle 2 (at x = 2, y = 0 — inside circle 1).
        assert!(trim_curve(&mut sketch, c2_idx, Vec2::new(2.0, 0.0)).unwrap());
        assert_eq!(sketch.curves.len(), 2, "both outer arcs must survive");
        assert!(
            sketch.curves.iter().all(|c| matches!(c.kind, CurveKind::Arc { .. })),
            "both remaining curves should be arcs"
        );
        let profiles = crate::find_profiles(&sketch);
        assert_eq!(profiles.len(), 1, "two trimmed arcs must form one closed profile");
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
