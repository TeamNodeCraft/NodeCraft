use crate::model::{CurveKind, Sketch, Vec2};
use scx_num::vector2d::Point2;
use scx_profile::{Loop2, Region2, Seg2};
use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;

/// A detected closed 2D profile in `scx_profile::Region2` format.
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub region: Region2,
    pub area: f64,
    pub hole_curves: Vec<Vec<usize>>,
}

/// Sample one curve of `sketch` into a polyline for viewport rendering or
/// geometric fallback.
#[must_use]
pub fn sample_curve(sketch: &Sketch, curve_index: usize, segments: usize) -> Vec<Vec2> {
    let Some(curve) = sketch.curves.get(curve_index) else {
        return Vec::new();
    };
    let n = segments.max(8);
    match &curve.kind {
        CurveKind::Line { a, b } => match (sketch.points.get(*a), sketch.points.get(*b)) {
            (Some(pa), Some(pb)) => vec![pa.pos, pb.pos],
            _ => Vec::new(),
        },
        CurveKind::Circle { c, r } => {
            let Some(pc) = sketch.points.get(*c) else { return Vec::new() };
            (0..=n)
                .map(|i| {
                    let t = TAU * (i as f64) / (n as f64);
                    Vec2::new(pc.pos.x + r * t.cos(), pc.pos.y + r * t.sin())
                })
                .collect()
        }
        CurveKind::Arc { c, a, b } => {
            let (Some(pc), Some(pa), Some(pb)) =
                (sketch.points.get(*c), sketch.points.get(*a), sketch.points.get(*b))
            else {
                return Vec::new();
            };
            let r = pc.pos.dist(pa.pos);
            let start = (pa.pos.y - pc.pos.y).atan2(pa.pos.x - pc.pos.x);
            let end = (pb.pos.y - pc.pos.y).atan2(pb.pos.x - pc.pos.x);
            let mut sweep = end - start;
            while sweep <= 0.0 {
                sweep += TAU;
            }
            (0..=n)
                .map(|i| {
                    let t = start + sweep * (i as f64) / (n as f64);
                    Vec2::new(pc.pos.x + r * t.cos(), pc.pos.y + r * t.sin())
                })
                .collect()
        }
        CurveKind::Ellipse { c, m, r } => {
            let (Some(pc), Some(pm)) = (sketch.points.get(*c), sketch.points.get(*m)) else {
                return Vec::new();
            };
            let major = pm.pos - pc.pos;
            let a_len = major.length();
            if a_len < 1.0e-9 {
                return Vec::new();
            }
            let ux = Vec2::new(major.x / a_len, major.y / a_len);
            let uy = Vec2::new(-ux.y, ux.x);
            (0..=n)
                .map(|i| {
                    let t = TAU * (i as f64) / (n as f64);
                    pc.pos + ux * (a_len * t.cos()) + uy * (*r * t.sin())
                })
                .collect()
        }
        CurveKind::Spline { pts, periodic, .. } => {
            let coords: Vec<Vec2> =
                pts.iter().filter_map(|&idx| sketch.points.get(idx).map(|p| p.pos)).collect();
            sample_spline(&coords, *periodic, n)
        }
    }
}

fn sample_spline(pts: &[Vec2], periodic: bool, steps_per_span: usize) -> Vec<Vec2> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    if pts.len() == 2 {
        return if periodic { vec![pts[0], pts[1], pts[0]] } else { vec![pts[0], pts[1]] };
    }
    let spans = if periodic { pts.len() } else { pts.len() - 1 };
    let sub = (steps_per_span / spans).clamp(4, 24);
    let mut out = Vec::with_capacity(spans * sub + 1);
    for i in 0..spans {
        let p0 = if periodic {
            pts[(i + pts.len() - 1) % pts.len()]
        } else if i == 0 {
            pts[0]
        } else {
            pts[i - 1]
        };
        let p1 = pts[i];
        let p2 = pts[(i + 1) % pts.len()];
        let p3 = if periodic {
            pts[(i + 2) % pts.len()]
        } else if i + 2 >= pts.len() {
            pts[pts.len() - 1]
        } else {
            pts[i + 2]
        };
        for s in 0..sub {
            let t = (s as f64) / (sub as f64);
            out.push(catmull_rom(p0, p1, p2, p3, t));
        }
    }
    out.push(if periodic { pts[0] } else { *pts.last().unwrap() });
    out
}

fn catmull_rom(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, t: f64) -> Vec2 {
    let t2 = t * t;
    let t3 = t2 * t;
    let x = 0.5
        * ((2.0 * p1.x)
            + (-p0.x + p2.x) * t
            + (2.0 * p0.x - 5.0 * p1.x + 4.0 * p2.x - p3.x) * t2
            + (-p0.x + 3.0 * p1.x - 3.0 * p2.x + p3.x) * t3);
    let y = 0.5
        * ((2.0 * p1.y)
            + (-p0.y + p2.y) * t
            + (2.0 * p0.y - 5.0 * p1.y + 4.0 * p2.y - p3.y) * t2
            + (-p0.y + 3.0 * p1.y - 3.0 * p2.y + p3.y) * t3);
    Vec2::new(x, y)
}

/// Sample a `scx_profile::Loop2` into a closed polyline for display/lofting.
#[must_use]
pub fn loop_polyline(loop2: &Loop2, chord_tol: f64) -> Vec<Vec2> {
    let mut out = Vec::new();
    let tol = chord_tol.max(1.0e-5);
    for &seg in &loop2.segs {
        match seg {
            Seg2::Line { a, b } => {
                if out.is_empty() {
                    out.push(Vec2::from(a));
                }
                out.push(Vec2::from(b));
            }
            Seg2::Arc { centre, radius, start, sweep } => {
                let steps = (((sweep.abs() * radius / tol).sqrt().ceil() as usize).clamp(8, 256))
                    .max((sweep.abs() / (TAU / 32.0)).ceil() as usize);
                for i in 0..=steps {
                    if i == 0 && !out.is_empty() {
                        continue;
                    }
                    let theta = start + sweep * (i as f64) / (steps as f64);
                    out.push(Vec2::new(
                        centre.x + radius * theta.cos(),
                        centre.y + radius * theta.sin(),
                    ));
                }
            }
            Seg2::Cubic { p0, p1, p2, p3 } => {
                let steps = 24usize;
                for i in 0..=steps {
                    if i == 0 && !out.is_empty() {
                        continue;
                    }
                    let t = (i as f64) / (steps as f64);
                    let u = 1.0 - t;
                    let x = u * u * u * p0.x
                        + 3.0 * u * u * t * p1.x
                        + 3.0 * u * t * t * p2.x
                        + t * t * t * p3.x;
                    let y = u * u * u * p0.y
                        + 3.0 * u * u * t * p1.y
                        + 3.0 * u * t * t * p2.y
                        + t * t * t * p3.y;
                    out.push(Vec2::new(x, y));
                }
            }
            Seg2::Conic { a, apex, b, w } => {
                let steps = 24usize;
                for i in 0..=steps {
                    if i == 0 && !out.is_empty() {
                        continue;
                    }
                    let t = (i as f64) / (steps as f64);
                    let u = 1.0 - t;
                    let denom = u * u + 2.0 * u * t * w + t * t;
                    let x = (u * u * a.x + 2.0 * u * t * w * apex.x + t * t * b.x) / denom;
                    let y = (u * u * a.y + 2.0 * u * t * w * apex.y + t * t * b.y) / denom;
                    out.push(Vec2::new(x, y));
                }
            }
            Seg2::Bezier(bez) => {
                let ctrls = bez.controls();
                let steps = 24usize;
                for i in 0..=steps {
                    if i == 0 && !out.is_empty() {
                        continue;
                    }
                    let t = (i as f64) / (steps as f64);
                    let p = eval_de_casteljau(ctrls, t);
                    out.push(Vec2::from(p));
                }
            }
        }
    }
    out
}

fn eval_de_casteljau(pts: &[Point2], t: f64) -> Point2 {
    let mut work: Vec<Point2> = pts.to_vec();
    while work.len() > 1 {
        for i in 0..work.len() - 1 {
            work[i] = Point2::new(
                work[i].x + (work[i + 1].x - work[i].x) * t,
                work[i].y + (work[i + 1].y - work[i].y) * t,
            );
        }
        work.pop();
    }
    work[0]
}

fn seg_start(seg: Seg2) -> Vec2 {
    match seg {
        Seg2::Line { a, .. } => Vec2::from(a),
        Seg2::Arc { centre, radius, start, .. } => {
            Vec2::new(centre.x + radius * start.cos(), centre.y + radius * start.sin())
        }
        Seg2::Cubic { p0, .. } => Vec2::from(p0),
        Seg2::Conic { a, .. } => Vec2::from(a),
        Seg2::Bezier(b) => Vec2::from(b.start()),
    }
}

fn seg_end(seg: Seg2) -> Vec2 {
    match seg {
        Seg2::Line { b, .. } => Vec2::from(b),
        Seg2::Arc { centre, radius, start, sweep } => {
            let e = start + sweep;
            Vec2::new(centre.x + radius * e.cos(), centre.y + radius * e.sin())
        }
        Seg2::Cubic { p3, .. } => Vec2::from(p3),
        Seg2::Conic { b, .. } => Vec2::from(b),
        Seg2::Bezier(b) => Vec2::from(b.end()),
    }
}

fn seg_reversed(seg: Seg2) -> Seg2 {
    match seg {
        Seg2::Line { a, b } => Seg2::Line { a: b, b: a },
        Seg2::Arc { centre, radius, start, sweep } => {
            Seg2::Arc { centre, radius, start: start + sweep, sweep: -sweep }
        }
        Seg2::Cubic { p0, p1, p2, p3 } => Seg2::Cubic { p0: p3, p1: p2, p2: p1, p3: p0 },
        Seg2::Conic { a, apex, b, w } => Seg2::Conic { a: b, apex, b: a, w },
        Seg2::Bezier(b) => Seg2::Bezier(b.reversed()),
    }
}

fn loop_signed_area(loop2: &Loop2) -> f64 {
    let poly = loop_polyline(loop2, 0.05);
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += a.x * b.y - b.x * a.y;
    }
    0.5 * sum
}

fn loop_reversed(loop2: &Loop2) -> Loop2 {
    Loop2 { segs: loop2.segs.iter().rev().copied().map(seg_reversed).collect() }
}

fn point_in_loop(p: Vec2, loop2: &Loop2) -> bool {
    let poly = loop_polyline(loop2, 0.05);
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let pi = poly[i];
        let pj = poly[j];
        if ((pi.y > p.y) != (pj.y > p.y))
            && (p.x < (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y) + pi.x)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Detect all closed 2D profiles (outer CCW loops + nested CW holes) in
/// `sketch`, returning `scx_profile::Region2` directly.
#[must_use]
pub fn find_profiles(sketch: &Sketch) -> Vec<Profile> {
    let mut standalone_loops: Vec<(Loop2, Vec<usize>)> = Vec::new();
    let mut open_segs: Vec<(Seg2, usize)> = Vec::new();

    for (curve_idx, curve) in sketch.curves.iter().enumerate() {
        if curve.construction || curve.centerline || curve.infinite {
            continue;
        }
        match &curve.kind {
            CurveKind::Circle { c, r } => {
                if let Some(pc) = sketch.points.get(*c)
                    && *r > 1.0e-9
                {
                    let seg =
                        Seg2::Arc { centre: pc.pos.into(), radius: *r, start: 0.0, sweep: TAU };
                    standalone_loops.push((Loop2 { segs: vec![seg] }, vec![curve_idx]));
                }
            }
            CurveKind::Ellipse { c, m, r } => {
                if let (Some(pc), Some(pm)) = (sketch.points.get(*c), sketch.points.get(*m)) {
                    let major = pm.pos - pc.pos;
                    let a_len = major.length();
                    if a_len > 1.0e-9 && *r > 1.0e-9 {
                        // Exact 4-quadrant rational quadratic (conic) representation of ellipse
                        // with weight w = cos(pi/4) = sqrt(2)/2.
                        let ux = Vec2::new(major.x / a_len, major.y / a_len);
                        let uy = Vec2::new(-ux.y, ux.x);
                        let p0 = pc.pos + ux * a_len;
                        let p1 = pc.pos + uy * *r;
                        let p2 = pc.pos - ux * a_len;
                        let p3 = pc.pos - uy * *r;
                        let w = std::f64::consts::FRAC_1_SQRT_2;
                        let segs = vec![
                            Seg2::Conic {
                                a: p0.into(),
                                apex: (pc.pos + ux * a_len + uy * *r).into(),
                                b: p1.into(),
                                w,
                            },
                            Seg2::Conic {
                                a: p1.into(),
                                apex: (pc.pos - ux * a_len + uy * *r).into(),
                                b: p2.into(),
                                w,
                            },
                            Seg2::Conic {
                                a: p2.into(),
                                apex: (pc.pos - ux * a_len - uy * *r).into(),
                                b: p3.into(),
                                w,
                            },
                            Seg2::Conic {
                                a: p3.into(),
                                apex: (pc.pos + ux * a_len - uy * *r).into(),
                                b: p0.into(),
                                w,
                            },
                        ];
                        standalone_loops.push((Loop2 { segs }, vec![curve_idx]));
                    }
                }
            }
            CurveKind::Line { a, b } => {
                if let (Some(pa), Some(pb)) = (sketch.points.get(*a), sketch.points.get(*b))
                    && pa.pos.dist(pb.pos) > 1.0e-9
                {
                    open_segs.push((Seg2::Line { a: pa.pos.into(), b: pb.pos.into() }, curve_idx));
                }
            }
            CurveKind::Arc { c, a, b } => {
                if let (Some(pc), Some(pa), Some(pb)) =
                    (sketch.points.get(*c), sketch.points.get(*a), sketch.points.get(*b))
                {
                    let radius = pc.pos.dist(pa.pos);
                    if radius > 1.0e-9 {
                        let start = (pa.pos.y - pc.pos.y).atan2(pa.pos.x - pc.pos.x);
                        let end = (pb.pos.y - pc.pos.y).atan2(pb.pos.x - pc.pos.x);
                        let mut sweep = end - start;
                        while sweep <= 0.0 {
                            sweep += TAU;
                        }
                        open_segs.push((
                            Seg2::Arc { centre: pc.pos.into(), radius, start, sweep },
                            curve_idx,
                        ));
                    }
                }
            }
            CurveKind::Spline { pts, periodic, .. } => {
                let coords: Vec<Vec2> =
                    pts.iter().filter_map(|&idx| sketch.points.get(idx).map(|p| p.pos)).collect();
                let sampled = sample_spline(&coords, *periodic, 48);
                if sampled.len() >= 2 {
                    let segs: Vec<Seg2> = sampled
                        .windows(2)
                        .filter(|w| w[0].dist(w[1]) > 1.0e-9)
                        .map(|w| Seg2::Line { a: w[0].into(), b: w[1].into() })
                        .collect();
                    if *periodic && segs.len() >= 3 {
                        standalone_loops.push((Loop2 { segs }, vec![curve_idx]));
                    } else {
                        for seg in segs {
                            open_segs.push((seg, curve_idx));
                        }
                    }
                }
            }
        }
    }

    // Chain open segments into closed loops by endpoint proximity.
    let chained = chain_closed_loops(&open_segs, 1.0e-4);
    let mut all_loops: Vec<(Loop2, Vec<usize>, f64)> = Vec::new();
    for (mut l, curves) in standalone_loops.into_iter().chain(chained) {
        let area = loop_signed_area(&l);
        if area.abs() < 1.0e-6 {
            continue;
        }
        if area < 0.0 {
            l = loop_reversed(&l);
        }
        all_loops.push((l, curves, area.abs()));
    }

    // Sort largest to smallest so outer loops come before nested holes.
    all_loops.sort_by(|a, b| b.2.total_cmp(&a.2));

    let mut used_as_hole = vec![false; all_loops.len()];
    let mut profiles = Vec::new();

    for i in 0..all_loops.len() {
        if used_as_hole[i] {
            continue;
        }
        let outer = &all_loops[i].0;
        let mut area = all_loops[i].2;
        let mut holes = Vec::new();
        let mut hole_curves = Vec::new();

        for j in (i + 1)..all_loops.len() {
            if used_as_hole[j] {
                continue;
            }
            let sample_pt = all_loops[j].0.segs.first().copied().map(seg_start);
            if let Some(pt) = sample_pt
                && point_in_loop(pt, outer)
            {
                used_as_hole[j] = true;
                holes.push(loop_reversed(&all_loops[j].0));
                hole_curves.push(all_loops[j].1.clone());
                area = (area - all_loops[j].2).max(0.0);
            }
        }

        profiles.push(Profile { region: Region2::new(outer.clone(), holes), area, hole_curves });
    }

    profiles
}

fn chain_closed_loops(segs: &[(Seg2, usize)], tol: f64) -> Vec<(Loop2, Vec<usize>)> {
    if segs.is_empty() {
        return Vec::new();
    }
    // Snap endpoints into vertex ids.
    let mut verts: Vec<Vec2> = Vec::new();
    let mut intern = |p: Vec2| -> usize {
        if let Some(idx) = verts.iter().position(|v| v.dist(p) <= tol) {
            return idx;
        }
        let idx = verts.len();
        verts.push(p);
        idx
    };

    struct Edge {
        u: usize,
        v: usize,
        seg: Seg2,
        curve_idx: usize,
    }
    let mut edges = Vec::with_capacity(segs.len());
    let mut adj: HashMap<usize, Vec<(usize, bool)>> = HashMap::new();
    for (ei, &(seg, curve_idx)) in segs.iter().enumerate() {
        let u = intern(seg_start(seg));
        let v = intern(seg_end(seg));
        if u == v {
            continue;
        }
        edges.push(Edge { u, v, seg, curve_idx });
        adj.entry(u).or_default().push((ei, true));
        adj.entry(v).or_default().push((ei, false));
    }

    let mut used = vec![false; edges.len()];
    let mut loops = Vec::new();

    for start_edge in 0..edges.len() {
        if used[start_edge] {
            continue;
        }
        let start_v = edges[start_edge].u;
        let mut curr_v = edges[start_edge].v;
        let mut chain_segs = vec![edges[start_edge].seg];
        let mut chain_curves = HashSet::new();
        chain_curves.insert(edges[start_edge].curve_idx);
        let mut visited_edges = vec![start_edge];

        let mut closed = false;
        while curr_v != start_v {
            let next = adj.get(&curr_v).and_then(|list| {
                list.iter().find(|&&(ei, _)| !used[ei] && !visited_edges.contains(&ei)).copied()
            });
            let Some((ei, forward)) = next else {
                break;
            };
            visited_edges.push(ei);
            chain_curves.insert(edges[ei].curve_idx);
            if forward {
                chain_segs.push(edges[ei].seg);
                curr_v = edges[ei].v;
            } else {
                chain_segs.push(seg_reversed(edges[ei].seg));
                curr_v = edges[ei].u;
            }
            if curr_v == start_v {
                closed = true;
                break;
            }
        }
        if closed {
            for ei in visited_edges {
                used[ei] = true;
            }
            let mut curves: Vec<usize> = chain_curves.into_iter().collect();
            curves.sort_unstable();
            loops.push((Loop2 { segs: chain_segs }, curves));
        }
    }
    loops
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_with_circle_hole_builds_scx_region() {
        let mut sketch = Sketch::new();
        let a = sketch.add_point(Vec2::new(-10.0, -10.0), None).unwrap();
        let b = sketch.add_point(Vec2::new(10.0, -10.0), None).unwrap();
        let c = sketch.add_point(Vec2::new(10.0, 10.0), None).unwrap();
        let d = sketch.add_point(Vec2::new(-10.0, 10.0), None).unwrap();
        sketch.add_line_pts(a, b, None).unwrap();
        sketch.add_line_pts(b, c, None).unwrap();
        sketch.add_line_pts(c, d, None).unwrap();
        sketch.add_line_pts(d, a, None).unwrap();
        sketch.add_circle(Vec2::ZERO, 3.0, None, None).unwrap();

        let profiles = find_profiles(&sketch);
        assert_eq!(profiles.len(), 1);
        assert_eq!(profiles[0].region.holes.len(), 1);
        let expected_area = 400.0 - std::f64::consts::PI * 9.0;
        assert!((profiles[0].area - expected_area).abs() < 1.0, "area {}", profiles[0].area);
    }

    #[test]
    fn ellipse_produces_closed_profile() {
        let mut sketch = Sketch::new();
        sketch.add_ellipse(Vec2::ZERO, Vec2::new(10.0, 0.0), 5.0, None).unwrap();
        let profiles = find_profiles(&sketch);
        assert_eq!(profiles.len(), 1);
        let expected = std::f64::consts::PI * 50.0;
        assert!((profiles[0].area - expected).abs() < 2.0, "area {}", profiles[0].area);
    }
}
