//! Rational B-spline (NURBS) metadata and exact evaluation / subdivision /
//! Bézier extraction for [`CurveKind::Spline`](crate::CurveKind::Spline).
//!
//! A control spline with `nurbs: None` keeps its existing Catmull-Rom /
//! uniform meaning. A spline with `nurbs: Some(..)` stores clamped knots
//! (`n + degree + 1`) and optional positive weights (`n`, or empty for all 1),
//! matching SolidCraft's spline representation.

use crate::model::{MAX_SPLINE_POINTS, Result, SketchError, Vec2};
use scx_num::vector2d::Point2;
use scx_profile::Seg2;
use serde::{Deserialize, Serialize};

/// Polyline samples per knot span for display and picking.
const DEFAULT_SPAN_SAMPLES: usize = 24;

/// Clamped knot vector and optional positive weights of a control spline of
/// `degree` over `n` control points.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Nurbs {
    pub knots: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weights: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
struct HPoint {
    x: f64,
    y: f64,
    w: f64,
}

impl HPoint {
    fn from_point(p: Vec2, w: f64) -> Self {
        Self { x: p.x * w, y: p.y * w, w }
    }

    fn lerp(self, other: Self, t: f64) -> Self {
        let s = 1.0 - t;
        Self {
            x: self.x * s + other.x * t,
            y: self.y * s + other.y * t,
            w: self.w * s + other.w * t,
        }
    }

    fn project(self) -> Option<Vec2> {
        (self.w.is_finite() && self.w.abs() > 1.0e-15)
            .then_some(Vec2::new(self.x / self.w, self.y / self.w))
    }
}

fn bad<T>(why: &str) -> Result<T> {
    Err(SketchError::Invalid(format!("spline knots: {why}")))
}

fn knot_tol(knots: &[f64]) -> f64 {
    let span = match (knots.first(), knots.last()) {
        (Some(&lo), Some(&hi)) => (hi - lo).abs(),
        _ => 1.0,
    };
    span.max(1.0) * 1.0e-12
}

fn insert_knot_once(
    d: usize,
    knots: &[f64],
    h: &[HPoint],
    u: f64,
) -> Option<(Vec<f64>, Vec<HPoint>)> {
    let n = h.len();
    if knots.len() != n + d + 1 || n < d + 1 {
        return None;
    }
    let lo = knots[d];
    let hi = knots[n];
    if u < lo || u > hi {
        return None;
    }
    // Find span k with knots[k] <= u < knots[k + 1] (or last non-empty span at hi).
    let mut k = d;
    while k + 1 < n && knots[k + 1] <= u {
        k += 1;
    }
    let mut new_knots = Vec::with_capacity(knots.len() + 1);
    new_knots.extend_from_slice(&knots[..=k]);
    new_knots.push(u);
    new_knots.extend_from_slice(&knots[k + 1..]);

    let mut new_h = Vec::with_capacity(n + 1);
    for i in 0..=n {
        if i <= k.saturating_sub(d) {
            new_h.push(h[i]);
        } else if i <= k {
            let denom = knots[i + d] - knots[i];
            let alpha = if denom.abs() > 1.0e-15 { (u - knots[i]) / denom } else { 0.0 };
            new_h.push(h[i - 1].lerp(h[i], alpha));
        } else {
            new_h.push(h[i - 1]);
        }
    }
    Some((new_knots, new_h))
}

fn to_homogeneous(pts: &[Vec2], weights: &[f64]) -> (Vec<HPoint>, f64) {
    if weights.is_empty() {
        (pts.iter().map(|&p| HPoint::from_point(p, 1.0)).collect(), 1.0)
    } else {
        let scale = weights.iter().copied().fold(0.0_f64, f64::max).max(1.0e-15);
        let h = pts
            .iter()
            .zip(weights.iter())
            .map(|(&p, &w)| HPoint::from_point(p, w / scale))
            .collect();
        (h, scale)
    }
}

fn from_homogeneous(
    h: &[HPoint],
    has_weights: bool,
    weight_scale: f64,
) -> Option<(Vec<Vec2>, Vec<f64>)> {
    let mut pts = Vec::with_capacity(h.len());
    let mut weights = if has_weights { Vec::with_capacity(h.len()) } else { Vec::new() };
    for &q in h {
        pts.push(q.project()?);
        if has_weights {
            let w = q.w * weight_scale;
            if !(w.is_finite() && w > 0.0) {
                return None;
            }
            weights.push(w);
        }
    }
    Some((pts, weights))
}

fn bezier_spans(knots: &[f64], h: &[HPoint], d: usize) -> Option<Vec<Vec<HPoint>>> {
    let n = h.len();
    let (lo, hi) = (*knots.get(d)?, *knots.get(n)?);
    let tol = knot_tol(knots);
    let mut interior = Vec::new();
    for &x in knots.iter().filter(|x| **x > lo + tol && **x < hi - tol) {
        if interior.last().is_none_or(|&prev: &f64| (x - prev).abs() > tol) {
            interior.push(x);
        }
    }
    let mut k = knots.to_vec();
    let mut c = h.to_vec();
    for u in interior {
        while k.iter().filter(|&&x| (x - u).abs() <= tol).count() < d {
            (k, c) = insert_knot_once(d, &k, &c, u)?;
        }
    }
    let mut spans = Vec::new();
    for i in d..c.len() {
        if k.get(i)? + tol < *k.get(i + 1)? {
            spans.push(c.get(i - d..=i)?.to_vec());
        }
    }
    Some(spans)
}

impl Nurbs {
    /// Validate knots and weights for a clamped spline of `degree` over `n` points.
    pub fn check(&self, n: usize, degree: u8) -> Result<()> {
        let d = usize::from(degree);
        if d == 0 || d > scx_profile::MAX_BEZIER_DEGREE {
            return bad("degree out of range");
        }
        if n < d + 1 || n > MAX_SPLINE_POINTS {
            return bad("control point count out of range for degree");
        }
        if self.knots.len() != n + d + 1 {
            return bad("expected n + degree + 1 knots");
        }
        if !self.knots.iter().all(|k| k.is_finite()) {
            return bad("knots must be finite");
        }
        if self.knots.windows(2).any(|w| w[0] > w[1]) {
            return bad("knots must be non-decreasing");
        }
        let lo = self.knots[d];
        let hi = self.knots[n];
        if !(hi > lo) {
            return bad("knot domain must have positive length");
        }
        let tol = knot_tol(&self.knots);
        if self.knots[..=d].iter().any(|&k| (k - lo).abs() > tol) {
            return bad("start knot must be clamped (multiplicity degree + 1)");
        }
        if self.knots[n..].iter().any(|&k| (k - hi).abs() > tol) {
            return bad("end knot must be clamped (multiplicity degree + 1)");
        }
        let mut i = d + 1;
        while i < n {
            let v = self.knots[i];
            let mut j = i + 1;
            while j < n && (self.knots[j] - v).abs() <= tol {
                j += 1;
            }
            if j - i > d {
                return bad("interior knot multiplicity exceeds degree");
            }
            i = j;
        }
        if !self.weights.is_empty()
            && (self.weights.len() != n
                || self.weights.iter().any(|w| !(w.is_finite() && *w > 0.0)))
        {
            return bad("weights must be empty or match point count with positive finite values");
        }
        Ok(())
    }

    /// The knot domain `[lo, hi]` for `n` control points of `degree`.
    #[must_use]
    pub fn domain(&self, n: usize, degree: u8) -> Option<(f64, f64)> {
        let d = usize::from(degree);
        let lo = *self.knots.get(d)?;
        let hi = *self.knots.get(n)?;
        (hi > lo).then_some((lo, hi))
    }

    /// Evaluate the spline at knot parameter `u` (clamped to the domain).
    #[must_use]
    pub fn eval(&self, pts: &[Vec2], degree: u8, u: f64) -> Option<Vec2> {
        self.check(pts.len(), degree).ok()?;
        let d = usize::from(degree);
        let (lo, hi) = self.domain(pts.len(), degree)?;
        let (h, _) = to_homogeneous(pts, &self.weights);
        self.eval_h(&h, d, u.clamp(lo, hi))
    }

    /// Evaluate the spline at normalized parameter `t` in `[0, 1]`.
    #[must_use]
    pub fn eval_unit(&self, pts: &[Vec2], degree: u8, t: f64) -> Option<Vec2> {
        self.check(pts.len(), degree).ok()?;
        let d = usize::from(degree);
        let (lo, hi) = self.domain(pts.len(), degree)?;
        let (h, _) = to_homogeneous(pts, &self.weights);
        self.eval_h(&h, d, lo + (hi - lo) * t.clamp(0.0, 1.0))
    }

    fn eval_h(&self, h: &[HPoint], d: usize, u: f64) -> Option<Vec2> {
        let k = &self.knots;
        let n = h.len();
        let mut s = d;
        while s + 1 < n && k[s + 1] <= u {
            s += 1;
        }
        let mut c: Vec<HPoint> = h.get(s - d..=s)?.to_vec();
        for r in 1..=d {
            for j in (r..=d).rev() {
                let i = s + j - d;
                let a = k[i];
                let b = k[i + d + 1 - r];
                let alpha = if b > a { (u - a) / (b - a) } else { 0.0 };
                c[j] = c[j - 1].lerp(c[j], alpha);
            }
        }
        c[d].project()
    }

    /// Split the spline cleanly at interior knot parameter `u` into two exact
    /// clamped sub-splines `(left, right)`.
    #[must_use]
    pub fn split_at(
        &self,
        pts: &[Vec2],
        degree: u8,
        u: f64,
    ) -> Option<((Vec<Vec2>, Self), (Vec<Vec2>, Self))> {
        self.check(pts.len(), degree).ok()?;
        let d = usize::from(degree);
        let (lo, hi) = self.domain(pts.len(), degree)?;
        let tol = knot_tol(&self.knots);
        if u <= lo + tol || u >= hi - tol {
            return None;
        }
        // Snap u to an existing interior knot if very close so knots stay sorted.
        let u_snap = self.knots.iter().copied().find(|&kv| (kv - u).abs() <= tol).unwrap_or(u);
        let has_weights = !self.weights.is_empty();
        let (mut h, scale) = to_homogeneous(pts, &self.weights);
        let mut k = self.knots.clone();
        while k.iter().filter(|&&x| (x - u_snap).abs() <= tol).count() < d {
            (k, h) = insert_knot_once(d, &k, &h, u_snap)?;
        }
        let last = k.iter().rposition(|&x| (x - u_snap).abs() <= tol)?;
        if last < d || last + 1 >= k.len() {
            return None;
        }
        let split_pt = last - d;
        let left_h = &h[..=split_pt];
        let mut left_k = k[..=last].to_vec();
        left_k.push(u_snap);

        let right_h = &h[split_pt..];
        let mut right_k = Vec::with_capacity(1 + k.len() - (split_pt + 1));
        right_k.push(u_snap);
        right_k.extend_from_slice(&k[split_pt + 1..]);

        let (left_pts, left_w) = from_homogeneous(left_h, has_weights, scale)?;
        let (right_pts, right_w) = from_homogeneous(right_h, has_weights, scale)?;
        let left_nurbs = Self { knots: left_k, weights: left_w };
        let right_nurbs = Self { knots: right_k, weights: right_w };
        left_nurbs.check(left_pts.len(), degree).ok()?;
        right_nurbs.check(right_pts.len(), degree).ok()?;
        Some(((left_pts, left_nurbs), (right_pts, right_nurbs)))
    }

    /// Extract the exact clamped sub-spline over normalized parameter interval
    /// `[t0, t1]` in `[0, 1]`.
    #[must_use]
    pub fn extract_subcurve_unit(
        &self,
        pts: &[Vec2],
        degree: u8,
        t0: f64,
        t1: f64,
    ) -> Option<(Vec<Vec2>, Self)> {
        self.check(pts.len(), degree).ok()?;
        let (lo, hi) = self.domain(pts.len(), degree)?;
        let u0 = lo + (hi - lo) * t0.clamp(0.0, 1.0);
        let u1 = lo + (hi - lo) * t1.clamp(0.0, 1.0);
        let tol = knot_tol(&self.knots);
        if u1 <= u0 + tol {
            return None;
        }
        let mut cur_pts = pts.to_vec();
        let mut cur_nurbs = self.clone();
        if u1 < hi - tol {
            let ((left_pts, left_nurbs), _) = cur_nurbs.split_at(&cur_pts, degree, u1)?;
            cur_pts = left_pts;
            cur_nurbs = left_nurbs;
        }
        if u0 > lo + tol {
            let (_, (right_pts, right_nurbs)) = cur_nurbs.split_at(&cur_pts, degree, u0)?;
            cur_pts = right_pts;
            cur_nurbs = right_nurbs;
        }
        Some((cur_pts, cur_nurbs))
    }

    /// Sample the spline into a polyline across its knot spans.
    #[must_use]
    pub fn polyline(&self, pts: &[Vec2], degree: u8, min_segments: usize) -> Vec<Vec2> {
        let d = usize::from(degree);
        let Ok(()) = self.check(pts.len(), degree) else { return Vec::new() };
        let Some((lo, hi)) = self.domain(pts.len(), degree) else { return Vec::new() };
        let tol = knot_tol(&self.knots);
        let mut breaks = Vec::new();
        for &x in self.knots.iter().filter(|x| **x >= lo - tol && **x <= hi + tol) {
            if breaks.last().is_none_or(|&prev: &f64| (x - prev).abs() > tol) {
                breaks.push(x.clamp(lo, hi));
            }
        }
        if breaks.len() < 2 {
            return Vec::new();
        }
        let span_count = breaks.len() - 1;
        let per_span = (min_segments.div_ceil(span_count)).max(DEFAULT_SPAN_SAMPLES);
        let (h, _) = to_homogeneous(pts, &self.weights);
        let mut out = Vec::with_capacity(span_count * per_span + 1);
        for w in breaks.windows(2) {
            for i in 0..per_span {
                let u = w[0] + (w[1] - w[0]) * (i as f64) / (per_span as f64);
                if let Some(p) = self.eval_h(&h, d, u) {
                    out.push(p);
                }
            }
        }
        if let Some(p) = self.eval_h(&h, d, hi) {
            out.push(p);
        }
        out
    }

    /// Convert the spline into exact [`Seg2`] pieces (one per knot span).
    /// Rational quadratic spans emit exact [`Seg2::Conic`]; non-rational spans
    /// emit exact `Line`, `Cubic`, or `Bezier`.
    #[must_use]
    pub fn to_segs(&self, pts: &[Vec2], degree: u8) -> Option<Vec<Seg2>> {
        self.check(pts.len(), degree).ok()?;
        let d = usize::from(degree);
        let (h, _) = to_homogeneous(pts, &self.weights);
        let spans = bezier_spans(&self.knots, &h, d)?;
        let rational = self.weights.windows(2).any(|w| (w[0] - w[1]).abs() > 1.0e-12);
        spans
            .iter()
            .map(|span| {
                let ctrl: Vec<Vec2> = span.iter().map(|q| q.project()).collect::<Option<_>>()?;
                match (rational, ctrl.as_slice()) {
                    (false, [a, b]) => Some(Seg2::Line { a: (*a).into(), b: (*b).into() }),
                    (false, [p0, p1, p2, p3]) => Some(Seg2::Cubic {
                        p0: (*p0).into(),
                        p1: (*p1).into(),
                        p2: (*p2).into(),
                        p3: (*p3).into(),
                    }),
                    (false, _) => {
                        let p2s: Vec<Point2> = ctrl.iter().copied().map(Point2::from).collect();
                        scx_profile::Bezier::new(&p2s).ok().map(Seg2::Bezier)
                    }
                    (true, [a, apex, b]) => {
                        let w = span[1].w / (span[0].w * span[2].w).sqrt();
                        (w.is_finite() && w > 0.0).then_some(Seg2::Conic {
                            a: (*a).into(),
                            apex: (*apex).into(),
                            b: (*b).into(),
                            w,
                        })
                    }
                    _ => None,
                }
            })
            .collect()
    }
}

/// Convert a Catmull-Rom fit-point spline (open or periodic) into its exact
/// clamped degree-3 B-spline control representation (matching `profiles.rs` and
/// `exact_curves.rs`).
#[must_use]
pub fn catmull_rom_to_nurbs(points: &[Vec2], periodic: bool) -> Option<(Vec<Vec2>, Nurbs)> {
    let count = points.len();
    if count < 2 {
        return None;
    }
    if count == 2 {
        let p0 = points[0];
        let p1 = points[1];
        let d = p1 - p0;
        let controls = vec![p0, p0 + d * (1.0 / 3.0), p1 - d * (1.0 / 3.0), p1];
        let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let nurbs = Nurbs { knots, weights: Vec::new() };
        return Some((controls, nurbs));
    }
    let spans = if periodic { count } else { count - 1 };
    let tangent = |i: usize| {
        let (before, after) = if periodic {
            (points[(i + count - 1) % count], points[(i + 1) % count])
        } else {
            (points[i.saturating_sub(1)], points[(i + 1).min(count - 1)])
        };
        (after - before) * 0.5
    };
    let mut controls = vec![points[0]];
    let mut knots = vec![0.0; 4];
    for span in 0..spans {
        let next = (span + 1) % count;
        controls.push(points[span] + tangent(span) * (1.0 / 3.0));
        controls.push(points[next] - tangent(next) * (1.0 / 3.0));
        if span + 1 < spans {
            knots.extend([(span + 1) as f64; 2]);
        }
    }
    controls.push(points[spans % count]);
    knots.extend([spans as f64; 4]);
    let nurbs = Nurbs { knots, weights: Vec::new() };
    nurbs.check(controls.len(), 3).ok()?;
    Some((controls, nurbs))
}
