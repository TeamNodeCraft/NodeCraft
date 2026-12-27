//! Exact curves in space, as they pass between nodes.
//!
//! A [`SketchOutput`] is the one value a curve travels in. [`SketchOutput::exact_spans`] reads
//! any of them (a drawn sketch, a 3D spline, a curve taken from a body, a sampled path) as
//! kernel curves in world space, and [`chains`] orders those end to end. Nodes that build
//! geometry from curves read them here, so all of them follow the same curve.
//!
//! [`SketchOutput::from_chain`] and [`SketchOutput::from_loops`] go the other way. A closed
//! chain lying in a plane comes out with its exact profile as well, so it can be extruded.

use std::sync::Arc;

use nodecraft_exact::Affine3;
use nodecraft_solidcore::scx_brep::{EdgeId, EdgeShape};
use nodecraft_solidcore::scx_curve::{Circle, Curve, Ellipse, Line, plane_of::plane_of};
use nodecraft_solidcore::scx_make::PatchSide;
use nodecraft_solidcore::scx_nurbs::fit::{End, Param, interpolate, parameters};
use nodecraft_solidcore::scx_nurbs::{KnotVector, NurbsCurve};
use nodecraft_solidcore::scx_paths::{PathSeg, curve_segs};
use nodecraft_solidcore::scx_planar::{Polycurve, Segment};
use scx_num::extent1d::Extent1d;
use scx_num::frame::{Frame, Sense};
use scx_num::math::Affine;
use scx_num::units::{Length, Resolution};
use scx_num::vector2d::Point2;
use scx_num::vector3d::{Point3, Vec3};
use scx_profile::{Bezier, Loop2, Seg2};

use crate::SketchOutput;
use crate::sketch::{CurveKind, Sketch, Vec2, profiles_from_loops};

/// How far apart (mm) two curve ends may be and still be the same point: the kernel's own
/// resolution, past which it refuses to run one curve on from another.
pub(crate) fn touching() -> f64 {
    resolution().zone().mm()
}

/// The resolution of the documents the kernel works in.
fn resolution() -> Resolution {
    nodecraft_kernel_profile::document().resolution()
}

/// A display chord strays from its curve by at most this part of the curve's length.
const RELATIVE_CHORD: f64 = 2.0e-4;

/// A sampled path turning by more than this between two chords has a corner there, and a
/// smooth curve is not fitted across it.
const CORNER_COSINE: f64 = 0.906; // 25 degrees

/// Samples of a path closer together (mm) than this are one sample.
const SAME_SAMPLE: f64 = 1.0e-7;

/// One exact curve over an interval, run from the interval's start to its end.
#[derive(Clone, Debug)]
pub(crate) struct CurveSpan {
    pub curve: Curve,
    pub over: Extent1d,
}

/// Curves running end to end: each starts where the one before it ends.
#[derive(Clone, Debug)]
pub(crate) struct CurveChain {
    pub spans: Vec<CurveSpan>,
    /// Whether the last curve ends where the first starts.
    pub closed: bool,
}

pub(crate) fn point3(p: [f64; 3]) -> Point3 {
    Point3::new(p[0], p[1], p[2])
}

fn kernel_affine(matrix: &Affine3) -> Affine {
    let column = |index: usize| {
        let c = matrix.linear_column(index);
        Vec3::new(c[0], c[1], c[2])
    };
    Affine::from_axes(column(0), column(1), column(2), point3(matrix.translation()))
}

impl CurveSpan {
    pub(crate) fn new(curve: Curve, over: Extent1d) -> Self {
        Self { curve, over }
    }

    /// The straight line from `a` to `b`, or `None` when they are the same point.
    ///
    /// The kernel's line through two points reaches the second at parameter 1, not at its
    /// length.
    pub(crate) fn line(a: Point3, b: Point3) -> Option<Self> {
        if a.distance(b) <= touching() {
            return None;
        }
        let line = Line::through(a, b).ok()?;
        Some(Self::new(Curve::Line(line), Extent1d::new(0.0, 1.0)?))
    }

    /// A whole NURBS curve.
    pub(crate) fn nurbs(curve: NurbsCurve<3>) -> Self {
        let over = curve.domain();
        Self::new(Curve::Nurbs(Arc::new(curve)), over)
    }

    /// The exact curve of a body's edge, in the edge's own direction. `None` for an edge
    /// collapsed to a point.
    pub(crate) fn of_edge(brep: &nodecraft_solidcore::Brep, edge: EdgeId) -> Option<Self> {
        match brep.inner().edge(edge)?.shape() {
            EdgeShape::Curve { curve, interval } => Some(Self::new(curve.clone(), *interval)),
            EdgeShape::Collapsed => None,
        }
    }

    pub(crate) fn start(&self) -> Point3 {
        self.curve.point(self.over.min())
    }

    pub(crate) fn end(&self) -> Point3 {
        self.curve.point(self.over.max())
    }

    /// The point a fraction `f` (0 to 1) of the way through the parameter interval.
    pub(crate) fn at(&self, f: f64) -> Point3 {
        self.curve.point(self.over.min() + self.over.length() * f)
    }

    /// The same curve run the other way.
    pub(crate) fn reversed(&self) -> Self {
        Self::new(self.curve.reversed(), self.over.negated())
    }

    /// The curve's two halves, cut at the middle of its parameter.
    pub(crate) fn halves(&self) -> Option<[Self; 2]> {
        let (low, high) = (self.over.min(), self.over.max());
        let middle = low + 0.5 * (high - low);
        let half = |from, to| Some(Self::new(self.curve.clone(), Extent1d::new(from, to)?));
        Some([half(low, middle)?, half(middle, high)?])
    }

    /// The exact image of the curve under `matrix`.
    pub(crate) fn transformed(&self, matrix: &Affine3) -> Result<Self, String> {
        let (curve, shift) = self
            .curve
            .transformed(&kernel_affine(matrix))
            .map_err(|error| format!("curve transform: {error}"))?;
        let over = Extent1d::spanning(shift.apply(self.over.min()), shift.apply(self.over.max()))
            .ok_or("curve transform: the curve's interval is not finite")?;
        Ok(Self::new(curve, over))
    }

    /// The curve as a side of a loft section or a patch.
    pub(crate) fn side(&self) -> PatchSide {
        PatchSide::new(self.curve.clone(), self.over)
    }

    /// The curve as one NURBS curve, exactly.
    pub(crate) fn to_nurbs(&self) -> Result<NurbsCurve<3>, String> {
        let form =
            self.curve.nurbs_form(self.over).map_err(|error| format!("curve form: {error}"))?;
        Ok(form.curve.as_ref().clone())
    }

    /// The curve as the lines, arcs and Bezier pieces a sweep runs along, exactly.
    pub(crate) fn path_segs(&self) -> Result<Vec<PathSeg>, String> {
        curve_segs(&self.curve, [self.over.min(), self.over.max()], resolution())
            .map_err(|cause| format!("curve path: {cause:?}"))
    }

    /// Points along the curve, close enough together to draw it.
    pub(crate) fn polyline(&self) -> Vec<[f64; 3]> {
        if matches!(self.curve, Curve::Line(_)) {
            return vec![self.start().to_array(), self.end().to_array()];
        }
        const FIRST_PIECES: usize = 16;
        const MOST_HALVINGS: u32 = 6;
        let knots = match &self.curve {
            Curve::Nurbs(nurbs) => nurbs.points().len(),
            _ => 0,
        };
        let pieces = FIRST_PIECES.max(knots * 2);
        let at = |t: f64| self.curve.point(t);
        let step = self.over.length() / pieces as f64;
        let params: Vec<f64> = (0..=pieces).map(|i| self.over.min() + step * i as f64).collect();
        let length: f64 = params.windows(2).map(|w| at(w[0]).distance(at(w[1]))).sum();
        let chord = (length * RELATIVE_CHORD).max(touching());
        fn halve(
            at: &dyn Fn(f64) -> Point3,
            [a, b]: [f64; 2],
            chord: f64,
            left: u32,
            out: &mut Vec<[f64; 3]>,
        ) {
            let middle = 0.5 * (a + b);
            let (pa, pb) = (at(a), at(b));
            let flat = pa + (pb - pa) * 0.5;
            if left > 0 && at(middle).distance(flat) > chord {
                halve(at, [a, middle], chord, left - 1, out);
                halve(at, [middle, b], chord, left - 1, out);
            } else {
                out.push(pb.to_array());
            }
        }
        let mut out = vec![self.start().to_array()];
        for window in params.windows(2) {
            halve(&at, [window[0], window[1]], chord, MOST_HALVINGS, &mut out);
        }
        if let Some(last) = out.last_mut() {
            *last = self.end().to_array();
        }
        out
    }
}

impl CurveChain {
    pub(crate) fn start(&self) -> Option<Point3> {
        self.spans.first().map(CurveSpan::start)
    }

    pub(crate) fn end(&self) -> Option<Point3> {
        self.spans.last().map(CurveSpan::end)
    }

    /// The same chain run the other way.
    pub(crate) fn reversed(&self) -> Self {
        Self {
            spans: self.spans.iter().rev().map(CurveSpan::reversed).collect(),
            closed: self.closed,
        }
    }

    /// The exact image of the chain under `matrix`.
    pub(crate) fn transformed(&self, matrix: &Affine3) -> Result<Self, String> {
        let spans =
            self.spans.iter().map(|span| span.transformed(matrix)).collect::<Result<_, _>>()?;
        Ok(Self { spans, closed: self.closed })
    }

    /// The chain's curves as the sides of a loft section or a patch.
    pub(crate) fn sides(&self) -> Vec<PatchSide> {
        self.spans.iter().map(CurveSpan::side).collect()
    }

    /// Points along the chain, close enough together to draw it.
    pub(crate) fn polyline(&self) -> Vec<[f64; 3]> {
        let mut out: Vec<[f64; 3]> = Vec::new();
        for span in &self.spans {
            let points = span.polyline();
            let skip = usize::from(!out.is_empty());
            out.extend(points.into_iter().skip(skip));
        }
        out
    }

    /// The plane of a flat closed chain and the chain as an exact loop of that plane, or
    /// `None` when the chain is open, not flat, or not a curve a profile can hold.
    ///
    /// The plane's normal is turned so its largest component is positive (Z before Y before
    /// X when equal), so a horizontal outline faces up whichever way its curves run.
    pub(crate) fn outline(&self) -> Option<(Affine3, Loop2)> {
        if !self.closed {
            return None;
        }
        let pieces: Vec<(&Curve, Extent1d)> =
            self.spans.iter().map(|span| (&span.curve, span.over)).collect();
        let plane = plane_of(&pieces, touching()).ok().flatten()?;
        let normal = plane.normal.as_vec();
        let mut largest = normal.z;
        for component in [normal.y, normal.x] {
            if component.abs() > largest.abs() + 1.0e-9 {
                largest = component;
            }
        }
        let normal = if largest < 0.0 { normal * -1.0 } else { normal };
        let hint =
            if normal.x.abs() < 0.9 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
        let frame = Frame::new(self.start()?, normal, hint)?;
        let mut segs = Vec::new();
        for span in &self.spans {
            for seg in span.path_segs().ok()? {
                segs.push(planar_seg(&frame, &seg)?);
            }
        }
        Some((frame_matrix(&frame), Loop2 { segs }))
    }

    /// The chain drawn in `frame`'s plane, open or closed, and for each segment whether it goes
    /// on the curve of the one before it. `None` when the chain leaves the plane, crosses
    /// itself, or has a curve a profile cannot hold.
    pub(crate) fn in_plane(&self, frame: &Frame) -> Option<(Polycurve, Vec<bool>)> {
        let off = |p: &Point3| (*p - frame.origin()).dot(frame.z().as_vec()).abs();
        let (mut segments, mut joins) = (Vec::new(), Vec::new());
        for span in &self.spans {
            for (piece, seg) in span.path_segs().ok()?.iter().enumerate() {
                if plane_points(seg)?.iter().any(|p| off(p) > touching()) {
                    return None;
                }
                segments.push(Segment::from_loose(&planar_seg(frame, seg)?, resolution()).ok()?);
                joins.push(piece > 0);
            }
        }
        Some((Polycurve::new(segments, resolution()).ok()?, joins))
    }
}

/// Points of `seg` that fix the plane it lies in: it is in a plane exactly when they are.
fn plane_points(seg: &PathSeg) -> Option<Vec<Point3>> {
    match seg {
        PathSeg::Line { a, b } => Some(vec![*a, *b]),
        PathSeg::Arc { a, centre, axis, .. } => {
            Some(vec![*a, *centre, *centre + axis.cross(*a - *centre)])
        }
        PathSeg::Bezier(bezier) => Some(
            bezier
                .ctrl()
                .iter()
                .map(|h| Point3::new(h[0] / h[3], h[1] / h[3], h[2] / h[3]))
                .collect(),
        ),
        _ => None,
    }
}

/// `frame` as the placement of a sketch drawn in it.
pub(crate) fn frame_matrix(frame: &Frame) -> Affine3 {
    let (x, y, z) = (frame.x().as_vec(), frame.y().as_vec(), frame.z().as_vec());
    Affine3::from_linear_translation(
        [[x.x, y.x, z.x], [x.y, y.y, z.y], [x.z, y.z, z.z]],
        frame.origin().to_array(),
    )
}

/// A path segment lying in `frame`'s plane, in the plane's coordinates. `None` for a rational
/// piece of degree above 2, which a profile has no exact segment for.
fn planar_seg(frame: &Frame, seg: &PathSeg) -> Option<Seg2> {
    let (origin, x, y) = (frame.origin(), frame.x().as_vec(), frame.y().as_vec());
    let flat = |p: Point3| Point2::new((p - origin).dot(x), (p - origin).dot(y));
    match seg {
        PathSeg::Line { a, b } => Some(Seg2::Line { a: flat(*a), b: flat(*b) }),
        PathSeg::Arc { a, centre, axis, angle } => {
            let (start, middle) = (flat(*a), flat(*centre));
            let spoke = start - middle;
            Some(Seg2::Arc {
                centre: middle,
                radius: spoke.length(),
                start: spoke.y.atan2(spoke.x),
                sweep: angle * axis.dot(frame.z().as_vec()).signum(),
            })
        }
        PathSeg::Bezier(bezier) => {
            let points: Vec<Point2> = bezier
                .ctrl()
                .iter()
                .map(|h| flat(Point3::new(h[0] / h[3], h[1] / h[3], h[2] / h[3])))
                .collect();
            let weights: Vec<f64> = bezier.ctrl().iter().map(|h| h[3]).collect();
            let even = weights.iter().all(|w| (w - weights[0]).abs() <= 1.0e-12 * weights[0]);
            match (points.as_slice(), even) {
                (&[a, b], _) => Some(Seg2::Line { a, b }),
                (&[a, apex, b], false) => {
                    let w = weights[1] / (weights[0] * weights[2]).sqrt();
                    Some(Seg2::Conic { a, apex, b, w })
                }
                (&[p0, p1, p2, p3], true) => Some(Seg2::Cubic { p0, p1, p2, p3 }),
                (_, true) => Bezier::new(&points).ok().map(Seg2::Bezier),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Order `spans` end to end wherever their ends are within `gap` (mm) of each other, turning
/// curves round as needed. Each chain runs the way its first curve was given, and chains
/// come out in the order of their first curves.
pub(crate) fn chains(spans: Vec<CurveSpan>, gap: f64) -> Vec<CurveChain> {
    let mut left: Vec<Option<CurveSpan>> = spans.into_iter().map(Some).collect();
    let mut out = Vec::new();
    let take_near = |left: &mut Vec<Option<CurveSpan>>, at: Point3, at_start: bool| {
        let mut best: Option<(f64, usize, bool)> = None;
        for (index, span) in left.iter().enumerate() {
            let Some(span) = span else { continue };
            for (end, is_start) in [(span.start(), true), (span.end(), false)] {
                let distance = end.distance(at);
                if distance <= gap && best.is_none_or(|(least, ..)| distance < least) {
                    best = Some((distance, index, is_start == at_start));
                }
            }
        }
        let (_, index, forward) = best?;
        let span = left[index].take()?;
        Some(if forward { span } else { span.reversed() })
    };
    for index in 0..left.len() {
        let Some(first) = left[index].take() else { continue };
        let is_closed = |spans: &[CurveSpan]| {
            matches!((spans.first(), spans.last()), (Some(a), Some(b))
                if a.start().distance(b.end()) <= gap)
        };
        let mut spans = std::collections::VecDeque::from([first]);
        while !is_closed(spans.make_contiguous()) {
            let end = spans.back().expect("a chain has a curve").end();
            let start = spans.front().expect("a chain has a curve").start();
            if let Some(next) = take_near(&mut left, end, true) {
                spans.push_back(next);
            } else if let Some(before) = take_near(&mut left, start, false) {
                spans.push_front(before);
            } else {
                break;
            }
        }
        let spans: Vec<CurveSpan> = spans.into();
        let closed = is_closed(&spans);
        out.push(CurveChain { spans, closed });
    }
    out
}

/// The exact curve of one profile segment, in the plane z = 0.
fn span_of_segment(seg: &Seg2) -> Option<CurveSpan> {
    let lift = |p: Point2| [p.x, p.y, 0.0];
    let bezier = |points: Vec<[f64; 3]>, weights: Option<Vec<f64>>| {
        let degree = points.len() - 1;
        let knots = [vec![0.0; degree + 1], vec![1.0; degree + 1]].concat();
        let knots = KnotVector::new(degree, knots).ok()?;
        NurbsCurve::new(knots, points, weights).ok().map(CurveSpan::nurbs)
    };
    match *seg {
        Seg2::Line { a, b } => CurveSpan::line(point3(lift(a)), point3(lift(b))),
        Seg2::Arc { centre, radius, start, sweep } => {
            let (sin, cos) = start.sin_cos();
            let frame = Frame::new(
                point3(lift(centre)),
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(cos, sin, 0.0),
            )?;
            let sense = if sweep < 0.0 { Sense::Reversed } else { Sense::Forward };
            let circle = Circle::new(frame, Length::from_mm(radius), sense).ok()?;
            Some(CurveSpan::new(Curve::Circle(circle), Extent1d::new(0.0, sweep.abs())?))
        }
        Seg2::Cubic { p0, p1, p2, p3 } => bezier([p0, p1, p2, p3].map(lift).to_vec(), None),
        Seg2::Conic { a, apex, b, w } => {
            bezier([a, apex, b].map(lift).to_vec(), Some(vec![1.0, w, 1.0]))
        }
        Seg2::Bezier(b) => bezier(b.controls().iter().copied().map(lift).collect(), None),
    }
}

/// Flat `segments`, given in the axes of `frame`, as exact curves where they lie.
pub(crate) fn placed_spans(frame: &Frame, segments: &[Segment]) -> Result<Vec<CurveSpan>, String> {
    let place = frame_matrix(frame);
    segments
        .iter()
        .flat_map(Segment::to_loose)
        .filter_map(|segment| span_of_segment(&segment))
        .map(|span| span.transformed(&place))
        .collect()
}

/// The exact curve of a sketch's curve `index`, in the plane z = 0: the same curve
/// [`crate::sketch::sample_curve`] draws. `None` for a curve with no length.
fn span_of_drawn(sketch: &Sketch, index: usize) -> Option<CurveSpan> {
    let at = |id: usize| sketch.point(id);
    match &sketch.curves.get(index)?.kind {
        CurveKind::Line { a, b } => {
            span_of_segment(&Seg2::Line { a: at(*a)?.into(), b: at(*b)?.into() })
        }
        CurveKind::Circle { c, r } => span_of_segment(&Seg2::Arc {
            centre: at(*c)?.into(),
            radius: *r,
            start: 0.0,
            sweep: std::f64::consts::TAU,
        }),
        CurveKind::Arc { c, a, b } => {
            let (centre, from, to) = (at(*c)?, at(*a)?, at(*b)?);
            let start = (from.y - centre.y).atan2(from.x - centre.x);
            let mut sweep = (to.y - centre.y).atan2(to.x - centre.x) - start;
            while sweep <= 0.0 {
                sweep += std::f64::consts::TAU;
            }
            let radius = centre.dist(from);
            span_of_segment(&Seg2::Arc { centre: centre.into(), radius, start, sweep })
        }
        CurveKind::Ellipse { c, m, r } => {
            let (centre, tip) = (at(*c)?, at(*m)?);
            let major = tip - centre;
            let frame = Frame::new(
                Point3::new(centre.x, centre.y, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(major.x, major.y, 0.0),
            )?;
            let ellipse = Ellipse::new(
                frame,
                Length::from_mm(major.length()),
                Length::from_mm(*r),
                Sense::Forward,
            )
            .ok()?;
            let turn = Extent1d::new(0.0, std::f64::consts::TAU)?;
            Some(CurveSpan::new(Curve::Ellipse(ellipse), turn))
        }
        CurveKind::Spline { pts, degree, periodic, nurbs, .. } => {
            let points: Vec<Vec2> = pts.iter().filter_map(|&id| at(id)).collect();
            if let Some(nurbs) = nurbs {
                nurbs.check(points.len(), *degree).ok()?;
                let knots = KnotVector::new(usize::from(*degree), nurbs.knots.clone()).ok()?;
                let controls: Vec<[f64; 3]> = points.iter().map(|p| [p.x, p.y, 0.0]).collect();
                let weights = (!nurbs.weights.is_empty()).then(|| nurbs.weights.clone());
                NurbsCurve::new(knots, controls, weights).ok().map(CurveSpan::nurbs)
            } else {
                catmull_rom_curve(&points, *periodic)
            }
        }
    }
}

/// The Catmull-Rom spline through `points` that the sketch draws, as one cubic.
fn catmull_rom_curve(points: &[Vec2], periodic: bool) -> Option<CurveSpan> {
    let count = points.len();
    if count < 2 {
        return None;
    }
    if count == 2 {
        return span_of_segment(&Seg2::Line { a: points[0].into(), b: points[1].into() });
    }
    let spans = if periodic { count } else { count - 1 };
    // The tangent at point `i`, over a parameter length of 1 for each span: half the way
    // from the point before to the point after, an end standing in for its missing one.
    let tangent = |i: usize| {
        let (before, after) = if periodic {
            (points[(i + count - 1) % count], points[(i + 1) % count])
        } else {
            (points[i.saturating_sub(1)], points[(i + 1).min(count - 1)])
        };
        (after - before) * 0.5
    };
    let lift = |p: Vec2| [p.x, p.y, 0.0];
    // Each point is the middle of the two control points beside it, so with its knot
    // doubled it needs none of its own and the curve is smooth through it.
    let mut controls = vec![lift(points[0])];
    let mut knots = vec![0.0; 4];
    for span in 0..spans {
        let next = (span + 1) % count;
        controls.push(lift(points[span] + tangent(span) * (1.0 / 3.0)));
        controls.push(lift(points[next] - tangent(next) * (1.0 / 3.0)));
        if span + 1 < spans {
            knots.extend([(span + 1) as f64; 2]);
        }
    }
    controls.push(lift(points[spans % count]));
    knots.extend([spans as f64; 4]);
    let knots = KnotVector::new(3, knots).ok()?;
    NurbsCurve::new(knots, controls, None).ok().map(CurveSpan::nurbs)
}

/// Smooth curves through a sampled path, one between each pair of corners. Two points, or
/// samples all on one line, are a straight line.
pub(crate) fn curves_through(points: &[[f64; 3]]) -> Result<Vec<CurveSpan>, String> {
    let mut distinct: Vec<Point3> = Vec::with_capacity(points.len());
    for &p in points {
        let p = point3(p);
        if distinct.last().is_none_or(|last| last.distance(p) > touching()) {
            distinct.push(p);
        }
    }
    let mut runs: Vec<Vec<Point3>> = vec![Vec::new()];
    for (index, &p) in distinct.iter().enumerate() {
        runs.last_mut().expect("one run").push(p);
        if index == 0 || index + 1 == distinct.len() {
            continue;
        }
        let (into, out) = (p - distinct[index - 1], distinct[index + 1] - p);
        if into.dot(out) < CORNER_COSINE * into.length() * out.length() {
            runs.push(vec![p]);
        }
    }
    let mut out = Vec::new();
    for run in runs {
        let (Some(&a), Some(&b)) = (run.first(), run.last()) else { continue };
        let chord = b - a;
        let straight = run.len() == 2
            || run.iter().all(|&p| {
                (p - a).cross(chord).length() <= touching() * chord.length()
                    && (p - a).dot(chord) >= 0.0
            }) && chord.length() > touching();
        if straight {
            out.extend(CurveSpan::line(a, b));
            continue;
        }
        if run.len() < 3 {
            continue;
        }
        let run: Vec<[f64; 3]> = run.iter().map(|p| p.to_array()).collect();
        let fitted = parameters(&run, Param::Centripetal)
            .and_then(|t| interpolate(&run, &t, 3.min(run.len() - 1), &End::Point, &End::Point))
            .map_err(|error| format!("curve through points: {error}"))?;
        let curve =
            fitted.into_curve().map_err(|error| format!("curve through points: {error}"))?;
        out.push(CurveSpan::nurbs(curve));
    }
    if out.is_empty() {
        return Err("curve contains no geometry.".into());
    }
    Ok(out)
}

impl SketchOutput {
    /// Every curve this value carries, exactly and in world space, in the order drawn.
    ///
    /// Construction and centre lines are left out. A path that only holds samples (a script's
    /// or a projection's) comes back as the smooth curves through them.
    pub(crate) fn exact_spans(&self) -> Result<Vec<CurveSpan>, String> {
        let matrix = self.matrix();
        if let Some(curves) = &self.curves {
            return curves.iter().map(|span| span.transformed(&matrix)).collect();
        }
        if let Some(path) = self.path_3d_world() {
            return curves_through(&path);
        }
        let drawn = self.sketch.curves.iter().enumerate();
        let spans = drawn
            .filter(|(_, curve)| !curve.construction && !curve.centerline && !curve.infinite)
            .filter_map(|(index, _)| span_of_drawn(&self.sketch, index))
            .map(|span| span.transformed(&matrix))
            .collect::<Result<Vec<_>, _>>()?;
        if spans.is_empty() {
            return Err("sketch contains no curves.".into());
        }
        Ok(spans)
    }

    /// This value's curves ordered end to end where they touch.
    pub(crate) fn exact_chains(&self) -> Result<Vec<CurveChain>, String> {
        Ok(chains(self.exact_spans()?, touching()))
    }

    /// This value's one path: its curves end to end. Curves that do not all join are an
    /// error, since a node following them would drop the rest.
    pub(crate) fn exact_path(&self, label: &str) -> Result<CurveChain, String> {
        let mut chains = self.exact_chains()?;
        if chains.len() != 1 {
            return Err(format!(
                "{label} has {} separate curves; it must be one connected path",
                chains.len()
            ));
        }
        Ok(chains.remove(0))
    }

    /// Every curve as points close enough together to draw, in world space, one list each.
    pub(crate) fn world_polylines(&self) -> Vec<Vec<[f64; 3]>> {
        if let Some(path) = self.path_3d_world() {
            return if path.len() >= 2 { vec![path] } else { Vec::new() };
        }
        if let Some(curves) = &self.curves {
            let local = curves.iter().map(CurveSpan::polyline);
            return local
                .map(|points| points.into_iter().map(|p| self.point_3d(p)).collect())
                .collect();
        }
        let drawn = self.sketch.curves.iter().enumerate();
        drawn
            .filter(|(_, curve)| !curve.construction && !curve.centerline && !curve.infinite)
            .map(|(index, _)| self.sketch.polyline(index))
            .filter(|points| points.len() >= 2)
            .map(|points| points.into_iter().map(|p| self.point(p.x, p.y)).collect())
            .collect()
    }

    /// All the curves as one polyline in world space, for nodes that sample a path. Curves are
    /// taken nearest end first, so a path drawn in any order still runs in one direction.
    pub(crate) fn world_path(&self) -> Result<Vec<[f64; 3]>, String> {
        let distance = |a: [f64; 3], b: [f64; 3]| point3(a).distance(point3(b));
        let mut left = self.world_polylines();
        if left.is_empty() {
            return Err("curve contains no geometry.".into());
        }
        let mut path = left.remove(0);
        while !left.is_empty() {
            let (head, tail) = (path[0], path[path.len() - 1]);
            let mut best = (f64::INFINITY, 0, false, false);
            for (index, piece) in left.iter().enumerate() {
                let (start, end) = (piece[0], piece[piece.len() - 1]);
                for (gap, before, reversed) in [
                    (distance(tail, start), false, false),
                    (distance(tail, end), false, true),
                    (distance(head, start), true, true),
                    (distance(head, end), true, false),
                ] {
                    if gap < best.0 {
                        best = (gap, index, before, reversed);
                    }
                }
            }
            let (_, index, before, reversed) = best;
            let mut piece = left.remove(index);
            if reversed {
                piece.reverse();
            }
            if before {
                piece.pop();
                piece.append(&mut path);
                path = piece;
            } else {
                path.extend_from_slice(&piece[1..]);
            }
        }
        let mut distinct: Vec<[f64; 3]> = Vec::with_capacity(path.len());
        for p in path {
            if distinct.last().is_none_or(|&last| distance(last, p) > SAME_SAMPLE) {
                distinct.push(p);
            }
        }
        if distinct.len() < 2 {
            return Err("curve has fewer than 2 distinct points.".into());
        }
        Ok(distinct)
    }

    /// The value carrying `chain`, given in world space. A flat closed chain is placed on its
    /// plane with its exact profile, so it extrudes as a drawn outline does.
    pub(crate) fn from_chain(chain: &CurveChain) -> Result<Self, String> {
        let mut output = Self::new(Sketch::new());
        let mut spans = chain.spans.clone();
        if let Some((matrix, outline)) = chain.outline() {
            let to_local = matrix.inverse();
            spans =
                spans.iter().map(|span| span.transformed(&to_local)).collect::<Result<_, _>>()?;
            output.profiles = profiles_from_loops(vec![(outline, Vec::new())]);
            output = output.with_affine(matrix);
        }
        let local = CurveChain { spans, closed: chain.closed };
        output.path_3d = Some(local.polyline());
        output.curves = Some(Arc::new(local.spans));
        Ok(output)
    }

    /// The value carrying the outlines `loops`, drawn exactly in the plane that `matrix`
    /// places. A loop inside another is a hole of it.
    pub(crate) fn from_loops(matrix: Affine3, loops: Vec<Loop2>) -> Self {
        let spans = loops.iter().flat_map(|l| &l.segs).filter_map(span_of_segment).collect();
        let mut output = Self::new(Sketch::new()).with_affine(matrix);
        output.profiles = profiles_from_loops(loops.into_iter().map(|l| (l, Vec::new())).collect());
        output.curves = Some(Arc::new(spans));
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::testing::{body, circle, close, polygon, run, spline, square, volume};
    use std::f64::consts::{PI, TAU};

    fn output(part: &crate::Part) -> SketchOutput {
        part.sketches[0].realized()
    }

    /// The part carrying `chain`.
    fn part_of(chain: &CurveChain) -> Arc<crate::Part> {
        let output = SketchOutput::from_chain(chain).expect("chain output");
        Arc::new(crate::Part::from_sketch(Arc::new(output)))
    }

    /// A drawn sketch reads as its own lines, arcs and circles, where the sketch is placed.
    #[test]
    fn a_placed_sketch_reads_as_its_exact_curves() {
        let chains = output(&circle(5.0, 12.0)).exact_chains().expect("circle");
        assert_eq!(chains.len(), 1);
        assert!(chains[0].closed);
        let Curve::Circle(found) = &chains[0].spans[0].curve else { panic!("a circle") };
        close(found.radius().mm(), 5.0, 1.0e-12);
        close(found.frame().origin().z, 12.0, 1.0e-12);

        // A mirror keeps the point set and a stretch makes the circle an exact ellipse.
        for (linear, tip) in [
            ([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [-5.0, 0.0]),
            ([[3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [15.0, 0.0]),
        ] {
            let placed = output(&circle(5.0, 0.0))
                .with_affine(Affine3::from_linear_translation(linear, [0.0; 3]));
            let span = placed.exact_spans().expect("spans").remove(0);
            close(span.start().distance(Point3::new(tip[0], tip[1], 0.0)), 0.0, 1.0e-9);
            close(span.at(0.25).y.abs(), 5.0, 1.0e-9);
        }
    }

    /// The exact curve of a sketch spline is the one the sketch draws, open or closed.
    #[test]
    fn a_sketch_spline_is_the_curve_the_sketch_draws() {
        for periodic in [false, true] {
            let mut sketch = Sketch::new();
            let at = [[0.0, 0.0], [10.0, 8.0], [22.0, -3.0], [30.0, 5.0]];
            let pts = at.map(|p| sketch.add_point(Vec2::new(p[0], p[1]), None).expect("point"));
            let kind = CurveKind::Spline {
                pts: pts.to_vec(),
                control: false,
                degree: 3,
                periodic,
                nurbs: None,
            };
            sketch.add_curve(kind, None).expect("spline");
            let drawn = sketch.polyline(0);
            let spans = if periodic { 4 } else { 3 };
            let steps = (drawn.len() - 1) / spans;
            let exact = SketchOutput::new(sketch).exact_spans().expect("spans").remove(0);
            for (index, p) in drawn.iter().enumerate() {
                let t = index as f64 / steps as f64;
                let gap = exact.curve.point(t).distance(Point3::new(p.x, p.y, 0.0));
                assert!(gap < 1.0e-9, "periodic {periodic}, sample {index}: {gap}");
            }
        }
    }

    /// Curves given in any order and direction come out as one closed run, the way the first
    /// one was given, and curves that touch nothing stay on their own.
    #[test]
    fn touching_curves_chain_end_to_end() {
        let p = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let line = |a, b| CurveSpan::line(a, b).expect("line");
        let spans = vec![
            line(p(0.0, 0.0), p(10.0, 0.0)),
            line(p(0.0, 10.0), p(10.0, 10.0)),
            line(p(50.0, 0.0), p(60.0, 0.0)),
            line(p(0.0, 10.0), p(0.0, 0.0)),
            line(p(10.0, 10.0), p(10.0, 0.0)),
        ];
        let found = chains(spans, touching());
        assert_eq!(found.len(), 2);
        assert!(found[0].closed && !found[1].closed);
        let corners: Vec<[f64; 3]> =
            found[0].spans.iter().map(|span| span.start().to_array()).collect();
        assert_eq!(corners, [[0.0; 3], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0]]);
    }

    /// A flat closed chain extrudes as the outline it is: exact arcs, on its own plane.
    #[test]
    fn a_flat_closed_chain_extrudes_exactly() {
        for (shape, area) in [(circle(5.0, 7.0), 25.0 * PI), (square(6.0, 7.0), 36.0)] {
            let chain = output(&shape).exact_chains().expect("chains").remove(0);
            for chain in [chain.clone(), chain.reversed()] {
                let values = serde_json::json!({"amount": 10.0});
                let made = run("extrude", values, &[("shape", &part_of(&chain))]);
                let solid = body(&made.part.expect("extrude"));
                close(volume(&solid), area * 10.0, 1.0e-6);
                let (low, high) = solid.vertices().fold((f64::MAX, f64::MIN), |(a, b), v| {
                    (a.min(v.point().z), b.max(v.point().z))
                });
                close(low, 7.0, 1.0e-9);
                close(high, 17.0, 1.0e-9);
            }
        }
    }

    /// An outline that is an ellipse or a free-form curve is held exactly, not as chords.
    #[test]
    fn a_stretched_circle_has_the_exact_ellipse_area() {
        let wide = Affine3::from_linear_translation(
            [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
        );
        let chain =
            output(&circle(5.0, 0.0)).with_affine(wide).exact_chains().expect("chains").remove(0);
        let made =
            run("extrude", serde_json::json!({"amount": 1.0}), &[("shape", &part_of(&chain))]);
        close(volume(&body(&made.part.expect("extrude"))), 50.0 * PI, 1.0e-6);
    }

    /// A pipe along a path of exact curves keeps its lines and arcs: the volume is the
    /// section's area times the path's length.
    #[test]
    fn a_pipe_follows_an_exact_path() {
        let p = |x: f64, y: f64, z: f64| Point3::new(x, y, z);
        let frame =
            Frame::new(p(20.0, 0.0, 10.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        let bend = Circle::new(frame.expect("frame"), Length::from_mm(10.0), Sense::Reversed);
        let quarter = CurveSpan::new(
            Curve::Circle(bend.expect("circle")),
            Extent1d::new(0.0, TAU / 4.0).expect("extent"),
        );
        let end = quarter.end();
        let away = p(30.0, 0.0, 25.0);
        close(end.distance(p(30.0, 0.0, 10.0)), 0.0, 1.0e-9);
        let spans = vec![
            CurveSpan::line(p(0.0, 0.0, 0.0), p(20.0, 0.0, 0.0)).expect("line"),
            quarter,
            CurveSpan::line(end, away).expect("line"),
        ];
        let found = chains(spans, touching());
        assert_eq!(found.len(), 1, "one path");
        let made =
            run("pipe", serde_json::json!({"diameter": 4.0}), &[("path", &part_of(&found[0]))]);
        let length = 20.0 + 10.0 * TAU / 4.0 + 15.0;
        close(volume(&body(&made.part.expect("pipe"))), 4.0 * PI * length, 1.0e-3);
    }

    /// A 3D spline keeps its exact curve, and samples of a path with a corner are not
    /// rounded across it.
    #[test]
    fn splines_stay_whole_and_sampled_corners_stay_sharp() {
        let points = [[0.0, 0.0, 0.0], [10.0, 5.0, 3.0], [20.0, 0.0, 9.0]];
        let spans = output(&spline(&points)).exact_spans().expect("spans");
        assert_eq!(spans.len(), 1);
        close(spans[0].end().distance(point3(points[2])), 0.0, 1.0e-9);

        let bent = curves_through(&[[0.0; 3], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 8.0, 0.0]]);
        let bent = bent.expect("bent path");
        assert_eq!(bent.len(), 2);
        assert!(bent.iter().all(|span| matches!(span.curve, Curve::Line(_))));
    }

    /// Two curves that do not touch are not one path, and the error says how many there are.
    #[test]
    fn separate_curves_are_not_a_path() {
        let mut sketch = Sketch::new();
        for y in [0.0, 5.0] {
            let a = sketch.add_point(Vec2::new(0.0, y), None).expect("point");
            let b = sketch.add_point(Vec2::new(9.0, y), None).expect("point");
            sketch.add_line_pts(a, b, None).expect("line");
        }
        let error = SketchOutput::new(sketch).exact_path("Path").expect_err("two lines");
        assert!(error.contains("2 separate curves"), "{error}");
        let open = output(&polygon(&[[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]], false, 0.0));
        assert!(!open.exact_path("Path").expect("one path").closed);
    }
}
