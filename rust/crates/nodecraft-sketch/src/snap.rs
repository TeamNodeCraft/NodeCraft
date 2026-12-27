//! Pure 2D snapping, geometric inference, hover-wake tracking, and drag-time
//! snapping engine for parametric sketches.
//!
//! Operates strictly on [`Sketch`] and [`Vec2`] with zero UI framework
//! dependencies. Screen-space tolerances are converted to sketch millimetres
//! via [`SnapConfig::mm_per_px`].

use crate::model::{ConstraintKind, CurveKind, Sketch, Vec2};
use crate::profiles::sample_curve;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Tolerance for considering a computed point to lie on an analytic curve (mm).
const ON_CURVE_TOL: f64 = 1.0e-4;
/// Maximum number of near-cursor curves considered for pairwise intersections.
const MAX_INTERSECTION_CANDIDATES: usize = 256;

/// Configuration and screen-space tolerances for [`SnapEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnapConfig {
    pub enabled: bool,
    pub snap_to_grid: bool,
    pub align_points: bool,
    pub track_recent: bool,
    pub midpoint_only: bool,
    pub mm_per_px: f64,
    pub grid_minor: f64,
    pub grid_fine: f64,
    pub point_px: f64,
    pub curve_px: f64,
    pub align_px: f64,
    pub wake_px: f64,
    pub cursor_scope_px: f64,
}

impl Default for SnapConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            snap_to_grid: true,
            align_points: true,
            track_recent: true,
            midpoint_only: false,
            mm_per_px: 0.25,
            grid_minor: 10.0,
            grid_fine: 1.0,
            point_px: 8.0,
            curve_px: 6.0,
            align_px: 7.0,
            wake_px: 8.0,
            cursor_scope_px: 24.0,
        }
    }
}

/// Active tool context passed to [`SnapEngine::snap_draw`] or [`SnapEngine::snap_drag`].
#[derive(Clone, Copy, Debug)]
pub enum SnapToolMode<'a> {
    Point {
        own_points: &'a [Vec2],
    },
    Line {
        prev: Vec2,
        own_points: &'a [Vec2],
    },
    ArcThreePoint {
        start: Vec2,
        end: Vec2,
    },
    Drag {
        moving: &'a [(usize, Vec2)],
        exclude: &'a [usize],
        dragged_curve: Option<usize>,
        delta: Vec2,
    },
}

/// A sketch reference woken by hovering the cursor near it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrackRef {
    Point(usize),
    LineMidpoint(usize),
    CurveCenter(usize),
}

/// Two-slot LRU memory of recently hovered sketch references for transient
/// H/V tracking guides and virtual crossing snaps.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrackingMemory {
    pub anchor: Option<TrackRef>,
    pub previous: Option<TrackRef>,
}

impl TrackingMemory {
    /// Forget all tracked references.
    pub fn clear(&mut self) {
        self.anchor = None;
        self.previous = None;
    }

    /// Return the currently remembered references (`[anchor, previous]`).
    #[must_use]
    pub const fn refs(&self) -> [Option<TrackRef>; 2] {
        [self.anchor, self.previous]
    }

    /// Resolve a [`TrackRef`] to its current 2D position in `sketch`, returning
    /// `None` if the referenced entity no longer exists or is hidden.
    #[must_use]
    pub fn resolve(sketch: &Sketch, tr: TrackRef) -> Option<Vec2> {
        match tr {
            TrackRef::Point(idx) => {
                if !point_visible(sketch, idx) {
                    return None;
                }
                sketch.point(idx)
            }
            TrackRef::LineMidpoint(ci) => {
                if !curve_visible(sketch, ci) {
                    return None;
                }
                let CurveKind::Line { a, b } = sketch.curves.get(ci)?.kind else {
                    return None;
                };
                Some((sketch.point(a)? + sketch.point(b)?) * 0.5)
            }
            TrackRef::CurveCenter(ci) => {
                if !curve_visible(sketch, ci) {
                    return None;
                }
                curve_center(sketch, ci)
            }
        }
    }

    /// Promote `tr` into the most-recent `anchor` slot without dropping the
    /// other slot when re-hovering `previous`.
    fn remember(&mut self, tr: TrackRef) {
        if self.anchor == Some(tr) {
            return;
        }
        if self.previous == Some(tr) {
            std::mem::swap(&mut self.anchor, &mut self.previous);
            return;
        }
        self.previous = self.anchor.replace(tr);
    }

    /// Sketch point index associated with `tr` when an alignment constraint can
    /// directly reference a point (`Point` or `CurveCenter`).
    fn point_index(sketch: &Sketch, tr: TrackRef) -> Option<usize> {
        match tr {
            TrackRef::Point(idx) => (idx < sketch.points.len()).then_some(idx),
            TrackRef::CurveCenter(ci) => match sketch.curves.get(ci)?.kind {
                CurveKind::Circle { c, .. }
                | CurveKind::Arc { c, .. }
                | CurveKind::Ellipse { c, .. } => Some(c),
                _ => None,
            },
            TrackRef::LineMidpoint(_) => None,
        }
    }
}

/// Classification of a snap or inference badge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SnapKind {
    Origin,
    Point,
    Midpoint,
    Center,
    Quadrant,
    Intersection,
    TrackingCrossing,
    OnCurve,
    Horizontal,
    Vertical,
    Parallel,
    Perpendicular,
    Tangent,
    Extension,
    ThroughCenter,
    Grid,
}

impl SnapKind {
    /// Short badge label matching standard CAD inference glyphs.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Origin => "Orig",
            Self::Point => "Pt",
            Self::Midpoint => "Mid",
            Self::Center | Self::ThroughCenter => "Ctr",
            Self::Quadrant => "Quad",
            Self::Intersection => "X",
            Self::TrackingCrossing => "+",
            Self::OnCurve => "On",
            Self::Horizontal => "H",
            Self::Vertical => "V",
            Self::Parallel => "//",
            Self::Perpendicular => "\u{22a5}",
            Self::Tangent => "T",
            Self::Extension => "Ext",
            Self::Grid => "",
        }
    }
}

/// Visual style of a dashed snap or tracking guide segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GuideKind {
    Alignment,
    Tracking,
    Extension,
    Direction,
    Tangent,
}

/// A finite dashed guide segment in sketch coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnapGuide {
    pub from: Vec2,
    pub to: Vec2,
    pub kind: GuideKind,
}

/// A sketch entity highlighted as the source of an active snap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SnapHighlight {
    Point(Vec2),
    Curve(usize),
}

/// Parametric constraint suggested by an active snap upon commit/release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoConstraint {
    ReusePoint(usize),
    CoincidentPoints { moving: usize, target: usize },
    MidpointOfLine(usize),
    PointOnLine(usize),
    PointOnCircle(usize),
    HorizontalNewLine,
    VerticalNewLine,
    ParallelToLine(usize),
    PerpendicularToLine(usize),
    TangentToCurve(usize),
    CollinearExtension(usize),
    CenterOnNewLine(usize),
    AlignHorizontal(usize),
    AlignVertical(usize),
}

/// Complete snap evaluation result returned by [`SnapEngine::snap_draw`] and
/// [`SnapEngine::snap_drag`].
#[derive(Clone, Debug, PartialEq)]
pub struct SnapResult {
    pub pos: Vec2,
    pub primary: Option<SnapKind>,
    pub badges: Vec<SnapKind>,
    pub guides: Vec<SnapGuide>,
    pub highlights: Vec<SnapHighlight>,
    pub auto_constraints: Vec<AutoConstraint>,
    pub snapped_point: Option<usize>,
}

impl SnapResult {
    #[must_use]
    pub fn raw(pos: Vec2) -> Self {
        Self {
            pos,
            primary: None,
            badges: Vec::new(),
            guides: Vec::new(),
            highlights: Vec::new(),
            auto_constraints: Vec::new(),
            snapped_point: None,
        }
    }

    fn with_primary(pos: Vec2, primary: SnapKind) -> Self {
        let mut res = Self::raw(pos);
        res.primary = Some(primary);
        res.push_badge(primary);
        res
    }

    fn push_badge(&mut self, kind: SnapKind) {
        if !self.badges.contains(&kind) {
            self.badges.push(kind);
        }
    }

    fn push_guide(&mut self, from: Vec2, to: Vec2, kind: GuideKind) {
        if from.dist(to) <= 1.0e-9 {
            return;
        }
        let dup = self
            .guides
            .iter()
            .any(|g| g.kind == kind && g.from.dist(from) <= 1.0e-6 && g.to.dist(to) <= 1.0e-6);
        if !dup {
            self.guides.push(SnapGuide { from, to, kind });
        }
    }

    fn push_highlight(&mut self, h: SnapHighlight) {
        let dup = self.highlights.iter().any(|existing| match (existing, h) {
            (SnapHighlight::Curve(a), SnapHighlight::Curve(b)) => *a == b,
            (SnapHighlight::Point(a), SnapHighlight::Point(b)) => a.dist(b) <= 1.0e-6,
            _ => false,
        });
        if !dup {
            self.highlights.push(h);
        }
    }

    fn push_constraint(&mut self, c: AutoConstraint) {
        if !self.auto_constraints.contains(&c) {
            self.auto_constraints.push(c);
        }
    }
}

/// Stateful 2D sketch snapping and hover-wake tracking engine.
#[derive(Clone, Debug, Default)]
pub struct SnapEngine {
    pub tracking: TrackingMemory,
}

impl SnapEngine {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear hover-wake tracking memory.
    pub fn clear(&mut self) {
        self.tracking.clear();
    }

    /// Update hover-wake tracking for `cursor` and return active transient
    /// tracking guides.
    ///
    /// Wakes `CurveCenter` and `LineMidpoint` first, then `Point` (when
    /// `include_points` is true) within `wake_px * mm_per_px`. Projects `cursor`
    /// onto horizontal and vertical rays from both `anchor` and `previous`, and
    /// terminates both guides at their virtual crossing when within `wake_px`.
    pub fn update_tracking(
        &mut self,
        sketch: &Sketch,
        cursor: Vec2,
        include_points: bool,
        config: &SnapConfig,
    ) -> Vec<SnapGuide> {
        if !config.enabled
            || !config.track_recent
            || !cursor.is_finite()
            || !(config.mm_per_px > 0.0 && config.mm_per_px.is_finite())
        {
            return Vec::new();
        }

        if !include_points {
            for slot in [&mut self.tracking.anchor, &mut self.tracking.previous] {
                if matches!(slot, Some(TrackRef::Point(_))) {
                    *slot = None;
                }
            }
            if self.tracking.anchor.is_none() {
                self.tracking.anchor = self.tracking.previous.take();
            }
        }

        let wake_tol = config.wake_px * config.mm_per_px;
        let align_tol = config.align_px * config.mm_per_px;

        let mut nearest = wake_tol;
        let mut nearest_ref: Option<TrackRef> = None;

        // Centers and midpoints wake before plain points so a curve's center
        // or midpoint claims the wake over a coincident point.
        for (ci, curve) in sketch.curves.iter().enumerate() {
            if !curve_visible(sketch, ci) {
                continue;
            }
            let cand = match curve.kind {
                CurveKind::Circle { .. } | CurveKind::Arc { .. } | CurveKind::Ellipse { .. } => {
                    curve_center(sketch, ci).map(|p| (TrackRef::CurveCenter(ci), p))
                }
                CurveKind::Line { a, b } => sketch
                    .point(a)
                    .zip(sketch.point(b))
                    .map(|(pa, pb)| (TrackRef::LineMidpoint(ci), (pa + pb) * 0.5)),
                CurveKind::Spline { .. } => None,
            };
            if let Some((tr, pos)) = cand {
                let d = cursor.dist(pos);
                if d < nearest {
                    nearest = d;
                    nearest_ref = Some(tr);
                }
            }
        }

        if include_points {
            for (pi, pt) in sketch.points.iter().enumerate() {
                if is_origin(sketch, pi) || !point_visible(sketch, pi) {
                    continue;
                }
                let d = cursor.dist(pt.pos);
                if d < nearest {
                    nearest = d;
                    nearest_ref = Some(TrackRef::Point(pi));
                }
            }
        }

        if let Some(tr) = nearest_ref {
            self.tracking.remember(tr);
        }

        // Validate remembered references; drop stale entries.
        let anchor_pos =
            self.tracking.anchor.and_then(|r| TrackingMemory::resolve(sketch, r)).or_else(|| {
                self.tracking.anchor = self.tracking.previous.take();
                self.tracking.anchor.and_then(|r| TrackingMemory::resolve(sketch, r))
            });
        let Some(anchor) = anchor_pos else {
            self.tracking.clear();
            return Vec::new();
        };

        let prev_pos = self.tracking.previous.and_then(|r| TrackingMemory::resolve(sketch, r));
        if prev_pos.is_none() {
            self.tracking.previous = None;
        }

        let mut guides = Vec::new();

        // Near a virtual crossing of anchor + previous, terminate both guides
        // cleanly at the crossing point.
        if let Some(meeting) = self.tracking_crossing(sketch, cursor, wake_tol) {
            if anchor.dist(meeting.at) > wake_tol {
                guides.push(SnapGuide { from: anchor, to: meeting.at, kind: GuideKind::Tracking });
            }
            if let Some(prev) = prev_pos
                && prev.dist(meeting.at) > wake_tol
            {
                guides.push(SnapGuide { from: prev, to: meeting.at, kind: GuideKind::Tracking });
            }
            return guides;
        }

        for r in [Some(anchor), prev_pos].into_iter().flatten() {
            if let Some(end) = tracking_axis_projection(r, cursor, align_tol, wake_tol) {
                guides.push(SnapGuide { from: r, to: end, kind: GuideKind::Tracking });
            }
        }
        guides
    }

    /// Evaluate the full drawing-time snap and inference priority pipeline.
    #[must_use]
    pub fn snap_draw(
        &self,
        sketch: &Sketch,
        cursor: Vec2,
        mode: SnapToolMode<'_>,
        config: &SnapConfig,
    ) -> SnapResult {
        if !config.enabled
            || !cursor.is_finite()
            || !(config.mm_per_px > 0.0 && config.mm_per_px.is_finite())
        {
            return SnapResult::raw(cursor);
        }

        if let SnapToolMode::Drag { .. } = mode {
            return self
                .snap_drag(sketch, cursor, mode, config)
                .unwrap_or_else(|| SnapResult::raw(cursor));
        }

        let point_tol = config.point_px * config.mm_per_px;
        let curve_tol = config.curve_px * config.mm_per_px;
        let align_tol = config.align_px * config.mm_per_px;
        let wake_tol = config.wake_px * config.mm_per_px;

        let (prev, line_tool, arc_ends, own_points): (
            Option<Vec2>,
            bool,
            Option<(Vec2, Vec2)>,
            &[Vec2],
        ) = match mode {
            SnapToolMode::Point { own_points } => (None, false, None, own_points),
            SnapToolMode::Line { prev, own_points } => (Some(prev), true, None, own_points),
            SnapToolMode::ArcThreePoint { start, end } => (None, false, Some((start, end)), &[]),
            SnapToolMode::Drag { .. } => unreachable!(),
        };

        // 2. Shift midpoint-only mode: capture line midpoints with widened tolerance
        // and skip all other snaps/inferences.
        if config.midpoint_only {
            if let Some((ci, mid)) = nearest_line_midpoint(sketch, cursor, point_tol * 1.5) {
                let mut res = SnapResult::with_primary(mid, SnapKind::Midpoint);
                res.push_highlight(SnapHighlight::Curve(ci));
                res.push_highlight(SnapHighlight::Point(mid));
                res.push_constraint(AutoConstraint::MidpointOfLine(ci));
                return res;
            }
            return SnapResult::raw(cursor);
        }

        let align_targets = if config.align_points {
            self.collect_align_targets(sketch, own_points, arc_ends)
        } else {
            Vec::new()
        };

        // 3. Existing SketchPoint / Origin (distinguishing Origin, Center, Point).
        if let Some((pi, pt_pos, kind)) = nearest_sketch_point(sketch, cursor, point_tol) {
            let mut res = SnapResult::with_primary(pt_pos, kind);
            res.snapped_point = Some(pi);
            res.push_highlight(SnapHighlight::Point(pt_pos));
            res.push_constraint(AutoConstraint::ReusePoint(pi));
            enrich_locked_point(
                sketch,
                prev,
                line_tool,
                &align_targets,
                config.align_points,
                false,
                &mut res,
            );
            return res;
        }

        // 4. Curve-Curve Intersection (X).
        if let Some((q, ci, cj)) = nearest_curve_intersection(sketch, cursor, point_tol) {
            let mut res = SnapResult::with_primary(q, SnapKind::Intersection);
            res.push_highlight(SnapHighlight::Curve(ci));
            res.push_highlight(SnapHighlight::Curve(cj));
            res.push_highlight(SnapHighlight::Point(q));
            push_on_curve_constraint(&mut res, sketch, ci);
            push_on_curve_constraint(&mut res, sketch, cj);
            enrich_locked_point(
                sketch,
                prev,
                line_tool,
                &align_targets,
                config.align_points,
                true,
                &mut res,
            );
            return res;
        }

        // 5. Line Midpoint (Mid).
        if let Some((ci, mid)) = nearest_line_midpoint(sketch, cursor, point_tol) {
            let mut res = SnapResult::with_primary(mid, SnapKind::Midpoint);
            res.push_highlight(SnapHighlight::Curve(ci));
            res.push_highlight(SnapHighlight::Point(mid));
            res.push_constraint(AutoConstraint::MidpointOfLine(ci));
            enrich_locked_point(
                sketch,
                prev,
                line_tool,
                &align_targets,
                config.align_points,
                true,
                &mut res,
            );
            return res;
        }

        // 6. Circle / Arc Quadrant (0°/90°/180°/270°).
        if let Some((ci, quad)) = nearest_quadrant(sketch, cursor, point_tol) {
            let mut res = SnapResult::with_primary(quad, SnapKind::Quadrant);
            res.push_highlight(SnapHighlight::Curve(ci));
            res.push_highlight(SnapHighlight::Point(quad));
            res.push_constraint(AutoConstraint::PointOnCircle(ci));
            enrich_locked_point(
                sketch,
                prev,
                line_tool,
                &align_targets,
                config.align_points,
                true,
                &mut res,
            );
            return res;
        }

        // 7. Tracking Crossing (+ from tracking.anchor and tracking.previous).
        if config.track_recent
            && let Some(meeting) = self.tracking_crossing(sketch, cursor, wake_tol)
        {
            let mut res = SnapResult::with_primary(meeting.at, SnapKind::TrackingCrossing);
            if let Some((plumb_ref, plumb_pos)) = meeting.plumb {
                res.push_guide(plumb_pos, meeting.at, GuideKind::Tracking);
                res.push_highlight(SnapHighlight::Point(plumb_pos));
                if config.align_points {
                    res.push_badge(SnapKind::Vertical);
                    if let Some(pid) = TrackingMemory::point_index(sketch, plumb_ref) {
                        res.push_constraint(AutoConstraint::AlignVertical(pid));
                    }
                }
            }
            if let Some((level_ref, level_pos)) = meeting.level {
                res.push_guide(level_pos, meeting.at, GuideKind::Tracking);
                res.push_highlight(SnapHighlight::Point(level_pos));
                if config.align_points {
                    res.push_badge(SnapKind::Horizontal);
                    if let Some(pid) = TrackingMemory::point_index(sketch, level_ref) {
                        res.push_constraint(AutoConstraint::AlignHorizontal(pid));
                    }
                }
            }
            enrich_locked_point(sketch, prev, line_tool, &align_targets, false, false, &mut res);
            return res;
        }

        // 8. Line Locked Tangent (T+On) & Through-Center (Ctr) / 3-Point Arc Tangent & Center.
        if line_tool && let Some(pr) = prev {
            if let Some(inf) = infer_tangent(sketch, pr, cursor, align_tol)
                && inf.locked
            {
                let mut res = SnapResult::with_primary(inf.at, SnapKind::Tangent);
                res.push_badge(SnapKind::OnCurve);
                res.push_guide(inf.guide.0, inf.guide.1, GuideKind::Tangent);
                res.push_highlight(SnapHighlight::Curve(inf.curve));
                res.push_highlight(SnapHighlight::Point(inf.at));
                res.push_constraint(AutoConstraint::TangentToCurve(inf.curve));
                res.push_constraint(AutoConstraint::PointOnCircle(inf.curve));
                enrich_locked_point(
                    sketch,
                    prev,
                    line_tool,
                    &align_targets,
                    config.align_points,
                    true,
                    &mut res,
                );
                return res;
            }
            if let Some(inf) = infer_through_center(sketch, pr, cursor, align_tol)
                && inf.locked
            {
                let mut res = SnapResult::with_primary(inf.at, SnapKind::ThroughCenter);
                res.push_guide(inf.guide.0, inf.guide.1, GuideKind::Direction);
                res.push_highlight(SnapHighlight::Curve(inf.curve));
                if let Some(c_pos) = curve_center(sketch, inf.curve) {
                    res.push_highlight(SnapHighlight::Point(c_pos));
                }
                if let Some(cid) = inf.center_point {
                    res.snapped_point = Some(cid);
                    res.push_constraint(AutoConstraint::ReusePoint(cid));
                } else if inf.on_rim {
                    res.push_badge(SnapKind::OnCurve);
                    res.push_constraint(AutoConstraint::PointOnCircle(inf.curve));
                    res.push_constraint(AutoConstraint::CenterOnNewLine(inf.curve));
                }
                enrich_locked_point(
                    sketch,
                    prev,
                    line_tool,
                    &align_targets,
                    config.align_points,
                    true,
                    &mut res,
                );
                return res;
            }
        }

        if let Some((start, end)) = arc_ends {
            if let Some((ci, center, at)) = infer_arc_tangent(sketch, start, end, cursor, align_tol)
            {
                let mut res = SnapResult::with_primary(at, SnapKind::Tangent);
                res.push_guide(center, at, GuideKind::Tangent);
                res.push_highlight(SnapHighlight::Curve(ci));
                res.push_highlight(SnapHighlight::Point(at));
                res.push_constraint(AutoConstraint::TangentToCurve(ci));
                return res;
            }
            if let Some((pi, target_pt, center, at)) =
                infer_arc_center(sketch, start, end, cursor, align_tol)
            {
                let mut res = SnapResult::with_primary(at, SnapKind::Center);
                res.snapped_point = Some(pi);
                res.push_guide(center, at, GuideKind::Direction);
                res.push_highlight(SnapHighlight::Point(target_pt));
                return res;
            }
        }

        // Gather non-locked candidates for Steps 9..13.
        let best_on = nearest_on_curve(sketch, cursor, curve_tol);

        let axis_from_prev = (line_tool).then_some(prev).flatten().and_then(|pr| {
            let dx = (cursor.x - pr.x).abs();
            let dy = (cursor.y - pr.y).abs();
            if dy < align_tol && dx > align_tol {
                Some((SnapKind::Horizontal, pr, Vec2::new(1.0, 0.0)))
            } else if dx < align_tol && dy > align_tol {
                Some((SnapKind::Vertical, pr, Vec2::new(0.0, 1.0)))
            } else {
                None
            }
        });

        let (dir_inf, ext_inf) = if line_tool && let Some(pr) = prev {
            let d = infer_tangent(sketch, pr, cursor, align_tol)
                .filter(|i| !i.locked)
                .or_else(|| {
                    infer_through_center(sketch, pr, cursor, align_tol).filter(|i| !i.locked)
                })
                .or_else(|| infer_line_direction(sketch, pr, cursor, align_tol));
            let e = infer_line_extension(sketch, pr, cursor, align_tol);
            (d, e)
        } else {
            (None, None)
        };

        let (level, plumb) = if config.align_points {
            line_up(&align_targets, cursor, align_tol)
        } else {
            (None, None)
        };

        let snap_free_axis = |val: f64| -> f64 {
            if config.snap_to_grid && !sketch.view.no_snap {
                snap_axis_to_grid(val, config.grid_minor, config.grid_fine, point_tol * 0.5)
            } else {
                val
            }
        };

        // 9. On-Curve (On) + compound intersection with H/V, // / ⊥ / T / Ctr, Ext, or Align.
        if let Some((ci, q_on)) = best_on {
            if let Some((axis_kind, origin, dir)) = axis_from_prev
                && let Some(q) =
                    intersect_curve_with_line(sketch, ci, origin, dir, cursor, align_tol * 1.4)
            {
                let mut res = SnapResult::with_primary(q, axis_kind);
                res.push_badge(SnapKind::OnCurve);
                res.push_guide(origin, q, GuideKind::Direction);
                res.push_highlight(SnapHighlight::Curve(ci));
                res.push_highlight(SnapHighlight::Point(q));
                push_axis_line_constraint(&mut res, axis_kind);
                push_on_curve_constraint(&mut res, sketch, ci);
                enrich_locked_point(
                    sketch,
                    prev,
                    line_tool,
                    &align_targets,
                    config.align_points,
                    true,
                    &mut res,
                );
                return res;
            }
            if let Some(inf) = dir_inf
                && inf.curve != ci
                && let Some((origin, dir)) = inf.direction_ray(prev)
                && let Some(q) =
                    intersect_curve_with_line(sketch, ci, origin, dir, cursor, align_tol * 1.4)
            {
                let mut res = SnapResult::with_primary(q, inf.kind);
                apply_inference(&mut res, inf, q);
                res.push_badge(SnapKind::OnCurve);
                res.push_highlight(SnapHighlight::Curve(ci));
                res.push_highlight(SnapHighlight::Point(q));
                push_on_curve_constraint(&mut res, sketch, ci);
                enrich_locked_point(
                    sketch,
                    prev,
                    line_tool,
                    &align_targets,
                    config.align_points,
                    true,
                    &mut res,
                );
                return res;
            }
            if let Some(ext) = ext_inf
                && ext.curve != ci
                && let Some((origin, dir)) = ext.direction_ray(prev)
                && let Some(q) =
                    intersect_curve_with_line(sketch, ci, origin, dir, cursor, align_tol * 1.4)
                && (q - origin).dot(dir) > 1.0e-6
            {
                let mut res = SnapResult::with_primary(q, SnapKind::Extension);
                apply_inference(&mut res, ext, q);
                res.push_badge(SnapKind::OnCurve);
                res.push_highlight(SnapHighlight::Curve(ci));
                res.push_highlight(SnapHighlight::Point(q));
                push_on_curve_constraint(&mut res, sketch, ci);
                enrich_locked_point(
                    sketch,
                    prev,
                    line_tool,
                    &align_targets,
                    config.align_points,
                    true,
                    &mut res,
                );
                return res;
            }
            if let Some((q, target, align_kind)) =
                intersect_curve_with_align(sketch, ci, level, plumb, cursor, align_tol * 1.4)
            {
                let mut res = SnapResult::with_primary(q, align_kind);
                apply_align(&mut res, target, align_kind, q);
                res.push_badge(SnapKind::OnCurve);
                res.push_highlight(SnapHighlight::Curve(ci));
                res.push_highlight(SnapHighlight::Point(q));
                push_on_curve_constraint(&mut res, sketch, ci);
                enrich_locked_point(
                    sketch,
                    prev,
                    line_tool,
                    &align_targets,
                    config.align_points,
                    true,
                    &mut res,
                );
                return res;
            }

            let mut res = SnapResult::with_primary(q_on, SnapKind::OnCurve);
            res.push_highlight(SnapHighlight::Curve(ci));
            res.push_highlight(SnapHighlight::Point(q_on));
            push_on_curve_constraint(&mut res, sketch, ci);
            enrich_locked_point(
                sketch,
                prev,
                line_tool,
                &align_targets,
                config.align_points,
                true,
                &mut res,
            );
            return res;
        }

        // 10. H/V from `prev` (Line mode) + compound with Ext or orthogonal alignment,
        // else grid-snap free axis.
        if let Some((axis_kind, pr, axis_dir)) = axis_from_prev {
            if let Some(ext) = ext_inf
                && let Some((ext_origin, ext_dir)) = ext.direction_ray(prev)
                && let Some(q) = intersect_extension_ray(
                    pr,
                    axis_dir,
                    ext_origin,
                    ext_dir,
                    cursor,
                    align_tol * 1.4,
                )
            {
                let mut res = SnapResult::with_primary(q, axis_kind);
                res.push_guide(pr, q, GuideKind::Direction);
                push_axis_line_constraint(&mut res, axis_kind);
                apply_inference(&mut res, ext, q);
                enrich_locked_point(
                    sketch,
                    prev,
                    line_tool,
                    &align_targets,
                    config.align_points,
                    true,
                    &mut res,
                );
                return res;
            }

            let pos = match (axis_kind, plumb, level) {
                (SnapKind::Horizontal, Some(pl), _) => Vec2::new(pl.pos.x, pr.y),
                (SnapKind::Horizontal, None, _) => Vec2::new(snap_free_axis(cursor.x), pr.y),
                (SnapKind::Vertical, _, Some(lv)) => Vec2::new(pr.x, lv.pos.y),
                _ => Vec2::new(pr.x, snap_free_axis(cursor.y)),
            };
            let mut res = SnapResult::with_primary(pos, axis_kind);
            res.push_guide(pr, pos, GuideKind::Direction);
            push_axis_line_constraint(&mut res, axis_kind);
            if axis_kind == SnapKind::Horizontal
                && let Some(pl) = plumb
            {
                apply_align(&mut res, pl, SnapKind::Vertical, pos);
            } else if axis_kind == SnapKind::Vertical
                && let Some(lv) = level
            {
                apply_align(&mut res, lv, SnapKind::Horizontal, pos);
            }
            enrich_locked_point(
                sketch,
                prev,
                line_tool,
                &align_targets,
                config.align_points,
                true,
                &mut res,
            );
            return res;
        }

        // 11. Directional inference (//, ⊥, on-rim T, free Ctr) + compound with Ext or alignment.
        if let Some(inf) = dir_inf {
            let ray = inf.direction_ray(prev);
            if let (Some((origin, dir)), Some(ext)) = (ray, ext_inf)
                && ext.curve != inf.curve
                && let Some((ext_origin, ext_dir)) = ext.direction_ray(prev)
                && let Some(q) = intersect_extension_ray(
                    origin,
                    dir,
                    ext_origin,
                    ext_dir,
                    cursor,
                    align_tol * 1.4,
                )
            {
                let mut res = SnapResult::with_primary(q, inf.kind);
                apply_inference(&mut res, inf, q);
                apply_inference(&mut res, ext, q);
                enrich_locked_point(
                    sketch,
                    prev,
                    line_tool,
                    &align_targets,
                    config.align_points,
                    true,
                    &mut res,
                );
                return res;
            }
            if let Some((origin, dir)) = ray
                && let Some((q, target, align_kind)) = intersect_line_with_align(
                    origin,
                    dir,
                    false,
                    level,
                    plumb,
                    cursor,
                    align_tol * 1.2,
                )
            {
                let mut res = SnapResult::with_primary(q, inf.kind);
                apply_inference(&mut res, inf, q);
                apply_align(&mut res, target, align_kind, q);
                enrich_locked_point(
                    sketch,
                    prev,
                    line_tool,
                    &align_targets,
                    config.align_points,
                    true,
                    &mut res,
                );
                return res;
            }
            let mut res = SnapResult::with_primary(inf.at, inf.kind);
            apply_inference(&mut res, inf, inf.at);
            enrich_locked_point(
                sketch,
                prev,
                line_tool,
                &align_targets,
                config.align_points,
                true,
                &mut res,
            );
            return res;
        }

        // 12. Collinear / Edge Extension (Ext) past line ends + compound with alignment.
        if let Some(ext) = ext_inf {
            let (pos, align_hit) = match ext.direction_ray(prev).and_then(|(origin, dir)| {
                intersect_line_with_align(origin, dir, true, level, plumb, cursor, align_tol * 1.2)
            }) {
                Some((q, target, align_kind)) => (q, Some((target, align_kind))),
                None => (ext.at, None),
            };
            let mut res = SnapResult::with_primary(pos, SnapKind::Extension);
            apply_inference(&mut res, ext, pos);
            if let Some((target, align_kind)) = align_hit {
                apply_align(&mut res, target, align_kind, pos);
            }
            enrich_locked_point(
                sketch,
                prev,
                line_tool,
                &align_targets,
                config.align_points,
                true,
                &mut res,
            );
            return res;
        }

        // 13. Point-to-Point H/V alignment (H, V from tracked refs + sketch points + own_points).
        if level.is_some() || plumb.is_some() {
            let pos = Vec2::new(
                plumb.map_or_else(|| snap_free_axis(cursor.x), |pl| pl.pos.x),
                level.map_or_else(|| snap_free_axis(cursor.y), |lv| lv.pos.y),
            );
            let primary = if level.is_some() { SnapKind::Horizontal } else { SnapKind::Vertical };
            let mut res = SnapResult::with_primary(pos, primary);
            if let Some(lv) = level {
                apply_align(&mut res, lv, SnapKind::Horizontal, pos);
            }
            if let Some(pl) = plumb {
                apply_align(&mut res, pl, SnapKind::Vertical, pos);
            }
            return res;
        }

        // 14. Adaptive grid fallback.
        if config.snap_to_grid && !sketch.view.no_snap {
            let snapped = Vec2::new(snap_free_axis(cursor.x), snap_free_axis(cursor.y));
            return SnapResult::with_primary(snapped, SnapKind::Grid);
        }

        SnapResult::raw(cursor)
    }

    /// Evaluate drag-time snapping with two-pass cursor scoping.
    ///
    /// Priority: `Point` (`CoincidentPoints`) > `Midpoint` > `Tangent` >
    /// `OnCurve` > `Align` (visual H/V guide only, emitting no auto-constraints
    /// on release and skipping axes locked by driving constraints).
    #[must_use]
    pub fn snap_drag(
        &self,
        sketch: &Sketch,
        cursor: Vec2,
        mode: SnapToolMode<'_>,
        config: &SnapConfig,
    ) -> Option<SnapResult> {
        if !config.enabled
            || !cursor.is_finite()
            || !(config.mm_per_px > 0.0 && config.mm_per_px.is_finite())
        {
            return None;
        }
        let SnapToolMode::Drag { moving, exclude, dragged_curve, delta } = mode else {
            return None;
        };
        if moving.is_empty() && dragged_curve.is_none() {
            return None;
        }

        let point_tol = config.point_px * config.mm_per_px;
        let curve_tol = config.curve_px * config.mm_per_px;
        let align_tol = config.align_px * config.mm_per_px;
        let cursor_tol = config.cursor_scope_px * config.mm_per_px;

        let near_cursor = |pt: Vec2| pt.dist(cursor) <= cursor_tol;

        let targets: Vec<(usize, Vec2)> = sketch
            .points
            .iter()
            .enumerate()
            .filter(|&(i, _)| !exclude.contains(&i) && point_visible(sketch, i))
            .map(|(i, p)| (i, p.pos))
            .collect();

        let free_curves: Vec<usize> = (0..sketch.curves.len())
            .filter(|&ci| {
                curve_visible(sketch, ci)
                    && sketch
                        .curves
                        .get(ci)
                        .is_some_and(|cu| !exclude.iter().any(|&p| curve_uses_point(&cu.kind, p)))
            })
            .collect();

        let drag_pass = |filter_near: bool| -> Option<SnapResult> {
            let matches = |pt: Vec2| if filter_near { near_cursor(pt) } else { !near_cursor(pt) };

            // 1. Point (CoincidentPoints)
            let mut best_pt: Option<(f64, usize, usize, Vec2)> = None;
            for &(mi, p) in moving {
                if !matches(p) {
                    continue;
                }
                for &(ti, t) in &targets {
                    if already_coincident(sketch, mi, ti) {
                        continue;
                    }
                    let d = p.dist(t);
                    if d < point_tol && best_pt.is_none_or(|b| d < b.0) {
                        best_pt = Some((d, mi, ti, t));
                    }
                }
            }
            if let Some((_, mi, ti, t)) = best_pt {
                let kind = classify_point(sketch, ti);
                let mut res = SnapResult::with_primary(t, kind);
                res.snapped_point = Some(ti);
                res.push_highlight(SnapHighlight::Point(t));
                res.push_constraint(AutoConstraint::CoincidentPoints { moving: mi, target: ti });
                return Some(res);
            }

            // 2. Midpoint
            let mut best_mid: Option<(f64, usize, Vec2)> = None;
            for &(mi, p) in moving {
                if !matches(p) {
                    continue;
                }
                for &ci in &free_curves {
                    if already_midpoint(sketch, mi, ci) {
                        continue;
                    }
                    let CurveKind::Line { a, b } = sketch.curves[ci].kind else { continue };
                    let (Some(pa), Some(pb)) = (sketch.point(a), sketch.point(b)) else { continue };
                    let mid = (pa + pb) * 0.5;
                    let d = p.dist(mid);
                    if d < point_tol && best_mid.is_none_or(|b| d < b.0) {
                        best_mid = Some((d, ci, mid));
                    }
                }
            }
            if let Some((_, ci, mid)) = best_mid {
                let mut res = SnapResult::with_primary(mid, SnapKind::Midpoint);
                res.push_highlight(SnapHighlight::Curve(ci));
                res.push_highlight(SnapHighlight::Point(mid));
                res.push_constraint(AutoConstraint::MidpointOfLine(ci));
                return Some(res);
            }

            // 3. Tangent (near cursor only, when dragging a curve)
            if filter_near
                && let Some(dci) = dragged_curve
                && let Some(hit) =
                    find_tangent_drag(sketch, dci, cursor, delta, exclude, curve_tol, cursor_tol)
            {
                let mut res = SnapResult::with_primary(hit.at, SnapKind::Tangent);
                res.push_highlight(SnapHighlight::Curve(hit.target_curve));
                res.push_highlight(SnapHighlight::Point(hit.at));
                res.push_constraint(AutoConstraint::TangentToCurve(hit.target_curve));
                return Some(res);
            }

            // 4. OnCurve
            let mut best_on: Option<(f64, usize, Vec2)> = None;
            for &(mi, p) in moving {
                if !matches(p) {
                    continue;
                }
                for &ci in &free_curves {
                    if already_on_curve(sketch, mi, ci) {
                        continue;
                    }
                    let Some((d, q)) = curve_distance_and_projection(sketch, ci, p) else {
                        continue;
                    };
                    if d < curve_tol && best_on.is_none_or(|b| d < b.0) {
                        best_on = Some((d, ci, q));
                    }
                }
            }
            if let Some((_, ci, q)) = best_on {
                let mut res = SnapResult::with_primary(q, SnapKind::OnCurve);
                res.push_highlight(SnapHighlight::Curve(ci));
                res.push_highlight(SnapHighlight::Point(q));
                push_on_curve_constraint(&mut res, sketch, ci);
                return Some(res);
            }

            None
        };

        if let Some(hit) = drag_pass(true).or_else(|| drag_pass(false)) {
            return Some(hit);
        }

        // 5. Align (visual H/V guide only — no auto-constraints on release).
        if !config.align_points {
            return None;
        }
        let align_pass = |filter_near: bool| -> (
            Option<(f64, usize, Vec2, Vec2)>,
            Option<(f64, usize, Vec2, Vec2)>,
        ) {
            let matches = |pt: Vec2| if filter_near { near_cursor(pt) } else { !near_cursor(pt) };
            let mut hx: Option<(f64, usize, Vec2, Vec2)> = None;
            let mut vy: Option<(f64, usize, Vec2, Vec2)> = None;
            for &(mi, p) in moving {
                if !matches(p) {
                    continue;
                }
                let (x_locked, y_locked) = point_axis_constrained(sketch, mi, moving, exclude);
                for &(ti, t) in &targets {
                    let dx = (p.x - t.x).abs();
                    let dy = (p.y - t.y).abs();
                    if !y_locked
                        && !already_aligned_with(sketch, mi, ti, true)
                        && dy < align_tol
                        && dx > align_tol
                        && hx.is_none_or(|h| dy < h.0)
                    {
                        hx = Some((dy, mi, p, t));
                    }
                    if !x_locked
                        && !already_aligned_with(sketch, mi, ti, false)
                        && dx < align_tol
                        && dy > align_tol
                        && vy.is_none_or(|v| dx < v.0)
                    {
                        vy = Some((dx, mi, p, t));
                    }
                }
            }
            (hx, vy)
        };

        let (mut hx, mut vy) = align_pass(true);
        if hx.is_none() && vy.is_none() {
            (hx, vy) = align_pass(false);
        }

        let mut offset = Vec2::ZERO;
        let mut primary_mi = None;
        if let Some((_, mi, p, t)) = hx {
            offset.y = t.y - p.y;
            primary_mi = Some(mi);
        }
        if let Some((_, mi, p, t)) = vy {
            offset.x = t.x - p.x;
            primary_mi = primary_mi.or(Some(mi));
        }
        let mi = primary_mi?;
        let base_p = moving.iter().find(|&&(idx, _)| idx == mi).map_or(Vec2::ZERO, |&(_, p)| p);
        let at = base_p + offset;

        let primary = if hx.is_some() { SnapKind::Horizontal } else { SnapKind::Vertical };
        let mut res = SnapResult::with_primary(at, primary);
        if let Some((_, _, _, t)) = hx {
            res.push_badge(SnapKind::Horizontal);
            res.push_guide(t, Vec2::new(at.x, t.y), GuideKind::Alignment);
            res.push_highlight(SnapHighlight::Point(t));
        }
        if let Some((_, _, _, t)) = vy {
            res.push_badge(SnapKind::Vertical);
            res.push_guide(t, Vec2::new(t.x, at.y), GuideKind::Alignment);
            res.push_highlight(SnapHighlight::Point(t));
        }
        Some(res)
    }

    /// Compute the virtual crossing `(a.x, b.y)` or `(b.x, a.y)` of the two
    /// tracked references when within `tol` of `cursor`.
    fn tracking_crossing(&self, sketch: &Sketch, cursor: Vec2, tol: f64) -> Option<CrossingHit> {
        let ra = self.tracking.anchor?;
        let rb = self.tracking.previous?;
        let a = TrackingMemory::resolve(sketch, ra)?;
        let b = TrackingMemory::resolve(sketch, rb)?;
        if a.dist(b) < 1.0e-6 {
            return None;
        }
        let mut best: Option<(f64, CrossingHit)> = None;
        for ((plumb_ref, px), (level_ref, lx)) in [((ra, a), (rb, b)), ((rb, b), (ra, a))] {
            let at = Vec2::new(px.x, lx.y);
            if at.dist(a) < 1.0e-6 || at.dist(b) < 1.0e-6 {
                continue;
            }
            let d = cursor.dist(at);
            if d < tol && best.as_ref().is_none_or(|(bd, _)| d < *bd) {
                best = Some((
                    d,
                    CrossingHit { at, plumb: Some((plumb_ref, px)), level: Some((level_ref, lx)) },
                ));
            }
        }
        best.map(|(_, hit)| hit)
    }

    /// Build ordered alignment targets: tracked refs first, then all visible
    /// sketch points, then `own_points` (and arc endpoints if present).
    fn collect_align_targets(
        &self,
        sketch: &Sketch,
        own_points: &[Vec2],
        arc_ends: Option<(Vec2, Vec2)>,
    ) -> Vec<AlignTarget> {
        let mut out = Vec::new();
        for tr in self.tracking.refs().into_iter().flatten() {
            if let Some(pos) = TrackingMemory::resolve(sketch, tr) {
                out.push(AlignTarget {
                    point_idx: TrackingMemory::point_index(sketch, tr),
                    pos,
                    from_tracking: true,
                });
            }
        }
        for (pi, pt) in sketch.points.iter().enumerate() {
            if point_visible(sketch, pi) {
                out.push(AlignTarget { point_idx: Some(pi), pos: pt.pos, from_tracking: false });
            }
        }
        for &p in own_points {
            out.push(AlignTarget { point_idx: None, pos: p, from_tracking: false });
        }
        if let Some((start, end)) = arc_ends {
            out.push(AlignTarget { point_idx: None, pos: start, from_tracking: false });
            out.push(AlignTarget { point_idx: None, pos: end, from_tracking: false });
        }
        out
    }
}

/// Compute adaptive `(minor, fine)` grid steps in millimetres from the current
/// zoom scale `mm_per_px`, following a 1-2-5 sequence so minor grid lines stay
/// roughly 40–100 px apart and `fine = minor / 10.0`.
#[must_use]
pub fn adaptive_grid_step(mm_per_px: f64) -> (f64, f64) {
    if !(mm_per_px.is_finite() && mm_per_px > 0.0) {
        return (10.0, 1.0);
    }
    let min_mm = 40.0 * mm_per_px;
    let exp = min_mm.log10().floor();
    let pow10 = 10.0_f64.powf(exp);
    let norm = min_mm / pow10;
    let mult = if norm <= 1.0 + 1.0e-12 {
        1.0
    } else if norm <= 2.0 + 1.0e-12 {
        2.0
    } else if norm <= 5.0 + 1.0e-12 {
        5.0
    } else {
        10.0
    };
    let minor = mult * pow10;
    (minor, minor / 10.0)
}

// ============================================================================
// Internal geometry & inference helpers
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct CrossingHit {
    at: Vec2,
    plumb: Option<(TrackRef, Vec2)>,
    level: Option<(TrackRef, Vec2)>,
}

#[derive(Clone, Copy, Debug)]
struct AlignTarget {
    point_idx: Option<usize>,
    pos: Vec2,
    from_tracking: bool,
}

#[derive(Clone, Copy, Debug)]
struct CurveInference {
    kind: SnapKind,
    curve: usize,
    at: Vec2,
    dist: f64,
    guide: (Vec2, Vec2),
    locked: bool,
    on_rim: bool,
    center_point: Option<usize>,
}

impl CurveInference {
    fn direction_ray(&self, prev: Option<Vec2>) -> Option<(Vec2, Vec2)> {
        if self.locked {
            return None;
        }
        match self.kind {
            SnapKind::Parallel
            | SnapKind::Perpendicular
            | SnapKind::ThroughCenter
            | SnapKind::Tangent => {
                let pr = prev?;
                let dir = (self.at - pr).normalized()?;
                Some((pr, dir))
            }
            SnapKind::Extension => {
                let dir = (self.guide.1 - self.guide.0).normalized()?;
                Some((self.guide.0, dir))
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum AnalyticShape {
    Line { a: Vec2, b: Vec2 },
    Round { c: Vec2, r: f64, start: f64, sweep: f64 },
}

impl AnalyticShape {
    fn from_sketch(sketch: &Sketch, ci: usize) -> Option<Self> {
        let curve = sketch.curves.get(ci)?;
        match curve.kind {
            CurveKind::Line { a, b } => {
                let (pa, pb) = (sketch.point(a)?, sketch.point(b)?);
                (pa.dist(pb) > 1.0e-12).then_some(Self::Line { a: pa, b: pb })
            }
            CurveKind::Circle { c, r } => {
                let pc = sketch.point(c)?;
                (r > 1.0e-12 && r.is_finite()).then_some(Self::Round {
                    c: pc,
                    r,
                    start: 0.0,
                    sweep: TAU,
                })
            }
            CurveKind::Arc { c, a, b } => {
                let (pc, pa, pb) = (sketch.point(c)?, sketch.point(a)?, sketch.point(b)?);
                let r = pc.dist(pa);
                if !(r > 1.0e-12 && r.is_finite()) {
                    return None;
                }
                let start = norm_angle((pa.y - pc.y).atan2(pa.x - pc.x));
                let end = norm_angle((pb.y - pc.y).atan2(pb.x - pc.x));
                let mut sweep = norm_angle(end - start);
                if sweep <= 1.0e-9 {
                    sweep = TAU;
                }
                Some(Self::Round { c: pc, r, start, sweep })
            }
            _ => None,
        }
    }

    fn point(&self, t: f64) -> Vec2 {
        match *self {
            Self::Line { a, b } => a + (b - a) * t,
            Self::Round { c, r, start, .. } => {
                let ang = start + t;
                Vec2::new(c.x + r * ang.cos(), c.y + r * ang.sin())
            }
        }
    }

    fn param(&self, p: Vec2) -> f64 {
        match *self {
            Self::Line { a, b } => {
                let d = b - a;
                let l2 = d.length_sq();
                if l2 < 1.0e-24 { 0.0 } else { (p - a).dot(d) / l2 }
            }
            Self::Round { c, start, .. } => norm_angle((p.y - c.y).atan2(p.x - c.x) - start),
        }
    }

    fn project_bounded(&self, p: Vec2, infinite: bool) -> Vec2 {
        match *self {
            Self::Line { .. } => {
                let t = self.param(p);
                let t = if infinite { t } else { t.clamp(0.0, 1.0) };
                self.point(t)
            }
            Self::Round { c, r, sweep, .. } => {
                let u = (p - c).normalized().unwrap_or(Vec2::new(1.0, 0.0));
                if sweep >= TAU - 1.0e-9 {
                    return c + u * r;
                }
                let t = self.param(p);
                if t <= sweep {
                    c + u * r
                } else {
                    let p0 = self.point(0.0);
                    let p1 = self.point(sweep);
                    if p.dist(p0) <= p.dist(p1) { p0 } else { p1 }
                }
            }
        }
    }

    fn dist(&self, p: Vec2, infinite: bool) -> f64 {
        p.dist(self.project_bounded(p, infinite))
    }
}

fn perp(v: Vec2) -> Vec2 {
    Vec2::new(-v.y, v.x)
}

fn norm_angle(a: f64) -> f64 {
    a.rem_euclid(TAU)
}

fn is_origin(sketch: &Sketch, pi: usize) -> bool {
    pi == 0 && sketch.points.first().is_some_and(|p| p.id == "origin")
}

fn curve_visible(sketch: &Sketch, ci: usize) -> bool {
    sketch.curves.get(ci).is_some_and(|c| !(sketch.view.hide_construction && c.construction))
}

fn point_visible(sketch: &Sketch, pi: usize) -> bool {
    let Some(pt) = sketch.points.get(pi) else {
        return false;
    };
    if is_origin(sketch, pi) {
        return true;
    }
    if sketch.view.hide_construction && pt.construction {
        return false;
    }
    if !sketch.view.hide_points {
        return true;
    }
    // Even when standalone points are hidden, endpoints/centers of visible
    // curves remain snappable.
    sketch
        .curves
        .iter()
        .enumerate()
        .any(|(ci, c)| curve_visible(sketch, ci) && curve_uses_point(&c.kind, pi))
}

fn curve_uses_point(kind: &CurveKind, pi: usize) -> bool {
    match kind {
        CurveKind::Line { a, b } => *a == pi || *b == pi,
        CurveKind::Circle { c, .. } => *c == pi,
        CurveKind::Arc { c, a, b } => *c == pi || *a == pi || *b == pi,
        CurveKind::Ellipse { c, m, .. } => *c == pi || *m == pi,
        CurveKind::Spline { pts, .. } => pts.contains(&pi),
    }
}

fn curve_center(sketch: &Sketch, ci: usize) -> Option<Vec2> {
    match sketch.curves.get(ci)?.kind {
        CurveKind::Circle { c, .. } | CurveKind::Arc { c, .. } | CurveKind::Ellipse { c, .. } => {
            sketch.point(c)
        }
        _ => None,
    }
}

fn curve_center_index(sketch: &Sketch, ci: usize) -> Option<usize> {
    match sketch.curves.get(ci)?.kind {
        CurveKind::Circle { c, .. } | CurveKind::Arc { c, .. } | CurveKind::Ellipse { c, .. } => {
            Some(c)
        }
        _ => None,
    }
}

fn curve_radius(sketch: &Sketch, ci: usize) -> Option<f64> {
    match sketch.curves.get(ci)?.kind {
        CurveKind::Circle { r, .. } => (r > 1.0e-12 && r.is_finite()).then_some(r),
        CurveKind::Arc { c, a, .. } => {
            let r = sketch.point(c)?.dist(sketch.point(a)?);
            (r > 1.0e-12 && r.is_finite()).then_some(r)
        }
        _ => None,
    }
}

fn line_ends(sketch: &Sketch, ci: usize) -> Option<(Vec2, Vec2)> {
    match sketch.curves.get(ci)?.kind {
        CurveKind::Line { a, b } => Some((sketch.point(a)?, sketch.point(b)?)),
        _ => None,
    }
}

fn classify_point(sketch: &Sketch, pi: usize) -> SnapKind {
    if is_origin(sketch, pi) {
        return SnapKind::Origin;
    }
    let is_center = sketch.curves.iter().any(|c| {
        matches!(
            c.kind,
            CurveKind::Circle { c: ci, .. }
                | CurveKind::Arc { c: ci, .. }
                | CurveKind::Ellipse { c: ci, .. }
                if ci == pi
        )
    });
    if is_center { SnapKind::Center } else { SnapKind::Point }
}

fn nearest_sketch_point(
    sketch: &Sketch,
    cursor: Vec2,
    tol: f64,
) -> Option<(usize, Vec2, SnapKind)> {
    let mut best: Option<(f64, usize, Vec2, SnapKind)> = None;
    for (pi, pt) in sketch.points.iter().enumerate() {
        if !point_visible(sketch, pi) {
            continue;
        }
        let d = cursor.dist(pt.pos);
        if d < tol && best.is_none_or(|b| d < b.0) {
            best = Some((d, pi, pt.pos, classify_point(sketch, pi)));
        }
    }
    best.map(|(_, pi, pos, kind)| (pi, pos, kind))
}

fn nearest_line_midpoint(sketch: &Sketch, cursor: Vec2, tol: f64) -> Option<(usize, Vec2)> {
    let mut best: Option<(f64, usize, Vec2)> = None;
    for (ci, curve) in sketch.curves.iter().enumerate() {
        if !curve_visible(sketch, ci) {
            continue;
        }
        let CurveKind::Line { a, b } = curve.kind else { continue };
        let (Some(pa), Some(pb)) = (sketch.point(a), sketch.point(b)) else { continue };
        if pa.dist(pb) <= 1.0e-9 {
            continue;
        }
        let mid = (pa + pb) * 0.5;
        let d = cursor.dist(mid);
        if d < tol && best.is_none_or(|b| d < b.0) {
            best = Some((d, ci, mid));
        }
    }
    best.map(|(_, ci, mid)| (ci, mid))
}

fn nearest_quadrant(sketch: &Sketch, cursor: Vec2, tol: f64) -> Option<(usize, Vec2)> {
    const ANGLES: [f64; 4] = [0.0, FRAC_PI_2, PI, 3.0 * FRAC_PI_2];
    let mut best: Option<(f64, usize, Vec2)> = None;
    for (ci, _) in sketch.curves.iter().enumerate() {
        if !curve_visible(sketch, ci) {
            continue;
        }
        let Some(AnalyticShape::Round { c, r, start, sweep }) =
            AnalyticShape::from_sketch(sketch, ci)
        else {
            continue;
        };
        let full = sweep >= TAU - 1.0e-9;
        for ang in ANGLES {
            if !full {
                let off = norm_angle(ang - start);
                if off > sweep + 1.0e-6 && (TAU - off) > 1.0e-6 {
                    continue;
                }
            }
            let q = Vec2::new(c.x + r * ang.cos(), c.y + r * ang.sin());
            let d = cursor.dist(q);
            if d < tol && best.is_none_or(|b| d < b.0) {
                best = Some((d, ci, q));
            }
        }
    }
    best.map(|(_, ci, q)| (ci, q))
}

fn shape_intersections_within(x: &AnalyticShape, y: &AnalyticShape, tol: f64) -> Vec<Vec2> {
    match (*x, *y) {
        (AnalyticShape::Line { a, b }, AnalyticShape::Line { a: c, b: d }) => {
            let (r, s) = (b - a, d - c);
            let den = r.cross(s);
            if den.abs() < 1.0e-12 * r.length() * s.length() {
                return Vec::new();
            }
            let t = (c - a).cross(s) / den;
            vec![a + r * t]
        }
        (AnalyticShape::Line { a, b }, AnalyticShape::Round { c, r, .. })
        | (AnalyticShape::Round { c, r, .. }, AnalyticShape::Line { a, b }) => {
            let Some(dir) = (b - a).normalized() else { return Vec::new() };
            let foot = a + dir * (c - a).dot(dir);
            let dist = foot.dist(c);
            if dist > r + tol {
                return Vec::new();
            }
            let half = ((r - dist).max(0.0) * (r + dist)).sqrt();
            vec![foot - dir * half, foot + dir * half]
        }
        (AnalyticShape::Round { c: c1, r: r1, .. }, AnalyticShape::Round { c: c2, r: r2, .. }) => {
            let ((small, r), (large, radius)) =
                if r1 <= r2 { ((c1, r1), (c2, r2)) } else { ((c2, r2), (c1, r1)) };
            let delta = small - large;
            let dist = delta.length();
            if dist < 1.0e-12 || dist > radius + r + tol || dist < radius - r - tol {
                return Vec::new();
            }
            let u = delta * (1.0 / dist);
            let along = ((dist - r) * (dist + r) + radius * radius) / (2.0 * dist);
            let height = ((radius - along).max(0.0) * (radius + along).max(0.0)).sqrt();
            let foot = large + u * along.clamp(-radius, radius);
            let n = perp(u);
            vec![foot - n * height, foot + n * height]
        }
    }
}

fn nearest_curve_intersection(
    sketch: &Sketch,
    cursor: Vec2,
    tol: f64,
) -> Option<(Vec2, usize, usize)> {
    let mut candidates: Vec<(usize, AnalyticShape, bool)> = Vec::new();
    for (ci, curve) in sketch.curves.iter().enumerate() {
        if candidates.len() >= MAX_INTERSECTION_CANDIDATES {
            break;
        }
        if !curve_visible(sketch, ci) {
            continue;
        }
        let Some(sh) = AnalyticShape::from_sketch(sketch, ci) else { continue };
        if sh.dist(cursor, curve.infinite) <= tol {
            candidates.push((ci, sh, curve.infinite));
        }
    }

    let mut best: Option<(f64, Vec2, usize, usize)> = None;
    for i in 0..candidates.len() {
        for j in (i + 1)..candidates.len() {
            let (ia, sa, inf_a) = candidates[i];
            let (ib, sb, inf_b) = candidates[j];
            for q in shape_intersections_within(&sa, &sb, 1.0e-6) {
                if !q.is_finite()
                    || sa.dist(q, inf_a) > ON_CURVE_TOL
                    || sb.dist(q, inf_b) > ON_CURVE_TOL
                {
                    continue;
                }
                let d = q.dist(cursor);
                if d > tol {
                    continue;
                }
                // Skip crossings already occupied by an existing sketch point.
                if sketch.points.iter().any(|pt| pt.pos.dist(q) <= ON_CURVE_TOL) {
                    continue;
                }
                if best.is_none_or(|b| d < b.0) {
                    best = Some((d, q, ia, ib));
                }
            }
        }
    }
    best.map(|(_, q, ia, ib)| (q, ia, ib))
}

fn nearest_on_polyline(poly: &[Vec2], p: Vec2) -> Option<Vec2> {
    poly.windows(2)
        .map(|w| {
            let (a, b) = (w[0], w[1]);
            let ab = b - a;
            let l2 = ab.length_sq();
            let t = if l2 > 1.0e-24 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
            a + ab * t
        })
        .min_by(|x, y| x.dist(p).total_cmp(&y.dist(p)))
}

fn curve_distance_and_projection(sketch: &Sketch, ci: usize, p: Vec2) -> Option<(f64, Vec2)> {
    let curve = sketch.curves.get(ci)?;
    if let Some(sh) = AnalyticShape::from_sketch(sketch, ci) {
        let q = sh.project_bounded(p, curve.infinite);
        Some((p.dist(q), q))
    } else {
        let poly = sample_curve(sketch, ci, 64);
        let q = nearest_on_polyline(&poly, p)?;
        Some((p.dist(q), q))
    }
}

fn nearest_on_curve(sketch: &Sketch, cursor: Vec2, tol: f64) -> Option<(usize, Vec2)> {
    let mut best: Option<(f64, usize, Vec2)> = None;
    for ci in 0..sketch.curves.len() {
        if !curve_visible(sketch, ci) {
            continue;
        }
        let Some((d, q)) = curve_distance_and_projection(sketch, ci, cursor) else {
            continue;
        };
        if d < tol && best.is_none_or(|b| d < b.0) {
            best = Some((d, ci, q));
        }
    }
    best.map(|(_, ci, q)| (ci, q))
}

fn intersect_infinite_lines(p0: Vec2, d0: Vec2, p1: Vec2, d1: Vec2) -> Option<Vec2> {
    let u0 = d0.normalized()?;
    let u1 = d1.normalized()?;
    let den = u0.cross(u1);
    if den.abs() < 1.0e-12 {
        return None;
    }
    let t = (p1 - p0).cross(u1) / den;
    let q = p0 + u0 * t;
    q.is_finite().then_some(q)
}

fn intersect_extension_ray(
    origin: Vec2,
    dir: Vec2,
    ext_origin: Vec2,
    ext_dir: Vec2,
    near: Vec2,
    max_dist: f64,
) -> Option<Vec2> {
    let ext_u = ext_dir.normalized()?;
    let q = intersect_infinite_lines(origin, dir, ext_origin, ext_u)?;
    ((q - ext_origin).dot(ext_u) > 1.0e-6 && q.dist(near) <= max_dist).then_some(q)
}

fn intersect_curve_with_line(
    sketch: &Sketch,
    ci: usize,
    origin: Vec2,
    dir: Vec2,
    near: Vec2,
    max_dist: f64,
) -> Option<Vec2> {
    let u = dir.normalized()?;
    let line = AnalyticShape::Line { a: origin, b: origin + u };
    let mut best: Option<(f64, Vec2)> = None;
    let mut offer = |q: Vec2| {
        if q.is_finite() {
            let d = q.dist(near);
            if d <= max_dist && best.is_none_or(|b| d < b.0) {
                best = Some((d, q));
            }
        }
    };
    if let Some(sh) = AnalyticShape::from_sketch(sketch, ci) {
        let infinite = sketch.curves.get(ci).is_some_and(|c| c.infinite);
        for q in shape_intersections_within(&line, &sh, 1.0e-6) {
            if sh.dist(q, infinite) <= ON_CURVE_TOL {
                offer(q);
            }
        }
    } else {
        let poly = sample_curve(sketch, ci, 64);
        for w in poly.windows(2) {
            let seg = AnalyticShape::Line { a: w[0], b: w[1] };
            for q in shape_intersections_within(&line, &seg, 1.0e-6) {
                if seg.dist(q, false) <= ON_CURVE_TOL {
                    offer(q);
                }
            }
        }
    }
    best.map(|(_, q)| q)
}

fn intersect_curve_with_align(
    sketch: &Sketch,
    ci: usize,
    level: Option<AlignTarget>,
    plumb: Option<AlignTarget>,
    near: Vec2,
    max_dist: f64,
) -> Option<(Vec2, AlignTarget, SnapKind)> {
    let h = level.and_then(|t| {
        intersect_curve_with_line(sketch, ci, t.pos, Vec2::new(1.0, 0.0), near, max_dist)
            .map(|q| (q.dist(near), q, t, SnapKind::Horizontal))
    });
    let v = plumb.and_then(|t| {
        intersect_curve_with_line(sketch, ci, t.pos, Vec2::new(0.0, 1.0), near, max_dist)
            .map(|q| (q.dist(near), q, t, SnapKind::Vertical))
    });
    [h, v].into_iter().flatten().min_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, q, t, k)| (q, t, k))
}

fn intersect_line_with_align(
    origin: Vec2,
    dir: Vec2,
    require_forward: bool,
    level: Option<AlignTarget>,
    plumb: Option<AlignTarget>,
    near: Vec2,
    max_dist: f64,
) -> Option<(Vec2, AlignTarget, SnapKind)> {
    let h = level.and_then(|t| {
        intersect_infinite_lines(origin, dir, t.pos, Vec2::new(1.0, 0.0))
            .map(|q| (q, t, SnapKind::Horizontal))
    });
    let v = plumb.and_then(|t| {
        intersect_infinite_lines(origin, dir, t.pos, Vec2::new(0.0, 1.0))
            .map(|q| (q, t, SnapKind::Vertical))
    });
    [h, v]
        .into_iter()
        .flatten()
        .filter(|(q, _, _)| {
            (!require_forward || (*q - origin).dot(dir) > 1.0e-6) && q.dist(near) <= max_dist
        })
        .min_by(|a, b| a.0.dist(near).total_cmp(&b.0.dist(near)))
}

fn tracking_axis_projection(
    anchor: Vec2,
    cursor: Vec2,
    align_tol: f64,
    wake_tol: f64,
) -> Option<Vec2> {
    let mut best_off = align_tol;
    let mut best_end = None;
    for cand in [Vec2::new(cursor.x, anchor.y), Vec2::new(anchor.x, cursor.y)] {
        let off = cursor.dist(cand);
        let along = anchor.dist(cand);
        if along > wake_tol && off < best_off {
            best_off = off;
            best_end = Some(cand);
        }
    }
    best_end
}

fn line_up(
    targets: &[AlignTarget],
    cursor: Vec2,
    tol: f64,
) -> (Option<AlignTarget>, Option<AlignTarget>) {
    let mut level: Option<(f64, AlignTarget)> = None;
    let mut plumb: Option<(f64, AlignTarget)> = None;
    for &t in targets {
        let dx = (cursor.x - t.pos.x).abs();
        let dy = (cursor.y - t.pos.y).abs();
        if dy < tol && dx > tol && level.is_none_or(|l| dy < l.0) {
            level = Some((dy, t));
        }
        if dx < tol && dy > tol && plumb.is_none_or(|p| dx < p.0) {
            plumb = Some((dx, t));
        }
    }
    (level.map(|l| l.1), plumb.map(|p| p.1))
}

/// Infer tangent from `prev` to a circle or arc: either locked at an external
/// tangent point on the rim, or sliding along the rim tangent when `prev` lies
/// on the circle/arc itself.
fn infer_tangent(sketch: &Sketch, prev: Vec2, cursor: Vec2, tol: f64) -> Option<CurveInference> {
    let mut best: Option<CurveInference> = None;
    for (ci, curve) in sketch.curves.iter().enumerate() {
        if curve.construction
            || !matches!(curve.kind, CurveKind::Circle { .. } | CurveKind::Arc { .. })
        {
            continue;
        }
        let (Some(o), Some(r), Some(sh)) = (
            curve_center(sketch, ci),
            curve_radius(sketch, ci),
            AnalyticShape::from_sketch(sketch, ci),
        ) else {
            continue;
        };
        let d = prev.dist(o);
        // Starting on the rim: slide along the curve tangent at `prev`.
        if (d - r).abs() <= 1.0e-6 * r.max(1.0) {
            if sh.dist(prev, false) > 1.0e-5 {
                continue;
            }
            let Some(dir) = (prev - o).normalized().map(perp) else { continue };
            let along = (cursor - prev).dot(dir);
            let at = prev + dir * along;
            let e = at.dist(cursor);
            if along.abs() > tol && e < tol && best.is_none_or(|b| e < b.dist) {
                best = Some(CurveInference {
                    kind: SnapKind::Tangent,
                    curve: ci,
                    at,
                    dist: e,
                    guide: (prev, at),
                    locked: false,
                    on_rim: false,
                    center_point: None,
                });
            }
            continue;
        }
        if d <= r + 1.0e-9 {
            continue;
        }
        // External point: two exact tangent points on the circle/arc.
        let base = (prev.y - o.y).atan2(prev.x - o.x);
        let half = (r / d).clamp(-1.0, 1.0).acos();
        for sign in [-1.0, 1.0] {
            let ang = base + sign * half;
            let t = Vec2::new(o.x + r * ang.cos(), o.y + r * ang.sin());
            if sh.dist(t, false) > 1.0e-5 {
                continue;
            }
            let e = t.dist(cursor);
            if e < tol && best.is_none_or(|b| e < b.dist) {
                best = Some(CurveInference {
                    kind: SnapKind::Tangent,
                    curve: ci,
                    at: t,
                    dist: e,
                    guide: (prev, t),
                    locked: true,
                    on_rim: true,
                    center_point: None,
                });
            }
        }
    }
    best
}

/// Infer a radial line from `prev` passing through the center of a circle or arc.
fn infer_through_center(
    sketch: &Sketch,
    prev: Vec2,
    cursor: Vec2,
    tol: f64,
) -> Option<CurveInference> {
    let mut best: Option<CurveInference> = None;
    for (ci, curve) in sketch.curves.iter().enumerate() {
        if !curve_visible(sketch, ci)
            || !matches!(curve.kind, CurveKind::Circle { .. } | CurveKind::Arc { .. })
        {
            continue;
        }
        let (Some(o), Some(r), Some(sh)) = (
            curve_center(sketch, ci),
            curve_radius(sketch, ci),
            AnalyticShape::from_sketch(sketch, ci),
        ) else {
            continue;
        };
        let Some(dir) = (o - prev).normalized() else { continue };
        let off = (cursor - prev).cross(dir).abs();
        if off > tol {
            continue;
        }
        let along = (cursor - prev).dot(dir);
        if along < tol {
            continue;
        }
        let d = prev.dist(o);
        let past = along + tol >= d;
        let far = prev + dir * (d + r);
        let on_arc = sh.dist(far, false) < 1.0e-5;
        let near_curve = sh.dist(cursor, false) < tol * 0.8;
        let rim = near_curve && on_arc && past && far.dist(cursor) <= tol;
        let at_center = cursor.dist(o) <= tol;

        let (at, locked, on_rim, center_point) =
            if rim && (!at_center || far.dist(cursor) <= cursor.dist(o)) {
                (far, true, true, None)
            } else if at_center {
                (o, true, false, curve_center_index(sketch, ci))
            } else if past {
                let pt = prev + dir * along;
                if pt.dist(o) <= tol {
                    (o, true, false, curve_center_index(sketch, ci))
                } else {
                    (pt, false, false, None)
                }
            } else {
                continue;
            };

        if at.dist(prev) < 1.0e-6 {
            continue;
        }
        let dist = at.dist(cursor);
        if dist <= tol && best.is_none_or(|b| dist < b.dist) {
            best = Some(CurveInference {
                kind: SnapKind::ThroughCenter,
                curve: ci,
                at,
                dist,
                guide: (prev, at),
                locked,
                on_rim,
                center_point,
            });
        }
    }
    best
}

/// Infer parallel or perpendicular direction from existing non-axis sketch lines.
fn infer_line_direction(
    sketch: &Sketch,
    prev: Vec2,
    cursor: Vec2,
    tol: f64,
) -> Option<CurveInference> {
    let v = cursor - prev;
    if v.length() < tol * 2.0 {
        return None;
    }
    let mut best: Option<CurveInference> = None;
    for (ci, curve) in sketch.curves.iter().enumerate() {
        if (curve.construction && curve.link.is_none()) || !curve_visible(sketch, ci) {
            continue;
        }
        let Some((a, b)) = line_ends(sketch, ci) else { continue };
        let Some(dir) = (b - a).normalized() else { continue };
        // Axis-aligned lines are handled by H/V inference.
        let axis = dir.x.abs() < 1.0e-9 || dir.y.abs() < 1.0e-9;
        if axis {
            continue;
        }
        let touches = a.dist(prev) < 1.0e-9 || b.dist(prev) < 1.0e-9;
        for (kind, d) in [(SnapKind::Parallel, dir), (SnapKind::Perpendicular, perp(dir))] {
            if kind == SnapKind::Parallel && touches {
                continue;
            }
            let t = v.dot(d);
            let at = prev + d * t;
            let e = at.dist(cursor);
            if e < tol && best.is_none_or(|b| e < b.dist) {
                let sgn = if t < 0.0 { -1.0 } else { 1.0 };
                best = Some(CurveInference {
                    kind,
                    curve: ci,
                    at,
                    dist: e,
                    guide: (prev - d * (sgn * tol * 6.0), at + d * (sgn * tol * 6.0)),
                    locked: false,
                    on_rim: false,
                    center_point: None,
                });
            }
        }
    }
    best
}

/// Infer collinear extension past the endpoints of an existing sketch line.
fn infer_line_extension(
    sketch: &Sketch,
    prev: Vec2,
    cursor: Vec2,
    tol: f64,
) -> Option<CurveInference> {
    let v = cursor - prev;
    if v.length() < tol * 2.0 {
        return None;
    }
    let mut best: Option<CurveInference> = None;
    for (ci, curve) in sketch.curves.iter().enumerate() {
        if (curve.construction && curve.link.is_none()) || !curve_visible(sketch, ci) {
            continue;
        }
        let Some((a, b)) = line_ends(sketch, ci) else { continue };
        let Some(dir) = (b - a).normalized() else { continue };
        let touches = a.dist(prev) < 1.0e-9 || b.dist(prev) < 1.0e-9;
        if touches {
            continue;
        }
        let s = (cursor - a).dot(dir);
        let len = a.dist(b);
        if !(-tol..=len + tol).contains(&s) {
            let at = a + dir * s;
            let e = at.dist(cursor);
            if e < tol * 0.8 {
                let from = if s < 0.0 { a } else { b };
                let dist = e * 0.9;
                if best.is_none_or(|b| dist < b.dist) {
                    best = Some(CurveInference {
                        kind: SnapKind::Extension,
                        curve: ci,
                        at,
                        dist,
                        guide: (from, at),
                        locked: false,
                        on_rim: false,
                        center_point: None,
                    });
                }
            }
        }
    }
    best
}

fn leaving_directions(sketch: &Sketch, p: Vec2) -> Vec<(usize, Vec2)> {
    let eps = 1.0e-7 * (1.0 + p.length());
    let near = |q: Option<Vec2>| q.is_some_and(|q| q.dist(p) <= eps);
    let mut out = Vec::new();
    for (ci, curve) in sketch.curves.iter().enumerate() {
        if curve.construction || !curve_visible(sketch, ci) {
            continue;
        }
        match curve.kind {
            CurveKind::Line { a, b } => {
                if (near(sketch.point(a)) || near(sketch.point(b)))
                    && let Some((pa, pb)) = line_ends(sketch, ci)
                    && let Some(dir) = (pb - pa).normalized()
                {
                    out.push((ci, dir));
                }
            }
            CurveKind::Arc { c, a, b } => {
                let Some(o) = sketch.point(c) else { continue };
                let at_end = [a, b].into_iter().any(|pid| {
                    near(sketch.point(pid)) && sketch.point(pid).is_some_and(|q| q.dist(o) > 1.0e-9)
                });
                if at_end && let Some(dir) = (p - o).normalized().map(perp) {
                    out.push((ci, dir));
                }
            }
            _ => {}
        }
    }
    out
}

fn tangent_arc_center(from: Vec2, other: Vec2, dir: Vec2) -> Option<(Vec2, f64)> {
    let u = dir.normalized()?;
    let n = perp(u);
    let chord = other - from;
    let denom = n.dot(chord);
    if denom.abs() < 1.0e-12 {
        return None;
    }
    let t = 0.5 * chord.length_sq() / denom;
    let center = from + n * t;
    let r = center.dist(from);
    (center.is_finite() && r.is_finite() && r > 1.0e-9).then_some((center, r))
}

fn circumcenter(a: Vec2, b: Vec2, c: Vec2) -> Option<Vec2> {
    let d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y));
    if d.abs() < 1.0e-12 {
        return None;
    }
    let a2 = a.length_sq();
    let b2 = b.length_sq();
    let c2 = c.length_sq();
    let ux = (a2 * (b.y - c.y) + b2 * (c.y - a.y) + c2 * (a.y - b.y)) / d;
    let uy = (a2 * (c.x - b.x) + b2 * (a.x - c.x) + c2 * (b.x - a.x)) / d;
    let center = Vec2::new(ux, uy);
    center.is_finite().then_some(center)
}

fn bisector_center(start: Vec2, end: Vec2, p: Vec2) -> Option<Vec2> {
    let dir = (end - start).normalized()?;
    let n = perp(dir);
    let mid = (start + end) * 0.5;
    Some(mid + n * (p - mid).dot(n))
}

fn infer_arc_tangent(
    sketch: &Sketch,
    start: Vec2,
    end: Vec2,
    cursor: Vec2,
    tol: f64,
) -> Option<(usize, Vec2, Vec2)> {
    let mut best: Option<(f64, usize, Vec2, Vec2)> = None;
    for (from, other) in [(start, end), (end, start)] {
        for (ci, dir) in leaving_directions(sketch, from) {
            let Some((center, r)) = tangent_arc_center(from, other, dir) else { continue };
            let v = cursor - center;
            let d = v.length();
            if d <= 1.0e-12 {
                continue;
            }
            let at = center + v * (r / d);
            let off = (d - r).abs();
            if off < tol
                && at.dist(start) > tol
                && at.dist(end) > tol
                && best.is_none_or(|b| off < b.0)
            {
                best = Some((off, ci, center, at));
            }
        }
    }
    best.map(|(_, ci, center, at)| (ci, center, at))
}

fn infer_arc_center(
    sketch: &Sketch,
    start: Vec2,
    end: Vec2,
    cursor: Vec2,
    tol: f64,
) -> Option<(usize, Vec2, Vec2, Vec2)> {
    let now = circumcenter(start, cursor, end)?;
    let mut best: Option<(f64, usize, Vec2, Vec2, Vec2)> = None;
    for (pi, pt) in sketch.points.iter().enumerate() {
        if !point_visible(sketch, pi) {
            continue;
        }
        let off = now.dist(pt.pos);
        if !off.is_finite() || off >= tol || best.is_some_and(|b| off >= b.0) {
            continue;
        }
        let Some(center) = bisector_center(start, end, pt.pos) else { continue };
        let r = center.dist(start);
        let v = cursor - center;
        let d = v.length();
        if d <= 1.0e-12 || !r.is_finite() || r <= 1.0e-9 {
            continue;
        }
        let at = center + v * (r / d);
        if at.dist(start) > tol && at.dist(end) > tol {
            best = Some((off, pi, pt.pos, center, at));
        }
    }
    best.map(|(_, pi, target_pt, center, at)| (pi, target_pt, center, at))
}

/// Enrich a locked snap point `res.pos` with any compatible H/V, //, ⊥, T, Ext,
/// or point-to-point alignment badges and auto-constraints.
fn enrich_locked_point(
    sketch: &Sketch,
    prev: Option<Vec2>,
    line_tool: bool,
    align_targets: &[AlignTarget],
    align_points: bool,
    allow_align_constraints: bool,
    res: &mut SnapResult,
) {
    let p = res.pos;
    let mut axis = false;
    if line_tool && let Some(pr) = prev {
        let d = p - pr;
        let len = d.length();
        if len > 1.0e-6 {
            if d.y.abs() <= len * 1.0e-9 {
                res.push_badge(SnapKind::Horizontal);
                res.push_guide(pr, p, GuideKind::Direction);
                res.push_constraint(AutoConstraint::HorizontalNewLine);
                axis = true;
            } else if d.x.abs() <= len * 1.0e-9 {
                res.push_badge(SnapKind::Vertical);
                res.push_guide(pr, p, GuideKind::Direction);
                res.push_constraint(AutoConstraint::VerticalNewLine);
                axis = true;
            }

            let has_dir = res.badges.iter().any(|k| {
                matches!(
                    k,
                    SnapKind::Parallel
                        | SnapKind::Perpendicular
                        | SnapKind::Tangent
                        | SnapKind::ThroughCenter
                )
            });
            let has_ext = res.badges.contains(&SnapKind::Extension);
            let dir_cand = if !has_dir {
                infer_tangent(sketch, pr, p, 1.0e-4)
                    .or_else(|| infer_through_center(sketch, pr, p, 1.0e-4))
                    .or_else(|| {
                        (!axis).then(|| infer_line_direction(sketch, pr, p, 1.0e-4)).flatten()
                    })
            } else {
                None
            };
            let ext_cand =
                (!has_ext).then(|| infer_line_extension(sketch, pr, p, 1.0e-4)).flatten();

            for inf in [dir_cand, ext_cand].into_iter().flatten() {
                if inf.at.dist(p) <= 1.0e-4 {
                    apply_inference(res, inf, p);
                }
            }
        }
    }

    if align_points {
        let other: Vec<AlignTarget> = align_targets
            .iter()
            .copied()
            .filter(|t| t.pos.dist(p) > 1.0e-6 && prev.is_none_or(|pr| t.pos.dist(pr) > 1.0e-6))
            .collect();
        let (level, plumb) = line_up(&other, p, 1.0e-4);
        if let Some(lv) = level
            && (p.y - lv.pos.y).abs() <= 1.0e-6
        {
            res.push_badge(SnapKind::Horizontal);
            res.push_highlight(SnapHighlight::Point(lv.pos));
            let gk = if lv.from_tracking { GuideKind::Tracking } else { GuideKind::Alignment };
            res.push_guide(lv.pos, p, gk);
            if allow_align_constraints && let Some(pid) = lv.point_idx {
                res.push_constraint(AutoConstraint::AlignHorizontal(pid));
            }
        }
        if let Some(pl) = plumb
            && (p.x - pl.pos.x).abs() <= 1.0e-6
        {
            res.push_badge(SnapKind::Vertical);
            res.push_highlight(SnapHighlight::Point(pl.pos));
            let gk = if pl.from_tracking { GuideKind::Tracking } else { GuideKind::Alignment };
            res.push_guide(pl.pos, p, gk);
            if allow_align_constraints && let Some(pid) = pl.point_idx {
                res.push_constraint(AutoConstraint::AlignVertical(pid));
            }
        }
    }
}

fn apply_inference(res: &mut SnapResult, inf: CurveInference, at: Vec2) {
    res.push_badge(inf.kind);
    res.push_highlight(SnapHighlight::Curve(inf.curve));
    let gk = match inf.kind {
        SnapKind::Extension => GuideKind::Extension,
        SnapKind::Tangent => GuideKind::Tangent,
        _ => GuideKind::Direction,
    };
    res.push_guide(inf.guide.0, at, gk);
    match inf.kind {
        SnapKind::Parallel => res.push_constraint(AutoConstraint::ParallelToLine(inf.curve)),
        SnapKind::Perpendicular => {
            res.push_constraint(AutoConstraint::PerpendicularToLine(inf.curve));
        }
        SnapKind::Tangent => res.push_constraint(AutoConstraint::TangentToCurve(inf.curve)),
        SnapKind::Extension => res.push_constraint(AutoConstraint::CollinearExtension(inf.curve)),
        SnapKind::ThroughCenter => res.push_constraint(AutoConstraint::CenterOnNewLine(inf.curve)),
        _ => {}
    }
}

fn apply_align(res: &mut SnapResult, target: AlignTarget, kind: SnapKind, at: Vec2) {
    res.push_badge(kind);
    res.push_highlight(SnapHighlight::Point(target.pos));
    let gk = if target.from_tracking { GuideKind::Tracking } else { GuideKind::Alignment };
    res.push_guide(target.pos, at, gk);
    if let Some(pid) = target.point_idx {
        match kind {
            SnapKind::Horizontal => res.push_constraint(AutoConstraint::AlignHorizontal(pid)),
            SnapKind::Vertical => res.push_constraint(AutoConstraint::AlignVertical(pid)),
            _ => {}
        }
    }
}

fn push_axis_line_constraint(res: &mut SnapResult, kind: SnapKind) {
    match kind {
        SnapKind::Horizontal => res.push_constraint(AutoConstraint::HorizontalNewLine),
        SnapKind::Vertical => res.push_constraint(AutoConstraint::VerticalNewLine),
        _ => {}
    }
}

fn push_on_curve_constraint(res: &mut SnapResult, sketch: &Sketch, ci: usize) {
    match sketch.curves.get(ci).map(|c| &c.kind) {
        Some(CurveKind::Line { .. }) => res.push_constraint(AutoConstraint::PointOnLine(ci)),
        Some(CurveKind::Circle { .. } | CurveKind::Arc { .. }) => {
            res.push_constraint(AutoConstraint::PointOnCircle(ci));
        }
        _ => {}
    }
}

fn snap_axis_to_grid(val: f64, minor: f64, fine: f64, minor_tol: f64) -> f64 {
    if minor > 0.0 && minor.is_finite() {
        let m = (val / minor).round() * minor;
        if (val - m).abs() <= minor_tol {
            return m;
        }
    }
    if fine > 0.0 && fine.is_finite() {
        return (val / fine).round() * fine;
    }
    if minor > 0.0 && minor.is_finite() {
        return (val / minor).round() * minor;
    }
    val
}

// ============================================================================
// Drag-time constraint & tangent helpers
// ============================================================================

fn already_coincident(sketch: &Sketch, mi: usize, ti: usize) -> bool {
    mi == ti
        || sketch.constraints.iter().any(|c| {
            matches!(
                c.kind,
                ConstraintKind::Coincident { a, b } if (a == mi && b == ti) || (a == ti && b == mi)
            )
        })
}

fn already_midpoint(sketch: &Sketch, mi: usize, ci: usize) -> bool {
    sketch
        .constraints
        .iter()
        .any(|c| matches!(c.kind, ConstraintKind::Midpoint { p, l } if p == mi && l == ci))
}

fn already_on_curve(sketch: &Sketch, mi: usize, ci: usize) -> bool {
    sketch.constraints.iter().any(|c| {
        matches!(
            c.kind,
            ConstraintKind::PointOnLine { p, l } | ConstraintKind::Midpoint { p, l }
                if p == mi && l == ci
        )
    })
}

fn already_tangent(sketch: &Sketch, c1: usize, c2: usize) -> bool {
    c1 == c2
        || sketch.constraints.iter().any(|c| {
            matches!(
                c.kind,
                ConstraintKind::Tangent { a, b } if (a == c1 && b == c2) || (a == c2 && b == c1)
            )
        })
}

fn point_axis_constrained(
    sketch: &Sketch,
    mi: usize,
    moving: &[(usize, Vec2)],
    exclude: &[usize],
) -> (bool, bool) {
    let is_moving = |pt: usize| moving.iter().any(|&(m, _)| m == pt);
    let mut x_locked = false;
    let mut y_locked = false;
    for c in &sketch.constraints {
        if c.driven {
            continue;
        }
        match c.kind {
            ConstraintKind::Fix { p } if p == mi => return (true, true),
            ConstraintKind::PointOnLine { p, l } | ConstraintKind::Midpoint { p, l } if p == mi => {
                let moves_with_drag = sketch
                    .curves
                    .get(l)
                    .is_some_and(|cu| cu.kind.point_ids().iter().all(|pt| exclude.contains(pt)));
                if !moves_with_drag {
                    return (true, true);
                }
            }
            ConstraintKind::PointOnCircle { p, c: ci } if p == mi => {
                let moves_with_drag = sketch
                    .curves
                    .get(ci)
                    .is_some_and(|cu| cu.kind.point_ids().iter().all(|pt| exclude.contains(pt)));
                if !moves_with_drag {
                    return (true, true);
                }
            }
            ConstraintKind::Horizontal { l } => {
                if let Some(CurveKind::Line { a, b }) = sketch.curves.get(l).map(|cu| &cu.kind)
                    && ((*a == mi && !is_moving(*b)) || (*b == mi && !is_moving(*a)))
                {
                    y_locked = true;
                }
            }
            ConstraintKind::Vertical { l } => {
                if let Some(CurveKind::Line { a, b }) = sketch.curves.get(l).map(|cu| &cu.kind)
                    && ((*a == mi && !is_moving(*b)) || (*b == mi && !is_moving(*a)))
                {
                    x_locked = true;
                }
            }
            ConstraintKind::HorizontalPoints { a, b } => {
                if (a == mi && !is_moving(b)) || (b == mi && !is_moving(a)) {
                    y_locked = true;
                }
            }
            ConstraintKind::VerticalPoints { a, b } => {
                if (a == mi && !is_moving(b)) || (b == mi && !is_moving(a)) {
                    x_locked = true;
                }
            }
            _ => {}
        }
    }
    (x_locked, y_locked)
}

fn already_aligned_with(sketch: &Sketch, mi: usize, ti: usize, horizontal: bool) -> bool {
    sketch.constraints.iter().any(|c| {
        if c.driven {
            return false;
        }
        match c.kind {
            ConstraintKind::Horizontal { l } if horizontal => matches!(
                sketch.curves.get(l).map(|cu| &cu.kind),
                Some(CurveKind::Line { a, b }) if (*a == mi && *b == ti) || (*a == ti && *b == mi)
            ),
            ConstraintKind::Vertical { l } if !horizontal => matches!(
                sketch.curves.get(l).map(|cu| &cu.kind),
                Some(CurveKind::Line { a, b }) if (*a == mi && *b == ti) || (*a == ti && *b == mi)
            ),
            ConstraintKind::HorizontalPoints { a, b } if horizontal => {
                (a == mi && b == ti) || (a == ti && b == mi)
            }
            ConstraintKind::VerticalPoints { a, b } if !horizontal => {
                (a == mi && b == ti) || (a == ti && b == mi)
            }
            _ => false,
        }
    })
}

fn point_on_segment_within(a: Vec2, b: Vec2, p: Vec2, margin: f64) -> bool {
    let Some(dir) = (b - a).normalized() else { return false };
    let len = a.dist(b);
    let s = (p - a).dot(dir);
    s >= -margin && s <= len + margin
}

struct TangentDragHit {
    target_curve: usize,
    at: Vec2,
    gap: f64,
}

fn find_tangent_drag(
    sketch: &Sketch,
    dragged_ci: usize,
    cursor: Vec2,
    delta: Vec2,
    exclude: &[usize],
    curve_tol: f64,
    cursor_tol: f64,
) -> Option<TangentDragHit> {
    let dragged_curve = sketch.curves.get(dragged_ci)?;
    let mut best: Option<TangentDragHit> = None;
    let mut offer = |hit: TangentDragHit| {
        if best.as_ref().is_none_or(|b| hit.gap < b.gap) {
            best = Some(hit);
        }
    };

    match dragged_curve.kind {
        CurveKind::Line { a, b } => {
            let (pa, pb) = (sketch.point(a)?, sketch.point(b)?);
            let (a_m, b_m) = (pa + delta, pb + delta);
            let dir = (b_m - a_m).normalized()?;
            let n = perp(dir);
            for (ci, cu) in sketch.curves.iter().enumerate() {
                if ci == dragged_ci
                    || !curve_visible(sketch, ci)
                    || !matches!(cu.kind, CurveKind::Circle { .. } | CurveKind::Arc { .. })
                    || exclude.iter().any(|&p| curve_uses_point(&cu.kind, p))
                    || already_tangent(sketch, dragged_ci, ci)
                {
                    continue;
                }
                let (Some(o), Some(r)) = (curve_center(sketch, ci), curve_radius(sketch, ci))
                else {
                    continue;
                };
                if r <= 1.0e-6 {
                    continue;
                }
                let sd = (o - a_m).dot(n);
                if sd.abs() <= 1.0e-6 {
                    continue;
                }
                let gap = (sd.abs() - r).abs();
                if gap >= curve_tol {
                    continue;
                }
                let tan_pt = o - n * (sd.signum() * r);
                let foot = o - n * sd;
                let on_arc = AnalyticShape::from_sketch(sketch, ci)
                    .is_none_or(|sh| sh.dist(tan_pt, false) < ON_CURVE_TOL);
                if !on_arc || tan_pt.dist(cursor) > cursor_tol {
                    continue;
                }
                let offset = tan_pt - foot;
                if !point_on_segment_within(a_m + offset, b_m + offset, tan_pt, curve_tol) {
                    continue;
                }
                offer(TangentDragHit { target_curve: ci, at: tan_pt, gap });
            }
        }
        CurveKind::Circle { .. } | CurveKind::Arc { .. } => {
            let o = curve_center(sketch, dragged_ci)?;
            let r_new = cursor.dist(o);
            for (ci, cu) in sketch.curves.iter().enumerate() {
                if ci == dragged_ci
                    || !curve_visible(sketch, ci)
                    || exclude.iter().any(|&p| curve_uses_point(&cu.kind, p))
                    || already_tangent(sketch, dragged_ci, ci)
                {
                    continue;
                }
                match cu.kind {
                    CurveKind::Line { a, b } => {
                        let (Some(pa), Some(pb)) = (sketch.point(a), sketch.point(b)) else {
                            continue;
                        };
                        let Some(dir) = (pb - pa).normalized() else { continue };
                        let n = perp(dir);
                        let sd = (o - pa).dot(n);
                        let r_tan = sd.abs();
                        let gap = (r_new - r_tan).abs();
                        if r_tan <= 1.0e-6 || gap >= curve_tol {
                            continue;
                        }
                        let foot = o - n * sd;
                        if !point_on_segment_within(pa, pb, foot, curve_tol)
                            || foot.dist(cursor) > cursor_tol
                        {
                            continue;
                        }
                        offer(TangentDragHit { target_curve: ci, at: foot, gap });
                    }
                    CurveKind::Circle { .. } | CurveKind::Arc { .. } => {
                        let (Some(o2), Some(r2)) =
                            (curve_center(sketch, ci), curve_radius(sketch, ci))
                        else {
                            continue;
                        };
                        let d_c = o.dist(o2);
                        if r2 <= 1.0e-6 || d_c <= 1.0e-6 {
                            continue;
                        }
                        let u = (o2 - o) * (1.0 / d_c);
                        for (r_tan, tan_pt) in [
                            (d_c - r2, o2 - u * r2),
                            (d_c + r2, o2 + u * r2),
                            (r2 - d_c, o2 - u * r2),
                        ] {
                            if r_tan <= 1.0e-6 {
                                continue;
                            }
                            let gap = (r_new - r_tan).abs();
                            if gap >= curve_tol || tan_pt.dist(cursor) > cursor_tol {
                                continue;
                            }
                            let on_arc = AnalyticShape::from_sketch(sketch, ci)
                                .is_none_or(|sh| sh.dist(tan_pt, false) < ON_CURVE_TOL);
                            if !on_arc {
                                continue;
                            }
                            offer(TangentDragHit { target_curve: ci, at: tan_pt, gap });
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    best
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> SnapConfig {
        SnapConfig {
            mm_per_px: 0.1, // point_tol = 0.8mm, curve_tol = 0.6mm, align_tol = 0.7mm
            ..SnapConfig::default()
        }
    }

    #[test]
    fn endpoint_and_origin_snap_emit_reuse_point() {
        let mut sk = Sketch::new();
        let l1 = sk.add_line(Vec2::new(10.0, 0.0), Vec2::new(30.0, 0.0), None, None, None).unwrap();
        let CurveKind::Line { a, b } = sk.curves[l1].kind else { panic!("line") };
        let engine = SnapEngine::new();
        let c = cfg();

        // Origin snap
        let res_orig = engine.snap_draw(
            &sk,
            Vec2::new(0.2, -0.3),
            SnapToolMode::Point { own_points: &[] },
            &c,
        );
        assert_eq!(res_orig.primary, Some(SnapKind::Origin));
        assert_eq!(res_orig.pos, Vec2::ZERO);
        assert_eq!(res_orig.snapped_point, Some(0));
        assert!(res_orig.auto_constraints.contains(&AutoConstraint::ReusePoint(0)));

        // Endpoint snap
        let res_pt = engine.snap_draw(
            &sk,
            Vec2::new(10.3, 0.2),
            SnapToolMode::Point { own_points: &[] },
            &c,
        );
        assert_eq!(res_pt.primary, Some(SnapKind::Point));
        assert_eq!(res_pt.pos, Vec2::new(10.0, 0.0));
        assert_eq!(res_pt.snapped_point, Some(a));
        assert!(res_pt.auto_constraints.contains(&AutoConstraint::ReusePoint(a)));

        let res_end = engine.snap_draw(
            &sk,
            Vec2::new(29.8, -0.2),
            SnapToolMode::Point { own_points: &[] },
            &c,
        );
        assert_eq!(res_end.snapped_point, Some(b));
    }

    #[test]
    fn midpoint_snap_and_shift_midpoint_only_mode() {
        let mut sk = Sketch::new();
        let l1 = sk.add_line(Vec2::new(0.0, 0.0), Vec2::new(20.0, 0.0), None, None, None).unwrap();
        let engine = SnapEngine::new();
        let c = cfg();

        let res = engine.snap_draw(
            &sk,
            Vec2::new(10.2, 0.3),
            SnapToolMode::Point { own_points: &[] },
            &c,
        );
        assert_eq!(res.primary, Some(SnapKind::Midpoint));
        assert!(res.pos.dist(Vec2::new(10.0, 0.0)) < 1.0e-9);
        assert!(res.auto_constraints.contains(&AutoConstraint::MidpointOfLine(l1)));

        // Shift midpoint_only widens capture (1.5 * 0.8 = 1.2mm) and ignores endpoints.
        let mut shift_cfg = c;
        shift_cfg.midpoint_only = true;
        let widened = engine.snap_draw(
            &sk,
            Vec2::new(10.0, 1.0),
            SnapToolMode::Point { own_points: &[] },
            &shift_cfg,
        );
        assert_eq!(widened.primary, Some(SnapKind::Midpoint));
        assert!(widened.pos.dist(Vec2::new(10.0, 0.0)) < 1.0e-9);

        // Near endpoint (20, 0) with midpoint_only -> no snap (returns raw cursor).
        let near_end = engine.snap_draw(
            &sk,
            Vec2::new(20.1, 0.1),
            SnapToolMode::Point { own_points: &[] },
            &shift_cfg,
        );
        assert_eq!(near_end.primary, None);
        assert_eq!(near_end.pos, Vec2::new(20.1, 0.1));
    }

    #[test]
    fn circle_and_arc_center_and_quadrant_snaps() {
        let mut sk = Sketch::new();
        let c1 = sk.add_circle(Vec2::new(20.0, 10.0), 10.0, None, None).unwrap();
        let a1 = sk
            .add_arc(
                Vec2::new(-20.0, 0.0),
                Vec2::new(-10.0, 0.0),  // 0°
                Vec2::new(-20.0, 10.0), // 90°
                [None; 3],
                None,
            )
            .unwrap();
        let engine = SnapEngine::new();
        let c = cfg();

        // Circle center
        let ctr = engine.snap_draw(
            &sk,
            Vec2::new(20.2, 10.1),
            SnapToolMode::Point { own_points: &[] },
            &c,
        );
        assert_eq!(ctr.primary, Some(SnapKind::Center));
        assert!(ctr.pos.dist(Vec2::new(20.0, 10.0)) < 1.0e-9);

        // Circle top quadrant (90°)
        let quad = engine.snap_draw(
            &sk,
            Vec2::new(20.1, 19.7),
            SnapToolMode::Point { own_points: &[] },
            &c,
        );
        assert_eq!(quad.primary, Some(SnapKind::Quadrant));
        assert!(quad.pos.dist(Vec2::new(20.0, 20.0)) < 1.0e-9);
        assert!(quad.auto_constraints.contains(&AutoConstraint::PointOnCircle(c1)));

        // Arc misses 180° quadrant (-30, 0) because sweep is only 0°..90°
        let missed = engine.snap_draw(
            &sk,
            Vec2::new(-30.1, 0.1),
            SnapToolMode::Point { own_points: &[] },
            &c,
        );
        assert_ne!(missed.primary, Some(SnapKind::Quadrant));
        let _ = a1;
    }

    #[test]
    fn curve_curve_intersection_line_line_and_line_circle() {
        let mut sk = Sketch::new();
        let l1 = sk.add_line(Vec2::new(0.0, 0.0), Vec2::new(20.0, 20.0), None, None, None).unwrap();
        let l2 = sk.add_line(Vec2::new(0.0, 20.0), Vec2::new(20.0, 0.0), None, None, None).unwrap();
        let c1 = sk.add_circle(Vec2::new(50.0, 0.0), 10.0, None, None).unwrap();
        let l3 = sk.add_line(Vec2::new(30.0, 0.0), Vec2::new(70.0, 0.0), None, None, None).unwrap();
        let engine = SnapEngine::new();
        let c = cfg();

        // Line-line crossing at (10, 10)
        let x1 = engine.snap_draw(
            &sk,
            Vec2::new(10.2, 9.8),
            SnapToolMode::Point { own_points: &[] },
            &c,
        );
        assert_eq!(x1.primary, Some(SnapKind::Intersection));
        assert!(x1.pos.dist(Vec2::new(10.0, 10.0)) < 1.0e-9);
        assert!(x1.auto_constraints.contains(&AutoConstraint::PointOnLine(l1)));
        assert!(x1.auto_constraints.contains(&AutoConstraint::PointOnLine(l2)));

        // Line-circle crossing at (60, 0)
        let x2 = engine.snap_draw(
            &sk,
            Vec2::new(60.2, 0.2),
            SnapToolMode::Point { own_points: &[] },
            &c,
        );
        assert_eq!(x2.primary, Some(SnapKind::Intersection));
        assert!(x2.pos.dist(Vec2::new(60.0, 0.0)) < 1.0e-9);
        assert!(x2.auto_constraints.contains(&AutoConstraint::PointOnCircle(c1)));
        assert!(x2.auto_constraints.contains(&AutoConstraint::PointOnLine(l3)));
    }

    #[test]
    fn hover_wake_tracking_single_guide_and_virtual_crossing() {
        let mut sk = Sketch::new();
        let p1 = sk.add_point(Vec2::new(10.0, 30.0), None).unwrap();
        let p2 = sk.add_point(Vec2::new(40.0, 10.0), None).unwrap();
        let mut engine = SnapEngine::new();
        let c = cfg();

        // Hover p1 -> wakes p1 as anchor
        let g0 = engine.update_tracking(&sk, Vec2::new(10.1, 30.0), true, &c);
        assert_eq!(engine.tracking.anchor, Some(TrackRef::Point(p1)));
        assert!(g0.is_empty(), "no zero-length guide right on top of the point");

        // Move downwards along x = 10 -> vertical tracking guide + AlignVertical on snap_draw
        let g1 = engine.update_tracking(&sk, Vec2::new(10.2, 5.0), true, &c);
        assert_eq!(g1.len(), 1);
        assert_eq!(g1[0].kind, GuideKind::Tracking);
        assert!(g1[0].from.dist(Vec2::new(10.0, 30.0)) < 1.0e-9);
        assert!(g1[0].to.dist(Vec2::new(10.0, 5.0)) < 1.0e-9);

        let snap_down = engine.snap_draw(
            &sk,
            Vec2::new(10.2, 5.0),
            SnapToolMode::Point { own_points: &[] },
            &c,
        );
        assert_eq!(snap_down.primary, Some(SnapKind::Vertical));
        assert!((snap_down.pos.x - 10.0).abs() < 1.0e-9);
        assert!(snap_down.auto_constraints.contains(&AutoConstraint::AlignVertical(p1)));

        // Hover p2 -> p2 becomes anchor, p1 becomes previous
        engine.update_tracking(&sk, Vec2::new(40.1, 10.1), true, &c);
        assert_eq!(engine.tracking.anchor, Some(TrackRef::Point(p2)));
        assert_eq!(engine.tracking.previous, Some(TrackRef::Point(p1)));

        // Move near virtual crossing (10, 10) -> both guides terminate at crossing + TrackingCrossing snap
        let g_cross = engine.update_tracking(&sk, Vec2::new(10.2, 10.2), true, &c);
        assert_eq!(g_cross.len(), 2);
        assert!(g_cross.iter().all(|g| g.to.dist(Vec2::new(10.0, 10.0)) < 1.0e-9));

        let snap_cross = engine.snap_draw(
            &sk,
            Vec2::new(10.2, 10.2),
            SnapToolMode::Point { own_points: &[] },
            &c,
        );
        assert_eq!(snap_cross.primary, Some(SnapKind::TrackingCrossing));
        assert!(snap_cross.pos.dist(Vec2::new(10.0, 10.0)) < 1.0e-9);
        assert!(snap_cross.auto_constraints.contains(&AutoConstraint::AlignVertical(p1)));
        assert!(snap_cross.auto_constraints.contains(&AutoConstraint::AlignHorizontal(p2)));
    }

    #[test]
    fn line_hv_inference_and_compound_horizontal_on_curve() {
        let mut sk = Sketch::new();
        let l_diag =
            sk.add_line(Vec2::new(20.0, 0.0), Vec2::new(20.0, 30.0), None, None, None).unwrap();
        let engine = SnapEngine::new();
        let c = cfg();
        let prev = Vec2::new(0.0, 12.0);

        // Pure horizontal from prev
        let h = engine.snap_draw(
            &sk,
            Vec2::new(10.3, 12.2),
            SnapToolMode::Line { prev, own_points: &[prev] },
            &c,
        );
        assert_eq!(h.primary, Some(SnapKind::Horizontal));
        assert!((h.pos.y - 12.0).abs() < 1.0e-9);
        assert!(h.auto_constraints.contains(&AutoConstraint::HorizontalNewLine));

        // Compound H + OnCurve where horizontal line y = 12 hits vertical line x = 20
        let h_on = engine.snap_draw(
            &sk,
            Vec2::new(20.2, 12.2),
            SnapToolMode::Line { prev, own_points: &[prev] },
            &c,
        );
        assert!(h_on.pos.dist(Vec2::new(20.0, 12.0)) < 1.0e-9);
        assert!(h_on.badges.contains(&SnapKind::Horizontal));
        assert!(h_on.badges.contains(&SnapKind::OnCurve));
        assert!(h_on.auto_constraints.contains(&AutoConstraint::HorizontalNewLine));
        assert!(h_on.auto_constraints.contains(&AutoConstraint::PointOnLine(l_diag)));
    }

    #[test]
    fn parallel_perpendicular_extension_and_tangent_inferences() {
        let mut sk = Sketch::new();
        let l1 = sk.add_line(Vec2::new(0.0, 0.0), Vec2::new(10.0, 10.0), None, None, None).unwrap();
        let c1 = sk.add_circle(Vec2::new(50.0, 0.0), 10.0, None, None).unwrap();
        let engine = SnapEngine::new();
        let c = cfg();

        // Parallel to l1 (45°) from (0, 20)
        let prev = Vec2::new(0.0, 20.0);
        let par = engine.snap_draw(
            &sk,
            Vec2::new(10.2, 30.0),
            SnapToolMode::Line { prev, own_points: &[prev] },
            &c,
        );
        assert_eq!(par.primary, Some(SnapKind::Parallel));
        assert!(par.auto_constraints.contains(&AutoConstraint::ParallelToLine(l1)));

        // Perpendicular to l1 (-45°) from (0, 30) -> (10, 20), away from l1's endpoint (10, 10)
        let prev_perp = Vec2::new(0.0, 30.0);
        let perp_res = engine.snap_draw(
            &sk,
            Vec2::new(10.1, 20.0),
            SnapToolMode::Line { prev: prev_perp, own_points: &[prev_perp] },
            &c,
        );
        assert_eq!(perp_res.primary, Some(SnapKind::Perpendicular));
        assert!(perp_res.auto_constraints.contains(&AutoConstraint::PerpendicularToLine(l1)));

        // Collinear Extension past (10, 10) along l1
        let prev_ext = Vec2::new(30.0, 15.0);
        let ext = engine.snap_draw(
            &sk,
            Vec2::new(20.1, 19.9),
            SnapToolMode::Line { prev: prev_ext, own_points: &[prev_ext] },
            &c,
        );
        assert_eq!(ext.primary, Some(SnapKind::Extension));
        assert!(ext.auto_constraints.contains(&AutoConstraint::CollinearExtension(l1)));

        // Tangent from (50 - 20, 0) = (30, 0) to circle at (50, 0) r = 10.
        // External tangent points: cos(half) = 10/20 = 0.5 -> half = 60° from (30-50, 0) = (-20, 0) (angle 180°).
        // Tangent point at angle 120°: (50 - 5, 10 * sin(120°)) = (45, 8.660254...).
        let prev_t = Vec2::new(30.0, 0.0);
        let expected_t = Vec2::new(45.0, 10.0 * (PI / 3.0).sin());
        let tan = engine.snap_draw(
            &sk,
            expected_t + Vec2::new(0.1, -0.1),
            SnapToolMode::Line { prev: prev_t, own_points: &[prev_t] },
            &c,
        );
        assert_eq!(tan.primary, Some(SnapKind::Tangent));
        assert!(tan.pos.dist(expected_t) < 1.0e-6);
        assert!(tan.auto_constraints.contains(&AutoConstraint::TangentToCurve(c1)));
        assert!(tan.auto_constraints.contains(&AutoConstraint::PointOnCircle(c1)));
    }

    #[test]
    fn drag_time_snapping_cursor_scoped_and_align_without_auto_constraint() {
        let mut sk = Sketch::new();
        let l1 = sk.add_line(Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), None, None, None).unwrap();
        let l2 =
            sk.add_line(Vec2::new(20.0, 5.0), Vec2::new(30.0, 15.0), None, None, None).unwrap();
        let CurveKind::Line { b: l1_end, .. } = sk.curves[l1].kind else { panic!("line") };
        let CurveKind::Line { a: l2_start, b: l2_end } = sk.curves[l2].kind else { panic!("line") };
        let engine = SnapEngine::new();
        let c = cfg();

        // Point snap -> CoincidentPoints
        let pt_snap = engine
            .snap_drag(
                &sk,
                Vec2::new(10.3, 0.3),
                SnapToolMode::Drag {
                    moving: &[(l2_start, Vec2::new(10.3, 0.3))],
                    exclude: &[l2_start, l2_end],
                    dragged_curve: None,
                    delta: Vec2::ZERO,
                },
                &c,
            )
            .expect("point drag snap");
        assert_eq!(pt_snap.primary, Some(SnapKind::Point));
        assert_eq!(pt_snap.pos, Vec2::new(10.0, 0.0));
        assert!(
            pt_snap
                .auto_constraints
                .contains(&AutoConstraint::CoincidentPoints { moving: l2_start, target: l1_end })
        );

        // Midpoint snap -> MidpointOfLine
        let mid_snap = engine
            .snap_drag(
                &sk,
                Vec2::new(5.2, 0.2),
                SnapToolMode::Drag {
                    moving: &[(l2_start, Vec2::new(5.2, 0.2))],
                    exclude: &[l2_start, l2_end],
                    dragged_curve: None,
                    delta: Vec2::ZERO,
                },
                &c,
            )
            .expect("midpoint drag snap");
        assert_eq!(mid_snap.primary, Some(SnapKind::Midpoint));
        assert!(mid_snap.auto_constraints.contains(&AutoConstraint::MidpointOfLine(l1)));

        // Align snap -> visual H guide only, zero auto-constraints on release
        let align_snap = engine
            .snap_drag(
                &sk,
                Vec2::new(40.0, 0.3),
                SnapToolMode::Drag {
                    moving: &[(l2_end, Vec2::new(40.0, 0.3))],
                    exclude: &[l2_start, l2_end],
                    dragged_curve: None,
                    delta: Vec2::ZERO,
                },
                &c,
            )
            .expect("align drag snap");
        assert_eq!(align_snap.primary, Some(SnapKind::Horizontal));
        assert!((align_snap.pos.y - 0.0).abs() < 1.0e-9);
        assert_eq!(align_snap.guides.len(), 1);
        assert!(align_snap.auto_constraints.is_empty());
    }

    #[test]
    fn disabled_snap_returns_raw_cursor() {
        let mut sk = Sketch::new();
        sk.add_point(Vec2::new(10.0, 10.0), None).unwrap();
        let engine = SnapEngine::new();
        let mut c = cfg();
        c.enabled = false;
        let raw = Vec2::new(10.1, 10.1);
        let res = engine.snap_draw(&sk, raw, SnapToolMode::Point { own_points: &[] }, &c);
        assert_eq!(res.pos, raw);
        assert_eq!(res.primary, None);
        assert!(res.badges.is_empty());
        assert!(res.auto_constraints.is_empty());
        assert!(
            engine
                .snap_drag(
                    &sk,
                    raw,
                    SnapToolMode::Drag {
                        moving: &[(0, raw)],
                        exclude: &[0],
                        dragged_curve: None,
                        delta: Vec2::ZERO,
                    },
                    &c,
                )
                .is_none()
        );
    }

    #[test]
    fn adaptive_grid_step_stays_within_40_to_100_px() {
        for mm_per_px in [0.005, 0.02, 0.1, 0.25, 0.7, 1.5, 12.0] {
            let (minor, fine) = adaptive_grid_step(mm_per_px);
            let px = minor / mm_per_px;
            assert!(
                (40.0 - 1.0e-9..=100.0 + 1.0e-9).contains(&px),
                "mm_per_px={mm_per_px} -> {px}px"
            );
            assert!((fine - minor / 10.0).abs() < 1.0e-12);
        }
    }
}
