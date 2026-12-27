//! Shared 2D planar operations backed by `scx-planar` (exact lines, circular
//! arcs, circles, ellipses, and chorded Béziers) with an integer-snapped
//! `i_overlay` fallback for multi-island splits, self-intersecting offsets,
//! and dense polygon clipping.

use std::f64::consts::TAU;

use i_overlay::core::fill_rule::FillRule;
use i_overlay::core::overlay_rule::OverlayRule;
use i_overlay::float::single::SingleFloatOverlay;
use i_overlay::mesh::outline::offset::OutlineOffset;
use i_overlay::mesh::style::{LineJoin, OutlineStyle};
use scx_num::budget::{Budget, Stop};
use scx_num::frame::Sense;
use scx_num::units::Resolution;
use scx_num::vector2d::Point2;
use scx_planar::{
    Region, RegionOp, Segment, boolean_chorded, nurbs_segments, offset_loop, regions_overlap,
};
use scx_profile::{Loop2, Region2, Seg2};

use super::voronoi::{add_rounded_polygon_to_sketch, clean_polygon, polygon_signed_area};
use crate::SketchOutput;
use crate::sketch::{CurveKind, MAX_SPLINE_POINTS, Nurbs, Sketch, Vec2, loop_polyline};

/// Minimum surviving loop area (mm^2) after 2D boolean/offset; smaller slivers are dropped.
const MIN_LOOP_AREA: f64 = 1.0e-2;

/// Tolerance for checking that two sketches lie on the same plane.
const COPLANAR_NORMAL_DOT: f64 = 0.999;
const COPLANAR_DIST_MM: f64 = 1.0e-2;

/// An orthonormal 3D reference frame for coplanar 2D sketch operations.
struct PlaneFrame {
    origin: [f64; 3],
    ux: [f64; 3],
    uy: [f64; 3],
    uz: [f64; 3],
}

impl PlaneFrame {
    fn from_sketch(sketch: &SketchOutput) -> Result<Self, String> {
        let origin = sketch.point(0.0, 0.0);
        let px = sketch.point(1.0, 0.0);
        let py = sketch.point(0.0, 1.0);
        let vx = sub3(px, origin);
        let vy = sub3(py, origin);
        let ux = normalize3(vx)
            .ok_or_else(|| "2D planar operation: degenerate sketch X axis".to_owned())?;
        let raw_z = cross3(ux, vy);
        let uz = normalize3(raw_z)
            .ok_or_else(|| "2D planar operation: degenerate sketch plane normal".to_owned())?;
        let uy = normalize3(cross3(uz, ux))
            .ok_or_else(|| "2D planar operation: degenerate sketch Y axis".to_owned())?;
        Ok(Self { origin, ux, uy, uz })
    }

    fn affine(&self) -> nodecraft_exact::Affine3 {
        let linear = [
            [self.ux[0], self.uy[0], self.uz[0]],
            [self.ux[1], self.uy[1], self.uz[1]],
            [self.ux[2], self.uy[2], self.uz[2]],
        ];
        nodecraft_exact::Affine3::from_linear_translation(linear, self.origin)
    }

    /// Build the 2D affine map sending local points of `sketch` into `(u, v)`
    /// coordinates on `self`, failing if `sketch` is not coplanar with `self`.
    fn map_from_sketch(&self, sketch: &SketchOutput) -> Result<Affine2, String> {
        let o = sketch.point(0.0, 0.0);
        let px = sketch.point(1.0, 0.0);
        let py = sketch.point(0.0, 1.0);
        let d_o = sub3(o, self.origin);
        if dot3(d_o, self.uz).abs() > COPLANAR_DIST_MM {
            return Err("2D Boolean requires coplanar sketches".to_owned());
        }
        let vx = sub3(px, o);
        let vy = sub3(py, o);
        if let Some(n) = normalize3(cross3(vx, vy)) {
            if dot3(n, self.uz).abs() < COPLANAR_NORMAL_DOT {
                return Err("2D Boolean requires coplanar sketches".to_owned());
            }
        }
        let t = [dot3(d_o, self.ux), dot3(d_o, self.uy)];
        let ax = [dot3(vx, self.ux), dot3(vx, self.uy)];
        let ay = [dot3(vy, self.ux), dot3(vy, self.uy)];
        Ok(Affine2 { ax, ay, t })
    }
}

/// 2D affine map `p' = ax * p.x + ay * p.y + t`.
#[derive(Clone, Copy)]
struct Affine2 {
    ax: [f64; 2],
    ay: [f64; 2],
    t: [f64; 2],
}

impl Affine2 {
    fn apply(&self, p: Point2) -> Point2 {
        Point2::new(
            self.ax[0] * p.x + self.ay[0] * p.y + self.t[0],
            self.ax[1] * p.x + self.ay[1] * p.y + self.t[1],
        )
    }

    fn det(&self) -> f64 {
        self.ax[0] * self.ay[1] - self.ax[1] * self.ay[0]
    }

    /// Returns `Some((uniform_scale, reflected))` when this map is a 2D similarity
    /// (translation, rotation, uniform scale, optional reflection), so circular arcs
    /// stay exact circular arcs.
    fn similarity(&self) -> Option<(f64, bool)> {
        let sx = self.ax[0].hypot(self.ax[1]);
        let sy = self.ay[0].hypot(self.ay[1]);
        if sx < 1.0e-9 || sy < 1.0e-9 {
            return None;
        }
        let dot = (self.ax[0] * self.ay[0] + self.ax[1] * self.ay[1]) / (sx * sy);
        if (sx - sy).abs() <= 1.0e-5 * sx.max(sy) && dot.abs() <= 1.0e-5 {
            Some((0.5 * (sx + sy), self.det() < 0.0))
        } else {
            None
        }
    }

    fn map_loop(&self, loop2: &Loop2) -> Loop2 {
        let mut segs = Vec::with_capacity(loop2.segs.len());
        let sim = self.similarity();
        for &seg in &loop2.segs {
            match seg {
                Seg2::Line { a, b } => {
                    segs.push(Seg2::Line { a: self.apply(a), b: self.apply(b) });
                }
                Seg2::Arc { centre, radius, start, sweep } => {
                    if let Some((scale, reflected)) = sim {
                        let new_centre = self.apply(centre);
                        let p_start = Point2::new(
                            centre.x + radius * start.cos(),
                            centre.y + radius * start.sin(),
                        );
                        let mapped_start = self.apply(p_start);
                        let new_start =
                            (mapped_start.y - new_centre.y).atan2(mapped_start.x - new_centre.x);
                        let new_sweep = if reflected { -sweep } else { sweep };
                        segs.push(Seg2::Arc {
                            centre: new_centre,
                            radius: radius * scale,
                            start: new_start,
                            sweep: new_sweep,
                        });
                    } else {
                        // Non-uniform affine turns a circular arc into an exact elliptical arc:
                        // split into <= 90-degree rational quadratic Conic spans (exact under
                        // any affine map by transforming control points and keeping weights).
                        let spans = (sweep.abs() / std::f64::consts::FRAC_PI_2 - 1.0e-9)
                            .ceil()
                            .max(1.0) as usize;
                        let step = sweep / (spans as f64);
                        let w = (step.abs() * 0.5).cos();
                        let eval = |ang: f64| {
                            self.apply(Point2::new(
                                centre.x + radius * ang.cos(),
                                centre.y + radius * ang.sin(),
                            ))
                        };
                        for i in 0..spans {
                            let a0 = start + step * (i as f64);
                            let a_mid = a0 + step * 0.5;
                            let a1 = if i + 1 == spans { start + sweep } else { a0 + step };
                            let apex = self.apply(Point2::new(
                                centre.x + (radius / w) * a_mid.cos(),
                                centre.y + (radius / w) * a_mid.sin(),
                            ));
                            segs.push(Seg2::Conic { a: eval(a0), apex, b: eval(a1), w });
                        }
                    }
                }
                Seg2::Conic { a, apex, b, w } => {
                    segs.push(Seg2::Conic {
                        a: self.apply(a),
                        apex: self.apply(apex),
                        b: self.apply(b),
                        w,
                    });
                }
                Seg2::Cubic { p0, p1, p2, p3 } => {
                    segs.push(Seg2::Cubic {
                        p0: self.apply(p0),
                        p1: self.apply(p1),
                        p2: self.apply(p2),
                        p3: self.apply(p3),
                    });
                }
                Seg2::Bezier(bez) => {
                    let pts: Vec<_> =
                        bez.controls().iter().copied().map(|p| self.apply(p)).collect();
                    segs.push(
                        scx_profile::Bezier::new(&pts).map_or(Seg2::Bezier(bez), Seg2::Bezier),
                    );
                }
            }
        }
        Loop2 { segs }
    }

    fn map_region(&self, region: &Region2) -> Region2 {
        Region2 {
            outer: self.map_loop(&region.outer),
            holes: region.holes.iter().map(|h| self.map_loop(h)).collect(),
        }
    }
}

/// Exact 2D planar boolean over two sets of coplanar sketches using
/// `scx_planar::boolean_chorded`, falling back to integer-snapped `i_overlay`
/// if the exact arrangement rejects degenerate or self-intersecting input.
pub(crate) fn boolean_sketches(
    a: &[&SketchOutput],
    b: &[&SketchOutput],
    op: RegionOp,
) -> Result<SketchOutput, String> {
    let Some(&first) = a.first().or_else(|| b.first()) else {
        return Ok(SketchOutput::new(Sketch::new()));
    };
    let frame = PlaneFrame::from_sketch(first)?;

    let mut a_mapped = Vec::new();
    for &sk in a {
        let map = frame.map_from_sketch(sk)?;
        for profile in &sk.profiles {
            a_mapped.push(map.map_region(&profile.region));
        }
    }
    let mut b_mapped = Vec::new();
    for &sk in b {
        let map = frame.map_from_sketch(sk)?;
        for profile in &sk.profiles {
            b_mapped.push(map.map_region(&profile.region));
        }
    }

    if a_mapped.is_empty() && b_mapped.is_empty() {
        return Ok(SketchOutput::new(Sketch::new()).with_affine(frame.affine()));
    }

    // Try exact `scx_planar::boolean_chorded` first (preserves exact lines, arcs, circles).
    if let Ok(sketch) = try_scx_planar_boolean(&a_mapped, &b_mapped, op) {
        return Ok(SketchOutput::new(sketch).with_affine(frame.affine()));
    }

    // Fallback to integer-snapped `i_overlay` (handles self-intersections, degenerate tangencies,
    // and dense Voronoi/text polygons cleanly).
    let sketch = run_i_overlay_boolean(&a_mapped, &b_mapped, op)?;
    Ok(SketchOutput::new(sketch).with_affine(frame.affine()))
}

fn try_scx_planar_boolean(
    a_regions: &[Region2],
    b_regions: &[Region2],
    op: RegionOp,
) -> Result<Sketch, String> {
    let res = Resolution::default();
    let to_scx = |list: &[Region2]| -> Result<Vec<Region>, String> {
        let mut out = Vec::with_capacity(list.len());
        for region in list {
            out.push(region2_to_scx_region(region, res)?);
        }
        Ok(out)
    };

    let scx_a = to_scx(a_regions)?;
    let scx_b = to_scx(b_regions)?;
    let mut budget = Budget::unlimited();
    let stop = Stop::new();

    let pieces = if scx_b.is_empty() && op == RegionOp::Union {
        // Multi-input Union on port `a` alone: fold each region into an accumulator.
        let mut acc: Vec<Region> = Vec::new();
        for region in scx_a {
            if acc.is_empty() {
                acc.push(region);
            } else {
                let refs: Vec<&Region> = acc.iter().collect();
                let merged =
                    boolean_chorded(&refs, &[&region], RegionOp::Union, res, &mut budget, &stop)
                        .map_err(|e| format!("scx_planar union: {e:?}"))?;
                acc = merged.into_iter().map(|p| p.region).collect();
            }
        }
        let mut sketch = Sketch::new();
        for region in &acc {
            append_scx_region_to_sketch(&mut sketch, region)?;
        }
        return Ok(sketch);
    } else {
        let refs_a: Vec<&Region> = scx_a.iter().collect();
        let refs_b: Vec<&Region> = scx_b.iter().collect();
        boolean_chorded(&refs_a, &refs_b, op, res, &mut budget, &stop)
            .map_err(|e| format!("scx_planar boolean: {e:?}"))?
    };

    let mut sketch = Sketch::new();
    for piece in &pieces {
        append_scx_region_to_sketch(&mut sketch, &piece.region)?;
    }
    Ok(sketch)
}

fn run_i_overlay_boolean(
    a_regions: &[Region2],
    b_regions: &[Region2],
    op: RegionOp,
) -> Result<Sketch, String> {
    let subj = regions_to_i_overlay_shapes(a_regions);
    let clip = regions_to_i_overlay_shapes(b_regions);

    let result_shapes: Vec<Vec<Vec<[f64; 2]>>> = if clip.is_empty() && op == RegionOp::Union {
        let empty: Vec<Vec<Vec<[f64; 2]>>> = Vec::new();
        subj.overlay(&empty, OverlayRule::Union, FillRule::NonZero)
    } else {
        let rule = match op {
            RegionOp::Union | RegionOp::Merge => OverlayRule::Union,
            RegionOp::Subtract => OverlayRule::Difference,
            RegionOp::Intersect => OverlayRule::Intersect,
            RegionOp::ExclusiveOr => OverlayRule::Xor,
        };
        subj.overlay(&clip, rule, FillRule::EvenOdd)
    };

    let mut sketch = Sketch::new();
    append_i_overlay_shapes_to_sketch(&mut sketch, &result_shapes, 0.0)?;
    Ok(sketch)
}

/// Union one or more 2D [`Region2`] pieces into a single watertight [`Sketch`].
///
/// Tries exact analytical `scx_planar::boolean_chorded` first (preserving exact
/// circular arcs and circles), falling back cleanly to integer-snapped
/// `i_overlay` union if any piece triggers a geometric degeneracy.
pub(crate) fn union_regions_to_sketch(regions: &[Region2]) -> Result<Sketch, String> {
    if regions.is_empty() {
        return Ok(Sketch::new());
    }
    if regions.len() == 1 {
        let res = Resolution::default();
        if let Ok(scx_region) = region2_to_scx_region(&regions[0], res) {
            let mut sketch = Sketch::new();
            append_scx_region_to_sketch(&mut sketch, &scx_region)?;
            return Ok(sketch);
        }
    }
    if let Ok(sketch) = try_scx_planar_boolean(regions, &[], RegionOp::Union)
        && !sketch.curves.is_empty()
    {
        return Ok(sketch);
    }
    run_i_overlay_boolean(regions, &[], RegionOp::Union)
}

/// Offset every closed profile in `input` by `distance` (`> 0` expands outward /
/// shrinks holes, `< 0` shrinks inward / expands holes) with optional tangent
/// corner rounding.
///
/// Uses exact analytical `scx_planar::offset_loop` first (preserving exact
/// circular arcs and free curves), falling back cleanly to integer-snapped
/// `i_overlay::OutlineOffset` when an offset splits into multiple islands,
/// merges holes, hits a non-tangent arc corner, or applies corner rounding.
pub(crate) fn offset_sketch(
    input: &SketchOutput,
    distance: f64,
    corner_radius: f64,
) -> Result<SketchOutput, String> {
    if distance.abs() <= 1.0e-7 && corner_radius <= 1.0e-6 {
        return Ok(input.clone());
    }

    // Try exact `scx_planar::offset_loop` when no polygon corner rounding is requested.
    if corner_radius <= 1.0e-6 {
        if let Ok(sketch) = try_scx_planar_offset(input, distance) {
            return Ok(SketchOutput::new(sketch).with_affine(input.matrix()));
        }
    }

    // Fallback to integer-snapped `i_overlay::OutlineOffset`: handles multi-island
    // splitting, hole merging, self-intersection pruning, and sharp/round joins.
    let regions: Vec<Region2> = input.profiles.iter().map(|p| p.region.clone()).collect();
    let shapes = regions_to_i_overlay_shapes(&regions);
    let mut sketch = Sketch::new();
    if shapes.is_empty() {
        return Ok(SketchOutput::new(sketch).with_affine(input.matrix()));
    }

    let style = if distance.abs() <= 1.0e-7 {
        None
    } else {
        let has_curves = regions.iter().any(|r| {
            r.outer.segs.iter().any(|s| !matches!(s, Seg2::Line { .. }))
                || r.holes.iter().any(|h| h.segs.iter().any(|s| !matches!(s, Seg2::Line { .. })))
        });
        let join = if has_curves { LineJoin::Round(0.12) } else { LineJoin::Miter(0.15) };
        Some(OutlineStyle::new(distance).line_join(join))
    };

    let result_shapes = match style {
        Some(style) => shapes.outline(&style),
        None => shapes,
    };
    append_i_overlay_shapes_to_sketch(&mut sketch, &result_shapes, corner_radius)?;
    Ok(SketchOutput::new(sketch).with_affine(input.matrix()))
}

fn try_scx_planar_offset(input: &SketchOutput, distance: f64) -> Result<Sketch, String> {
    let res = Resolution::default();
    let mut budget = Budget::unlimited();
    let stop = Stop::new();
    let mut out_regions: Vec<Region> = Vec::with_capacity(input.profiles.len());

    for profile in &input.profiles {
        let region = region2_to_scx_region(&profile.region, res)?;
        let outer_segs: Vec<Segment> = region.outer().segments().to_vec();
        let moved_outer = offset_loop(&outer_segs, distance, res, &mut budget, &stop)
            .map_err(|e| format!("scx_planar outer offset: {e:?}"))?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        let mut moved_holes: Vec<Vec<Segment>> = Vec::new();
        for hole in region.holes() {
            let hole_segs: Vec<Segment> = hole.segments().to_vec();
            match offset_loop(&hole_segs, distance, res, &mut budget, &stop) {
                Ok(groups) => {
                    let flat: Vec<Segment> = groups.into_iter().flatten().collect();
                    if !flat.is_empty() {
                        moved_holes.push(flat);
                    }
                }
                // A hole collapsing to zero radius under outward expansion is valid: drop it.
                Err(scx_planar::LoopOffsetError::Closes) if distance > 0.0 => {}
                Err(e) => return Err(format!("scx_planar hole offset: {e:?}")),
            }
        }

        // Validate that the moved outer + holes still form a non-self-intersecting,
        // non-inverted Region (if an inward offset pinched or a hole crossed the outer
        // boundary, `Region::new` rejects it and we fall back to `i_overlay`).
        let validated = Region::new(moved_outer, moved_holes, res)
            .map_err(|e| format!("scx_planar offset region invalid: {e:?}"))?;
        if validated.outer().signed_area().abs() < MIN_LOOP_AREA {
            continue;
        }
        out_regions.push(validated);
    }

    // If multiple profiles expanded into each other, fall back to `i_overlay` to merge them.
    for i in 0..out_regions.len() {
        for j in (i + 1)..out_regions.len() {
            if regions_overlap(&out_regions[i], &out_regions[j], res, &mut budget, &stop)
                .unwrap_or(true)
            {
                return Err("offset profiles overlap; deferring to i_overlay".to_owned());
            }
        }
    }

    let mut sketch = Sketch::new();
    for region in &out_regions {
        append_scx_region_to_sketch(&mut sketch, region)?;
    }
    Ok(sketch)
}

fn region2_to_scx_region(region: &Region2, res: Resolution) -> Result<Region, String> {
    let convert_loop = |loop2: &Loop2| -> Result<Vec<Segment>, String> {
        loop2
            .segs
            .iter()
            .map(|seg| {
                Segment::from_loose(seg, res)
                    .map_err(|e| format!("segment conversion failed: {e:?}"))
            })
            .collect()
    };
    let outer = convert_loop(&region.outer)?;
    let mut holes = Vec::with_capacity(region.holes.len());
    for hole in &region.holes {
        holes.push(convert_loop(hole)?);
    }
    Region::new_collapsing(outer, holes, res)
        .map_err(|e| format!("region validation failed: {e:?}"))
}

fn append_scx_region_to_sketch(sketch: &mut Sketch, region: &Region) -> Result<(), String> {
    append_scx_loop_to_sketch(sketch, region.outer().segments())?;
    for hole in region.holes() {
        append_scx_loop_to_sketch(sketch, hole.segments())?;
    }
    Ok(())
}

/// Returns true when two consecutive `Segment::Cubic` pieces meet cleanly with
/// matching $C^1$ tangent direction so they can be merged into one multi-span
/// clamped degree-3 NURBS curve without losing exact geometry or creating
/// spurious internal endpoints in the sketch.
fn is_c1_cubic_join(prev: &Segment, curr: &Segment) -> bool {
    let (
        Segment::Cubic { start: a0, c1: a1, c2: a2, end: a3 },
        Segment::Cubic { start: b0, c1: b1, c2: b2, end: b3 },
    ) = (*prev, *curr)
    else {
        return false;
    };
    if a3.distance(b0) > 1.0e-5 {
        return false;
    }
    let tan_out = {
        let d = (a3.x - a2.x, a3.y - a2.y);
        if d.0 * d.0 + d.1 * d.1 > 1.0e-20 { d } else { (a3.x - a1.x, a3.y - a1.y) }
    };
    let tan_in = {
        let d = (b1.x - b0.x, b1.y - b0.y);
        if d.0 * d.0 + d.1 * d.1 > 1.0e-20 { d } else { (b2.x - b0.x, b2.y - b0.y) }
    };
    let la = tan_out.0.hypot(tan_out.1);
    let lb = tan_in.0.hypot(tan_in.1);
    if la <= 1.0e-12 || lb <= 1.0e-12 {
        return a0.distance(a3) > 1.0e-9 && b0.distance(b3) > 1.0e-9;
    }
    let dot = tan_out.0 * tan_in.0 + tan_out.1 * tan_in.1;
    let cross = (tan_out.0 * tan_in.1 - tan_out.1 * tan_in.0).abs();
    dot > 0.0 && cross <= 1.0e-3 * la * lb
}

fn append_scx_loop_to_sketch(sketch: &mut Sketch, segs: &[Segment]) -> Result<(), String> {
    let n = segs.len();
    if n == 0 {
        return Ok(());
    }
    // Rotate start out of the middle of any C1 cubic run so closed loops don't
    // split a single smooth curve at index 0.
    let start_idx =
        (0..n).find(|&i| !is_c1_cubic_join(&segs[(i + n - 1) % n], &segs[i])).unwrap_or(0);
    let max_cubic_spans = (MAX_SPLINE_POINTS - 1) / 3;

    let mut offset = 0usize;
    while offset < n {
        let first = &segs[(start_idx + offset) % n];
        if let Segment::Cubic { start, c1, c2, end } = *first {
            let mut run = vec![(start, c1, c2, end)];
            let mut prev = first;
            offset += 1;
            while offset < n {
                let next = &segs[(start_idx + offset) % n];
                if is_c1_cubic_join(prev, next)
                    && let Segment::Cubic { start, c1, c2, end } = *next
                {
                    run.push((start, c1, c2, end));
                    prev = next;
                    offset += 1;
                } else {
                    break;
                }
            }
            for chunk in run.chunks(max_cubic_spans) {
                let m = chunk.len();
                let mut controls = Vec::with_capacity(3 * m + 1);
                controls.push(chunk[0].0);
                for &(_, p1, p2, p3) in chunk {
                    controls.push(p1);
                    controls.push(p2);
                    controls.push(p3);
                }
                let mut knots = Vec::with_capacity(3 * m + 5);
                knots.extend([0.0; 4]);
                for j in 1..m {
                    let u = j as f64;
                    knots.extend([u, u, u]);
                }
                knots.extend([m as f64; 4]);
                append_nurbs_spline_to_sketch(sketch, &controls, 3, knots, Vec::new())?;
            }
        } else {
            append_scx_segment_to_sketch(sketch, first)?;
            offset += 1;
        }
    }
    Ok(())
}

/// Exact certified planar offset of one free-form 2D [`Seg2`] (`Cubic`, `Bezier`,
/// or `Conic`) along its left normal `(-t.y, t.x)` by `left_offset` mm, using
/// `scx_curve::Curve::planar_offset` + `scx_planar::nurbs_segments`.
pub(crate) fn offset_seg2_exact(seg: &Seg2, left_offset: f64) -> Option<Vec<Seg2>> {
    use nodecraft_solidcore::scx_curve::Curve;
    use nodecraft_solidcore::scx_num::vector3d::UnitVec3;
    use nodecraft_solidcore::scx_nurbs::{KnotVector, NurbsCurve};
    use std::sync::Arc;

    if left_offset.abs() <= 1.0e-9 {
        return Some(vec![*seg]);
    }
    let form = match *seg {
        Seg2::Cubic { p0, p1, p2, p3 } => {
            let controls =
                vec![[p0.x, p0.y, 0.0], [p1.x, p1.y, 0.0], [p2.x, p2.y, 0.0], [p3.x, p3.y, 0.0]];
            let knots = KnotVector::new(3, vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]).ok()?;
            NurbsCurve::new(knots, controls, None).ok()?
        }
        Seg2::Bezier(bez) => {
            let controls: Vec<[f64; 3]> = bez.controls().iter().map(|p| [p.x, p.y, 0.0]).collect();
            let d = controls.len().checked_sub(1)?;
            if d == 0 {
                return None;
            }
            let mut kv = vec![0.0; d + 1];
            kv.extend(std::iter::repeat_n(1.0, d + 1));
            let knots = KnotVector::new(d, kv).ok()?;
            NurbsCurve::new(knots, controls, None).ok()?
        }
        Seg2::Conic { a, apex, b, w } => {
            let controls = vec![[a.x, a.y, 0.0], [apex.x, apex.y, 0.0], [b.x, b.y, 0.0]];
            let knots = KnotVector::new(2, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]).ok()?;
            NurbsCurve::new(knots, controls, Some(vec![1.0, w, 1.0])).ok()?
        }
        _ => return None,
    };

    let res = Resolution::default();
    let over = form.domain();
    let mut budget = Budget::unlimited();
    let stop = Stop::new();
    // `planar_offset` offsets to the RIGHT of the curve seen from +Z; negate for left normal.
    let moved = Curve::Nurbs(Arc::new(form))
        .planar_offset(over, UnitVec3::Z, -left_offset, res.approx().mm(), &mut budget, &stop)
        .ok()?;
    let Curve::Nurbs(moved_form) = moved.curve else {
        return None;
    };
    let flat = NurbsCurve::new(
        moved_form.knot_vector().clone(),
        moved_form.points().iter().map(|p| [p[0], p[1]]).collect(),
        moved_form.weights().map(<[f64]>::to_vec),
    )
    .ok()?;
    let segs = nurbs_segments(&flat).ok()?;
    let mut out = Vec::with_capacity(segs.len());
    for s in segs {
        out.extend(s.to_loose());
    }
    (!out.is_empty()).then_some(out)
}

fn append_scx_segment_to_sketch(sketch: &mut Sketch, seg: &Segment) -> Result<(), String> {
    match *seg {
        Segment::Line { start, end } => {
            let a = Vec2::new(start.x, start.y);
            let b = Vec2::new(end.x, end.y);
            if a.dist(b) > 1.0e-5 {
                let ia = sketch.add_point(a, None).map_err(|e| format!("2D line a: {e}"))?;
                let ib = sketch.add_point(b, None).map_err(|e| format!("2D line b: {e}"))?;
                let _ = sketch.add_line_pts(ia, ib, None);
            }
        }
        Segment::Circle { centre, radius, .. } => {
            if radius > 1.0e-4 {
                let _ = sketch.add_circle(Vec2::new(centre.x, centre.y), radius, None, None);
            }
        }
        Segment::Arc { centre, start, end, sense } => {
            let c = Vec2::new(centre.x, centre.y);
            let p0 = Vec2::new(start.x, start.y);
            let p1 = Vec2::new(end.x, end.y);
            if p0.dist(p1) > 1.0e-5 {
                // `nodecraft_sketch::Sketch` arcs always sweep CCW from `a` to `b`.
                let (sa, sb) = match sense {
                    Sense::Forward => (p0, p1),
                    Sense::Reversed => (p1, p0),
                };
                let ia = sketch.add_point(sa, None).map_err(|e| format!("2D arc a: {e}"))?;
                let ib = sketch.add_point(sb, None).map_err(|e| format!("2D arc b: {e}"))?;
                let _ = sketch.add_arc(c, sa, sb, [None, Some(ia), Some(ib)], None);
            }
        }
        Segment::Cubic { start, c1, c2, end } => {
            append_clamped_bezier_to_sketch(sketch, &[start, c1, c2, end], None)?;
        }
        Segment::Bezier(ref bez) => {
            append_clamped_bezier_to_sketch(sketch, bez.controls(), None)?;
        }
        Segment::Conic { start, apex, end, weight } => {
            append_clamped_bezier_to_sketch(
                sketch,
                &[start, apex, end],
                Some(&[1.0, weight, 1.0]),
            )?;
        }
        Segment::Ellipse { centre, major, ratio, start, end, sense } => {
            let minor = scx_num::vector2d::Vec2::new(-major.y, major.x) * ratio;
            let a_len2 = major.x * major.x + major.y * major.y;
            let b_len2 = minor.x * minor.x + minor.y * minor.y;
            if a_len2 > 1.0e-12 && b_len2 > 1.0e-12 {
                let param = |p: Point2| -> f64 {
                    let dx = p.x - centre.x;
                    let dy = p.y - centre.y;
                    let u = (dx * major.x + dy * major.y) / a_len2;
                    let v = (dx * minor.x + dy * minor.y) / b_len2;
                    v.atan2(u)
                };
                let phi0 = param(start);
                let phi1 = param(end);
                let mut sweep = match sense {
                    Sense::Forward => {
                        let mut d = phi1 - phi0;
                        while d <= 0.0 {
                            d += TAU;
                        }
                        d
                    }
                    Sense::Reversed => {
                        let mut d = phi1 - phi0;
                        while d >= 0.0 {
                            d -= TAU;
                        }
                        d
                    }
                };
                if sweep.abs() > 1.0e-7 {
                    sweep = sweep.clamp(-TAU, TAU);
                    let spans = (sweep.abs() / std::f64::consts::FRAC_PI_2 - 1.0e-9).ceil().max(1.0)
                        as usize;
                    let step = sweep / (spans as f64);
                    let w = (step.abs() * 0.5).cos();
                    let eval = |phi: f64| -> Point2 {
                        let (s, c) = phi.sin_cos();
                        Point2::new(
                            centre.x + major.x * c + minor.x * s,
                            centre.y + major.y * c + minor.y * s,
                        )
                    };
                    let mut pts = Vec::with_capacity(2 * spans + 1);
                    let mut weights = Vec::with_capacity(2 * spans + 1);
                    let mut knots = vec![0.0; 3];
                    pts.push(start);
                    weights.push(1.0);
                    for j in 0..spans {
                        let a0 = phi0 + step * (j as f64);
                        let a_mid = a0 + step * 0.5;
                        let a1 = if j + 1 == spans { phi0 + sweep } else { a0 + step };
                        let (sm, cm) = a_mid.sin_cos();
                        let apex = Point2::new(
                            centre.x + (major.x * cm + minor.x * sm) / w,
                            centre.y + (major.y * cm + minor.y * sm) / w,
                        );
                        pts.push(apex);
                        weights.push(w);
                        pts.push(if j + 1 == spans { end } else { eval(a1) });
                        weights.push(1.0);
                        let u = (j + 1) as f64 / (spans as f64);
                        if j + 1 < spans {
                            knots.extend([u, u]);
                        } else {
                            knots.extend([1.0; 3]);
                        }
                    }
                    append_nurbs_spline_to_sketch(sketch, &pts, 2, knots, weights)?;
                }
            }
        }
        _ => {
            let steps = 24usize;
            let sp = seg.points();
            let pts: Vec<Vec2> = (0..=steps)
                .map(|i| {
                    let p = sp.point(i as f64 / steps as f64);
                    Vec2::new(p.x, p.y)
                })
                .collect();
            let _ = sketch.add_fit_spline(&pts, false);
        }
    }
    Ok(())
}

fn append_clamped_bezier_to_sketch(
    sketch: &mut Sketch,
    controls: &[Point2],
    weights: Option<&[f64]>,
) -> Result<(), String> {
    if controls.len() < 2 {
        return Ok(());
    }
    let degree = (controls.len() - 1) as u8;
    let d = usize::from(degree);
    let mut knots = Vec::with_capacity(2 * (d + 1));
    knots.resize(d + 1, 0.0);
    knots.resize(2 * (d + 1), 1.0);
    let w = weights.map(ToOwned::to_owned).unwrap_or_else(|| vec![1.0; controls.len()]);
    append_nurbs_spline_to_sketch(sketch, controls, degree, knots, w)
}

fn append_nurbs_spline_to_sketch(
    sketch: &mut Sketch,
    controls: &[Point2],
    degree: u8,
    knots: Vec<f64>,
    weights: Vec<f64>,
) -> Result<(), String> {
    if controls.len() < 2 {
        return Ok(());
    }
    let mut pt_ids = Vec::with_capacity(controls.len());
    for &p in controls {
        pt_ids.push(
            sketch
                .add_point(Vec2::new(p.x, p.y), None)
                .map_err(|e| format!("2D spline pt: {e}"))?,
        );
    }
    sketch
        .add_curve(
            CurveKind::Spline {
                pts: pt_ids,
                control: true,
                degree,
                periodic: false,
                nurbs: Some(Nurbs { knots, weights }),
            },
            None,
        )
        .map_err(|e| format!("2D spline curve: {e}"))?;
    Ok(())
}

fn loop2_to_polygon(loop2: &Loop2) -> Vec<[f64; 2]> {
    let all_lines = loop2.segs.iter().all(|s| matches!(s, Seg2::Line { .. }));
    if all_lines {
        return loop2
            .segs
            .iter()
            .filter_map(|s| match *s {
                Seg2::Line { a, .. } => Some([a.x, a.y]),
                _ => None,
            })
            .collect();
    }
    loop_polyline(loop2, 0.02).into_iter().map(|v| [v.x, v.y]).collect()
}

fn regions_to_i_overlay_shapes(regions: &[Region2]) -> Vec<Vec<Vec<[f64; 2]>>> {
    let mut shapes = Vec::with_capacity(regions.len());
    for region in regions {
        let mut outer = clean_polygon(&loop2_to_polygon(&region.outer), 1.0e-5);
        if outer.len() < 3 {
            continue;
        }
        if polygon_signed_area(&outer) < 0.0 {
            outer.reverse();
        }
        let mut contours = Vec::with_capacity(1 + region.holes.len());
        contours.push(outer);
        for hole in &region.holes {
            let mut h = clean_polygon(&loop2_to_polygon(hole), 1.0e-5);
            if h.len() < 3 {
                continue;
            }
            if polygon_signed_area(&h) > 0.0 {
                h.reverse();
            }
            contours.push(h);
        }
        shapes.push(contours);
    }
    shapes
}

fn append_i_overlay_shapes_to_sketch(
    sketch: &mut Sketch,
    shapes: &[Vec<Vec<[f64; 2]>>],
    corner_radius: f64,
) -> Result<(), String> {
    for shape in shapes {
        for contour in shape {
            let poly = clean_polygon(contour, 1.0e-5);
            if poly.len() < 3 || polygon_signed_area(&poly).abs() < MIN_LOOP_AREA {
                continue;
            }
            if corner_radius > 1.0e-6 {
                let mut ccw = poly;
                if polygon_signed_area(&ccw) < 0.0 {
                    ccw.reverse();
                }
                add_rounded_polygon_to_sketch(sketch, &ccw, corner_radius)?;
            } else {
                let mut ids = Vec::with_capacity(poly.len());
                for &[x, y] in &poly {
                    ids.push(
                        sketch
                            .add_point(Vec2::new(x, y), None)
                            .map_err(|e| format!("2D contour pt: {e}"))?,
                    );
                }
                for i in 0..ids.len() {
                    let a = ids[i];
                    let b = ids[(i + 1) % ids.len()];
                    if a != b {
                        let _ = sketch.add_line_pts(a, b, None);
                    }
                }
            }
        }
    }
    Ok(())
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1.0e-12 { Some([v[0] / len, v[1] / len, v[2] / len]) } else { None }
}
