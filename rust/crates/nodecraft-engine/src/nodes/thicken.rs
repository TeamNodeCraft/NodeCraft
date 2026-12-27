//! Thicken: polymorphic node that thickens either:
//! - **3D sheet bodies** into solids (or offsets their surfaces along face normals), or
//! - **2D sketches** (open, non-watertight, crossing rib networks, or closed loops) into a
//!   watertight 2D profile sketch with configurable end caps (`Round`, `Butt`, `Square`,
//!   `Point`) and corner joins (`Round`, `Miter`, `Bevel`), ready for `Extrude`, `Revolve`,
//!   `Loft`, `Boolean`, or `2D Plan`.

use std::f64::consts::{PI, TAU};
use std::sync::Arc;

use nodecraft_solidcore::{Brep, SolidBody};
use scx_num::Length;
use scx_num::vector2d::Point2;
use scx_profile::{Loop2, Region2, Seg2};

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::sketch::{
    CurveKind, OffsetOptions, Sketch, Vec2, catmull_rom_to_nurbs, offset_curves, sample_curve,
};
use crate::{Part, RequestIndex, SketchOutput};

const ENDPOINT_TOL: f64 = 1.0e-4;
const MITER_LIMIT_FACTOR: f64 = 4.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EndCap {
    Round,
    Butt,
    Square,
    Point,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CornerJoin {
    Round,
    Miter,
    Bevel,
}

/// Registered for the `thicken` contract id.
pub(crate) struct Thicken;

impl BuiltinNode for Thicken {
    fn node_types(&self) -> &'static [&'static str] {
        &["thicken"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape", "profile", "sketch"])? else {
            return Err("Thicken has no shape input".into());
        };
        if source.bodies.is_empty() && source.sketches.is_empty() {
            return Err("Thicken source Part is empty".into());
        }

        let mode = nodecraft_node_contract::resolve_choice_value("thicken", node.values, "mode")
            .map_err(|error| format!("Thicken: {error}"))?;
        let thickness = crate::contract_number("thicken", node.values, "thickness");
        if !thickness.is_finite() {
            return Err("Thicken thickness must be finite".into());
        }
        let both_sides = crate::contract_bool("thicken", node.values, "bothSides");
        let end_cap =
            match nodecraft_node_contract::resolve_choice_value("thicken", node.values, "endCap")
                .map_err(|error| format!("Thicken: {error}"))?
            {
                "round" => EndCap::Round,
                "butt" => EndCap::Butt,
                "square" => EndCap::Square,
                "point" => EndCap::Point,
                other => return Err(format!("Thicken: unsupported endCap {other:?}")),
            };
        let corner_join = match nodecraft_node_contract::resolve_choice_value(
            "thicken",
            node.values,
            "cornerJoin",
        )
        .map_err(|error| format!("Thicken: {error}"))?
        {
            "round" => CornerJoin::Round,
            "miter" => CornerJoin::Miter,
            "bevel" => CornerJoin::Bevel,
            other => return Err(format!("Thicken: unsupported cornerJoin {other:?}")),
        };

        if mode == "thicken" && thickness.abs() < 1e-9 {
            return Err("Thicken thickness must be non-zero".into());
        }

        let solids = source.realized_bodies()?;
        let mut bodies = Vec::with_capacity(solids.len());
        for (index, solid) in solids.into_iter().enumerate() {
            let source_inst = source.bodies.get(index);
            let result = match mode {
                "thicken" => {
                    let how = if both_sides {
                        let half = Length::from_mm(thickness.abs() / 2.0);
                        scx_offset::Thicken::Both { out: half, inside: half }
                    } else if thickness > 0.0 {
                        scx_offset::Thicken::Out(Length::from_mm(thickness))
                    } else {
                        scx_offset::Thicken::In(Length::from_mm(-thickness))
                    };
                    ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
                        let brep = solid.brep();
                        let done = kernel
                            .with_cx(|cx| {
                                scx_offset::thicken(brep.inner(), how, scx_offset::Join::Extend, cx)
                            })
                            .map_err(|error| format!("Thicken: {error}"))?;
                        let thickened = brep.carry_changes(done.body, &done.changes, &[]);
                        Ok(TaskResult::from(NodeOutput::Shape(SolidBody::new(thickened))))
                    }))?
                }
                "offset" => ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
                    let brep = solid.brep();
                    let inner = brep.inner();
                    let distance = Length::from_mm(thickness);
                    let asks: Vec<_> = inner.faces().map(|face| (face.id(), distance)).collect();
                    let aim = inner.resolution().approx().mm();
                    let out = kernel
                        .with_cx(|cx| scx_offset::offset_sheets(inner, &asks, aim, cx))
                        .map_err(|error| format!("Thicken offset: {error}"))?;
                    Ok(TaskResult::from(NodeOutput::Shape(SolidBody::new(Brep::new(
                        out.done.body,
                    )))))
                }))?,
                other => {
                    return Err(format!(
                        "Thicken mode {other:?} is not supported; expected thicken or offset."
                    ));
                }
            };

            let TaskResult { output, warnings } = result;
            ctx.warn(warnings);
            let body =
                output.into_shape().ok_or_else(|| "Thicken task returned no shape".to_owned())?;
            let new_face_count = body.brep().faces().count();
            let face_origins = source_inst
                .map(|u| crate::inherited_face_origins(&u.face_origins, new_face_count, node.id))
                .unwrap_or_default();
            bodies.push(crate::BodyInstance {
                body,
                placement: nodecraft_exact::Placement::identity(),
                realized: Default::default(),
                source: None,
                source_body: 0,
                name: source_inst.and_then(|u| u.name.clone()),
                color: source_inst.and_then(|u| u.color),
                material: source_inst.and_then(|u| u.material),
                provenance: source_inst.map(|u| u.provenance.clone()).unwrap_or_default(),
                face_origins,
            });
        }

        let mut sketches = Vec::with_capacity(source.sketches.len());
        for sketch_inst in &source.sketches {
            let realized = sketch_inst.realized();
            let (out_sketch, placement) = thicken_sketch_output(
                &realized,
                mode,
                thickness,
                both_sides,
                end_cap,
                corner_join,
            )?;
            sketches.push(crate::SketchInstance { output: Arc::new(out_sketch), placement });
        }
        if let Some(first) = sketches.first() {
            ctx.publish_sketch(node, Arc::new(first.realized()));
        }

        Ok(Part { bodies, sketches, datums: source.datums.clone(), physics: None, optics: None })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        3
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index
            .first_incoming_any(node.id, &["shape", "profile", "sketch"])
            .map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }
}

// ---------------------------------------------------------------------------
// 2D Sketch Thickening Engine
// ---------------------------------------------------------------------------

/// An oriented primitive curve piece extracted from a 2D sketch for thickening.
#[derive(Clone, Debug)]
enum StrokePiece {
    Line {
        a: Vec2,
        b: Vec2,
    },
    Arc {
        center: Vec2,
        radius: f64,
        start: f64,
        sweep: f64,
    },
    /// Exact free-form 2D segment (`Cubic`, `Bezier`, or `Conic`).
    Curve(Seg2),
}

fn seg2_start(seg: &Seg2) -> Vec2 {
    match *seg {
        Seg2::Line { a, .. } => Vec2::from(a),
        Seg2::Arc { centre, radius, start, .. } => {
            Vec2::new(centre.x + radius * start.cos(), centre.y + radius * start.sin())
        }
        Seg2::Cubic { p0, .. } => Vec2::from(p0),
        Seg2::Conic { a, .. } => Vec2::from(a),
        Seg2::Bezier(b) => Vec2::from(b.start()),
    }
}

fn seg2_end(seg: &Seg2) -> Vec2 {
    match *seg {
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

fn seg2_reversed(seg: &Seg2) -> Seg2 {
    match *seg {
        Seg2::Line { a, b } => Seg2::Line { a: b, b: a },
        Seg2::Arc { centre, radius, start, sweep } => {
            Seg2::Arc { centre, radius, start: start + sweep, sweep: -sweep }
        }
        Seg2::Cubic { p0, p1, p2, p3 } => Seg2::Cubic { p0: p3, p1: p2, p2: p1, p3: p0 },
        Seg2::Conic { a, apex, b, w } => Seg2::Conic { a: b, apex, b: a, w },
        Seg2::Bezier(b) => Seg2::Bezier(b.reversed()),
    }
}

fn seg2_tangent(seg: &Seg2, at_end: bool) -> Option<Vec2> {
    let res = scx_num::units::Resolution::default();
    if let Ok(scx_seg) = scx_planar::Segment::from_loose(seg, res) {
        let d = scx_seg.derivative_at(if at_end { 1.0 } else { 0.0 });
        if let Some(u) = Vec2::new(d.x, d.y).normalized() {
            return Some(u);
        }
    }
    match *seg {
        Seg2::Cubic { p0, p1, p2, p3 } => {
            let (a, b) = if at_end { (p2, p3) } else { (p0, p1) };
            Vec2::new(b.x - a.x, b.y - a.y)
                .normalized()
                .or_else(|| Vec2::new(p3.x - p0.x, p3.y - p0.y).normalized())
        }
        Seg2::Conic { a, apex, b, .. } => {
            let (u, v) = if at_end { (apex, b) } else { (a, apex) };
            Vec2::new(v.x - u.x, v.y - u.y)
                .normalized()
                .or_else(|| Vec2::new(b.x - a.x, b.y - a.y).normalized())
        }
        Seg2::Bezier(bez) => {
            let c = bez.controls();
            if c.len() < 2 {
                return None;
            }
            if at_end {
                let last = *c.last().unwrap();
                c.iter()
                    .rev()
                    .skip(1)
                    .find_map(|&p| Vec2::new(last.x - p.x, last.y - p.y).normalized())
            } else {
                let first = c[0];
                c.iter().skip(1).find_map(|&p| Vec2::new(p.x - first.x, p.y - first.y).normalized())
            }
        }
        _ => None,
    }
}

fn seg2_with_start(seg: Seg2, p: Vec2) -> Seg2 {
    let pt = Point2::new(p.x, p.y);
    match seg {
        Seg2::Line { b, .. } => Seg2::Line { a: pt, b },
        Seg2::Cubic { p1, p2, p3, .. } => Seg2::Cubic { p0: pt, p1, p2, p3 },
        Seg2::Conic { apex, b, w, .. } => Seg2::Conic { a: pt, apex, b, w },
        Seg2::Bezier(bez) => {
            let mut c = bez.controls().to_vec();
            if !c.is_empty() {
                c[0] = pt;
            }
            scx_profile::Bezier::new(&c).map_or(Seg2::Bezier(bez), Seg2::Bezier)
        }
        other => other,
    }
}

fn seg2_with_end(seg: Seg2, p: Vec2) -> Seg2 {
    let pt = Point2::new(p.x, p.y);
    match seg {
        Seg2::Line { a, .. } => Seg2::Line { a, b: pt },
        Seg2::Cubic { p0, p1, p2, .. } => Seg2::Cubic { p0, p1, p2, p3: pt },
        Seg2::Conic { a, apex, w, .. } => Seg2::Conic { a, apex, b: pt, w },
        Seg2::Bezier(bez) => {
            let mut c = bez.controls().to_vec();
            if let Some(last) = c.last_mut() {
                *last = pt;
            }
            scx_profile::Bezier::new(&c).map_or(Seg2::Bezier(bez), Seg2::Bezier)
        }
        other => other,
    }
}

impl StrokePiece {
    fn start_pt(&self) -> Vec2 {
        match *self {
            Self::Line { a, .. } => a,
            Self::Arc { center, radius, start, .. } => {
                Vec2::new(center.x + radius * start.cos(), center.y + radius * start.sin())
            }
            Self::Curve(ref seg) => seg2_start(seg),
        }
    }

    fn end_pt(&self) -> Vec2 {
        match *self {
            Self::Line { b, .. } => b,
            Self::Arc { center, radius, start, sweep } => {
                let end = start + sweep;
                Vec2::new(center.x + radius * end.cos(), center.y + radius * end.sin())
            }
            Self::Curve(ref seg) => seg2_end(seg),
        }
    }

    fn start_tangent(&self) -> Option<Vec2> {
        match *self {
            Self::Line { a, b } => (b - a).normalized(),
            Self::Arc { start, sweep, .. } => {
                let sign = if sweep >= 0.0 { 1.0 } else { -1.0 };
                Some(Vec2::new(-start.sin() * sign, start.cos() * sign))
            }
            Self::Curve(ref seg) => seg2_tangent(seg, false),
        }
    }

    fn end_tangent(&self) -> Option<Vec2> {
        match *self {
            Self::Line { a, b } => (b - a).normalized(),
            Self::Arc { start, sweep, .. } => {
                let end = start + sweep;
                let sign = if sweep >= 0.0 { 1.0 } else { -1.0 };
                Some(Vec2::new(-end.sin() * sign, end.cos() * sign))
            }
            Self::Curve(ref seg) => seg2_tangent(seg, true),
        }
    }

    fn reversed(&self) -> Self {
        match *self {
            Self::Line { a, b } => Self::Line { a: b, b: a },
            Self::Arc { center, radius, start, sweep } => {
                Self::Arc { center, radius, start: start + sweep, sweep: -sweep }
            }
            Self::Curve(ref seg) => Self::Curve(seg2_reversed(seg)),
        }
    }
}

fn thicken_sketch_output(
    source: &SketchOutput,
    mode: &str,
    thickness: f64,
    both_sides: bool,
    end_cap: EndCap,
    corner_join: CornerJoin,
) -> Result<(SketchOutput, nodecraft_exact::Placement), String> {
    let matrix = source.matrix();
    let placement = nodecraft_exact::Placement::from_matrix(matrix);

    if mode == "offset" {
        if thickness.abs() < 1.0e-9 {
            return Ok((source.clone(), placement));
        }
        if !source.profiles.is_empty() {
            let offset = super::planar2d::offset_sketch(source, thickness, 0.0)?;
            return Ok((offset, placement));
        }
        // Open curves: offset via `nodecraft_sketch::offset_curves`.
        let mut s = source.sketch.clone();
        let seed: Vec<usize> = s
            .curves
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.construction && !c.centerline)
            .map(|(i, _)| i)
            .collect();
        if seed.is_empty() {
            return Err("Thicken offset: sketch contains no geometry curves".into());
        }
        let side_pt = first_curve_side_point(&s, seed[0], thickness);
        let opts = OffsetOptions { distance: thickness.abs(), chain: true, symmetric: both_sides };
        let created = offset_curves(&mut s, &seed, side_pt, opts)
            .map_err(|e| format!("Thicken sketch offset: {e}"))?;
        let mut out = Sketch::new();
        for ci in created {
            copy_curve_to_sketch(&s, ci, &mut out)?;
        }
        return Ok((SketchOutput::new(out).with_affine(matrix), placement));
    }

    // `mode == "thicken"`: build exact thickened 2D Region2 pieces for every
    // non-construction curve (closed loops, circles, open arcs, lines, splines)
    // and boolean-union them into one watertight 2D profile Sketch.
    let (left, right) = if both_sides {
        let half = thickness.abs() * 0.5;
        (half, -half)
    } else if thickness > 0.0 {
        (thickness, 0.0)
    } else {
        (0.0, thickness)
    };

    let sketch = &source.sketch;
    let mut regions: Vec<Region2> = Vec::new();
    let mut pieces: Vec<StrokePiece> = Vec::new();

    for (ci, curve) in sketch.curves.iter().enumerate() {
        if curve.construction || curve.centerline {
            continue;
        }
        match &curve.kind {
            CurveKind::Circle { c, r } => {
                if let Some(center) = sketch.point(*c) {
                    // For circles, +left expands outward, -right expands inward.
                    if let Some(reg) = thicken_circle_region(center, *r, left, right) {
                        regions.push(reg);
                    }
                }
            }
            CurveKind::Ellipse { c, m, r } => {
                if let (Some(pc), Some(pm)) = (sketch.point(*c), sketch.point(*m)) {
                    let major = pm - pc;
                    let a_len = major.length();
                    if a_len > 1.0e-7 && *r > 1.0e-7 {
                        let u = major * (1.0 / a_len);
                        let minor = Vec2::new(-u.y, u.x) * *r;
                        let w = std::f64::consts::FRAC_1_SQRT_2;
                        let pts = [pc + major, pc + minor, pc - major, pc - minor];
                        let apices = [
                            pc + major + minor,
                            pc - major + minor,
                            pc - major - minor,
                            pc + major - minor,
                        ];
                        for k in 0..4 {
                            pieces.push(StrokePiece::Curve(Seg2::Conic {
                                a: pts[k].into(),
                                apex: apices[k].into(),
                                b: pts[(k + 1) % 4].into(),
                                w,
                            }));
                        }
                    }
                }
            }
            CurveKind::Line { a, b } => {
                if let (Some(pa), Some(pb)) = (sketch.point(*a), sketch.point(*b))
                    && pa.dist(pb) > 1.0e-7
                {
                    pieces.push(StrokePiece::Line { a: pa, b: pb });
                }
            }
            CurveKind::Arc { c, a, b } => {
                if let (Some(pc), Some(pa), Some(pb)) =
                    (sketch.point(*c), sketch.point(*a), sketch.point(*b))
                {
                    let radius = pc.dist(pa);
                    if radius > 1.0e-7 && pa.dist(pb) > 1.0e-7 {
                        let start = (pa.y - pc.y).atan2(pa.x - pc.x);
                        let end = (pb.y - pc.y).atan2(pb.x - pc.x);
                        let mut sweep = end - start;
                        while sweep <= 0.0 {
                            sweep += TAU;
                        }
                        pieces.push(StrokePiece::Arc { center: pc, radius, start, sweep });
                    }
                }
            }
            CurveKind::Spline { pts, degree, periodic, nurbs, .. } => {
                let coords: Vec<Vec2> = pts.iter().filter_map(|&idx| sketch.point(idx)).collect();
                let exact_segs = if let Some(n) = nurbs {
                    n.to_segs(&coords, *degree)
                } else {
                    catmull_rom_to_nurbs(&coords, *periodic)
                        .and_then(|(ctrl, n)| n.to_segs(&ctrl, 3))
                };
                if let Some(segs) = exact_segs
                    && !segs.is_empty()
                {
                    for seg in segs {
                        match seg {
                            Seg2::Line { a, b } => {
                                let pa = Vec2::from(a);
                                let pb = Vec2::from(b);
                                if pa.dist(pb) > 1.0e-7 {
                                    pieces.push(StrokePiece::Line { a: pa, b: pb });
                                }
                            }
                            Seg2::Arc { centre, radius, start, sweep } => {
                                pieces.push(StrokePiece::Arc {
                                    center: Vec2::from(centre),
                                    radius,
                                    start,
                                    sweep,
                                });
                            }
                            other => pieces.push(StrokePiece::Curve(other)),
                        }
                    }
                } else {
                    let pts = sample_curve(sketch, ci, 32);
                    append_polyline_pieces(&pts, *periodic, &mut pieces);
                }
            }
        }
    }

    if !pieces.is_empty() {
        thicken_stroke_graph(&pieces, left, right, end_cap, corner_join, &mut regions);
    }

    if regions.is_empty() {
        return Err("Thicken: sketch produced no valid thickened geometry".into());
    }

    let result_sketch = super::planar2d::union_regions_to_sketch(&regions)?;
    let out = SketchOutput::new(result_sketch).with_affine(matrix);
    if out.profiles.is_empty() {
        return Err("Thicken: thickened sketch produced no closed profile".into());
    }
    Ok((out, placement))
}

fn append_polyline_pieces(raw: &[Vec2], closed: bool, out: &mut Vec<StrokePiece>) {
    let mut pts: Vec<Vec2> = Vec::with_capacity(raw.len());
    for &p in raw {
        if pts.last().is_none_or(|prev| prev.dist(p) > 1.0e-5) {
            pts.push(p);
        }
    }
    if closed && pts.len() >= 2 && pts.first().unwrap().dist(*pts.last().unwrap()) <= 1.0e-4 {
        pts.pop();
    }
    if pts.len() < 2 {
        return;
    }
    let count = if closed { pts.len() } else { pts.len() - 1 };
    for i in 0..count {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        if a.dist(b) > 1.0e-6 {
            out.push(StrokePiece::Line { a, b });
        }
    }
}

/// Group stroke pieces into consistently oriented chains/loops, emit thickened
/// ribbons with end caps at degree-1 endpoints and corner joins at interior vertices.
fn thicken_stroke_graph(
    pieces: &[StrokePiece],
    left: f64,
    right: f64,
    end_cap: EndCap,
    corner_join: CornerJoin,
    regions: &mut Vec<Region2>,
) {
    // 1. Cluster endpoints into vertex IDs.
    let mut verts: Vec<Vec2> = Vec::new();
    let mut intern = |p: Vec2| -> usize {
        if let Some(id) = verts.iter().position(|v| v.dist(p) <= ENDPOINT_TOL) {
            return id;
        }
        let id = verts.len();
        verts.push(p);
        id
    };

    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(pieces.len());
    let mut adj: Vec<Vec<usize>> = Vec::new();
    for (ei, p) in pieces.iter().enumerate() {
        let u = intern(p.start_pt());
        let v = intern(p.end_pt());
        let need = u.max(v) + 1;
        while adj.len() < need {
            adj.push(Vec::new());
        }
        edges.push((u, v));
        adj[u].push(ei);
        if v != u {
            adj[v].push(ei);
        }
    }
    let degrees: Vec<usize> = adj.iter().map(Vec::len).collect();

    // 2. Walk maximal consistently oriented chains (starting at deg != 2 vertices
    //    first, then remaining closed loops where every vertex has deg == 2).
    let mut used = vec![false; pieces.len()];
    let mut chains: Vec<(Vec<StrokePiece>, bool, usize, usize)> = Vec::new();

    for start_v in 0..verts.len() {
        if degrees[start_v] == 2 {
            continue;
        }
        for &first_e in &adj[start_v] {
            if used[first_e] {
                continue;
            }
            let (chain, end_v) =
                walk_chain(start_v, first_e, pieces, &edges, &adj, &degrees, &mut used);
            let is_closed = start_v == end_v && degrees[start_v] == 2;
            chains.push((chain, is_closed, start_v, end_v));
        }
    }
    // Remaining unused edges form pure degree-2 closed loops.
    for ei in 0..pieces.len() {
        if used[ei] {
            continue;
        }
        let start_v = edges[ei].0;
        let (mut chain, end_v) = walk_chain(start_v, ei, pieces, &edges, &adj, &degrees, &mut used);
        let is_closed = start_v == end_v;
        // Orient closed loops CW so +left points outward (matching OffsetCurve convention).
        if is_closed && chain_signed_area(&chain) > 0.0 {
            chain.reverse();
            for p in &mut chain {
                *p = p.reversed();
            }
        }
        chains.push((chain, is_closed, start_v, end_v));
    }

    // 3. Emit thickened ribbons + end caps + interior corner joins for every chain.
    for (chain, is_closed, start_v, end_v) in &chains {
        let n = chain.len();
        if n == 0 {
            continue;
        }
        let start_is_open = !*is_closed && degrees[*start_v] == 1;
        let end_is_open = !*is_closed && degrees[*end_v] == 1;

        for (i, piece) in chain.iter().enumerate() {
            let cap_start = if i == 0 && start_is_open { Some(end_cap) } else { None };
            let cap_end = if i + 1 == n && end_is_open { Some(end_cap) } else { None };
            if let Some(reg) = thicken_piece(piece, left, right, cap_start, cap_end) {
                regions.push(reg);
            }
        }

        // Interior joins along the chain (and wrap-around join for closed loops).
        let join_count = if *is_closed { n } else { n.saturating_sub(1) };
        for i in 0..join_count {
            let prev = &chain[i];
            let next = &chain[(i + 1) % n];
            let corner = prev.end_pt();
            if let (Some(t0), Some(t1)) = (prev.end_tangent(), next.start_tangent())
                && let Some(join_reg) = corner_join_region(corner, t0, t1, left, right, corner_join)
            {
                regions.push(join_reg);
            }
        }
    }

    // 4. At high-degree junctions (deg >= 3, e.g. T-junctions or star hubs), add
    //    a small smoothing hub matching `corner_join` when centered so branches fuse cleanly.
    let hub_r = (left.max(0.0)).min((-right).max(0.0));
    if corner_join == CornerJoin::Round && hub_r > 1.0e-5 {
        for (vi, &deg) in degrees.iter().enumerate() {
            if deg >= 3 {
                regions.push(disk_region(verts[vi], hub_r));
            }
        }
    }
}

fn walk_chain(
    start_v: usize,
    first_e: usize,
    pieces: &[StrokePiece],
    edges: &[(usize, usize)],
    adj: &[Vec<usize>],
    degrees: &[usize],
    used: &mut [bool],
) -> (Vec<StrokePiece>, usize) {
    let mut chain = Vec::new();
    let mut cur_v = start_v;
    let mut cur_e = first_e;

    loop {
        used[cur_e] = true;
        let (u, v) = edges[cur_e];
        let (piece, next_v) =
            if u == cur_v { (pieces[cur_e].clone(), v) } else { (pieces[cur_e].reversed(), u) };
        chain.push(piece);
        cur_v = next_v;

        if cur_v == start_v || degrees[cur_v] != 2 {
            break;
        }
        let Some(&next_e) = adj[cur_v].iter().find(|&&e| !used[e]) else {
            break;
        };
        cur_e = next_e;
    }

    (chain, cur_v)
}

fn chain_signed_area(chain: &[StrokePiece]) -> f64 {
    let mut area = 0.0;
    for p in chain {
        match *p {
            StrokePiece::Curve(ref seg) => {
                let poly = crate::sketch::loop_polyline(&Loop2 { segs: vec![*seg] }, 0.1);
                for w in poly.windows(2) {
                    area += w[0].x * w[1].y - w[1].x * w[0].y;
                }
            }
            _ => {
                let a = p.start_pt();
                let b = p.end_pt();
                area += a.x * b.y - b.x * a.y;
            }
        }
    }
    area * 0.5
}

fn thicken_circle_region(center: Vec2, r: f64, left: f64, right: f64) -> Option<Region2> {
    let r_out = r + left;
    let r_in = r + right;
    if r_out <= 1.0e-5 {
        return None;
    }
    let outer = circle_loop_ccw(center, r_out);
    let holes = if r_in > 1.0e-4 && r_in < r_out - 1.0e-5 {
        vec![circle_loop_cw(center, r_in)]
    } else {
        Vec::new()
    };
    Some(Region2::new(outer, holes))
}

fn disk_region(center: Vec2, r: f64) -> Region2 {
    Region2::new(circle_loop_ccw(center, r), Vec::new())
}

fn circle_loop_ccw(center: Vec2, r: f64) -> Loop2 {
    let c = Point2::new(center.x, center.y);
    Loop2 {
        segs: vec![
            Seg2::Arc { centre: c, radius: r, start: 0.0, sweep: PI },
            Seg2::Arc { centre: c, radius: r, start: PI, sweep: PI },
        ],
    }
}

fn circle_loop_cw(center: Vec2, r: f64) -> Loop2 {
    let c = Point2::new(center.x, center.y);
    Loop2 {
        segs: vec![
            Seg2::Arc { centre: c, radius: r, start: 0.0, sweep: -PI },
            Seg2::Arc { centre: c, radius: r, start: -PI, sweep: -PI },
        ],
    }
}

/// Build an exact closed CCW [`Region2`] for a single line or arc piece with
/// optional start and end caps.
fn thicken_piece(
    piece: &StrokePiece,
    left: f64,
    right: f64,
    cap_start: Option<EndCap>,
    cap_end: Option<EndCap>,
) -> Option<Region2> {
    let width = left - right;
    if width <= 1.0e-6 {
        return None;
    }
    let half_w = width * 0.5;
    let center_shift = (left + right) * 0.5;

    match *piece {
        StrokePiece::Line { a, b } => {
            let t = (b - a).normalized()?;
            let n = Vec2::new(-t.y, t.x);
            let r0 = a + n * right;
            let r1 = b + n * right;
            let l1 = b + n * left;
            let l0 = a + n * left;

            let mut segs = Vec::with_capacity(8);
            segs.push(Seg2::Line { a: r0.into(), b: r1.into() });
            append_cap_segs(&mut segs, r1, l1, b + n * center_shift, t, half_w, cap_end);
            segs.push(Seg2::Line { a: l1.into(), b: l0.into() });
            append_cap_segs(&mut segs, l0, r0, a + n * center_shift, -t, half_w, cap_start);
            Some(Region2::new(Loop2 { segs }, Vec::new()))
        }
        StrokePiece::Arc { center, radius, start, sweep } => {
            // For a CCW arc (sweep > 0), left normal points INWARD (-radial);
            // for a CW arc (sweep < 0), left normal points OUTWARD (+radial).
            let sign = if sweep >= 0.0 { 1.0 } else { -1.0 };
            let r_left = radius - sign * left;
            let r_right = radius - sign * right;
            let end = start + sweep;

            let pt_at = |rad: f64, ang: f64| {
                Vec2::new(center.x + rad * ang.cos(), center.y + rad * ang.sin())
            };
            let t_start = Vec2::new(-start.sin() * sign, start.cos() * sign);
            let t_end = Vec2::new(-end.sin() * sign, end.cos() * sign);
            let n_start = Vec2::new(-t_start.y, t_start.x);
            let n_end = Vec2::new(-t_end.y, t_end.x);

            // If the inner radius collapses (<= 0), fall back to chorded thickening
            // so tight arcs still thicken cleanly without inverted arcs.
            if r_left <= 1.0e-4 || r_right <= 1.0e-4 {
                let steps = ((sweep.abs() / TAU) * 32.0).ceil().clamp(4.0, 32.0) as usize;
                let mut poly_segs = Vec::new();
                let mut left_pts = Vec::with_capacity(steps + 1);
                let mut right_pts = Vec::with_capacity(steps + 1);
                for i in 0..=steps {
                    let ang = start + sweep * (i as f64 / steps as f64);
                    let base = pt_at(radius, ang);
                    let t = Vec2::new(-ang.sin() * sign, ang.cos() * sign);
                    let n = Vec2::new(-t.y, t.x);
                    left_pts.push(base + n * left);
                    right_pts.push(base + n * right);
                }
                for w in right_pts.windows(2) {
                    if w[0].dist(w[1]) > 1.0e-6 {
                        poly_segs.push(Seg2::Line { a: w[0].into(), b: w[1].into() });
                    }
                }
                append_cap_segs(
                    &mut poly_segs,
                    *right_pts.last().unwrap(),
                    *left_pts.last().unwrap(),
                    pt_at(radius, end) + n_end * center_shift,
                    t_end,
                    half_w,
                    cap_end,
                );
                for w in left_pts.windows(2).rev() {
                    if w[1].dist(w[0]) > 1.0e-6 {
                        poly_segs.push(Seg2::Line { a: w[1].into(), b: w[0].into() });
                    }
                }
                append_cap_segs(
                    &mut poly_segs,
                    left_pts[0],
                    right_pts[0],
                    pt_at(radius, start) + n_start * center_shift,
                    -t_start,
                    half_w,
                    cap_start,
                );
                return Some(Region2::new(Loop2 { segs: poly_segs }, Vec::new()));
            }

            let c = Point2::new(center.x, center.y);
            let r0 = pt_at(r_right, start);
            let r1 = pt_at(r_right, end);
            let l1 = pt_at(r_left, end);
            let l0 = pt_at(r_left, start);

            let mut segs = Vec::with_capacity(8);
            segs.push(Seg2::Arc { centre: c, radius: r_right, start, sweep });
            append_cap_segs(
                &mut segs,
                r1,
                l1,
                pt_at(radius, end) + n_end * center_shift,
                t_end,
                half_w,
                cap_end,
            );
            segs.push(Seg2::Arc { centre: c, radius: r_left, start: end, sweep: -sweep });
            append_cap_segs(
                &mut segs,
                l0,
                r0,
                pt_at(radius, start) + n_start * center_shift,
                -t_start,
                half_w,
                cap_start,
            );
            Some(Region2::new(Loop2 { segs }, Vec::new()))
        }
        StrokePiece::Curve(ref seg) => {
            let p_start = seg2_start(seg);
            let p_end = seg2_end(seg);
            let t_start = seg2_tangent(seg, false)?;
            let t_end = seg2_tangent(seg, true)?;
            let n_start = Vec2::new(-t_start.y, t_start.x);
            let n_end = Vec2::new(-t_end.y, t_end.x);
            let r0 = p_start + n_start * right;
            let r1 = p_end + n_end * right;
            let l1 = p_end + n_end * left;
            let l0 = p_start + n_start * left;

            if let (Some(mut right_segs), Some(mut left_fwd)) = (
                super::planar2d::offset_seg2_exact(seg, right),
                super::planar2d::offset_seg2_exact(seg, left),
            ) {
                // Snap endpoints exactly to the analytical end normals so adjacent
                // caps and tangent lines meet cleanly with zero gap.
                if let Some(first) = right_segs.first_mut() {
                    *first = seg2_with_start(*first, r0);
                }
                if let Some(last) = right_segs.last_mut() {
                    *last = seg2_with_end(*last, r1);
                }
                if let Some(first) = left_fwd.first_mut() {
                    *first = seg2_with_start(*first, l0);
                }
                if let Some(last) = left_fwd.last_mut() {
                    *last = seg2_with_end(*last, l1);
                }
                let left_rev: Vec<Seg2> = left_fwd.iter().rev().map(seg2_reversed).collect();

                let mut segs = Vec::with_capacity(right_segs.len() + left_rev.len() + 6);
                segs.extend(right_segs);
                append_cap_segs(
                    &mut segs,
                    r1,
                    l1,
                    p_end + n_end * center_shift,
                    t_end,
                    half_w,
                    cap_end,
                );
                segs.extend(left_rev);
                append_cap_segs(
                    &mut segs,
                    l0,
                    r0,
                    p_start + n_start * center_shift,
                    -t_start,
                    half_w,
                    cap_start,
                );
                return Some(Region2::new(Loop2 { segs }, Vec::new()));
            }

            // Fallback when exact planar offset fails (e.g. offset exceeds radius of curvature).
            let res = scx_num::units::Resolution::default();
            let scx_seg = scx_planar::Segment::from_loose(seg, res).ok()?;
            let sp = scx_seg.points();
            let steps = 32usize;
            let mut left_pts = Vec::with_capacity(steps + 1);
            let mut right_pts = Vec::with_capacity(steps + 1);
            for i in 0..=steps {
                let t = i as f64 / steps as f64;
                let base = Vec2::from(sp.point(t));
                let d = scx_seg.derivative_at(t);
                let tan = Vec2::new(d.x, d.y).normalized().unwrap_or(t_start);
                let n = Vec2::new(-tan.y, tan.x);
                left_pts.push(base + n * left);
                right_pts.push(base + n * right);
            }
            let mut poly_segs = Vec::new();
            for w in right_pts.windows(2) {
                if w[0].dist(w[1]) > 1.0e-6 {
                    poly_segs.push(Seg2::Line { a: w[0].into(), b: w[1].into() });
                }
            }
            append_cap_segs(
                &mut poly_segs,
                *right_pts.last().unwrap(),
                *left_pts.last().unwrap(),
                p_end + n_end * center_shift,
                t_end,
                half_w,
                cap_end,
            );
            for w in left_pts.windows(2).rev() {
                if w[1].dist(w[0]) > 1.0e-6 {
                    poly_segs.push(Seg2::Line { a: w[1].into(), b: w[0].into() });
                }
            }
            append_cap_segs(
                &mut poly_segs,
                left_pts[0],
                right_pts[0],
                p_start + n_start * center_shift,
                -t_start,
                half_w,
                cap_start,
            );
            Some(Region2::new(Loop2 { segs: poly_segs }, Vec::new()))
        }
    }
}

/// Append exact segments closing a ribbon end from `from` to `to` (CCW around
/// the thickened ribbon interior) pointing along `outward_dir`.
fn append_cap_segs(
    segs: &mut Vec<Seg2>,
    from: Vec2,
    to: Vec2,
    center: Vec2,
    outward_dir: Vec2,
    half_w: f64,
    cap: Option<EndCap>,
) {
    match cap.unwrap_or(EndCap::Butt) {
        EndCap::Butt => {
            segs.push(Seg2::Line { a: from.into(), b: to.into() });
        }
        EndCap::Square => {
            let ext_from = from + outward_dir * half_w;
            let ext_to = to + outward_dir * half_w;
            segs.push(Seg2::Line { a: from.into(), b: ext_from.into() });
            segs.push(Seg2::Line { a: ext_from.into(), b: ext_to.into() });
            segs.push(Seg2::Line { a: ext_to.into(), b: to.into() });
        }
        EndCap::Point => {
            let tip = center + outward_dir * half_w;
            segs.push(Seg2::Line { a: from.into(), b: tip.into() });
            segs.push(Seg2::Line { a: tip.into(), b: to.into() });
        }
        EndCap::Round => {
            let start = (from.y - center.y).atan2(from.x - center.x);
            segs.push(Seg2::Arc { centre: center.into(), radius: half_w, start, sweep: PI });
        }
    }
}

/// Build an exact convex CCW corner-join wedge filling the outer bend at `corner`
/// where incoming tangent `t0` turns to outgoing tangent `t1`.
fn corner_join_region(
    corner: Vec2,
    t0: Vec2,
    t1: Vec2,
    left: f64,
    right: f64,
    join: CornerJoin,
) -> Option<Region2> {
    let cross = t0.cross(t1);
    let dot = t0.dot(t1).clamp(-1.0, 1.0);
    if cross.abs() < 1.0e-6 {
        if dot > 0.0 {
            return None; // Collinear continuation.
        }
        // 180-degree hairpin reversal: add a round cap at the corner.
        let r = left.abs().max(right.abs());
        return (r > 1.0e-5).then(|| disk_region(corner, r));
    }

    let n0 = Vec2::new(-t0.y, t0.x);
    let n1 = Vec2::new(-t1.y, t1.x);

    // Left turn (cross > 0) exposes the right side; right turn (cross < 0) exposes the left side.
    let (d_outer, ccw_a_to_b) = if cross > 0.0 { (right, true) } else { (left, false) };
    let r = d_outer.abs();
    if r <= 1.0e-5 {
        return None;
    }

    let a = corner + n0 * d_outer;
    let b = corner + n1 * d_outer;
    if a.dist(b) <= 1.0e-6 {
        return None;
    }

    // Order the two outer endpoints `(p_start, p_end)` so `(corner -> p_start -> p_end -> corner)` is CCW.
    let (p_start, p_end) = if ccw_a_to_b { (a, b) } else { (b, a) };

    match join {
        CornerJoin::Bevel => Some(Region2::new(
            Loop2 {
                segs: vec![
                    Seg2::Line { a: corner.into(), b: p_start.into() },
                    Seg2::Line { a: p_start.into(), b: p_end.into() },
                    Seg2::Line { a: p_end.into(), b: corner.into() },
                ],
            },
            Vec::new(),
        )),
        CornerJoin::Round => {
            // When symmetric (`left == -right`), a full disk of radius `r` overlaps both
            // segments smoothly without grazing endpoints; otherwise emit the exact CCW sector.
            if (left + right).abs() <= 1.0e-6 {
                return Some(disk_region(corner, r));
            }
            let ang0 = (p_start.y - corner.y).atan2(p_start.x - corner.x);
            let ang1 = (p_end.y - corner.y).atan2(p_end.x - corner.x);
            let mut sweep = ang1 - ang0;
            while sweep <= 0.0 {
                sweep += TAU;
            }
            if sweep >= TAU - 1.0e-5 {
                return Some(disk_region(corner, r));
            }
            Some(Region2::new(
                Loop2 {
                    segs: vec![
                        Seg2::Line { a: corner.into(), b: p_start.into() },
                        Seg2::Arc { centre: corner.into(), radius: r, start: ang0, sweep },
                        Seg2::Line { a: p_end.into(), b: corner.into() },
                    ],
                },
                Vec::new(),
            ))
        }
        CornerJoin::Miter => {
            // Intersect outer edge line `(a, t0)` with outer edge line `(b, -t1)`.
            let denom = t0.cross(t1);
            let miter_pt = if denom.abs() > 1.0e-9 {
                let s = (b - a).cross(t1) / denom;
                let m = a + t0 * s;
                if corner.dist(m) <= r * MITER_LIMIT_FACTOR { Some(m) } else { None }
            } else {
                None
            };
            if let Some(m) = miter_pt {
                Some(Region2::new(
                    Loop2 {
                        segs: vec![
                            Seg2::Line { a: corner.into(), b: p_start.into() },
                            Seg2::Line { a: p_start.into(), b: m.into() },
                            Seg2::Line { a: m.into(), b: p_end.into() },
                            Seg2::Line { a: p_end.into(), b: corner.into() },
                        ],
                    },
                    Vec::new(),
                ))
            } else {
                // Exceeded miter limit: bevel cleanly.
                Some(Region2::new(
                    Loop2 {
                        segs: vec![
                            Seg2::Line { a: corner.into(), b: p_start.into() },
                            Seg2::Line { a: p_start.into(), b: p_end.into() },
                            Seg2::Line { a: p_end.into(), b: corner.into() },
                        ],
                    },
                    Vec::new(),
                ))
            }
        }
    }
}

fn first_curve_side_point(sketch: &Sketch, ci: usize, signed_dist: f64) -> Vec2 {
    let poly = sketch.polyline(ci);
    if poly.len() >= 2
        && let Some(t) = (poly[1] - poly[0]).normalized()
    {
        let n = Vec2::new(-t.y, t.x);
        let sign = if signed_dist >= 0.0 { 1.0 } else { -1.0 };
        return (poly[0] + poly[1]) * 0.5 + n * (sign * signed_dist.abs().max(1.0));
    }
    Vec2::new(0.0, signed_dist)
}

fn copy_curve_to_sketch(src: &Sketch, ci: usize, dst: &mut Sketch) -> Result<(), String> {
    let curve = &src.curves[ci];
    match &curve.kind {
        CurveKind::Line { a, b } => {
            let (Some(pa), Some(pb)) = (src.point(*a), src.point(*b)) else { return Ok(()) };
            dst.add_line(pa, pb, None, None, None).map_err(|e| e.to_string())?;
        }
        CurveKind::Circle { c, r } => {
            if let Some(pc) = src.point(*c) {
                dst.add_circle(pc, *r, None, None).map_err(|e| e.to_string())?;
            }
        }
        CurveKind::Arc { c, a, b } => {
            if let (Some(pc), Some(pa), Some(pb)) = (src.point(*c), src.point(*a), src.point(*b)) {
                dst.add_arc(pc, pa, pb, [None, None, None], None).map_err(|e| e.to_string())?;
            }
        }
        CurveKind::Ellipse { c, m, r } => {
            if let (Some(pc), Some(pm)) = (src.point(*c), src.point(*m)) {
                dst.add_ellipse(pc, pm, *r, None).map_err(|e| e.to_string())?;
            }
        }
        CurveKind::Spline { pts, control, degree, periodic, nurbs } => {
            let mut new_pts = Vec::with_capacity(pts.len());
            for &pi in pts {
                if let Some(p) = src.point(pi) {
                    new_pts.push(dst.add_point(p, None).map_err(|e| e.to_string())?);
                }
            }
            if new_pts.len() >= 2 {
                dst.add_curve(
                    CurveKind::Spline {
                        pts: new_pts,
                        control: *control,
                        degree: *degree,
                        periodic: *periodic,
                        nurbs: nurbs.clone(),
                    },
                    None,
                )
                .map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_protocol::Request;

    /// Four collinear spline control points on XY at `y` from `x = 0` to `x = 10`,
    /// so `loft` builds a flat 10x10 planar sheet.
    fn line_spline_values(y: f64) -> serde_json::Value {
        serde_json::json!({
            "points": [
                {"x": 0.0, "y": y},
                {"x": 3.0, "y": y},
                {"x": 7.0, "y": y},
                {"x": 10.0, "y": y}
            ],
            "degree": 3,
            "periodic": false
        })
    }

    /// Build a request with a 10x10 planar sheet (on XY, z=0) wired into a `thicken` node.
    fn planar_sheet_thicken_request(values: serde_json::Value, suppressed: bool) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["thicken"],
            "meshTargets": [],
            "nodes": [
                {
                    "id": "s1",
                    "type": "spline",
                    "values": line_spline_values(0.0),
                    "cache": {"key": "s1"}
                },
                {
                    "id": "s2",
                    "type": "spline",
                    "values": line_spline_values(10.0),
                    "cache": {"key": "s2"}
                },
                {
                    "id": "sheet",
                    "type": "loft",
                    "values": {"ruled": 1.0, "result": "surface"},
                    "cache": {"key": "sheet"}
                },
                {
                    "id": "thicken",
                    "type": "thicken",
                    "values": values,
                    "suppressed": suppressed,
                    "cache": {"key": "thicken"}
                }
            ],
            "connections": [
                {"from": "s1", "to": "sheet", "in": "bottom", "out": "sketch"},
                {"from": "s2", "to": "sheet", "in": "top", "out": "sketch"},
                {"from": "sheet", "to": "thicken", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("thicken request")
    }

    fn sketch_thicken_extrude_volume(sketch: &Sketch, thicken_vals: serde_json::Value) -> f64 {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["ext"],
            "meshTargets": [],
            "nodes": [
                {
                    "id": "sk",
                    "type": "sketch",
                    "values": {"sketch": serde_json::to_value(sketch).unwrap()},
                    "cache": {"key": "sk"}
                },
                {
                    "id": "th",
                    "type": "thicken",
                    "values": thicken_vals,
                    "cache": {"key": "th"}
                },
                {
                    "id": "ext",
                    "type": "extrude",
                    "values": {"distance": 10.0},
                    "cache": {"key": "ext"}
                }
            ],
            "connections": [
                {"from": "sk", "to": "th", "in": "shape", "out": "shape"},
                {"from": "th", "to": "ext", "in": "profile", "out": "shape"}
            ]
        }))
        .expect("sketch thicken request");
        let output = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(
            output.response.node_errors.is_empty(),
            "unexpected errors: {:?}",
            output.response.node_errors
        );
        let part = output.exact_parts.get("ext").expect("extruded thickened sketch");
        assert_eq!(part.bodies.len(), 1);
        let brep = &part.bodies[0].brep;
        assert!(brep.is_solid(), "extruded thickened sketch must be a closed solid");
        SolidBody::new((**brep).clone()).volume().expect("volume")
    }

    #[test]
    fn registry_routes_thicken() {
        let builtin = crate::nodes::find("thicken").expect("thicken registered");
        assert_eq!(builtin.node_types(), &["thicken"]);
        let values = serde_json::json!({});
        let view = NodeView::new("t", "thicken", &values, false);
        assert_eq!(
            builtin.body_layout(view, &[("shape", vec!["sheet".to_owned()])]),
            Some(vec!["sheet".to_owned()])
        );
    }

    #[test]
    fn thicken_planar_sheet_produces_closed_solid_with_expected_volume() {
        let request = planar_sheet_thicken_request(
            serde_json::json!({"mode": "thicken", "thickness": 3.0, "bothSides": false}),
            false,
        );
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(
            output.response.node_errors.is_empty(),
            "unexpected errors: {:?}",
            output.response.node_errors
        );
        let part = output.exact_parts.get("thicken").expect("thicken part");
        assert_eq!(part.bodies.len(), 1);
        let brep = &part.bodies[0].brep;
        assert!(brep.is_solid(), "thickened sheet must be a closed solid");
        let volume = SolidBody::new((**brep).clone()).volume().expect("volume");
        assert!((volume - 300.0).abs() < 1e-3, "expected volume 10*10*3 = 300.0, got {volume}");
    }

    #[test]
    fn thicken_both_sides_centers_thickness_around_sheet() {
        let request = planar_sheet_thicken_request(
            serde_json::json!({"mode": "thicken", "thickness": 4.0, "bothSides": true}),
            false,
        );
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(
            output.response.node_errors.is_empty(),
            "unexpected errors: {:?}",
            output.response.node_errors
        );
        let part = output.exact_parts.get("thicken").expect("thicken part");
        assert_eq!(part.bodies.len(), 1);
        let brep = &part.bodies[0].brep;
        assert!(brep.is_solid(), "both-sides thickened sheet must be a solid");
        let volume = SolidBody::new((**brep).clone()).volume().expect("volume");
        assert!((volume - 400.0).abs() < 1e-3, "expected volume 10*10*4 = 400.0, got {volume}");
        let (lo, hi) = brep.bounds().expect("bounds");
        assert!((lo[2] - (-2.0)).abs() < 1e-3, "expected min z = -2.0, got {}", lo[2]);
        assert!((hi[2] - 2.0).abs() < 1e-3, "expected max z = 2.0, got {}", hi[2]);
    }

    #[test]
    fn offset_mode_shifts_sheet_by_thickness() {
        let request = planar_sheet_thicken_request(
            serde_json::json!({"mode": "offset", "thickness": 5.0}),
            false,
        );
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(
            output.response.node_errors.is_empty(),
            "unexpected errors: {:?}",
            output.response.node_errors
        );
        let part = output.exact_parts.get("thicken").expect("thicken part");
        assert_eq!(part.bodies.len(), 1);
        let brep = &part.bodies[0].brep;
        assert!(!brep.is_solid(), "offset surface should remain a sheet");
        let (lo, hi) = brep.bounds().expect("bounds");
        assert!(
            (lo[2].abs() - 5.0).abs() < 1e-3 && (hi[2].abs() - 5.0).abs() < 1e-3,
            "expected sheet shifted by 5.0 in Z, got z in [{}, {}]",
            lo[2],
            hi[2]
        );
    }

    #[test]
    fn thicken_rejects_zero_thickness() {
        let request = planar_sheet_thicken_request(
            serde_json::json!({"mode": "thicken", "thickness": 0.0}),
            false,
        );
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        let error = output.response.node_errors.get("thicken").expect("zero thickness error");
        assert!(error.contains("non-zero"), "{error}");
    }

    #[test]
    fn thicken_errors_on_missing_shape() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["thicken"],
            "meshTargets": [],
            "nodes": [
                {"id": "thicken", "type": "thicken", "values": {}, "cache": {"key": "thicken"}}
            ],
            "connections": []
        }))
        .expect("missing shape request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        let error = output.response.node_errors.get("thicken").expect("missing shape error");
        assert!(error.contains("no shape input"), "{error}");
    }

    #[test]
    fn thicken_suppression_passes_upstream_sheet_through() {
        let request = planar_sheet_thicken_request(
            serde_json::json!({"mode": "thicken", "thickness": 3.0}),
            true,
        );
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(
            output.response.node_errors.is_empty(),
            "unexpected errors: {:?}",
            output.response.node_errors
        );
        let part = output.exact_parts.get("thicken").expect("suppressed thicken part");
        assert_eq!(part.bodies.len(), 1);
        assert!(
            !part.bodies[0].brep.is_solid(),
            "suppressed thicken must pass through original sheet"
        );
    }

    #[test]
    fn thicken_open_line_supports_all_four_end_caps() {
        let mut sk = Sketch::new();
        sk.add_line(Vec2::new(0.0, 0.0), Vec2::new(20.0, 0.0), None, None, None).unwrap();

        // Butt: 20 * 4 * 10 = 800 mm^3
        let v_butt = sketch_thicken_extrude_volume(
            &sk,
            serde_json::json!({"thickness": 4.0, "bothSides": true, "endCap": "butt"}),
        );
        assert!((v_butt - 800.0).abs() < 1.0, "butt volume {v_butt}");

        // Square: (20 + 4) * 4 * 10 = 960 mm^3
        let v_square = sketch_thicken_extrude_volume(
            &sk,
            serde_json::json!({"thickness": 4.0, "bothSides": true, "endCap": "square"}),
        );
        assert!((v_square - 960.0).abs() < 1.0, "square volume {v_square}");

        // Point: (20 * 4 + 2 * (0.5 * 4 * 2)) * 10 = (80 + 8) * 10 = 880 mm^3
        let v_point = sketch_thicken_extrude_volume(
            &sk,
            serde_json::json!({"thickness": 4.0, "bothSides": true, "endCap": "point"}),
        );
        assert!((v_point - 880.0).abs() < 1.0, "point volume {v_point}");

        // Round: (20 * 4 + pi * 2^2) * 10 = (80 + 4*pi) * 10 ~= 925.66 mm^3
        let v_round = sketch_thicken_extrude_volume(
            &sk,
            serde_json::json!({"thickness": 4.0, "bothSides": true, "endCap": "round"}),
        );
        let expected_round = (80.0 + 4.0 * PI) * 10.0;
        assert!(
            (v_round - expected_round).abs() < 2.0,
            "round volume {v_round} vs {expected_round}"
        );
    }

    #[test]
    fn thicken_crossing_ribs_and_l_corner_joins_union_cleanly() {
        // Crossing X-ribs (two open lines intersecting in the middle) -> single solid!
        let mut x_sk = Sketch::new();
        x_sk.add_line(Vec2::new(-10.0, 0.0), Vec2::new(10.0, 0.0), None, None, None).unwrap();
        x_sk.add_line(Vec2::new(0.0, -10.0), Vec2::new(0.0, 10.0), None, None, None).unwrap();
        // Area of two 20x2 butt bars minus 2x2 overlap = 40 + 40 - 4 = 76; extruded 10 -> 760 mm^3
        let v_cross = sketch_thicken_extrude_volume(
            &x_sk,
            serde_json::json!({"thickness": 2.0, "bothSides": true, "endCap": "butt"}),
        );
        assert!((v_cross - 760.0).abs() < 2.0, "crossing rib volume {v_cross}");

        // Open L-shape with Miter vs Round vs Bevel corner joins.
        let mut l_sk = Sketch::new();
        let p0 = l_sk.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let p1 = l_sk.add_point(Vec2::new(20.0, 0.0), None).unwrap();
        let p2 = l_sk.add_point(Vec2::new(20.0, 20.0), None).unwrap();
        l_sk.add_line_pts(p0, p1, None).unwrap();
        l_sk.add_line_pts(p1, p2, None).unwrap();

        let v_miter = sketch_thicken_extrude_volume(
            &l_sk,
            serde_json::json!({"thickness": 4.0, "bothSides": true, "endCap": "butt", "cornerJoin": "miter"}),
        );
        let v_round = sketch_thicken_extrude_volume(
            &l_sk,
            serde_json::json!({"thickness": 4.0, "bothSides": true, "endCap": "butt", "cornerJoin": "round"}),
        );
        let v_bevel = sketch_thicken_extrude_volume(
            &l_sk,
            serde_json::json!({"thickness": 4.0, "bothSides": true, "endCap": "butt", "cornerJoin": "bevel"}),
        );
        assert!(
            v_miter > v_round && v_round > v_bevel,
            "expected miter ({v_miter}) > round ({v_round}) > bevel ({v_bevel})"
        );
    }

    #[test]
    fn thicken_closed_box_with_internal_rib_creates_hollow_ribbed_wall() {
        let mut sk = Sketch::new();
        let p0 = sk.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let p1 = sk.add_point(Vec2::new(30.0, 0.0), None).unwrap();
        let p2 = sk.add_point(Vec2::new(30.0, 20.0), None).unwrap();
        let p3 = sk.add_point(Vec2::new(0.0, 20.0), None).unwrap();
        sk.add_line_pts(p0, p1, None).unwrap();
        sk.add_line_pts(p1, p2, None).unwrap();
        sk.add_line_pts(p2, p3, None).unwrap();
        sk.add_line_pts(p3, p0, None).unwrap();
        // Internal vertical rib across the middle.
        sk.add_line(Vec2::new(15.0, 0.0), Vec2::new(15.0, 20.0), None, None, None).unwrap();

        let vol = sketch_thicken_extrude_volume(
            &sk,
            serde_json::json!({"thickness": 2.0, "bothSides": true, "endCap": "butt", "cornerJoin": "miter"}),
        );
        // Outer 32x22 = 704; two inner pockets (13x18 each = 234 * 2 = 468); area = 236 -> vol = 2360 mm^3.
        assert!((vol - 2360.0).abs() < 5.0, "ribbed box volume {vol} vs 2360");
    }

    #[test]
    fn thicken_open_and_closed_g2_fillet_sketch_stays_smooth_exact_nurbs() {
        // 1. Open L-shape with a G2 fillet corner -> Thicken -> Extrude.
        let mut open_sk = Sketch::new();
        let p0 = open_sk.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let p1 = open_sk.add_point(Vec2::new(30.0, 0.0), None).unwrap();
        let p2 = open_sk.add_point(Vec2::new(30.0, 30.0), None).unwrap();
        let l0 = open_sk.add_line_pts(p0, p1, None).unwrap();
        let l1 = open_sk.add_line_pts(p1, p2, None).unwrap();
        crate::sketch::g2_fillet_corner(
            &mut open_sk,
            l0,
            l1,
            8.0,
            crate::sketch::DEFAULT_G2_SMOOTHNESS,
        )
        .expect("open g2 fillet");

        let run = |sk: &Sketch, vals: serde_json::Value| -> nodecraft_exact::ExactPart {
            let req: nodecraft_protocol::Request = serde_json::from_value(serde_json::json!({
                "requestId": 1,
                "targets": ["ext"],
                "meshTargets": [],
                "binaryMesh": false,
                "nodes": [
                    {"id": "sk", "type": "sketch", "cache": {"key": "sk"},
                     "values": {"sketch": serde_json::to_value(sk).unwrap()}},
                    {"id": "th", "type": "thicken", "cache": {"key": "th"}, "values": vals},
                    {"id": "ext", "type": "extrude", "cache": {"key": "ext"},
                     "values": {"distance": 10.0}}
                ],
                "connections": [
                    {"from": "sk", "to": "th", "in": "shape", "out": "shape"},
                    {"from": "th", "to": "ext", "in": "profile", "out": "shape"}
                ]
            }))
            .expect("thicken g2 request");
            let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
            assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
            out.exact_parts.get("ext").expect("extruded thickened g2").clone()
        };

        let open_ext = run(
            &open_sk,
            serde_json::json!({"thickness": 4.0, "bothSides": true, "endCap": "round"}),
        );
        assert_eq!(open_ext.bodies.len(), 1);
        let open_faces = open_ext.bodies[0].brep.faces().count();
        let open_nurbs = open_ext.bodies[0]
            .brep
            .faces()
            .filter(|f| matches!(f.surface(), nodecraft_solidcore::scx_surface::Surface::Nurbs(_)))
            .count();
        assert!(
            open_nurbs >= 2 && open_faces <= 10,
            "open G2 thickened ribbon must have smooth NURBS walls (not 32 facets), got {open_faces} faces ({open_nurbs} NURBS)"
        );

        // 2. Closed G2-filleted square -> Thicken(bothSides=true) -> Extrude.
        let mut closed_sk = Sketch::new();
        let q0 = closed_sk.add_point(Vec2::new(-20.0, -20.0), None).unwrap();
        let q1 = closed_sk.add_point(Vec2::new(20.0, -20.0), None).unwrap();
        let q2 = closed_sk.add_point(Vec2::new(20.0, 20.0), None).unwrap();
        let q3 = closed_sk.add_point(Vec2::new(-20.0, 20.0), None).unwrap();
        let c0 = closed_sk.add_line_pts(q0, q1, None).unwrap();
        let c1 = closed_sk.add_line_pts(q1, q2, None).unwrap();
        let _c2 = closed_sk.add_line_pts(q2, q3, None).unwrap();
        let _c3 = closed_sk.add_line_pts(q3, q0, None).unwrap();
        crate::sketch::g2_fillet_corner(
            &mut closed_sk,
            c0,
            c1,
            8.0,
            crate::sketch::DEFAULT_G2_SMOOTHNESS,
        )
        .expect("closed g2 fillet");

        let closed_ext = run(
            &closed_sk,
            serde_json::json!({"thickness": 4.0, "bothSides": true, "cornerJoin": "miter"}),
        );
        assert_eq!(closed_ext.bodies.len(), 1);
        let closed_faces = closed_ext.bodies[0].brep.faces().count();
        let closed_nurbs = closed_ext.bodies[0]
            .brep
            .faces()
            .filter(|f| matches!(f.surface(), nodecraft_solidcore::scx_surface::Surface::Nurbs(_)))
            .count();
        assert!(
            closed_nurbs >= 2 && closed_faces <= 12,
            "closed G2 thickened wall must have smooth NURBS walls (not 32 facets), got {closed_faces} faces ({closed_nurbs} NURBS)"
        );
    }
}
