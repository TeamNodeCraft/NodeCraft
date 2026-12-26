//! Surface Trim and Surface Untrim: trim a sheet or solid body by a plane,
//! intersecting body, or sketch/curve, and recover the natural untrimmed
//! underlying surface domain of selected faces as open sheet B-reps.

use std::borrow::Cow;

use nodecraft_solidcore::scx_brep::FaceId;
use nodecraft_solidcore::scx_num::extent1d::Extent1d;
use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::units::Length;
use nodecraft_solidcore::scx_num::vector2d::Point2;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::scx_planar::{Region, Segment};
use nodecraft_solidcore::scx_surface::{Plane, Surface};
use nodecraft_solidcore::{Brep, SolidBody};
use scx_boolean::BooleanOp;
use scx_curve::{Curve, Line};
use scx_local::{Holes, ProjectTrim, Untrim};

use super::{BuiltinNode, NodeView, PartEval};
use crate::kernel_pool::Kernel;
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex, SketchOutput, contract_text};

/// Registered for the `surface_trim` contract id.
pub(crate) struct SurfaceTrimNode;

/// Registered for the `surface_untrim` contract id.
pub(crate) struct SurfaceUntrimNode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeepSide {
    Inside,
    Outside,
    Both,
}

impl KeepSide {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "inside" => Ok(Self::Inside),
            "outside" => Ok(Self::Outside),
            "both" => Ok(Self::Both),
            other => Err(format!(
                "Surface Trim: unknown keep mode {other:?}; expected \"inside\", \"outside\", or \"both\""
            )),
        }
    }

    fn flipped(self, flip: bool) -> Self {
        if !flip {
            return self;
        }
        match self {
            Self::Inside => Self::Outside,
            Self::Outside => Self::Inside,
            Self::Both => Self::Both,
        }
    }
}

/// What Surface Untrim keeps of a picked face (the node's `boundary` setting).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UntrimBoundary {
    /// The whole underlying surface: the outer loop goes back to its natural domain, holes go.
    Natural,
    /// The face's own outer edge, with its holes removed.
    Outline,
    /// An exact copy of the face, with its outer edge and its holes.
    Trimmed,
}

impl UntrimBoundary {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "natural" => Ok(Self::Natural),
            "outline" => Ok(Self::Outline),
            "trimmed" => Ok(Self::Trimmed),
            other => Err(format!(
                "Surface Untrim: unknown boundary {other:?}; expected \"natural\", \"outline\", or \"trimmed\""
            )),
        }
    }
}

/// `face` of `brep` as a sheet of its own: every other face is taken away (`remove_faces`),
/// so the face keeps its outer edge and its holes. Returns the sheet and the face's id in it.
/// A body that is one face already is the sheet.
fn isolate_face(
    kernel: &mut Kernel,
    brep: &Brep,
    face: FaceId,
    all_faces: &[FaceId],
) -> Result<(Brep, FaceId), String> {
    let others: Vec<FaceId> = all_faces.iter().copied().filter(|&id| id != face).collect();
    if others.is_empty() {
        return Ok((brep.clone(), face));
    }
    let removed = kernel
        .with_cx(|cx| scx_local::remove_faces(brep.inner(), &others, cx))
        .map_err(|error| format!("isolate: {error}"))?;
    let sheet = brep.carry_changes(removed.done.body, &removed.done.changes, &[]);
    let only = {
        let mut faces = sheet.faces().map(|f| f.id());
        match (faces.next(), faces.next()) {
            (Some(only), None) => Some(only),
            _ => None,
        }
    };
    only.map(|only| (sheet, only))
        .ok_or_else(|| "isolate: the picked face did not stand alone".to_owned())
}

/// The natural boundary of `face`: the whole underlying surface as an open sheet. Tried on the
/// body first; a multi-face body whose outer edges are shared is isolated, then untrimmed.
fn natural_sheet(
    kernel: &mut Kernel,
    body: &SolidBody,
    face: FaceId,
    all_faces: &[FaceId],
    face_idx: usize,
    warnings: &mut Vec<String>,
) -> Result<Brep, String> {
    let direct = kernel.with_cx(|cx| {
        scx_local::untrim(body.brep().inner(), face, Untrim::Outer { holes: Holes::All }, cx)
    });
    match direct {
        Ok(untrimmed) => {
            Ok(body.brep().carry_changes(untrimmed.done.body, &untrimmed.done.changes, &[]))
        }
        Err(first_err) if all_faces.len() > 1 => {
            // Multi-face sheet with shared outer edges: isolate this single face first, then
            // untrim its natural domain.
            let (isolated, iso_face) = isolate_face(kernel, body.brep(), face, all_faces)
                .map_err(|e| format!("Surface Untrim isolate face {face_idx}: {e}"))?;
            match kernel.with_cx(|cx| {
                scx_local::untrim(
                    isolated.inner(),
                    iso_face,
                    Untrim::Outer { holes: Holes::All },
                    cx,
                )
            }) {
                Ok(untrimmed) => {
                    Ok(isolated.carry_changes(untrimmed.done.body, &untrimmed.done.changes, &[]))
                }
                Err(err) => {
                    warnings.push(format!(
                        "Surface Untrim face {face_idx}: {first_err}; fallback failed ({err}), keeping isolated face"
                    ));
                    Ok(isolated)
                }
            }
        }
        Err(err) => Err(format!("Surface Untrim face {face_idx} failed: {err}")),
    }
}

fn field_text<'a>(
    node_type: &str,
    values: &'a serde_json::Value,
    key: &str,
    default: &'a str,
) -> Cow<'a, str> {
    nodecraft_node_contract::resolve_text(node_type, values, key).unwrap_or_else(|| {
        match values.get(key).and_then(serde_json::Value::as_str) {
            Some(s) => Cow::Borrowed(s),
            None => Cow::Borrowed(default),
        }
    })
}

fn field_bool(node_type: &str, values: &serde_json::Value, key: &str, default: bool) -> bool {
    nodecraft_node_contract::resolve_bool(node_type, values, key)
        .or_else(|| values.get(key).and_then(serde_json::Value::as_bool))
        .unwrap_or(default)
}

/// Build an oversized planar rectangular sheet on `plane` covering `target_bounds`
/// with a generous margin so `scx_boolean::split_sheet` cleanly intersects any target.
fn make_plane_tool_sheet(
    plane: &Plane,
    target_bounds: ([f64; 3], [f64; 3]),
    kernel: &mut crate::kernel_pool::Kernel,
) -> Result<Brep, String> {
    let (lo, hi) = target_bounds;
    let center = Point3::new(0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]));
    let dx = hi[0] - lo[0];
    let dy = hi[1] - lo[1];
    let dz = hi[2] - lo[2];
    let half = ((dx * dx + dy * dy + dz * dz).sqrt()).max(10.0) * 2.0;

    let frame = plane.frame();
    let origin = frame.origin();
    let normal = frame.z().as_vec();
    let rel = Vec3::new(center.x - origin.x, center.y - origin.y, center.z - origin.z);
    let dist = rel.dot(normal);
    let projected_center = Point3::new(
        center.x - normal.x * dist,
        center.y - normal.y * dist,
        center.z - normal.z * dist,
    );
    let sheet_frame = Frame::new(projected_center, normal, frame.x().as_vec())
        .ok_or_else(|| "Surface Trim: degenerate plane frame".to_owned())?;

    let corners = [
        Point2::new(-half, -half),
        Point2::new(half, -half),
        Point2::new(half, half),
        Point2::new(-half, half),
    ];
    let outer: Vec<Segment> =
        (0..4).map(|i| Segment::line(corners[i], corners[(i + 1) % 4])).collect();
    let resolution = nodecraft_solidcore::default_document().resolution();
    let region = Region::new_collapsing(outer, Vec::new(), resolution)
        .map_err(|error| format!("Surface Trim: plane tool region failed: {error:?}"))?;
    let made = kernel
        .with_cx(|cx| scx_make::sheet(&[region], &sheet_frame, cx))
        .map_err(|error| format!("Surface Trim: plane tool sheet failed: {error}"))?;
    Ok(Brep::new(made.body))
}

fn bounds_center(brep: &Brep) -> Option<Point3> {
    let (lo, hi) = brep.bounds()?;
    Some(Point3::new(0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])))
}

/// Signed distance of `p` along the plane/sheet's normal: positive = outside/front,
/// negative = inside/back.
fn classify_pieces_by_plane(
    pieces: Vec<Brep>,
    origin: Point3,
    normal: Vec3,
    keep: KeepSide,
) -> Vec<Brep> {
    if keep == KeepSide::Both {
        return pieces;
    }
    let want_positive = keep == KeepSide::Outside;
    let mut selected = Vec::new();
    for piece in &pieces {
        if let Some(c) = bounds_center(piece) {
            let signed = Vec3::new(c.x - origin.x, c.y - origin.y, c.z - origin.z).dot(normal);
            if (want_positive && signed >= 0.0) || (!want_positive && signed < 0.0) {
                selected.push(piece.clone());
            }
        }
    }
    if !selected.is_empty() {
        return selected;
    }
    // Symmetric fallback: pick first piece for Inside, remaining for Outside.
    let mut iter = pieces.into_iter();
    match keep {
        KeepSide::Inside => iter.next().into_iter().collect(),
        KeepSide::Outside => {
            let _ = iter.next();
            iter.collect()
        }
        KeepSide::Both => unreachable!(),
    }
}

/// Classify sheet pieces split by a curved/non-planar sheet tool by proximity to
/// the tool's bounding-box center (closer = Inside, farther = Outside).
fn classify_pieces_by_tool_center(
    pieces: Vec<Brep>,
    tool_center: Point3,
    keep: KeepSide,
) -> Vec<Brep> {
    if keep == KeepSide::Both || pieces.len() <= 1 {
        return pieces;
    }
    let mut scored: Vec<(f64, Brep)> = pieces
        .into_iter()
        .map(|p| {
            let d = bounds_center(&p).map_or(f64::INFINITY, |c| {
                let dx = c.x - tool_center.x;
                let dy = c.y - tool_center.y;
                let dz = c.z - tool_center.z;
                (dx * dx + dy * dy + dz * dz).sqrt()
            });
            (d, p)
        })
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    match keep {
        KeepSide::Inside => scored.into_iter().take(1).map(|(_, b)| b).collect(),
        KeepSide::Outside => scored.into_iter().skip(1).map(|(_, b)| b).collect(),
        KeepSide::Both => unreachable!(),
    }
}

/// Extract a representative `(origin, normal)` from a sheet tool if its first face is planar.
fn tool_first_plane(tool: &Brep) -> Option<(Point3, Vec3)> {
    let face = tool.faces().next()?;
    if let Surface::Plane(plane) = face.surface() {
        let f = plane.frame();
        return Some((f.origin(), f.z().as_vec()));
    }
    None
}

/// Build an extruded solid cutter from a closed 2D sketch profile spanning the target's bounds
/// along the sketch normal.
fn extrude_closed_sketch_cutter(
    sketch_out: &SketchOutput,
    target_bounds: ([f64; 3], [f64; 3]),
    kernel: &mut crate::kernel_pool::Kernel,
) -> Result<Option<Brep>, String> {
    let Ok(geom) = sketch_out.record_geometry() else {
        return Ok(None);
    };
    let resolution = nodecraft_solidcore::default_document().resolution();
    let outer: Vec<Segment> = geom
        .region
        .outer
        .segs
        .iter()
        .copied()
        .map(|seg| {
            Segment::from_loose(&seg, resolution)
                .map_err(|error| format!("Surface Trim sketch segment: {error:?}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if outer.is_empty() {
        return Ok(None);
    }
    let region = Region::new_collapsing(outer, Vec::new(), resolution)
        .map_err(|error| format!("Surface Trim sketch region: {error:?}"))?;

    let normal = geom.plane.x.cross(geom.plane.y);
    let origin = Point3::new(geom.plane.origin.x, geom.plane.origin.y, geom.plane.origin.z);
    let frame = Frame::new(origin, normal, geom.plane.x)
        .ok_or_else(|| "Surface Trim: degenerate sketch plane frame".to_owned())?;

    let (lo, hi) = target_bounds;
    let dx = hi[0] - lo[0];
    let dy = hi[1] - lo[1];
    let dz = hi[2] - lo[2];
    let margin = ((dx * dx + dy * dy + dz * dz).sqrt()).max(10.0) * 2.0;

    // Project target bounds center onto the sketch normal so the cutter spans both sides.
    let center = Point3::new(0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]));
    let rel = Vec3::new(center.x - origin.x, center.y - origin.y, center.z - origin.z);
    let proj = rel.dot(normal);
    let span = scx_make::Span::new(Length::from_mm(proj - margin), Length::from_mm(proj + margin));

    let made = kernel
        .with_cx(|cx| scx_make::extrude(&region, &frame, span, cx))
        .map_err(|error| format!("Surface Trim: sketch cutter extrude failed: {error}"))?;
    Ok(Some(Brep::new(made.body)))
}

/// Extract an open line curve and projection direction from a 2D sketch or 3D curve for
/// `scx_local::project_and_trim`.
fn extract_open_trim_curve(sketch_out: &SketchOutput) -> Option<(Curve, Extent1d, Vec3, Point3)> {
    let normal =
        Vec3::new(sketch_out.rotation[0][2], sketch_out.rotation[1][2], sketch_out.rotation[2][2]);
    let along = if normal.length() > 1e-9 { normal } else { Vec3::Z };

    let pts = sketch_out.world_polylines().into_iter().next()?;
    if pts.len() < 2 {
        return None;
    }
    let a = Point3::new(pts[0][0], pts[0][1], pts[0][2]);
    let b = Point3::new(pts[pts.len() - 1][0], pts[pts.len() - 1][1], pts[pts.len() - 1][2]);
    let chord = Vec3::new(b.x - a.x, b.y - a.y, b.z - a.z);
    let len = chord.length();
    if !(len > 1e-6) {
        return None;
    }
    let dir = chord.normalized()?;
    let line = Line::new(a, dir.as_vec()).ok()?;
    let extent = Extent1d::new(0.0, len)?;
    // Offset reference point to the left of the curve in the plane perpendicular to `along`.
    let side = along.cross(dir.as_vec()).normalized()?;
    let mid = Point3::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y), 0.5 * (a.z + b.z));
    let reference = Point3::new(
        mid.x + side.as_vec().x * (len * 0.25 + 1.0),
        mid.y + side.as_vec().y * (len * 0.25 + 1.0),
        mid.z + side.as_vec().z * (len * 0.25 + 1.0),
    );
    Some((Curve::Line(line), extent, along, reference))
}

fn trim_body_with_solid_tool(
    target: &Brep,
    tool: &Brep,
    keep: KeepSide,
    kernel: &mut crate::kernel_pool::Kernel,
) -> Result<Vec<SolidBody>, String> {
    let mut out = Vec::new();
    let ops: &[BooleanOp] = match keep {
        KeepSide::Inside => &[BooleanOp::Intersect],
        KeepSide::Outside => &[BooleanOp::Subtract],
        KeepSide::Both => &[BooleanOp::Intersect, BooleanOp::Subtract],
    };
    for &op in ops {
        let done = kernel
            .with_cx(|cx| scx_boolean::boolean(target.inner(), tool.inner(), op, cx))
            .map_err(|error| format!("Surface Trim boolean failed: {error}"))?;
        let trimmed = target.carry_changes(done.body, &done.changes, &[tool]);
        if trimmed.faces().count() > 0 {
            out.push(SolidBody::new(trimmed));
        }
    }
    Ok(out)
}

fn trim_body_with_plane(
    target: &Brep,
    plane: &Plane,
    keep: KeepSide,
    kernel: &mut crate::kernel_pool::Kernel,
) -> Result<Vec<SolidBody>, String> {
    let doc = nodecraft_solidcore::default_document();
    if target.is_solid() {
        let surface = Surface::Plane(plane.clone());
        let tool = scx_boolean::Tool::Surface(&surface);
        let sides = kernel
            .with_cx(|cx| scx_boolean::split(target.inner(), &tool, cx))
            .map_err(|error| format!("Surface Trim plane split failed: {error}"))?;
        let cellular = target.carry_changes(sides.done.body, &sides.done.changes, &[]);
        let keep_front = matches!(keep, KeepSide::Outside | KeepSide::Both);
        let keep_back = matches!(keep, KeepSide::Inside | KeepSide::Both);
        let mut out = Vec::new();
        if keep_front && !sides.front.is_empty() {
            let (raw, changes) = cellular
                .inner()
                .part(&sides.front, &doc)
                .map_err(|error| format!("Surface Trim front extraction failed: {error}"))?;
            out.push(SolidBody::new(cellular.carry_changes(raw, &changes, &[])));
        }
        if keep_back && !sides.back.is_empty() {
            let (raw, changes) = cellular
                .inner()
                .part(&sides.back, &doc)
                .map_err(|error| format!("Surface Trim back extraction failed: {error}"))?;
            out.push(SolidBody::new(cellular.carry_changes(raw, &changes, &[])));
        }
        return Ok(out);
    }

    // Target is an open sheet: build an oversized planar tool sheet and split_sheet.
    let bounds = target
        .bounds()
        .ok_or_else(|| "Surface Trim: target sheet has no bounding box".to_owned())?;
    let tool_sheet = make_plane_tool_sheet(plane, bounds, kernel)?;
    let pieces = kernel
        .with_cx(|cx| scx_boolean::split_sheet(target.inner(), tool_sheet.inner(), cx))
        .map_err(|error| format!("Surface Trim sheet split failed: {error}"))?;
    let breps: Vec<Brep> = pieces
        .into_iter()
        .map(|done| target.carry_changes(done.body, &done.changes, &[&tool_sheet]))
        .collect();
    let frame = plane.frame();
    let kept = classify_pieces_by_plane(breps, frame.origin(), frame.z().as_vec(), keep);
    Ok(kept.into_iter().map(SolidBody::new).collect())
}

fn trim_body_with_sheet_tool(
    target: &Brep,
    tool: &Brep,
    keep: KeepSide,
    kernel: &mut crate::kernel_pool::Kernel,
) -> Result<Vec<SolidBody>, String> {
    let doc = nodecraft_solidcore::default_document();
    if target.is_solid() {
        let facing = tool
            .faces()
            .next()
            .map(|f| f.id())
            .ok_or_else(|| "Surface Trim tool sheet has no faces".to_owned())?;
        let split_tool = scx_boolean::Tool::Sheet { sheet: tool.inner(), facing };
        let sides = kernel
            .with_cx(|cx| scx_boolean::split(target.inner(), &split_tool, cx))
            .map_err(|error| format!("Surface Trim sheet split failed: {error}"))?;
        let cellular = target.carry_changes(sides.done.body, &sides.done.changes, &[tool]);
        let keep_front = matches!(keep, KeepSide::Outside | KeepSide::Both);
        let keep_back = matches!(keep, KeepSide::Inside | KeepSide::Both);
        let mut out = Vec::new();
        if keep_front && !sides.front.is_empty() {
            let (raw, changes) = cellular
                .inner()
                .part(&sides.front, &doc)
                .map_err(|error| format!("Surface Trim front extraction failed: {error}"))?;
            out.push(SolidBody::new(cellular.carry_changes(raw, &changes, &[])));
        }
        if keep_back && !sides.back.is_empty() {
            let (raw, changes) = cellular
                .inner()
                .part(&sides.back, &doc)
                .map_err(|error| format!("Surface Trim back extraction failed: {error}"))?;
            out.push(SolidBody::new(cellular.carry_changes(raw, &changes, &[])));
        }
        return Ok(out);
    }

    let pieces = kernel
        .with_cx(|cx| scx_boolean::split_sheet(target.inner(), tool.inner(), cx))
        .map_err(|error| format!("Surface Trim split_sheet failed: {error}"))?;
    let breps: Vec<Brep> = pieces
        .into_iter()
        .map(|done| target.carry_changes(done.body, &done.changes, &[tool]))
        .collect();
    let kept = if let Some((origin, normal)) = tool_first_plane(tool) {
        classify_pieces_by_plane(breps, origin, normal, keep)
    } else if let Some(center) = bounds_center(tool) {
        classify_pieces_by_tool_center(breps, center, keep)
    } else {
        breps
    };
    Ok(kept.into_iter().map(SolidBody::new).collect())
}

impl BuiltinNode for SurfaceTrimNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["surface_trim"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Surface Trim has no shape input".into());
        };
        let Some(tool_part) = ctx.input_part(&["tool"])? else {
            return Err("Surface Trim requires a tool input (plane, body, or sketch/curve)".into());
        };

        let keep_raw = field_text("surface_trim", node.values, "keep", "inside");
        let flip = field_bool("surface_trim", node.values, "flip", false);
        let keep = KeepSide::parse(keep_raw.as_ref())?.flipped(flip);

        let solids = source.realized_bodies()?;
        if solids.is_empty() {
            return Ok(Part::empty());
        }

        let mut merged_provenance =
            crate::merge_provenances(source.bodies.iter().map(|b| b.provenance.as_slice()));
        for body in &tool_part.bodies {
            for id in &body.provenance {
                crate::push_provenance(&mut merged_provenance, id);
            }
        }

        // Explicit datum plane (distinct from a 2D sketch, which also exposes its sketch plane
        // via `Part::datum_plane`).
        let explicit_datum_plane = tool_part.datums.iter().find_map(|datum| match datum {
            nodecraft_exact::Datum::Plane(plane) => Some(*plane),
            nodecraft_exact::Datum::Axis(_) => None,
        });
        let tool_bodies = tool_part.realized_bodies()?;
        let tool_sketches: Vec<SketchOutput> =
            tool_part.sketches.iter().map(|s| s.realized()).collect();

        if explicit_datum_plane.is_none() && tool_bodies.is_empty() && tool_sketches.is_empty() {
            return Err(
                "Surface Trim tool input contains no datum plane, body, or sketch/curve".into()
            );
        }

        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let mut result_bodies = Vec::new();
            let warnings = Vec::new();

            if let Some(p) = explicit_datum_plane {
                let frame = Frame::new(
                    Point3::new(p.origin[0], p.origin[1], p.origin[2]),
                    Vec3::new(p.normal[0], p.normal[1], p.normal[2]),
                    Vec3::new(p.x[0], p.x[1], p.x[2]),
                )
                .ok_or_else(|| "Surface Trim: degenerate datum plane input".to_owned())?;
                let plane = Plane::new(frame);
                for body in solids {
                    result_bodies.extend(trim_body_with_plane(body.brep(), &plane, keep, kernel)?);
                }
            } else if let Some(tool_body) = tool_bodies.first() {
                for body in solids {
                    if tool_body.brep().is_solid() {
                        result_bodies.extend(trim_body_with_solid_tool(
                            body.brep(),
                            tool_body.brep(),
                            keep,
                            kernel,
                        )?);
                    } else {
                        result_bodies.extend(trim_body_with_sheet_tool(
                            body.brep(),
                            tool_body.brep(),
                            keep,
                            kernel,
                        )?);
                    }
                }
            } else if let Some(sketch_out) = tool_sketches.first() {
                for body in solids {
                    let bounds = body.brep().bounds().ok_or_else(|| {
                        "Surface Trim: target body has no bounding box".to_owned()
                    })?;
                    // Prefer extruding closed 2D profiles into an exact cutter solid.
                    if let Some(cutter) = extrude_closed_sketch_cutter(sketch_out, bounds, kernel)?
                    {
                        result_bodies.extend(trim_body_with_solid_tool(
                            body.brep(),
                            &cutter,
                            keep,
                            kernel,
                        )?);
                    } else if let Some((curve, extent, along, reference)) =
                        extract_open_trim_curve(sketch_out)
                    {
                        let trim_kind = match keep {
                            KeepSide::Inside => ProjectTrim::KeepPoint,
                            KeepSide::Outside => ProjectTrim::DeletePoint,
                            KeepSide::Both => ProjectTrim::Split,
                        };
                        let trimmed = kernel
                            .with_cx(|cx| {
                                scx_local::project_and_trim(
                                    body.brep().inner(),
                                    &curve,
                                    extent,
                                    along,
                                    reference,
                                    trim_kind,
                                    cx,
                                )
                            })
                            .map_err(|error| {
                                format!("Surface Trim curve projection failed: {error}")
                            })?;
                        let brep = body.brep().carry_changes(
                            trimmed.done.body,
                            &trimmed.done.changes,
                            &[],
                        );
                        result_bodies.push(SolidBody::new(brep));
                    } else {
                        return Err(
                            "Surface Trim: tool sketch contains no usable profile or curve".into(),
                        );
                    }
                }
            }

            Ok(TaskResult { output: NodeOutput::Shapes(result_bodies), warnings })
        }))?;

        ctx.warn(result.warnings);
        let shapes = result
            .output
            .into_shapes()
            .ok_or_else(|| "Surface Trim task returned no shapes".to_owned())?;
        Ok(Part::from_bodies(shapes).with_provenance(merged_provenance))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        5
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "profile"]).map(|link| link.from.clone())
    }
}

impl BuiltinNode for SurfaceUntrimNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["surface_untrim"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Surface Untrim has no shape input".into());
        };
        let solids = source.realized_bodies()?;
        if solids.is_empty() {
            return Ok(Part::empty());
        }

        // With nothing selected at all, every face is untrimmed.
        let selected = super::selected_body_faces("Surface Untrim", node.values, ctx, &source)?
            .unwrap_or_else(|| {
                solids.iter().map(|solid| (0..solid.brep().faces().count()).collect()).collect()
            });
        let Some(per_body_indices) = super::treated(Some(selected)) else {
            return Ok((*source).clone());
        };

        let merged_provenance =
            crate::merge_provenances(source.bodies.iter().map(|b| b.provenance.as_slice()));

        let boundary =
            UntrimBoundary::parse(&contract_text("surface_untrim", node.values, "boundary"))?;

        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let mut sheets = Vec::new();
            let mut warnings = Vec::new();

            for (body, face_indices) in solids.into_iter().zip(per_body_indices) {
                if face_indices.is_empty() {
                    continue;
                }
                let all_face_ids: Vec<_> = body.brep().faces().map(|f| f.id()).collect();
                for face_idx in face_indices {
                    let Some(&face_id) = all_face_ids.get(face_idx) else {
                        return Err(format!("Surface Untrim: face {face_idx} does not exist"));
                    };
                    let brep = match boundary {
                        UntrimBoundary::Natural => natural_sheet(
                            kernel,
                            &body,
                            face_id,
                            &all_face_ids,
                            face_idx,
                            &mut warnings,
                        )?,
                        UntrimBoundary::Outline | UntrimBoundary::Trimmed => {
                            let (isolated, iso_face) =
                                isolate_face(kernel, body.brep(), face_id, &all_face_ids)
                                    .map_err(|e| format!("Surface Untrim face {face_idx}: {e}"))?;
                            // Holes-only untrim refuses a face with no hole, so the outline
                            // of a face without holes is the isolated face itself.
                            let has_holes = isolated
                                .inner()
                                .face(iso_face)
                                .is_some_and(|face| face.loops().len() > 1);
                            if boundary == UntrimBoundary::Outline && has_holes {
                                let outline = kernel
                                    .with_cx(|cx| {
                                        scx_local::untrim(
                                            isolated.inner(),
                                            iso_face,
                                            Untrim::Holes(Holes::All),
                                            cx,
                                        )
                                    })
                                    .map_err(|e| format!("Surface Untrim face {face_idx}: {e}"))?;
                                isolated.carry_changes(
                                    outline.done.body,
                                    &outline.done.changes,
                                    &[],
                                )
                            } else {
                                isolated
                            }
                        }
                    };
                    sheets.push(SolidBody::new(brep));
                }
            }

            Ok(TaskResult { output: NodeOutput::Shapes(sheets), warnings })
        }))?;

        ctx.warn(result.warnings);
        let shapes = result
            .output
            .into_shapes()
            .ok_or_else(|| "Surface Untrim task returned no shapes".to_owned())?;
        Ok(Part::from_bodies(shapes).with_provenance(merged_provenance))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        3
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "profile"]).map(|link| link.from.clone())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::testing::{area, body, close};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestEval {
        shape: Option<Arc<Part>>,
        tool: Option<Arc<Part>>,
        warnings: Vec<String>,
    }

    impl PartEval for TestEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"shape") {
                Ok(self.shape.clone())
            } else if ports.contains(&"tool") {
                Ok(self.tool.clone())
            } else {
                Ok(None)
            }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in surface_trim tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            match port {
                "shape" if self.shape.is_some() => InputState::Active,
                "tool" if self.tool.is_some() => InputState::Active,
                _ => InputState::Unconnected,
            }
        }

        fn union_run(&mut self, _node: NodeView<'_>) -> Option<UnionRun> {
            None
        }

        fn input_parts(&mut self, _port: &str) -> Vec<Result<Arc<Part>, String>> {
            Vec::new()
        }

        fn input_sketch(&mut self, _port: &str) -> Result<Option<Arc<SketchOutput>>, String> {
            Ok(None)
        }

        fn input_sections(&mut self, _port: &str) -> Vec<InputSection> {
            Vec::new()
        }

        fn input_profile(&mut self, _ports: &[&str]) -> Result<ProfileInput, String> {
            Err("unused".into())
        }

        fn publish_sketch(&mut self, _node: NodeView<'_>, _sketch: Arc<SketchOutput>) {}

        fn cached_brep(
            &mut self,
            _node: NodeView<'_>,
        ) -> Result<Arc<nodecraft_solidcore::Brep>, String> {
            Err("unused".into())
        }

        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact_warned(task, "surface-trim-test", 0)
        }

        fn warn(&mut self, warnings: Vec<String>) {
            self.warnings.extend(warnings);
        }

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn datum_plane_part(origin: [f64; 3], normal: [f64; 3], x: [f64; 3]) -> Part {
        let plane = nodecraft_exact::DatumPlane::from_normal_and_x(origin, normal, Some(x))
            .expect("datum plane");
        Part::from_datum(nodecraft_exact::Datum::Plane(plane))
    }

    #[test]
    fn surface_trim_plane_splits_sheet_into_both_and_single_sides() {
        // 20x10 planar sheet on XY from (0,0,0) to (20,10,0).
        let sheet = Part::from_brep(crate::scx_test_sheet([0.0, 0.0, 0.0], [20.0, 10.0]));
        // YZ cutting plane at x = 10 with +X normal.
        let plane = datum_plane_part([10.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);

        let mut ctx_both = TestEval {
            shape: Some(Arc::new(sheet.clone())),
            tool: Some(Arc::new(plane.clone())),
            warnings: Vec::new(),
        };
        let vals_both = serde_json::json!({ "keep": "both", "flip": false });
        let out_both = SurfaceTrimNode
            .evaluate(NodeView::new("trim-both", "surface_trim", &vals_both, false), &mut ctx_both)
            .expect("trim sheet both");
        assert_eq!(out_both.bodies.len(), 2, "both mode should produce 2 trimmed sheet pieces");

        let mut ctx_in = TestEval {
            shape: Some(Arc::new(sheet.clone())),
            tool: Some(Arc::new(plane.clone())),
            warnings: Vec::new(),
        };
        let vals_in = serde_json::json!({ "keep": "inside", "flip": false });
        let out_in = SurfaceTrimNode
            .evaluate(NodeView::new("trim-in", "surface_trim", &vals_in, false), &mut ctx_in)
            .expect("trim sheet inside");
        assert_eq!(out_in.bodies.len(), 1);
        let (lo_in, hi_in) = out_in.bodies[0].body.brep().bounds().expect("inside bounds");
        assert!((lo_in[0] - 0.0).abs() < 1e-3 && (hi_in[0] - 10.0).abs() < 1e-3);

        let mut ctx_flip = TestEval {
            shape: Some(Arc::new(sheet)),
            tool: Some(Arc::new(plane)),
            warnings: Vec::new(),
        };
        let vals_flip = serde_json::json!({ "keep": "inside", "flip": true });
        let out_flip = SurfaceTrimNode
            .evaluate(NodeView::new("trim-flip", "surface_trim", &vals_flip, false), &mut ctx_flip)
            .expect("trim sheet flipped");
        assert_eq!(out_flip.bodies.len(), 1);
        let (lo_fl, hi_fl) = out_flip.bodies[0].body.brep().bounds().expect("flipped bounds");
        assert!((lo_fl[0] - 10.0).abs() < 1e-3 && (hi_fl[0] - 20.0).abs() < 1e-3);
    }

    #[test]
    fn surface_trim_closed_sketch_trims_sheet_inside_and_outside() {
        let sheet = Part::from_brep(crate::scx_test_sheet([0.0, 0.0, 0.0], [20.0, 20.0]));
        let mut sketch = crate::sketch::Sketch::new();
        let a = sketch.add_point(crate::sketch::Vec2::new(5.0, 5.0), None).expect("a");
        let b = sketch.add_point(crate::sketch::Vec2::new(15.0, 5.0), None).expect("b");
        let c = sketch.add_point(crate::sketch::Vec2::new(15.0, 15.0), None).expect("c");
        let d = sketch.add_point(crate::sketch::Vec2::new(5.0, 15.0), None).expect("d");
        sketch.add_line_pts(a, b, None).expect("ab");
        sketch.add_line_pts(b, c, None).expect("bc");
        sketch.add_line_pts(c, d, None).expect("cd");
        sketch.add_line_pts(d, a, None).expect("da");
        let tool = Part::from_sketch(Arc::new(SketchOutput::new(sketch)));

        let mut ctx = TestEval {
            shape: Some(Arc::new(sheet)),
            tool: Some(Arc::new(tool)),
            warnings: Vec::new(),
        };
        let vals = serde_json::json!({ "keep": "inside", "flip": false });
        let out = SurfaceTrimNode
            .evaluate(NodeView::new("trim-sk", "surface_trim", &vals, false), &mut ctx)
            .expect("trim sheet with sketch");
        assert_eq!(out.bodies.len(), 1);
        let (lo, hi) = out.bodies[0].body.brep().bounds().expect("trimmed bounds");
        assert!((lo[0] - 5.0).abs() < 1e-3 && (hi[0] - 15.0).abs() < 1e-3);
        assert!((lo[1] - 5.0).abs() < 1e-3 && (hi[1] - 15.0).abs() < 1e-3);
    }

    #[test]
    fn surface_untrim_recovers_open_sheet_from_solid_face() {
        let solid = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [20.0, 10.0, 5.0]));
        let mut ctx = TestEval { shape: Some(Arc::new(solid)), tool: None, warnings: Vec::new() };
        let vals = serde_json::json!({ "faces": [{"id": "face:0"}] });
        let out = SurfaceUntrimNode
            .evaluate(NodeView::new("untrim-1", "surface_untrim", &vals, false), &mut ctx)
            .expect("untrim solid face");
        assert_eq!(out.bodies.len(), 1);
        let brep = out.bodies[0].body.brep();
        assert!(!brep.is_solid(), "untrimmed face must be an open sheet");
        assert_eq!(brep.faces().count(), 1);
    }

    #[test]
    fn surface_untrim_empty_faces_recovers_all_faces_as_sheets() {
        let solid = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let mut ctx = TestEval { shape: Some(Arc::new(solid)), tool: None, warnings: Vec::new() };
        let vals = serde_json::json!({});
        let out = SurfaceUntrimNode
            .evaluate(NodeView::new("untrim-all", "surface_untrim", &vals, false), &mut ctx)
            .expect("untrim all faces");
        assert_eq!(out.bodies.len(), 6, "box has 6 faces");
        for body in &out.bodies {
            assert!(!body.body.brep().is_solid(), "each untrimmed face must be an open sheet");
        }
    }

    /// A 20 x 20 x 10 mm block with a 6 mm hole through it, its axis at (10, 10).
    fn holed_block() -> std::sync::Arc<Part> {
        use std::sync::Arc;
        let block = crate::nodes::testing::block([0.0; 3], [20.0, 20.0, 10.0]);
        let cylinder = crate::nodes::testing::run(
            "primitive",
            serde_json::json!({"primitiveType": "cylinder", "radius": 3.0, "height": 20.0}),
            &[],
        )
        .part
        .expect("cylinder");
        let placed = crate::nodes::testing::run(
            "translate",
            serde_json::json!({"pos": [10.0, 10.0, 0.0]}),
            &[("shape", &Arc::new(cylinder))],
        )
        .part
        .expect("place cylinder");
        let holed = crate::nodes::testing::run(
            "boolean",
            serde_json::json!({"mode": "subtract"}),
            &[("a", &block), ("b", &Arc::new(placed))],
        )
        .part
        .expect("hole the block");
        Arc::new(holed)
    }

    /// Index of the face of `brep` whose outward normal is +Z (the top of the holed block).
    fn top_face(brep: &Brep) -> usize {
        brep.faces()
            .position(|face| {
                let (_, normal, _) =
                    crate::nodes::plane::surface_point_and_normal(face, None, 0.0, 0.0)
                        .expect("face normal");
                (normal[2] - 1.0).abs() < 1.0e-9
            })
            .expect("a +Z face")
    }

    fn untrim(part: &Arc<Part>, faces: Vec<usize>, boundary: &str) -> Result<Part, String> {
        let faces: Vec<_> =
            faces.iter().map(|i| serde_json::json!({"id": format!("face:{i}")})).collect();
        crate::nodes::testing::run(
            "surface_untrim",
            serde_json::json!({"faces": faces, "boundary": boundary}),
            &[("shape", part)],
        )
        .part
    }

    /// Trimmed keeps the top face exactly as it is: one sheet with its hole, area
    /// 400 - 9 pi mm², and it stays in place at z = 10.
    #[test]
    fn untrim_trimmed_top_face_keeps_its_hole_and_place() {
        let holed = holed_block();
        let top = top_face(&body(&holed));
        let part = untrim(&holed, vec![top], "trimmed").expect("trimmed top");
        assert_eq!(part.bodies.len(), 1);
        let body = &part.bodies[0].body;
        let brep = body.brep();
        assert!(!brep.is_solid(), "a trimmed face is a sheet");
        assert_eq!(brep.faces().count(), 1);
        close(area(brep), 400.0 - 9.0 * std::f64::consts::PI, 1.0e-3);
        let (lo, hi) = body.bounds().expect("bounds");
        close(lo[2], 10.0, 1.0e-4);
        close(hi[2], 10.0, 1.0e-4);
        close(lo[0], 0.0, 1.0e-4);
        close(hi[0], 20.0, 1.0e-4);
        close(hi[1], 20.0, 1.0e-4);
    }

    /// Outline keeps the outer edge and drops the hole: area 400 mm².
    #[test]
    fn untrim_outline_top_face_drops_its_hole() {
        let holed = holed_block();
        let top = top_face(&body(&holed));
        let part = untrim(&holed, vec![top], "outline").expect("outline top");
        let brep = part.bodies[0].body.brep();
        assert!(!brep.is_solid(), "an outline is a sheet");
        assert_eq!(brep.faces().count(), 1);
        close(area(brep), 400.0, 1.0e-3);
    }

    /// A face that is a sheet already copies as it is, and its outline fills its hole.
    #[test]
    fn untrim_reads_a_sheet_as_it_reads_a_solid() {
        let holed = holed_block();
        let top = top_face(&body(&holed));
        let sheet = Arc::new(untrim(&holed, vec![top], "trimmed").expect("trimmed top"));
        for (boundary, expected) in
            [("trimmed", 400.0 - 9.0 * std::f64::consts::PI), ("outline", 400.0)]
        {
            let part = untrim(&sheet, vec![0], boundary).expect(boundary);
            close(area(part.bodies[0].body.brep()), expected, 1.0e-3);
        }
    }

    /// Natural is the whole underlying surface with no holes: 400 mm², the same as the
    /// behaviour before the boundary setting existed.
    #[test]
    fn untrim_natural_top_face_is_the_whole_surface() {
        let holed = holed_block();
        let top = top_face(&body(&holed));
        let part = untrim(&holed, vec![top], "natural").expect("natural top");
        let brep = part.bodies[0].body.brep();
        assert!(!brep.is_solid());
        close(area(brep), 400.0, 1.0e-3);
    }

    /// The hole's wall, trimmed: one sheet, area 2 pi r h = 2 pi 3 10 = 60 pi mm², in place
    /// (x and y from 7 to 13, z from 0 to 10).
    #[test]
    fn untrim_trimmed_cylinder_wall_is_one_sheet_in_place() {
        let holed = holed_block();
        let wall = body(&holed)
            .faces()
            .position(|face| matches!(face.surface(), Surface::Cylinder(_)))
            .expect("hole wall");
        let part = untrim(&holed, vec![wall], "trimmed").expect("trimmed wall");
        assert_eq!(part.bodies.len(), 1);
        let body = &part.bodies[0].body;
        let brep = body.brep();
        assert!(!brep.is_solid());
        assert_eq!(brep.faces().count(), 1);
        close(area(brep), 2.0 * std::f64::consts::PI * 3.0 * 10.0, 1.0e-3);
        let (lo, hi) = body.bounds().expect("bounds");
        close(lo[0], 7.0, 1.0e-4);
        close(hi[0], 13.0, 1.0e-4);
        close(lo[1], 7.0, 1.0e-4);
        close(hi[1], 13.0, 1.0e-4);
        close(lo[2], 0.0, 1.0e-4);
        close(hi[2], 10.0, 1.0e-4);
    }

    /// A face with no hole has nothing for outline to remove: its outline is the face itself.
    #[test]
    fn untrim_outline_of_a_face_without_holes_is_the_face() {
        let holed = holed_block();
        let wall = body(&holed)
            .faces()
            .position(|face| matches!(face.surface(), Surface::Cylinder(_)))
            .expect("hole wall");
        let part = untrim(&holed, vec![wall], "outline").expect("outline wall");
        let brep = part.bodies[0].body.brep();
        assert!(!brep.is_solid());
        close(area(brep), 2.0 * std::f64::consts::PI * 3.0 * 10.0, 1.0e-3);
    }

    /// Two picked faces trimmed give two sheets, one per face.
    #[test]
    fn untrim_two_picked_faces_give_two_sheets() {
        let holed = holed_block();
        let brep = body(&holed);
        let top = top_face(&brep);
        let wall = brep
            .faces()
            .position(|face| matches!(face.surface(), Surface::Cylinder(_)))
            .expect("hole wall");
        let part = untrim(&holed, vec![top, wall], "trimmed").expect("two faces");
        assert_eq!(part.bodies.len(), 2, "one sheet per picked face");
        for body in &part.bodies {
            assert!(!body.body.brep().is_solid());
        }
    }

    /// A boundary that is not one of the three is an error, not a silent default.
    #[test]
    fn untrim_unknown_boundary_is_an_error() {
        let holed = holed_block();
        let top = top_face(&body(&holed));
        let error = untrim(&holed, vec![top], "bogus").expect_err("unknown boundary");
        assert!(error.contains("unknown boundary"), "{error}");
    }
}
