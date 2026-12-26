//! 3D Curve Operations:
//! - [`IntersectionCurveNode`] (`intersection_curve`): 3D intersection curve(s)
//!   between two solid/surface bodies `a` and `b`.
//! - [`ExtractCurveNode`] (`extract_curve`): extract B-rep edges or exact U/V
//!   surface isocurves from `shape`.
//! - [`BlendCurveNode`] (`blend_curve`): smooth G1 (cubic Hermite) or G2
//!   (quintic Hermite) 3D bridge curve between curves `a` and `b`.
//!
//! All three emit live 3D [`SketchOutput`] curves (`path_3d`) usable directly
//! by downstream Sweep, Pipe, Trim, and Curve Pattern nodes.

use std::sync::Arc;

use nodecraft_solidcore::SolidBody;
use nodecraft_solidcore::scx_brep::{EdgeShape, Face};
use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::vector2d::Point2;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::scx_surface::{Plane, Surface};
use scx_profile::Loop2;

use super::{BuiltinNode, NodeView, OutputKind, PartEval};
use crate::exact_curves::{CurveChain, CurveSpan, chains, frame_matrix, touching};
use crate::{Part, RequestIndex, SketchInstance, SketchOutput};

const DEDUP_EPS: f64 = 1.0e-7;
const ISO_SAMPLES: usize = 48;
const MIN_BLEND_SAMPLES: usize = 4;
const MAX_BLEND_SAMPLES: usize = 256;

/// Registered for the `intersection_curve` contract id.
pub(crate) struct IntersectionCurveNode;

/// Registered for the `extract_curve` contract id.
pub(crate) struct ExtractCurveNode;

/// Registered for the `blend_curve` contract id.
pub(crate) struct BlendCurveNode;

fn resolve_number_or(node_type: &str, values: &serde_json::Value, key: &str, default: f64) -> f64 {
    nodecraft_node_contract::resolve_number(node_type, values, key)
        .or_else(|| values.get(key).and_then(serde_json::Value::as_f64))
        .unwrap_or(default)
}

fn resolve_bool_or(node_type: &str, values: &serde_json::Value, key: &str, default: bool) -> bool {
    nodecraft_node_contract::resolve_bool(node_type, values, key)
        .or_else(|| values.get(key).and_then(serde_json::Value::as_bool))
        .unwrap_or(default)
}

fn resolve_text_or<'a>(
    node_type: &str,
    values: &'a serde_json::Value,
    key: &str,
    default: &'a str,
) -> std::borrow::Cow<'a, str> {
    if let Some(text) = nodecraft_node_contract::resolve_text(node_type, values, key) {
        return text;
    }
    if let Some(text) = values.get(key).and_then(serde_json::Value::as_str) {
        return std::borrow::Cow::Borrowed(text);
    }
    std::borrow::Cow::Borrowed(default)
}

fn part_from_curves(
    node: NodeView<'_>,
    ctx: &mut dyn PartEval,
    curves: Vec<Vec<[f64; 3]>>,
) -> Part {
    let outputs: Vec<Arc<SketchOutput>> =
        curves.into_iter().map(|pts| Arc::new(SketchOutput::from_spline_3d(pts, None))).collect();
    part_from_outputs(node, ctx, outputs)
}

/// A Part holding each of `chains`, which are not none, as one sketch of its exact curves.
fn part_from_chains(
    node: NodeView<'_>,
    ctx: &mut dyn PartEval,
    chains: Vec<CurveChain>,
) -> Result<Part, String> {
    let outputs = chains
        .iter()
        .map(|chain| SketchOutput::from_chain(chain).map(Arc::new))
        .collect::<Result<Vec<_>, String>>()?;
    Ok(part_from_outputs(node, ctx, outputs))
}

/// A Part of `outputs`, the first published as this node's curve.
fn part_from_outputs(
    node: NodeView<'_>,
    ctx: &mut dyn PartEval,
    outputs: Vec<Arc<SketchOutput>>,
) -> Part {
    ctx.publish_sketch(node, outputs[0].clone());

    if outputs.len() == 1 {
        return Part::from_sketch(outputs.into_iter().next().expect("one output"));
    }

    let sketches = outputs
        .into_iter()
        .map(|output| SketchInstance {
            placement: nodecraft_exact::Placement::from_matrix(
                nodecraft_exact::Affine3::from_linear_translation(output.rotation, output.offset),
            ),
            output,
        })
        .collect();

    Part { bodies: Vec::new(), sketches, datums: Vec::new(), physics: None, optics: None }
}

// ---------------------------------------------------------------------------
// IntersectionCurveNode
// ---------------------------------------------------------------------------

impl BuiltinNode for IntersectionCurveNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["intersection_curve"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(part_a) = ctx.input_part(&["a"])? else {
            return Err("Intersection Curve requires body/surface input `a`.".into());
        };
        let Some(part_b) = ctx.input_part(&["b"])? else {
            return Err("Intersection Curve requires body/surface input `b`.".into());
        };
        let plane_a = datum_plane(&part_a);
        let plane_b = datum_plane(&part_b);
        let bodies_a = part_a.realized_bodies()?;
        let bodies_b = part_b.realized_bodies()?;
        match (bodies_a.is_empty(), bodies_b.is_empty()) {
            (false, false) => {
                let chains = intersect_bodies(&bodies_a, &bodies_b)?;
                part_from_chains(node, ctx, chains)
            }
            (false, true) => {
                let plane = plane_b.ok_or(
                    "Intersection Curve input `b` contains no solid or surface bodies and no datum plane.",
                )?;
                cut_by_plane(node, ctx, &bodies_a, &plane)
            }
            (true, false) => {
                let plane = plane_a.ok_or(
                    "Intersection Curve input `a` contains no solid or surface bodies and no datum plane.",
                )?;
                cut_by_plane(node, ctx, &bodies_b, &plane)
            }
            (true, true) => {
                Err("Intersection Curve needs bodies in `a` and `b`, or a body and a datum plane."
                    .into())
            }
        }
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        4
    }

    fn output_kind(&self) -> OutputKind {
        OutputKind::Sketch
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["a"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(Vec::new())
    }
}

/// The exact curves where two sets of bodies meet. Each pair goes through the kernel's own
/// intersection, which answers a wire of the meeting curves; every edge's exact curve is read
/// from it and the edges are chained end to end. Nothing is sampled. A pair the kernel refuses
/// gives its reason.
fn intersect_bodies(
    bodies_a: &[SolidBody],
    bodies_b: &[SolidBody],
) -> Result<Vec<CurveChain>, String> {
    let mut spans = Vec::new();
    for body_a in bodies_a {
        for body_b in bodies_b {
            let done = nodecraft_solidcore::with_cx(|cx| {
                scx_boolean::intersect(body_a.brep().inner(), body_b.brep().inner(), cx)
            })
            .map_err(|error| format!("Intersection Curve: {error}"))?;
            spans.extend(wire_spans(done.body));
        }
    }
    if spans.is_empty() {
        return Err("Intersection Curve: bodies `a` and `b` do not intersect.".into());
    }
    Ok(longest_first(chains(spans, touching())))
}

/// The curves of an intersection have no order of their own: the longest comes first, so a node
/// that takes one curve takes the main one.
fn longest_first(mut chains: Vec<CurveChain>) -> Vec<CurveChain> {
    chains
        .sort_by(|a, b| polyline_length(&b.polyline()).total_cmp(&polyline_length(&a.polyline())));
    chains
}

/// The datum plane a Part carries, if any.
fn datum_plane(part: &Part) -> Option<nodecraft_exact::DatumPlane> {
    part.datums.iter().find_map(|datum| match datum {
        nodecraft_exact::Datum::Plane(plane) => Some(*plane),
        nodecraft_exact::Datum::Axis(_) => None,
    })
}

/// The frame of a datum plane: its origin, its normal and its x direction.
fn plane_frame(plane: &nodecraft_exact::DatumPlane) -> Result<Frame, String> {
    let point = Point3::new(plane.origin[0], plane.origin[1], plane.origin[2]);
    let normal = Vec3::new(plane.normal[0], plane.normal[1], plane.normal[2]);
    let x = Vec3::new(plane.x[0], plane.x[1], plane.x[2]);
    Frame::new(point, normal, x)
        .ok_or_else(|| "Intersection Curve: the datum plane has no usable frame.".to_owned())
}

/// What a plane cuts from `bodies`. Each solid it cuts gives one sketch of the outlines and holes
/// of its section, drawn in the plane's frame so Extrude takes it. Sheets give the wire where the
/// plane meets them, as exact curves.
fn cut_by_plane(
    node: NodeView<'_>,
    ctx: &mut dyn PartEval,
    bodies: &[SolidBody],
    plane: &nodecraft_exact::DatumPlane,
) -> Result<Part, String> {
    let frame = plane_frame(plane)?;
    let solids = bodies.iter().filter(|body| body.brep().is_solid()).count();
    if solids == bodies.len() {
        let mut outputs = Vec::new();
        for body in bodies {
            let regions = nodecraft_solidcore::with_cx(|cx| {
                scx_boolean::plane_section_regions(body.brep().inner(), &Plane::new(frame), cx)
            })
            .map_err(|error| format!("Intersection Curve: {error}"))?;
            let loops: Vec<Loop2> = regions
                .iter()
                .flat_map(|region| std::iter::once(region.outer()).chain(region.holes()))
                .map(|path| Loop2 {
                    segs: path.segments().iter().flat_map(|seg| seg.to_loose()).collect(),
                })
                .collect();
            if !loops.is_empty() {
                outputs.push(Arc::new(SketchOutput::from_loops(frame_matrix(&frame), loops)));
            }
        }
        if outputs.is_empty() {
            return Err(
                "Intersection Curve: the plane misses the solid, or only touches it. Move the plane into the solid."
                    .into(),
            );
        }
        return Ok(part_from_outputs(node, ctx, outputs));
    }
    if solids > 0 {
        return Err(
            "Intersection Curve: a plane cannot cut solids and sheets in one node; cut each with its own node."
                .into(),
        );
    }
    let mut spans = Vec::new();
    for body in bodies {
        let done = nodecraft_solidcore::with_cx(|cx| {
            scx_boolean::section(body.brep().inner(), &Surface::Plane(Plane::new(frame)), cx)
        })
        .map_err(|error| format!("Intersection Curve: {error}"))?;
        if done.body.faces().next().is_some() {
            return Err(
                "Intersection Curve: a sheet lies in the plane, so the plane gives no curve from it."
                    .into(),
            );
        }
        spans.extend(wire_spans(done.body));
    }
    if spans.is_empty() {
        return Err("Intersection Curve: the plane misses the sheet, or only touches it.".into());
    }
    part_from_chains(node, ctx, longest_first(chains(spans, touching())))
}

/// The exact curve of each edge of a wire body (a body of no faces), in the body's edge order.
fn wire_spans(wire: nodecraft_solidcore::scx_brep::Brep) -> Vec<CurveSpan> {
    let brep = nodecraft_solidcore::Brep::new(wire);
    brep.edges().filter_map(|edge| CurveSpan::of_edge(&brep, edge.id())).collect()
}

// ---------------------------------------------------------------------------
// ExtractCurveNode
// ---------------------------------------------------------------------------

impl BuiltinNode for ExtractCurveNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["extract_curve"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(shape_part) = ctx.input_part(&["shape"])? else {
            return Err("Extract Curve requires a `shape` body input.".into());
        };
        let bodies = shape_part.realized_bodies()?;
        if bodies.is_empty() {
            return Err("Extract Curve `shape` input contains no solid or surface bodies.".into());
        }

        let mode_raw = resolve_text_or("extract_curve", node.values, "mode", "edges");
        let mode = mode_raw.trim().to_ascii_lowercase();
        let param = resolve_number_or("extract_curve", node.values, "param", 0.5);
        if !param.is_finite() || !(0.0..=1.0).contains(&param) {
            return Err("Extract Curve `param` must be finite and in 0.0..=1.0.".into());
        }
        let face_index = resolve_number_or("extract_curve", node.values, "faceIndex", 0.0)
            .max(0.0)
            .round() as usize;

        match mode.as_str() {
            "edges" => {
                let edges = extract_brep_edges(&bodies, ctx)?;
                if edges.is_empty() {
                    return Err(
                        "Extract Curve: no curves could be extracted from the input shape.".into(),
                    );
                }
                part_from_chains(node, ctx, edges)
            }
            "iso_u" => {
                let curve = extract_face_isocurve(&bodies, face_index, true, param)?;
                Ok(part_from_curves(node, ctx, vec![curve]))
            }
            "iso_v" => {
                let curve = extract_face_isocurve(&bodies, face_index, false, param)?;
                Ok(part_from_curves(node, ctx, vec![curve]))
            }
            other => Err(format!(
                "Extract Curve: unsupported mode `{other}` (expected `edges`, `iso_u`, or `iso_v`)."
            )),
        }
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        2
    }

    fn output_kind(&self) -> OutputKind {
        OutputKind::Sketch
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(Vec::new())
    }
}

/// Each picked B-rep edge as its exact curve, one chain per edge, in the body's edge order.
/// An edge with no length (or collapsed to a point) gives no curve.
fn extract_brep_edges(bodies: &[SolidBody], ctx: &dyn PartEval) -> Result<Vec<CurveChain>, String> {
    let mut edges = Vec::new();
    for body in bodies {
        let brep = body.brep();
        let selected = ctx.upstream_selected_edges(brep);
        for (idx, edge) in brep.edges().enumerate() {
            if let Some(ref keep) = selected {
                if !keep.contains(&idx) {
                    continue;
                }
            }
            let Some(span) = CurveSpan::of_edge(brep, edge.id()) else {
                continue;
            };
            if span.over.length() <= DEDUP_EPS {
                continue;
            }
            edges.extend(chains(vec![span], touching()));
        }
    }
    Ok(edges)
}

fn collect_face_boundary_points(face: Face<'_>) -> Vec<[f64; 3]> {
    let mut pts = Vec::new();
    for face_loop in face.loops() {
        for edge_use in face_loop.uses() {
            let edge = edge_use.edge();
            match edge.shape() {
                EdgeShape::Curve { curve, interval } => {
                    let t0 = interval.min();
                    let t1 = interval.max();
                    for i in 0..=8 {
                        let t = t0 + (t1 - t0) * (i as f64 / 8.0);
                        let p = curve.point(t);
                        pts.push([p.x, p.y, p.z]);
                    }
                }
                _ => {
                    let p = edge.start().point();
                    pts.push([p.x, p.y, p.z]);
                }
            }
        }
    }
    pts
}

fn extract_face_isocurve(
    bodies: &[SolidBody],
    face_index: usize,
    is_iso_u: bool,
    param: f64,
) -> Result<Vec<[f64; 3]>, String> {
    let mut seen = 0usize;
    let mut target_face: Option<Face<'_>> = None;
    for body in bodies {
        for face in body.brep().faces() {
            if seen == face_index {
                target_face = Some(face);
                break;
            }
            seen += 1;
        }
        if target_face.is_some() {
            break;
        }
    }
    let Some(face) = target_face else {
        return Err(format!(
            "Extract Curve: faceIndex {face_index} is out of range (shape has {seen} face(s))."
        ));
    };

    let boundary = collect_face_boundary_points(face);
    let mut pts = Vec::with_capacity(ISO_SAMPLES + 1);

    match face.surface() {
        Surface::Plane(plane) => {
            let f = plane.frame();
            let o = [f.origin().x, f.origin().y, f.origin().z];
            let ux = [f.x().as_vec().x, f.x().as_vec().y, f.x().as_vec().z];
            let uy = [f.y().as_vec().x, f.y().as_vec().y, f.y().as_vec().z];
            let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
            for &p in &boundary {
                let rel = sub3(p, o);
                let u = dot3(rel, ux);
                let v = dot3(rel, uy);
                u_min = u_min.min(u);
                u_max = u_max.max(u);
                v_min = v_min.min(v);
                v_max = v_max.max(v);
            }
            if !u_min.is_finite() || !v_min.is_finite() {
                u_min = -5.0;
                u_max = 5.0;
                v_min = -5.0;
                v_max = 5.0;
            }
            if is_iso_u {
                let u = u_min + (u_max - u_min) * param;
                for i in 0..=ISO_SAMPLES {
                    let v = v_min + (v_max - v_min) * (i as f64 / ISO_SAMPLES as f64);
                    pts.push(add3(o, add3(scale3(ux, u), scale3(uy, v))));
                }
            } else {
                let v = v_min + (v_max - v_min) * param;
                for i in 0..=ISO_SAMPLES {
                    let u = u_min + (u_max - u_min) * (i as f64 / ISO_SAMPLES as f64);
                    pts.push(add3(o, add3(scale3(ux, u), scale3(uy, v))));
                }
            }
        }
        Surface::Cylinder(cyl) => {
            let f = cyl.frame();
            let o = [f.origin().x, f.origin().y, f.origin().z];
            let rx = [f.x().as_vec().x, f.x().as_vec().y, f.x().as_vec().z];
            let ry = [f.y().as_vec().x, f.y().as_vec().y, f.y().as_vec().z];
            let axis = [f.z().as_vec().x, f.z().as_vec().y, f.z().as_vec().z];
            let r = cyl.radius().mm();

            let (mut h_min, mut h_max) = (f64::INFINITY, f64::NEG_INFINITY);
            for &p in &boundary {
                let h = dot3(sub3(p, o), axis);
                h_min = h_min.min(h);
                h_max = h_max.max(h);
            }
            if !h_min.is_finite() || (h_max - h_min).abs() < 1.0e-9 {
                h_min = 0.0;
                h_max = 10.0;
            }
            if is_iso_u {
                let theta = param * std::f64::consts::TAU;
                let rad = add3(scale3(rx, theta.cos()), scale3(ry, theta.sin()));
                for i in 0..=ISO_SAMPLES {
                    let h = h_min + (h_max - h_min) * (i as f64 / ISO_SAMPLES as f64);
                    pts.push(add3(add3(o, scale3(axis, h)), scale3(rad, r)));
                }
            } else {
                let h = h_min + (h_max - h_min) * param;
                let center = add3(o, scale3(axis, h));
                for i in 0..=ISO_SAMPLES {
                    let theta = std::f64::consts::TAU * (i as f64 / ISO_SAMPLES as f64);
                    let rad = add3(scale3(rx, theta.cos()), scale3(ry, theta.sin()));
                    pts.push(add3(center, scale3(rad, r)));
                }
            }
        }
        Surface::Cone(cone) => {
            let f = cone.frame();
            let o = [f.origin().x, f.origin().y, f.origin().z];
            let rx = [f.x().as_vec().x, f.x().as_vec().y, f.x().as_vec().z];
            let ry = [f.y().as_vec().x, f.y().as_vec().y, f.y().as_vec().z];
            let axis = [f.z().as_vec().x, f.z().as_vec().y, f.z().as_vec().z];
            let r0 = cone.radius().mm();
            let tan_half = cone.half_angle().tan();

            let (mut h_min, mut h_max) = (f64::INFINITY, f64::NEG_INFINITY);
            for &p in &boundary {
                let h = dot3(sub3(p, o), axis);
                h_min = h_min.min(h);
                h_max = h_max.max(h);
            }
            if !h_min.is_finite() || (h_max - h_min).abs() < 1.0e-9 {
                h_min = 0.0;
                h_max = 10.0;
            }
            if is_iso_u {
                let theta = param * std::f64::consts::TAU;
                let rad = add3(scale3(rx, theta.cos()), scale3(ry, theta.sin()));
                for i in 0..=ISO_SAMPLES {
                    let h = h_min + (h_max - h_min) * (i as f64 / ISO_SAMPLES as f64);
                    let r = (r0 + h * tan_half).max(0.0);
                    pts.push(add3(add3(o, scale3(axis, h)), scale3(rad, r)));
                }
            } else {
                let h = h_min + (h_max - h_min) * param;
                let r = (r0 + h * tan_half).max(1.0e-6);
                let center = add3(o, scale3(axis, h));
                for i in 0..=ISO_SAMPLES {
                    let theta = std::f64::consts::TAU * (i as f64 / ISO_SAMPLES as f64);
                    let rad = add3(scale3(rx, theta.cos()), scale3(ry, theta.sin()));
                    pts.push(add3(center, scale3(rad, r)));
                }
            }
        }
        Surface::Sphere(sphere) => {
            let f = sphere.frame();
            let o = [f.origin().x, f.origin().y, f.origin().z];
            let rx = [f.x().as_vec().x, f.x().as_vec().y, f.x().as_vec().z];
            let ry = [f.y().as_vec().x, f.y().as_vec().y, f.y().as_vec().z];
            let axis = [f.z().as_vec().x, f.z().as_vec().y, f.z().as_vec().z];
            let r = sphere.radius().mm();

            if is_iso_u {
                let lon = param * std::f64::consts::TAU;
                let horiz = add3(scale3(rx, lon.cos()), scale3(ry, lon.sin()));
                for i in 0..=ISO_SAMPLES {
                    let lat = -std::f64::consts::FRAC_PI_2
                        + std::f64::consts::PI * (i as f64 / ISO_SAMPLES as f64);
                    let rad = add3(scale3(horiz, lat.cos()), scale3(axis, lat.sin()));
                    pts.push(add3(o, scale3(rad, r)));
                }
            } else {
                let lat = (-std::f64::consts::FRAC_PI_2 + 1.0e-3)
                    + (std::f64::consts::PI - 2.0e-3) * param;
                for i in 0..=ISO_SAMPLES {
                    let lon = std::f64::consts::TAU * (i as f64 / ISO_SAMPLES as f64);
                    let horiz = add3(scale3(rx, lon.cos()), scale3(ry, lon.sin()));
                    let rad = add3(scale3(horiz, lat.cos()), scale3(axis, lat.sin()));
                    pts.push(add3(o, scale3(rad, r)));
                }
            }
        }
        Surface::Torus(torus) => {
            let f = torus.frame();
            let o = [f.origin().x, f.origin().y, f.origin().z];
            let rx = [f.x().as_vec().x, f.x().as_vec().y, f.x().as_vec().z];
            let ry = [f.y().as_vec().x, f.y().as_vec().y, f.y().as_vec().z];
            let axis = [f.z().as_vec().x, f.z().as_vec().y, f.z().as_vec().z];
            let major = torus.major().mm();
            let minor = torus.minor().mm();

            if is_iso_u {
                let u = param * std::f64::consts::TAU;
                let rad = add3(scale3(rx, u.cos()), scale3(ry, u.sin()));
                let tube = add3(o, scale3(rad, major));
                for i in 0..=ISO_SAMPLES {
                    let v = std::f64::consts::TAU * (i as f64 / ISO_SAMPLES as f64);
                    let minor_n = add3(scale3(rad, v.cos()), scale3(axis, v.sin()));
                    pts.push(add3(tube, scale3(minor_n, minor)));
                }
            } else {
                let v = param * std::f64::consts::TAU;
                for i in 0..=ISO_SAMPLES {
                    let u = std::f64::consts::TAU * (i as f64 / ISO_SAMPLES as f64);
                    let rad = add3(scale3(rx, u.cos()), scale3(ry, u.sin()));
                    let tube = add3(o, scale3(rad, major));
                    let minor_n = add3(scale3(rad, v.cos()), scale3(axis, v.sin()));
                    pts.push(add3(tube, scale3(minor_n, minor)));
                }
            }
        }
        other => {
            for i in 0..=ISO_SAMPLES {
                let s = i as f64 / ISO_SAMPLES as f64;
                let uv = if is_iso_u { Point2::new(param, s) } else { Point2::new(s, param) };
                let p = other.point(uv);
                pts.push([p.x, p.y, p.z]);
            }
        }
    }

    if pts.len() < 2 || polyline_length(&pts) <= DEDUP_EPS {
        return Err("Extract Curve: isocurve on selected face is degenerate.".into());
    }
    Ok(pts)
}

// ---------------------------------------------------------------------------
// BlendCurveNode
// ---------------------------------------------------------------------------

impl BuiltinNode for BlendCurveNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["blend_curve"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(part_a) = ctx.input_part(&["a"])? else {
            return Err("Blend Curve requires curve/sketch input `a`.".into());
        };
        let Some(part_b) = ctx.input_part(&["b"])? else {
            return Err("Blend Curve requires curve/sketch input `b`.".into());
        };
        let poly_a = first_curve_polyline(&part_a)
            .ok_or_else(|| "Blend Curve input `a` contains no curve geometry.".to_owned())?;
        let poly_b = first_curve_polyline(&part_b)
            .ok_or_else(|| "Blend Curve input `b` contains no curve geometry.".to_owned())?;

        let continuity_raw = resolve_text_or("blend_curve", node.values, "continuity", "g1");
        let continuity = continuity_raw.trim().to_ascii_lowercase();
        let is_g2 = match continuity.as_str() {
            "g1" => false,
            "g2" => true,
            other => {
                return Err(format!(
                    "Blend Curve: unsupported continuity `{other}` (expected `g1` or `g2`)."
                ));
            }
        };

        let tension = resolve_number_or("blend_curve", node.values, "tension", 1.0);
        if !tension.is_finite() || tension <= 0.0 {
            return Err("Blend Curve `tension` must be positive and finite.".into());
        }
        let tension = tension.clamp(0.05, 10.0);

        let flip_a = resolve_bool_or("blend_curve", node.values, "flipA", false);
        let flip_b = resolve_bool_or("blend_curve", node.values, "flipB", false);
        let samples = resolve_number_or("blend_curve", node.values, "samples", 24.0)
            .round()
            .clamp(MIN_BLEND_SAMPLES as f64, MAX_BLEND_SAMPLES as f64)
            as usize;

        // Curve A endpoint: default is the end of A leaving along A's forward tangent;
        // `flipA` selects the start of A leaving along A's reversed tangent.
        let (p0, t0, k0) = endpoint_kinematics(&poly_a, !flip_a, true)?;
        // Curve B endpoint: default is the start of B entering along B's forward tangent;
        // `flipB` selects the end of B entering along B's reversed tangent.
        let (p1, t1, k1) = endpoint_kinematics(&poly_b, flip_b, false)?;

        let chord = dist3(p0, p1);
        if chord <= 1.0e-9 {
            return Err("Blend Curve: selected endpoints of `a` and `b` coincide.".into());
        }

        let s = chord * tension;
        let m0 = scale3(t0, s);
        let m1 = scale3(t1, s);

        let mut pts = Vec::with_capacity(samples);
        if !is_g2 {
            // Cubic Hermite (G1)
            for i in 0..samples {
                let u = i as f64 / (samples - 1) as f64;
                let u2 = u * u;
                let u3 = u2 * u;
                let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
                let h10 = u3 - 2.0 * u2 + u;
                let h01 = -2.0 * u3 + 3.0 * u2;
                let h11 = u3 - u2;
                pts.push([
                    h00 * p0[0] + h10 * m0[0] + h01 * p1[0] + h11 * m1[0],
                    h00 * p0[1] + h10 * m0[1] + h01 * p1[1] + h11 * m1[1],
                    h00 * p0[2] + h10 * m0[2] + h01 * p1[2] + h11 * m1[2],
                ]);
            }
        } else {
            // Quintic Hermite (G2) matching position, unit tangent, and curvature vector.
            let c0 = scale3(k0, s * s);
            let c1 = scale3(k1, s * s);
            for i in 0..samples {
                let u = i as f64 / (samples - 1) as f64;
                let u2 = u * u;
                let u3 = u2 * u;
                let u4 = u3 * u;
                let u5 = u4 * u;
                let h00 = 1.0 - 10.0 * u3 + 15.0 * u4 - 6.0 * u5;
                let h10 = u - 6.0 * u3 + 8.0 * u4 - 3.0 * u5;
                let h20 = 0.5 * u2 - 1.5 * u3 + 1.5 * u4 - 0.5 * u5;
                let h01 = 10.0 * u3 - 15.0 * u4 + 6.0 * u5;
                let h11 = -4.0 * u3 + 7.0 * u4 - 3.0 * u5;
                let h21 = 0.5 * u3 - u4 + 0.5 * u5;
                pts.push([
                    h00 * p0[0]
                        + h10 * m0[0]
                        + h20 * c0[0]
                        + h01 * p1[0]
                        + h11 * m1[0]
                        + h21 * c1[0],
                    h00 * p0[1]
                        + h10 * m0[1]
                        + h20 * c0[1]
                        + h01 * p1[1]
                        + h11 * m1[1]
                        + h21 * c1[1],
                    h00 * p0[2]
                        + h10 * m0[2]
                        + h20 * c0[2]
                        + h01 * p1[2]
                        + h11 * m1[2]
                        + h21 * c1[2],
                ]);
            }
        }

        Ok(part_from_curves(node, ctx, vec![pts]))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        2
    }

    fn output_kind(&self) -> OutputKind {
        OutputKind::Sketch
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["a"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(Vec::new())
    }
}

fn first_curve_polyline(part: &Part) -> Option<Vec<[f64; 3]>> {
    part.sketches.iter().find_map(|sketch| sketch.realized().world_polylines().into_iter().next())
}

/// Compute `(position, unit_tangent, curvature_vector)` at either the start
/// (`at_end == false`) or end (`at_end == true`) of `poly`.
///
/// When `outgoing == true`, the tangent points *out* of the curve end (for
/// curve A); when `outgoing == false`, the tangent points *into* the curve
/// (for curve B).
fn endpoint_kinematics(
    poly: &[[f64; 3]],
    at_end: bool,
    outgoing: bool,
) -> Result<([f64; 3], [f64; 3], [f64; 3]), String> {
    if poly.len() < 2 {
        return Err("Blend Curve: input curve must have at least 2 points.".into());
    }
    // Orient a local copy so index 0 is the anchor point and index 1, 2 march
    // away from the anchor *into* the curve.
    let mut pts: Vec<[f64; 3]> = poly.to_vec();
    if at_end {
        pts.reverse();
    }
    // Remove coincident points near the anchor.
    let p0 = pts[0];
    let mut distinct = vec![p0];
    for &p in &pts[1..] {
        if dist3(*distinct.last().expect("non-empty"), p) > DEDUP_EPS {
            distinct.push(p);
            if distinct.len() >= 3 {
                break;
            }
        }
    }
    if distinct.len() < 2 {
        return Err("Blend Curve: degenerate input curve at endpoint.".into());
    }

    let d1_raw = sub3(distinct[1], distinct[0]);
    let ds1 = len3(d1_raw);
    let t_into = scale3(d1_raw, 1.0 / ds1);
    let tangent = if outgoing { scale3(t_into, -1.0) } else { t_into };

    // Estimate arc-length curvature vector `d²P/ds²` from 3 points if available.
    let curvature = if distinct.len() >= 3 {
        let d2_raw = sub3(distinct[2], distinct[1]);
        let ds2 = len3(d2_raw);
        let t_next = scale3(d2_raw, 1.0 / ds2);
        let dt = sub3(t_next, t_into);
        let avg_ds = 0.5 * (ds1 + ds2);
        // Curvature vector is invariant under curve reversal (`d²P/ds²` has the
        // same sign regardless of traversal direction).
        scale3(dt, 1.0 / avg_ds.max(1.0e-6))
    } else {
        [0.0, 0.0, 0.0]
    };

    Ok((p0, tangent, curvature))
}

// ---------------------------------------------------------------------------
// 3D Vector Helpers
// ---------------------------------------------------------------------------

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    len3(sub3(a, b))
}

fn polyline_length(pts: &[[f64; 3]]) -> f64 {
    pts.windows(2).map(|w| dist3(w[0], w[1])).sum()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::testing::{at_height, block, body, circle, close, run, volume};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };
    use nodecraft_solidcore::scx_curve::Curve;
    use std::f64::consts::PI;

    struct TestCurveEval {
        a: Option<Arc<Part>>,
        b: Option<Arc<Part>>,
        shape: Option<Arc<Part>>,
        published: Option<Arc<SketchOutput>>,
    }

    impl PartEval for TestCurveEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"a") {
                Ok(self.a.clone())
            } else if ports.contains(&"b") {
                Ok(self.b.clone())
            } else if ports.contains(&"shape") {
                Ok(self.shape.clone())
            } else {
                Ok(None)
            }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in curve_ops tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            match port {
                "a" if self.a.is_some() => InputState::Active,
                "b" if self.b.is_some() => InputState::Active,
                "shape" if self.shape.is_some() => InputState::Active,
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

        fn publish_sketch(&mut self, _node: NodeView<'_>, sketch: Arc<SketchOutput>) {
            self.published = Some(sketch);
        }

        fn cached_brep(
            &mut self,
            _node: NodeView<'_>,
        ) -> Result<Arc<nodecraft_solidcore::Brep>, String> {
            Err("unused".into())
        }

        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "curve-ops-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, _warnings: Vec<String>) {}

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn primitive_part(values: serde_json::Value) -> Part {
        let node: nodecraft_protocol::Node = serde_json::from_value(serde_json::json!({
            "id": "prim",
            "type": "primitive",
            "values": values
        }))
        .expect("primitive node");
        let brep = crate::nodes::primitive_brep(&node).expect("primitive brep");
        Part::from_brep(brep)
    }

    #[test]
    fn intersection_curve_between_overlapping_boxes_emits_3d_curve() {
        let box_a = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [20.0, 20.0, 20.0]));
        let box_b = Part::from_brep(crate::scx_test_box([10.0, 10.0, 5.0], [20.0, 20.0, 20.0]));
        let mut ctx = TestCurveEval {
            a: Some(Arc::new(box_a)),
            b: Some(Arc::new(box_b)),
            shape: None,
            published: None,
        };
        let values = serde_json::json!({});
        let view = NodeView::new("ic-1", "intersection_curve", &values, false);
        let out = IntersectionCurveNode.evaluate(view, &mut ctx).expect("intersection curve");

        assert!(ctx.published.is_some());
        assert!(!out.sketches.is_empty());
        let pts = out.sketches[0].realized().path_3d_world().expect("3d intersection polyline");
        assert!(pts.len() >= 4, "expected stitched intersection polyline, got {} pts", pts.len());
        assert!(polyline_length(&pts) > 5.0);
    }

    #[test]
    fn intersection_curve_disjoint_bodies_returns_error() {
        let box_a = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let box_b = Part::from_brep(crate::scx_test_box([50.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let mut ctx = TestCurveEval {
            a: Some(Arc::new(box_a)),
            b: Some(Arc::new(box_b)),
            shape: None,
            published: None,
        };
        let values = serde_json::json!({});
        let view = NodeView::new("ic-miss", "intersection_curve", &values, false);
        let err = IntersectionCurveNode.evaluate(view, &mut ctx).expect_err("disjoint error");
        assert!(err.contains("do not intersect"), "unexpected error: {err}");
    }

    #[test]
    fn extract_curve_edges_and_isocurves_on_cylinder() {
        let cyl = primitive_part(serde_json::json!({
            "primitiveType": "cylinder",
            "radius": 10.0,
            "height": 20.0
        }));

        // Edges mode
        let mut ctx =
            TestCurveEval { a: None, b: None, shape: Some(Arc::new(cyl.clone())), published: None };
        let values = serde_json::json!({ "mode": "edges" });
        let view = NodeView::new("ec-edges", "extract_curve", &values, false);
        let edges_out = ExtractCurveNode.evaluate(view, &mut ctx).expect("extract edges");
        assert!(edges_out.sketches.len() >= 2, "cylinder should have at least 2 edges");

        // Find cylindrical face index
        let cyl_face_idx = cyl.realized_bodies().unwrap()[0]
            .brep()
            .faces()
            .position(|f| matches!(f.surface(), Surface::Cylinder(_)))
            .expect("cylindrical face");

        // iso_v at param = 0.5 -> horizontal circle of radius 10 at mid-height
        let iso_v_vals = serde_json::json!({
            "mode": "iso_v",
            "param": 0.5,
            "faceIndex": cyl_face_idx
        });
        let view_v = NodeView::new("ec-isov", "extract_curve", &iso_v_vals, false);
        let iso_v_out = ExtractCurveNode.evaluate(view_v, &mut ctx).expect("extract iso_v");
        let pts = iso_v_out.sketches[0].realized().path_3d_world().expect("iso_v points");
        assert_eq!(pts.len(), ISO_SAMPLES + 1);
        for p in &pts {
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((r - 10.0).abs() < 1.0e-4, "expected cylinder radius 10.0, got {r}");
        }
    }

    #[test]
    fn blend_curve_g1_and_g2_connect_endpoints_and_match_tangents() {
        let curve_a = Part::from_sketch(Arc::new(SketchOutput::from_spline_3d(
            vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
            None,
        )));
        let curve_b = Part::from_sketch(Arc::new(SketchOutput::from_spline_3d(
            vec![[20.0, 10.0, 0.0], [20.0, 20.0, 0.0]],
            None,
        )));

        for continuity in ["g1", "g2"] {
            let mut ctx = TestCurveEval {
                a: Some(Arc::new(curve_a.clone())),
                b: Some(Arc::new(curve_b.clone())),
                shape: None,
                published: None,
            };
            let values = serde_json::json!({
                "continuity": continuity,
                "tension": 1.0,
                "flipA": false,
                "flipB": false,
                "samples": 24
            });
            let view = NodeView::new("bc-1", "blend_curve", &values, false);
            let out = BlendCurveNode.evaluate(view, &mut ctx).expect("blend curve");
            let pts = out.sketches[0].realized().path_3d_world().expect("blend 3d points");
            assert_eq!(pts.len(), 24);
            assert!(dist3(pts[0], [10.0, 0.0, 0.0]) < 1.0e-6, "{continuity} start mismatch");
            assert!(
                dist3(*pts.last().unwrap(), [20.0, 10.0, 0.0]) < 1.0e-6,
                "{continuity} end mismatch"
            );
            // Initial tangent should be along +X (matching curve A's outgoing tangent).
            let t_start = sub3(pts[1], pts[0]);
            assert!(t_start[0] > 0.0 && t_start[1].abs() < t_start[0] * 0.25);
            // Final tangent should be along +Y (matching curve B's incoming tangent).
            let t_end = sub3(pts[23], pts[22]);
            assert!(t_end[1] > 0.0 && t_end[0].abs() < t_end[1] * 0.25);
        }
    }

    /// A cylinder of radius `radius` along Z, from height `z0` up by `height`.
    fn z_cylinder(radius: f64, z0: f64, height: f64) -> Arc<Part> {
        let made = run(
            "extrude",
            serde_json::json!({"amount": height}),
            &[("shape", &circle(radius, z0))],
        );
        Arc::new(made.part.expect("extrude"))
    }

    /// A cylinder of radius `radius` along X, from `x0` on for `length`.
    fn x_cylinder(radius: f64, x0: f64, length: f64) -> Arc<Part> {
        // Local x, y and z become world y, z and x.
        let turn = nodecraft_exact::Affine3::from_linear_translation(
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [x0, 0.0, 0.0],
        );
        let disc = circle(radius, 0.0).sketches[0].realized().with_affine(turn);
        let shape = Arc::new(Part::from_sketch(Arc::new(disc)));
        let made = run("extrude", serde_json::json!({"amount": length}), &[("shape", &shape)]);
        Arc::new(made.part.expect("extrude"))
    }

    /// Where a cylinder passes through a box's top face, the intersection is the exact circle
    /// on that face: one closed circle of radius 5 at height 20 and length 10 pi.
    #[test]
    fn box_and_cylinder_meet_in_an_exact_circle() {
        let box_part = block([-10.0, -10.0, 0.0], [20.0, 20.0, 20.0]);
        let made = run(
            "intersection_curve",
            serde_json::json!({}),
            &[("a", &box_part), ("b", &z_cylinder(5.0, 10.0, 20.0))],
        );
        let part = made.part.expect("intersection curve");
        let chains = part.sketches[0].realized().exact_chains().expect("chains");
        assert_eq!(chains.len(), 1);
        assert!(chains[0].closed, "the circle is closed");
        let mut length = 0.0;
        for span in &chains[0].spans {
            let Curve::Circle(found) = &span.curve else {
                panic!("an exact circle: {:?}", span.curve)
            };
            close(found.radius().mm(), 5.0, 1.0e-9);
            close(found.frame().origin().z, 20.0, 1.0e-9);
            length += span.over.length() * 5.0;
        }
        close(length, 10.0 * PI, 1.0e-6);
    }

    /// A datum plane at `origin` with `normal`, its x direction `x`.
    fn plane_part(origin: [f64; 3], normal: [f64; 3], x: [f64; 3]) -> Arc<Part> {
        let plane = nodecraft_exact::DatumPlane::from_normal_and_x(origin, normal, Some(x))
            .expect("datum plane");
        Arc::new(Part {
            bodies: Vec::new(),
            sketches: Vec::new(),
            datums: vec![nodecraft_exact::Datum::Plane(plane)],
            physics: None,
            optics: None,
        })
    }

    /// A plane z = 5 through a box 10 x 20 x 10 cuts a 10 x 20 outline: extruded by 3 that is
    /// a solid of volume 600.
    #[test]
    fn a_plane_through_a_box_cuts_an_outline_that_extrudes() {
        let box_part = block([0.0, 0.0, 0.0], [10.0, 20.0, 10.0]);
        let plane = plane_part([0.0, 0.0, 5.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let made =
            run("intersection_curve", serde_json::json!({}), &[("a", &box_part), ("b", &plane)]);
        let section = Arc::new(made.part.expect("section"));
        let extruded = run("extrude", serde_json::json!({"amount": 3.0}), &[("shape", &section)]);
        close(volume(&body(&extruded.part.expect("extrude"))), 600.0, 1.0e-6);
    }

    /// A plane tilted 45 degrees through a cylinder r 5 cuts an ellipse of area 25 pi sqrt 2:
    /// extruded by 1 along the plane's normal it has that volume.
    #[test]
    fn a_tilted_plane_through_a_cylinder_cuts_an_exact_ellipse() {
        let cylinder = z_cylinder(5.0, 0.0, 20.0);
        let plane = plane_part([0.0, 0.0, 10.0], [0.0, 1.0, 1.0], [1.0, 0.0, 0.0]);
        let made =
            run("intersection_curve", serde_json::json!({}), &[("a", &cylinder), ("b", &plane)]);
        let section = Arc::new(made.part.expect("section"));
        let extruded = run("extrude", serde_json::json!({"amount": 1.0}), &[("shape", &section)]);
        close(volume(&body(&extruded.part.expect("extrude"))), 25.0 * PI * 2f64.sqrt(), 1.0e-5);
    }

    /// A plane through a tube (outer r 10, inner r 6) gives one outline with a hole: extruded
    /// by 1 it is the annulus, volume 64 pi.
    #[test]
    fn a_plane_through_a_tube_cuts_an_outline_with_a_hole() {
        let mut ring = crate::sketch::Sketch::new();
        let centre = crate::sketch::Vec2::new(0.0, 0.0);
        let _ = ring.add_circle(centre, 10.0, None, None);
        let _ = ring.add_circle(centre, 6.0, None, None);
        let tube = run(
            "extrude",
            serde_json::json!({"amount": 20.0}),
            &[("shape", &at_height(ring, 0.0))],
        );
        let tube = Arc::new(tube.part.expect("tube"));
        let plane = plane_part([0.0, 0.0, 5.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let made = run("intersection_curve", serde_json::json!({}), &[("a", &tube), ("b", &plane)]);
        let section = Arc::new(made.part.expect("section"));
        let extruded = run("extrude", serde_json::json!({"amount": 1.0}), &[("shape", &section)]);
        close(volume(&body(&extruded.part.expect("extrude"))), 64.0 * PI, 1.0e-6);
    }

    /// A small box inside a big one is a second solid, not a hole in it: each solid the plane
    /// cuts is a sketch of its own.
    #[test]
    fn a_plane_cuts_each_solid_on_its_own() {
        let mut both = (*block([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])).clone();
        both.bodies.extend(block([2.0, 2.0, 2.0], [4.0, 4.0, 4.0]).bodies.iter().cloned());
        let plane = plane_part([0.0, 0.0, 5.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let made = run(
            "intersection_curve",
            serde_json::json!({}),
            &[("a", &Arc::new(both)), ("b", &plane)],
        );
        let part = made.part.expect("section");
        let areas: Vec<f64> =
            part.sketches.iter().map(|sketch| sketch.realized().profiles[0].area).collect();
        assert_eq!(areas.len(), 2);
        close(areas[0], 100.0, 1.0e-6);
        close(areas[1], 16.0, 1.0e-6);
    }

    /// A plane that misses the box gives a clear error, not an empty part.
    #[test]
    fn a_plane_that_misses_the_body_is_an_error() {
        let box_part = block([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
        let plane = plane_part([0.0, 0.0, 50.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let error =
            run("intersection_curve", serde_json::json!({}), &[("a", &box_part), ("b", &plane)])
                .part
                .err()
                .expect("a plane that misses");
        assert!(error.contains("misses"), "unexpected error: {error}");
    }

    /// Extract Curve takes a cylinder's top edge exactly: an exact circle of radius 5 at height
    /// 10, which extrudes as the disc it bounds (volume 50 pi by 2).
    #[test]
    fn extract_curve_takes_a_cylinder_edge_exactly() {
        let cylinder = z_cylinder(5.0, 0.0, 10.0);
        let made =
            run("extract_curve", serde_json::json!({"mode": "edges"}), &[("shape", &cylinder)]);
        let part = made.part.expect("extract edges");
        let mut top = None;
        for sketch in &part.sketches {
            let spans = sketch.realized().exact_spans().expect("spans");
            if let [span] = spans.as_slice() {
                if let Curve::Circle(found) = &span.curve {
                    if (found.frame().origin().z - 10.0).abs() < 1.0e-9 {
                        close(found.radius().mm(), 5.0, 1.0e-9);
                        top = Some(sketch.realized());
                    }
                }
            }
        }
        let shape = Arc::new(Part::from_sketch(Arc::new(top.expect("the top circle"))));
        let extruded = run("extrude", serde_json::json!({"amount": 2.0}), &[("shape", &shape)]);
        close(volume(&body(&extruded.part.expect("extrude"))), 50.0 * PI, 1.0e-6);
    }

    /// A tall cylinder r 5 and a cylinder r 3 along X cross in two closed curves; every point
    /// of them lies on both cylinders.
    #[test]
    fn crossing_cylinders_meet_in_two_closed_curves_on_both() {
        let tall = z_cylinder(5.0, -10.0, 20.0);
        let across = x_cylinder(3.0, -10.0, 20.0);
        let made =
            run("intersection_curve", serde_json::json!({}), &[("a", &tall), ("b", &across)]);
        let part = made.part.expect("intersection curve");
        let chains: Vec<CurveChain> = part
            .sketches
            .iter()
            .flat_map(|sketch| sketch.realized().exact_chains().expect("chains"))
            .collect();
        assert_eq!(chains.len(), 2, "two curves");
        for chain in &chains {
            assert!(chain.closed, "each curve is closed");
            for [x, y, z] in chain.polyline() {
                let upright = ((x * x + y * y).sqrt() - 5.0).abs();
                let across_r = ((y * y + z * z).sqrt() - 3.0).abs();
                assert!(
                    upright < 1.0e-4 && across_r < 1.0e-4,
                    "point {x} {y} {z}: {upright} {across_r}"
                );
            }
        }
    }
}
