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
use nodecraft_solidcore::scx_curve::Curve;
use nodecraft_solidcore::scx_num::vector2d::Point2;
use nodecraft_solidcore::scx_surface::Surface;

use super::{BuiltinNode, NodeView, OutputKind, PartEval};
use crate::{Part, RequestIndex, SketchInstance, SketchOutput};

const TESS_TOLERANCE: f64 = 0.25;
const STITCH_TOL: f64 = 1.0e-3;
const DEDUP_EPS: f64 = 1.0e-7;
const PLANE_EPS: f64 = 1.0e-9;
const CURVE_EDGE_SAMPLES: usize = 32;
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

    Part { bodies: Vec::new(), sketches, datums: Vec::new() }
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
        let bodies_a = part_a.realized_bodies()?;
        let bodies_b = part_b.realized_bodies()?;
        if bodies_a.is_empty() {
            return Err("Intersection Curve input `a` contains no solid or surface bodies.".into());
        }
        if bodies_b.is_empty() {
            return Err("Intersection Curve input `b` contains no solid or surface bodies.".into());
        }

        let tris_a = tessellate_bodies(&bodies_a, "Intersection Curve (`a`)")?;
        let tris_b = tessellate_bodies(&bodies_b, "Intersection Curve (`b`)")?;

        let mut segments: Vec<([f64; 3], [f64; 3])> = Vec::new();
        for ta in &tris_a {
            for tb in &tris_b {
                if !aabb_overlap(ta.min, ta.max, tb.min, tb.max) {
                    continue;
                }
                if let Some((p0, p1)) = tri_tri_intersect(ta.verts, tb.verts) {
                    if dist3(p0, p1) > DEDUP_EPS {
                        segments.push((p0, p1));
                    }
                }
            }
        }

        if segments.is_empty() {
            return Err("Intersection Curve: bodies `a` and `b` do not intersect.".into());
        }

        let polylines = stitch_segments(segments, STITCH_TOL);
        if polylines.is_empty() {
            return Err(
                "Intersection Curve: intersection segments did not form a valid 3D curve.".into()
            );
        }

        Ok(part_from_curves(node, ctx, polylines))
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

struct TriWithAabb {
    verts: [[f64; 3]; 3],
    min: [f64; 3],
    max: [f64; 3],
}

fn tessellate_bodies(bodies: &[SolidBody], label: &str) -> Result<Vec<TriWithAabb>, String> {
    let mut tris = Vec::new();
    for body in bodies {
        let display = nodecraft_layers::tessellate_kernel(body.brep(), TESS_TOLERANCE)
            .map_err(|error| format!("{label} tessellation failed: {error}"))?;
        let mesh = &display.mesh;
        tris.reserve(mesh.faces.len());
        for &[i0, i1, i2] in &mesh.faces {
            let Some(&p0) = mesh.vertices.get(i0 as usize) else { continue };
            let Some(&p1) = mesh.vertices.get(i1 as usize) else { continue };
            let Some(&p2) = mesh.vertices.get(i2 as usize) else { continue };
            let v0 = [f64::from(p0[0]), f64::from(p0[1]), f64::from(p0[2])];
            let v1 = [f64::from(p1[0]), f64::from(p1[1]), f64::from(p1[2])];
            let v2 = [f64::from(p2[0]), f64::from(p2[1]), f64::from(p2[2])];
            let min = [
                v0[0].min(v1[0]).min(v2[0]) - STITCH_TOL,
                v0[1].min(v1[1]).min(v2[1]) - STITCH_TOL,
                v0[2].min(v1[2]).min(v2[2]) - STITCH_TOL,
            ];
            let max = [
                v0[0].max(v1[0]).max(v2[0]) + STITCH_TOL,
                v0[1].max(v1[1]).max(v2[1]) + STITCH_TOL,
                v0[2].max(v1[2]).max(v2[2]) + STITCH_TOL,
            ];
            tris.push(TriWithAabb { verts: [v0, v1, v2], min, max });
        }
    }
    if tris.is_empty() {
        return Err(format!("{label} produced no triangles."));
    }
    Ok(tris)
}

#[inline]
fn aabb_overlap(min_a: [f64; 3], max_a: [f64; 3], min_b: [f64; 3], max_b: [f64; 3]) -> bool {
    min_a[0] <= max_b[0]
        && max_a[0] >= min_b[0]
        && min_a[1] <= max_b[1]
        && max_a[1] >= min_b[1]
        && min_a[2] <= max_b[2]
        && max_a[2] >= min_b[2]
}

/// Exact Möller triangle-triangle intersection segment for non-coplanar
/// triangles. Returns `Some((p0, p1))` when the two triangles intersect along
/// a non-degenerate segment.
fn tri_tri_intersect(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> Option<([f64; 3], [f64; 3])> {
    let n_a = cross3(sub3(a[1], a[0]), sub3(a[2], a[0]));
    let n_a_len = len3(n_a);
    if n_a_len <= 1.0e-12 {
        return None;
    }
    let n_a = scale3(n_a, 1.0 / n_a_len);
    let d_a = -dot3(n_a, a[0]);

    let db = [dot3(n_a, b[0]) + d_a, dot3(n_a, b[1]) + d_a, dot3(n_a, b[2]) + d_a];
    if (db[0] > PLANE_EPS && db[1] > PLANE_EPS && db[2] > PLANE_EPS)
        || (db[0] < -PLANE_EPS && db[1] < -PLANE_EPS && db[2] < -PLANE_EPS)
    {
        return None;
    }

    let n_b = cross3(sub3(b[1], b[0]), sub3(b[2], b[0]));
    let n_b_len = len3(n_b);
    if n_b_len <= 1.0e-12 {
        return None;
    }
    let n_b = scale3(n_b, 1.0 / n_b_len);
    let d_b = -dot3(n_b, b[0]);

    let da = [dot3(n_b, a[0]) + d_b, dot3(n_b, a[1]) + d_b, dot3(n_b, a[2]) + d_b];
    if (da[0] > PLANE_EPS && da[1] > PLANE_EPS && da[2] > PLANE_EPS)
        || (da[0] < -PLANE_EPS && da[1] < -PLANE_EPS && da[2] < -PLANE_EPS)
    {
        return None;
    }

    let dir = cross3(n_a, n_b);
    let dir_len = len3(dir);
    if dir_len <= 1.0e-10 {
        // Coplanar or parallel triangles do not define a unique intersection curve.
        return None;
    }
    let dir = scale3(dir, 1.0 / dir_len);

    let seg_a = triangle_plane_segment(a, da)?;
    let seg_b = triangle_plane_segment(b, db)?;

    // Project both segments onto the intersection line `L(t) = origin + t * dir`.
    let origin = seg_a.0;
    let ta0 = dot3(sub3(seg_a.0, origin), dir);
    let ta1 = dot3(sub3(seg_a.1, origin), dir);
    let (a_lo, a_hi) = if ta0 <= ta1 { (ta0, ta1) } else { (ta1, ta0) };

    let tb0 = dot3(sub3(seg_b.0, origin), dir);
    let tb1 = dot3(sub3(seg_b.1, origin), dir);
    let (b_lo, b_hi) = if tb0 <= tb1 { (tb0, tb1) } else { (tb1, tb0) };

    let lo = a_lo.max(b_lo);
    let hi = a_hi.min(b_hi);
    if hi <= lo + DEDUP_EPS {
        return None;
    }

    let p0 = add3(origin, scale3(dir, lo));
    let p1 = add3(origin, scale3(dir, hi));
    Some((p0, p1))
}

/// Compute the intersection segment of triangle `tri` with a plane given the
/// signed distances `d` of its three vertices to that plane.
fn triangle_plane_segment(tri: [[f64; 3]; 3], d: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
    let mut hits: Vec<[f64; 3]> = Vec::with_capacity(4);
    for i in 0..3 {
        if d[i].abs() <= PLANE_EPS {
            hits.push(tri[i]);
        }
    }
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        let di = d[i];
        let dj = d[j];
        if (di > PLANE_EPS && dj < -PLANE_EPS) || (di < -PLANE_EPS && dj > PLANE_EPS) {
            let t = di / (di - dj);
            hits.push(lerp3(tri[i], tri[j], t));
        }
    }
    if hits.len() < 2 {
        return None;
    }
    // Pick the pair of hit points farthest apart to handle vertex-on-plane duplicates.
    let mut best = (hits[0], hits[1]);
    let mut best_d = dist3(best.0, best.1);
    for i in 0..hits.len() {
        for j in (i + 1)..hits.len() {
            let d_ij = dist3(hits[i], hits[j]);
            if d_ij > best_d {
                best_d = d_ij;
                best = (hits[i], hits[j]);
            }
        }
    }
    (best_d > DEDUP_EPS).then_some(best)
}

/// Stitch unordered 3D line segments into ordered continuous polylines
/// (open chains or closed loops).
fn stitch_segments(mut segments: Vec<([f64; 3], [f64; 3])>, tol: f64) -> Vec<Vec<[f64; 3]>> {
    // Deduplicate identical/reversed segments first.
    let mut unique: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(segments.len());
    for (a, b) in segments.drain(..) {
        let is_dup = unique.iter().any(|&(u, v)| {
            (dist3(a, u) <= tol * 0.25 && dist3(b, v) <= tol * 0.25)
                || (dist3(a, v) <= tol * 0.25 && dist3(b, u) <= tol * 0.25)
        });
        if !is_dup {
            unique.push((a, b));
        }
    }

    let mut polylines: Vec<Vec<[f64; 3]>> = Vec::new();
    while let Some((s0, s1)) = unique.pop() {
        let mut chain = vec![s0, s1];
        loop {
            let tail = *chain.last().expect("non-empty");
            let head = chain[0];
            let mut best_idx: Option<(usize, bool, bool, f64)> = None;
            // (segment_index, append_to_tail, flip_segment, distance)
            for (idx, &(a, b)) in unique.iter().enumerate() {
                let candidates = [
                    (true, false, dist3(tail, a)),
                    (true, true, dist3(tail, b)),
                    (false, true, dist3(head, a)),
                    (false, false, dist3(head, b)),
                ];
                for (to_tail, flip, d) in candidates {
                    if d <= tol && best_idx.map_or(true, |cur| d < cur.3) {
                        best_idx = Some((idx, to_tail, flip, d));
                    }
                }
            }

            let Some((idx, to_tail, flip, _)) = best_idx else {
                break;
            };
            let (a, b) = unique.swap_remove(idx);
            let next_pt = if flip { a } else { b };
            if to_tail {
                if dist3(*chain.last().expect("non-empty"), next_pt) > DEDUP_EPS {
                    chain.push(next_pt);
                }
            } else if dist3(chain[0], next_pt) > DEDUP_EPS {
                chain.insert(0, next_pt);
            }

            // Close loop cleanly if head and tail meet.
            if chain.len() >= 4 && dist3(chain[0], *chain.last().expect("non-empty")) <= tol {
                let first = chain[0];
                if dist3(*chain.last().expect("non-empty"), first) > DEDUP_EPS {
                    chain.push(first);
                } else if let Some(last) = chain.last_mut() {
                    *last = first;
                }
                break;
            }
        }
        if chain.len() >= 2 {
            polylines.push(chain);
        }
    }

    // Sort longest polylines first so the primary intersection curve is index 0.
    polylines.sort_by(|a, b| {
        polyline_length(b).partial_cmp(&polyline_length(a)).unwrap_or(std::cmp::Ordering::Equal)
    });
    polylines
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

        let curves = match mode.as_str() {
            "edges" => extract_brep_edges(&bodies, ctx)?,
            "iso_u" => vec![extract_face_isocurve(&bodies, face_index, true, param)?],
            "iso_v" => vec![extract_face_isocurve(&bodies, face_index, false, param)?],
            other => {
                return Err(format!(
                    "Extract Curve: unsupported mode `{other}` (expected `edges`, `iso_u`, or `iso_v`)."
                ));
            }
        };

        if curves.is_empty() {
            return Err("Extract Curve: no curves could be extracted from the input shape.".into());
        }

        Ok(part_from_curves(node, ctx, curves))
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

fn extract_brep_edges(
    bodies: &[SolidBody],
    ctx: &dyn PartEval,
) -> Result<Vec<Vec<[f64; 3]>>, String> {
    let mut curves = Vec::new();
    for body in bodies {
        let brep = body.brep();
        let selected = ctx.upstream_selected_edges(brep);
        for (idx, edge) in brep.edges().enumerate() {
            if let Some(ref keep) = selected {
                if !keep.contains(&idx) {
                    continue;
                }
            }
            let EdgeShape::Curve { curve, interval } = edge.shape() else {
                continue;
            };
            let t0 = interval.min();
            let t1 = interval.max();
            if !t0.is_finite() || !t1.is_finite() || (t1 - t0).abs() <= 1.0e-12 {
                continue;
            }
            let steps = match curve {
                Curve::Line(_) => 1usize,
                _ => CURVE_EDGE_SAMPLES,
            };
            let mut pts = Vec::with_capacity(steps + 1);
            for i in 0..=steps {
                let t = t0 + (t1 - t0) * (i as f64 / steps as f64);
                let p = curve.point(t);
                pts.push([p.x, p.y, p.z]);
            }
            if polyline_length(&pts) > DEDUP_EPS {
                curves.push(pts);
            }
        }
    }
    Ok(curves)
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
    for sketch_inst in &part.sketches {
        let realized = sketch_inst.realized();
        if let Some(pts) = realized.path_3d_world() {
            if pts.len() >= 2 {
                return Some(pts);
            }
        }
        for (idx, curve) in realized.sketch.curves.iter().enumerate() {
            if curve.construction || curve.centerline {
                continue;
            }
            let pts2 = realized.sketch.polyline(idx);
            if pts2.len() >= 2 {
                return Some(pts2.into_iter().map(|p| realized.point(p.x, p.y)).collect());
            }
        }
    }
    None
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
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    len3(sub3(a, b))
}

#[inline]
fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn polyline_length(pts: &[[f64; 3]]) -> f64 {
    pts.windows(2).map(|w| dist3(w[0], w[1])).sum()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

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
}
