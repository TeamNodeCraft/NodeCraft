//! Edge selection and tangent chaining on an `scx` B-rep.

use std::collections::BTreeSet;

use nodecraft_solidcore::Brep;
use scx_brep::{EdgeId, EdgeShape};
use serde_json::Value;

use super::error::BlendError;

const SELECTION_RADIUS_FRACTION: f64 = 0.25;

/// One selected B-rep edge with exact geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeSelection {
    pub ordinal: usize,
    pub edge: EdgeId,
    pub start: [f64; 3],
    pub end: [f64; 3],
    pub midpoint: [f64; 3],
    pub length: f64,
}

impl EdgeSelection {
    pub fn direction(&self) -> Result<[f64; 3], BlendError> {
        let delta = sub(self.end, self.start);
        let norm = length3(delta);
        if !(norm > 0.0) || !norm.is_finite() {
            return Err(BlendError::InvalidInput(format!(
                "edge {} is degenerate (zero length)",
                self.ordinal
            )));
        }
        Ok([delta[0] / norm, delta[1] / norm, delta[2] / norm])
    }
}

/// The B-rep's bounding-box centre.
pub fn brep_center(brep: &Brep) -> Result<[f64; 3], BlendError> {
    let (lo, hi) =
        brep.bounds().ok_or_else(|| BlendError::Kernel("bounding box unavailable".to_owned()))?;
    Ok([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5])
}

/// All edges of the B-rep in live edge order, with sampled geometry.
pub fn edge_selections(brep: &Brep) -> Result<Vec<EdgeSelection>, BlendError> {
    let mut out = Vec::with_capacity(brep.edges().len());
    for (ordinal, edge) in brep.edges().enumerate() {
        out.push(edge_selection(brep, edge.id(), ordinal)?);
    }
    Ok(out)
}

/// Select the edge nearest to `point` (B-rep coordinates).
pub fn select_edge_by_midpoint(brep: &Brep, point: [f64; 3]) -> Result<EdgeSelection, BlendError> {
    if !point.iter().all(|c| c.is_finite()) {
        return Err(BlendError::InvalidInput("edge selection point must be finite".into()));
    }
    let selections = edge_selections(brep)?;
    if selections.is_empty() {
        return Err(BlendError::InvalidInput("the B-rep has no edges to select".into()));
    }
    let (lo, hi) =
        brep.bounds().ok_or_else(|| BlendError::Kernel("bounding box unavailable".to_owned()))?;
    let diagonal = length3([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]);
    let limit = diagonal * SELECTION_RADIUS_FRACTION;

    let mut best: Option<(f64, f64, &EdgeSelection)> = None;
    for selection in &selections {
        let distance = point_to_edge_distance(brep, selection.edge, point);
        let midpoint_distance = length3(sub(selection.midpoint, point));
        if best.is_none_or(|(best_distance, best_mid, _)| {
            distance.total_cmp(&best_distance) == std::cmp::Ordering::Less
                || (distance == best_distance && midpoint_distance < best_mid)
        }) {
            best = Some((distance, midpoint_distance, selection));
        }
    }
    let (distance, _, selection) = best
        .ok_or_else(|| BlendError::InvalidInput("no edge could be sampled for selection".into()))?;
    if distance > limit {
        return Err(BlendError::InvalidInput(format!(
            "point ({:.3}, {:.3}, {:.3}) is not within {limit:.6} of any edge (nearest is edge {} at distance {distance:.6})",
            point[0], point[1], point[2], selection.ordinal
        )));
    }
    Ok(selection.clone())
}

/// Select one edge per approximate midpoint, in input order.
pub fn select_edges_by_midpoints(
    brep: &Brep,
    points: &[[f64; 3]],
) -> Result<Vec<EdgeSelection>, BlendError> {
    let mut out = Vec::with_capacity(points.len());
    for point in points {
        let selection = select_edge_by_midpoint(brep, *point)?;
        if !out.contains(&selection) {
            out.push(selection);
        }
    }
    if out.is_empty() {
        return Err(BlendError::InvalidInput("no edge midpoints were given".into()));
    }
    Ok(out)
}

/// Select one edge per ordinal.
pub fn select_edges_by_ordinals(
    brep: &Brep,
    ordinals: &[usize],
) -> Result<Vec<EdgeSelection>, BlendError> {
    let selections = edge_selections(brep)?;
    let mut out = Vec::with_capacity(ordinals.len());
    for ordinal in ordinals {
        let selection = selections.get(*ordinal).ok_or_else(|| {
            BlendError::InvalidInput(format!(
                "edge ordinal {ordinal} is out of range; the B-rep has {} edges",
                selections.len()
            ))
        })?;
        if !out.contains(selection) {
            out.push(selection.clone());
        }
    }
    if out.is_empty() {
        return Err(BlendError::InvalidInput("no edge ordinals were given".into()));
    }
    Ok(out)
}

/// Expand a selection along tangent-continuous edges meeting at shared vertices.
pub fn tangent_chain(
    brep: &Brep,
    selections: &[EdgeSelection],
    tangency_radians: f64,
) -> Result<Vec<EdgeSelection>, BlendError> {
    let all = edge_selections(brep)?;
    let cos_limit = tangency_radians.cos();
    let mut visited: BTreeSet<EdgeId> = selections.iter().map(|s| s.edge).collect();
    let mut queue: Vec<EdgeId> = selections.iter().map(|s| s.edge).collect();
    let mut order: Vec<EdgeId> = queue.clone();

    while let Some(edge_id) = queue.pop() {
        let Some(edge) = brep.edge(edge_id) else { continue };
        let ends = edge.ends();
        let Some((t_start, t_end)) = edge_end_tangents(brep, edge_id) else { continue };
        for (end_idx, vertex_id) in ends.into_iter().enumerate() {
            // Outward tangent leaving `edge_id` at `vertex_id`.
            let leave_dir = if end_idx == 0 { neg(t_start) } else { t_end };
            for candidate in brep.edges() {
                let cand_id = candidate.id();
                if visited.contains(&cand_id) {
                    continue;
                }
                let c_ends = candidate.ends();
                let Some((ct_start, ct_end)) = edge_end_tangents(brep, cand_id) else {
                    continue;
                };
                let enter_dir = if c_ends[0] == vertex_id {
                    ct_start
                } else if c_ends[1] == vertex_id {
                    neg(ct_end)
                } else {
                    continue;
                };
                if dot(leave_dir, enter_dir) >= cos_limit {
                    visited.insert(cand_id);
                    queue.push(cand_id);
                    order.push(cand_id);
                }
            }
        }
    }

    let mut out = Vec::with_capacity(order.len());
    for edge_id in order {
        if let Some(sel) = all.iter().find(|s| s.edge == edge_id) {
            out.push(sel.clone());
        }
    }
    Ok(out)
}

/// Select the edges referenced by a NodeCraft Edge-node `values` object.
pub fn select_edges_from_values(
    brep: &Brep,
    values: &Value,
) -> Result<Vec<EdgeSelection>, BlendError> {
    let refs = values
        .get("edges")
        .and_then(Value::as_array)
        .ok_or_else(|| BlendError::InvalidInput("edge node has no \"edges\" array".into()))?;
    if refs.is_empty() {
        return Err(BlendError::InvalidInput(
            "edge node has no edges selected; select at least one edge in the viewer".into(),
        ));
    }
    select_edge_references(brep, refs.iter().enumerate())
}

/// Select the edge each reference names on `brep`. The index beside a reference is its place in
/// the saved list, for the error text.
pub fn select_edge_references<'a>(
    brep: &Brep,
    references: impl IntoIterator<Item = (usize, &'a Value)>,
) -> Result<Vec<EdgeSelection>, BlendError> {
    let selections = edge_selections(brep)?;
    const CENTER_TOLERANCE: f64 = 1.0e-4;
    let mut out = Vec::new();
    for (index, reference) in references {
        let selection = resolve_edge_reference(brep, &selections, reference, CENTER_TOLERANCE)
            .map_err(|error| BlendError::InvalidInput(format!("edges[{index}]: {error}")))?;
        if out.contains(&selection) {
            return Err(BlendError::InvalidInput(format!(
                "edges[{index}]: more than one reference resolves to B-rep edge {}; reselect the join",
                selection.ordinal
            )));
        }
        out.push(selection);
    }
    Ok(out)
}

/// Which of a Part's `bodies` an edge reference is on.
///
/// The viewport saves a pick as `body:B:edge:N` on a Part with several bodies and as `edge:N`
/// on a single body. Edge numbers and nearest edges repeat from body to body, so a reference
/// without a body is an error when there are several. When one body is left, a reference that
/// names a body from before they were joined is still located by its `center`.
pub fn reference_body(reference: &Value, bodies: usize) -> Result<usize, BlendError> {
    let id = reference.get("id").and_then(Value::as_str).unwrap_or_default();
    let named = match id.split_once("body:") {
        Some((_, rest)) => {
            let body = rest.split(':').next().and_then(|body| body.parse::<usize>().ok());
            Some(body.ok_or_else(|| {
                BlendError::InvalidInput(format!(
                    "{id:?} is not an edge reference; expected edge:N or body:B:edge:N"
                ))
            })?)
        }
        None => None,
    };
    let located = reference.get("center").or_else(|| reference.get("point")).is_some();
    match named {
        Some(body) if body < bodies => Ok(body),
        Some(body) if bodies != 1 || !located => Err(BlendError::InvalidInput(format!(
            "{id} names body {body}, but the shape has {bodies} {}; reselect the edge",
            if bodies == 1 { "body" } else { "bodies" }
        ))),
        None if bodies != 1 => Err(BlendError::InvalidInput(format!(
            "the pick does not say which of the {bodies} bodies it is on; reselect the edge"
        ))),
        _ => Ok(0),
    }
}

fn resolve_edge_reference(
    brep: &Brep,
    selections: &[EdgeSelection],
    reference: &Value,
    center_tolerance: f64,
) -> Result<EdgeSelection, BlendError> {
    let center =
        reference.get("center").or_else(|| reference.get("point")).map(json_point).transpose()?;
    if reference.get("id").and_then(Value::as_str).is_some_and(|id| id.starts_with("preview-edge:"))
    {
        return Err(BlendError::InvalidInput(
            "a preview-only edge cannot be used for an exact treatment; select a B-rep edge".into(),
        ));
    }
    let ordinal = reference.get("ordinal").map(json_ordinal).transpose()?.or_else(|| {
        reference
            .get("id")
            .and_then(Value::as_str)
            .and_then(|id| id.rsplit("edge:").next())
            .and_then(|tail| tail.parse::<usize>().ok())
    });
    if let Some(ordinal) = ordinal {
        let selection = selections.get(ordinal).ok_or_else(|| {
            BlendError::InvalidInput(format!(
                "edge ordinal {ordinal} is out of range; the B-rep has {} edges",
                selections.len()
            ))
        })?;
        match center {
            Some(point) => {
                let distance = point_to_edge_distance(brep, selection.edge, point);
                if distance <= center_tolerance {
                    return Ok(selection.clone());
                }
                select_edge_by_midpoint(brep, point)
            }
            None => Ok(selection.clone()),
        }
    } else if let Some(point) = center {
        select_edge_by_midpoint(brep, point)
    } else {
        Err(BlendError::InvalidInput(
            "edge reference needs a \"center\"/\"point\", an \"ordinal\" or an \"id\"".into(),
        ))
    }
}

fn edge_selection(
    brep: &Brep,
    edge_id: EdgeId,
    ordinal: usize,
) -> Result<EdgeSelection, BlendError> {
    let edge = brep
        .edge(edge_id)
        .ok_or_else(|| BlendError::InvalidInput(format!("edge {edge_id:?} not found")))?;
    let EdgeShape::Curve { curve, interval } = edge.shape() else {
        let p = edge.start().point();
        let pt = [p.x, p.y, p.z];
        return Ok(EdgeSelection {
            ordinal,
            edge: edge_id,
            start: pt,
            end: pt,
            midpoint: pt,
            length: 0.0,
        });
    };
    let t0 = interval.min();
    let t1 = interval.max();
    let p0 = curve.point(t0);
    let p1 = curve.point(t1);
    let pm = curve.point(0.5 * (t0 + t1));
    let mut len = 0.0;
    let mut prev = [p0.x, p0.y, p0.z];
    for i in 1..=16 {
        let t = t0 + (t1 - t0) * (i as f64 / 16.0);
        let p = curve.point(t);
        let cur = [p.x, p.y, p.z];
        len += length3(sub(cur, prev));
        prev = cur;
    }
    Ok(EdgeSelection {
        ordinal,
        edge: edge_id,
        start: [p0.x, p0.y, p0.z],
        end: [p1.x, p1.y, p1.z],
        midpoint: [pm.x, pm.y, pm.z],
        length: len,
    })
}

fn edge_end_tangents(brep: &Brep, edge_id: EdgeId) -> Option<([f64; 3], [f64; 3])> {
    let edge = brep.edge(edge_id)?;
    let EdgeShape::Curve { curve, interval } = edge.shape() else { return None };
    let t0 = interval.min();
    let t1 = interval.max();
    let dt = (t1 - t0) * 1.0e-4;
    if dt <= 0.0 {
        return None;
    }
    let a0 = curve.point(t0);
    let a1 = curve.point(t0 + dt);
    let b0 = curve.point(t1 - dt);
    let b1 = curve.point(t1);
    let d0 = normalize([a1.x - a0.x, a1.y - a0.y, a1.z - a0.z])?;
    let d1 = normalize([b1.x - b0.x, b1.y - b0.y, b1.z - b0.z])?;
    Some((d0, d1))
}

fn point_to_edge_distance(brep: &Brep, edge_id: EdgeId, target: [f64; 3]) -> f64 {
    let Some(edge) = brep.edge(edge_id) else { return f64::INFINITY };
    let EdgeShape::Curve { curve, interval } = edge.shape() else {
        let p = edge.start().point();
        return length3(sub([p.x, p.y, p.z], target));
    };
    let t0 = interval.min();
    let t1 = interval.max();
    let samples = 32usize;
    let mut best_t = t0;
    let mut best_d = f64::INFINITY;
    let mut prev = {
        let p = curve.point(t0);
        [p.x, p.y, p.z]
    };
    for i in 1..=samples {
        let t = t0 + (t1 - t0) * (i as f64 / samples as f64);
        let p = curve.point(t);
        let cur = [p.x, p.y, p.z];
        let d = point_to_segment_distance(target, prev, cur);
        if d < best_d {
            best_d = d;
            best_t = t;
        }
        prev = cur;
    }
    let _ = best_t;
    best_d
}

fn point_to_segment_distance(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = sub(b, a);
    let ap = sub(p, a);
    let denom = dot(ab, ab);
    if denom <= 0.0 {
        return length3(ap);
    }
    let t = (dot(ap, ab) / denom).clamp(0.0, 1.0);
    let closest = [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t];
    length3(sub(p, closest))
}

fn json_point(value: &Value) -> Result<[f64; 3], BlendError> {
    if let Some(arr) = value.as_array()
        && arr.len() == 3
    {
        let x = arr[0].as_f64().ok_or_else(|| BlendError::InvalidInput("bad point x".into()))?;
        let y = arr[1].as_f64().ok_or_else(|| BlendError::InvalidInput("bad point y".into()))?;
        let z = arr[2].as_f64().ok_or_else(|| BlendError::InvalidInput("bad point z".into()))?;
        return Ok([x, y, z]);
    }
    Err(BlendError::InvalidInput("edge point must be a 3-element array".into()))
}

fn json_ordinal(value: &Value) -> Result<usize, BlendError> {
    value.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or_else(|| {
        BlendError::InvalidInput("edge ordinal must be a non-negative integer".into())
    })
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn neg(a: [f64; 3]) -> [f64; 3] {
    [-a[0], -a[1], -a[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn length3(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn normalize(a: [f64; 3]) -> Option<[f64; 3]> {
    let l = length3(a);
    if l > 1.0e-12 && l.is_finite() { Some([a[0] / l, a[1] / l, a[2] / l]) } else { None }
}
