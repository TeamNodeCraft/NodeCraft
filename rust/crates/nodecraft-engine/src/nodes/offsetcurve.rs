//! Offset Curve: 2D sketch loop offsetter with optional tangent corner rounding.
//!
//! Offsets every closed polygon or circle loop in an input [`SketchOutput`] by
//! `distance` (negative = inward, positive = outward) and optionally rounds
//! polygon corners with tangent circular arcs, dropping any collapsed loops
//! cleanly instead of emitting degenerate geometry.

use std::f64::consts::TAU;

use super::voronoi::{
    add_rounded_polygon_to_sketch, clean_polygon, inset_convex_polygon, polygon_signed_area,
};
use super::{BuiltinNode, NodeView, OutputKind, PartEval};
use crate::sketch::{Loop2, Seg2, Sketch, Vec2, loop_polyline};
use crate::{Part, RequestIndex, SketchOutput};

/// Minimum surviving loop area (mm^2) after offsetting; smaller loops are dropped.
const MIN_LOOP_AREA: f64 = 1.0e-2;

/// Minimum surviving circle radius (mm) after offsetting.
const MIN_CIRCLE_RADIUS: f64 = 1.0e-3;

/// Registered for the `offsetcurve` contract id.
pub(crate) struct OffsetCurve;

impl BuiltinNode for OffsetCurve {
    fn node_types(&self) -> &'static [&'static str] {
        &["offsetcurve"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(input_part) = ctx.input_part(&["sketch", "profile", "shape"])? else {
            return Err("Offset Curve requires an input sketch".to_owned());
        };
        let Some(sketch_inst) = input_part.sketches.first() else {
            return Err("Offset Curve input has no sketch geometry".to_owned());
        };
        let realized = sketch_inst.realized();
        let output = std::sync::Arc::new(evaluate_offset_sketch(&realized, node.values)?);
        ctx.publish_sketch(node, output.clone());
        Ok(Part::from_sketch(output))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn output_kind(&self) -> OutputKind {
        OutputKind::Sketch
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index
            .first_incoming_any(node.id, &["sketch", "profile", "shape"])
            .map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(Vec::new())
    }
}

/// Offset every closed polygon/circle loop in `input` by `distance`
/// (negative = inward, positive = outward) and optionally round polygon
/// corners with `cornerRadius` tangent circular arcs.
pub(crate) fn evaluate_offset_sketch(
    input: &SketchOutput,
    values: &serde_json::Value,
) -> Result<SketchOutput, String> {
    let distance = read_num(values, "distance", 0.0);
    let corner_radius = read_num(values, "cornerRadius", 0.0).max(0.0);

    let mut sketch = Sketch::new();

    for profile in &input.profiles {
        // Outer loop is canonical CCW: positive distance expands outward.
        offset_loop_into_sketch(&mut sketch, &profile.region.outer, distance, corner_radius)?;
        // Hole loops are canonical CW: positive distance expands solid (shrinks hole).
        for hole in &profile.region.holes {
            offset_loop_into_sketch(&mut sketch, hole, -distance, corner_radius)?;
        }
    }

    Ok(SketchOutput::new(sketch).with_affine(input.matrix()))
}

fn read_num(values: &serde_json::Value, key: &str, default: f64) -> f64 {
    values
        .get(key)
        .and_then(serde_json::Value::as_f64)
        .or_else(|| nodecraft_node_contract::resolve_number("offsetcurve", values, key))
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

/// Detect whether `loop2` represents a full circle (one full-sweep arc or
/// multiple concentric arcs covering `2π`).
fn as_circle(loop2: &Loop2) -> Option<(Vec2, f64)> {
    if loop2.segs.is_empty() {
        return None;
    }
    let mut centre_opt: Option<Vec2> = None;
    let mut radius_opt: Option<f64> = None;
    let mut total_sweep = 0.0;

    for &seg in &loop2.segs {
        let Seg2::Arc { centre, radius, sweep, .. } = seg else {
            return None;
        };
        let c = Vec2::from(centre);
        if let Some(prev_c) = centre_opt {
            if prev_c.dist(c) > 1.0e-4 {
                return None;
            }
        } else {
            centre_opt = Some(c);
        }
        if let Some(prev_r) = radius_opt {
            if (prev_r - radius).abs() > 1.0e-4 {
                return None;
            }
        } else {
            radius_opt = Some(radius);
        }
        total_sweep += sweep.abs();
    }

    if total_sweep >= TAU - 1.0e-3 { Some((centre_opt?, radius_opt?)) } else { None }
}

/// Offset one closed loop (`signed_distance > 0` expands the loop outward,
/// `signed_distance < 0` shrinks it inward) and append to `sketch` if it does
/// not collapse.
fn offset_loop_into_sketch(
    sketch: &mut Sketch,
    loop2: &Loop2,
    signed_distance: f64,
    corner_radius: f64,
) -> Result<(), String> {
    if let Some((center, radius)) = as_circle(loop2) {
        let new_radius = radius + signed_distance;
        if new_radius > MIN_CIRCLE_RADIUS {
            sketch
                .add_circle(center, new_radius, None, None)
                .map_err(|e| format!("offset circle: {e}"))?;
        }
        return Ok(());
    }

    let raw_poly = extract_loop_polygon(loop2);
    let mut poly = clean_polygon(&raw_poly, 1.0e-4);
    if poly.len() < 3 {
        return Ok(());
    }
    if polygon_signed_area(&poly) < 0.0 {
        poly.reverse();
    }

    let offset_poly = if signed_distance.abs() <= 1.0e-7 {
        poly
    } else if signed_distance < 0.0 && is_convex_ccw(&poly) {
        clean_polygon(&inset_convex_polygon(&poly, -signed_distance), 1.0e-4)
    } else {
        clean_polygon(&offset_general_polygon_ccw(&poly, signed_distance), 1.0e-4)
    };

    if offset_poly.len() < 3 || polygon_signed_area(&offset_poly) < MIN_LOOP_AREA {
        return Ok(());
    }

    add_rounded_polygon_to_sketch(sketch, &offset_poly, corner_radius)
}

fn extract_loop_polygon(loop2: &Loop2) -> Vec<[f64; 2]> {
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
    let sampled = loop_polyline(loop2, 0.05);
    sampled.into_iter().map(|v| [v.x, v.y]).collect()
}

fn is_convex_ccw(poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let c = poly[(i + 2) % n];
        let cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
        if cross < -1.0e-6 {
            return false;
        }
    }
    true
}

/// Offset a CCW polygon by `distance` (`> 0` outward, `< 0` inward) using
/// shifted-edge line intersections with a miter limit to prevent acute spikes.
fn offset_general_polygon_ccw(poly: &[[f64; 2]], distance: f64) -> Vec<[f64; 2]> {
    let n = poly.len();
    if n < 3 {
        return Vec::new();
    }

    // Build shifted edge lines (orig_a, p_start, p_end, unit_dir).
    struct ShiftedEdge {
        orig_a: [f64; 2],
        a: [f64; 2],
        b: [f64; 2],
        dir: [f64; 2],
    }

    let mut edges: Vec<ShiftedEdge> = Vec::with_capacity(n);
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        if len <= 1.0e-9 {
            continue;
        }
        let ux = dx / len;
        let uy = dy / len;
        // Outward normal for CCW edge is (uy, -ux).
        let nx = uy;
        let ny = -ux;
        edges.push(ShiftedEdge {
            orig_a: a,
            a: [a[0] + nx * distance, a[1] + ny * distance],
            b: [b[0] + nx * distance, b[1] + ny * distance],
            dir: [ux, uy],
        });
    }

    let m = edges.len();
    if m < 3 {
        return Vec::new();
    }

    let miter_limit = (distance.abs() * 4.0).max(1.0);
    let mut out = Vec::with_capacity(m);

    for i in 0..m {
        let prev = &edges[(i + m - 1) % m];
        let curr = &edges[i];
        let orig_v = curr.orig_a;

        let denom = prev.dir[0] * curr.dir[1] - prev.dir[1] * curr.dir[0];
        if denom.abs() > 1.0e-7 {
            let rx = curr.a[0] - prev.a[0];
            let ry = curr.a[1] - prev.a[1];
            let t = (rx * curr.dir[1] - ry * curr.dir[0]) / denom;
            let hit = [prev.a[0] + prev.dir[0] * t, prev.a[1] + prev.dir[1] * t];
            let dist_from_v = (hit[0] - orig_v[0]).hypot(hit[1] - orig_v[1]);
            if dist_from_v <= miter_limit {
                out.push(hit);
            } else {
                // Bevel very sharp corners instead of creating a huge spike.
                out.push(prev.b);
                out.push(curr.a);
            }
        } else {
            out.push(curr.a);
        }
    }

    // If an inward offset inverted the polygon, reject it cleanly.
    if distance < 0.0 {
        let orig_area = polygon_signed_area(poly);
        let new_area = polygon_signed_area(&out);
        if new_area <= MIN_LOOP_AREA || new_area >= orig_area {
            return Vec::new();
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn square_sketch(half: f64) -> SketchOutput {
        let mut s = Sketch::new();
        let a = s.add_point(Vec2::new(-half, -half), None).unwrap();
        let b = s.add_point(Vec2::new(half, -half), None).unwrap();
        let c = s.add_point(Vec2::new(half, half), None).unwrap();
        let d = s.add_point(Vec2::new(-half, half), None).unwrap();
        s.add_line_pts(a, b, None).unwrap();
        s.add_line_pts(b, c, None).unwrap();
        s.add_line_pts(c, d, None).unwrap();
        s.add_line_pts(d, a, None).unwrap();
        SketchOutput::new(s)
    }

    fn circle_sketch(radius: f64) -> SketchOutput {
        let mut s = Sketch::new();
        s.add_circle(Vec2::ZERO, radius, None, None).unwrap();
        SketchOutput::new(s)
    }

    #[test]
    fn polygon_offset_inward_outward_and_collapse() {
        let input = square_sketch(10.0); // 20 x 20 -> area = 400

        let inward =
            evaluate_offset_sketch(&input, &json!({ "distance": -2.0 })).expect("inward offset");
        assert_eq!(inward.profiles.len(), 1);
        // 16 x 16 = 256
        assert!(
            (inward.profiles[0].area - 256.0).abs() < 0.5,
            "inward area = {}",
            inward.profiles[0].area
        );

        let outward =
            evaluate_offset_sketch(&input, &json!({ "distance": 3.0 })).expect("outward offset");
        assert_eq!(outward.profiles.len(), 1);
        // 26 x 26 = 676
        assert!(
            (outward.profiles[0].area - 676.0).abs() < 0.5,
            "outward area = {}",
            outward.profiles[0].area
        );

        let collapsed = evaluate_offset_sketch(&input, &json!({ "distance": -15.0 }))
            .expect("collapsed offset drops cleanly");
        assert!(collapsed.profiles.is_empty(), "collapsed loop should be dropped");
    }

    #[test]
    fn circle_offset_inward_outward_and_collapse() {
        let input = circle_sketch(10.0);

        let inward =
            evaluate_offset_sketch(&input, &json!({ "distance": -3.0 })).expect("inward circle");
        assert_eq!(inward.profiles.len(), 1);
        let expected_in = std::f64::consts::PI * 7.0 * 7.0;
        assert!(
            (inward.profiles[0].area - expected_in).abs() < 1.0,
            "inward circle area = {}",
            inward.profiles[0].area
        );

        let outward =
            evaluate_offset_sketch(&input, &json!({ "distance": 5.0 })).expect("outward circle");
        assert_eq!(outward.profiles.len(), 1);
        let expected_out = std::f64::consts::PI * 15.0 * 15.0;
        assert!(
            (outward.profiles[0].area - expected_out).abs() < expected_out * 0.01,
            "outward circle area = {} (expected ~{expected_out})",
            outward.profiles[0].area
        );

        let collapsed = evaluate_offset_sketch(&input, &json!({ "distance": -12.0 }))
            .expect("collapsed circle");
        assert!(collapsed.profiles.is_empty(), "collapsed circle should be dropped");
    }

    #[test]
    fn polygon_offset_with_corner_rounding_emits_tangent_arcs() {
        let input = square_sketch(10.0);
        let rounded =
            evaluate_offset_sketch(&input, &json!({ "distance": -1.0, "cornerRadius": 2.0 }))
                .expect("rounded offset");
        assert_eq!(rounded.profiles.len(), 1);
        let arcs = rounded.profiles[0]
            .region
            .outer
            .segs
            .iter()
            .filter(|s| matches!(s, Seg2::Arc { .. }))
            .count();
        assert_eq!(arcs, 4, "expected 4 corner fillet arcs on rounded square");
        // Area of 18x18 square minus 4 corners of (4 - pi) * r^2
        let expected = 18.0 * 18.0 - (4.0 - std::f64::consts::PI) * 4.0;
        assert!(
            (rounded.profiles[0].area - expected).abs() < 1.0,
            "rounded area = {}, expected = {expected}",
            rounded.profiles[0].area
        );
    }
}
