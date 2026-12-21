//! Profile 2D: parametric 2D sketch primitive generator.
//!
//! Emits exact analytical `Sketch` curves (lines and circular arcs — zero
//! polygonization) for common engineering profiles: `rectangle`, `circle`
//! (optional ring via `innerRadius`), `slot` (stadium with optional end holes),
//! `tapered_slot` (exact external-tangent link between two circles), and
//! regular `polygon`, optionally positioned on a wired `plane` datum.

use std::f64::consts::TAU;

use super::voronoi::add_rounded_polygon_to_sketch;
use super::{BuiltinNode, NodeView, OutputKind, PartEval};
use crate::sketch::{Sketch, Vec2};
use crate::{Part, RequestIndex, SketchOutput, contract_number, contract_text, contract_vec2};

/// Registered for the `profile2d` contract id.
pub(crate) struct Profile2D;

impl BuiltinNode for Profile2D {
    fn node_types(&self) -> &'static [&'static str] {
        &["profile2d"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let shape = contract_text("profile2d", node.values, "shape").to_ascii_lowercase();
        let width = contract_number("profile2d", node.values, "width").max(0.1);
        let height = contract_number("profile2d", node.values, "height").max(0.1);
        let radius = contract_number("profile2d", node.values, "radius").max(0.1);
        let radius_b = contract_number("profile2d", node.values, "radiusB").max(0.1);
        let inner_radius = contract_number("profile2d", node.values, "innerRadius").max(0.0);
        let corner_radius = contract_number("profile2d", node.values, "cornerRadius").max(0.0);
        let sides =
            contract_number("profile2d", node.values, "sides").round().clamp(3.0, 64.0) as usize;
        let [cx, cy] = contract_vec2("profile2d", node.values, "offset");

        let mut sketch = Sketch::new();
        match shape.as_str() {
            "circle" => {
                sketch
                    .add_circle(Vec2::new(cx, cy), radius, None, None)
                    .map_err(|e| format!("Profile 2D circle: {e}"))?;
                if inner_radius > 1.0e-4 && inner_radius < radius - 1.0e-4 {
                    sketch
                        .add_circle(Vec2::new(cx, cy), inner_radius, None, None)
                        .map_err(|e| format!("Profile 2D inner circle: {e}"))?;
                }
            }
            "slot" => {
                add_tapered_slot(&mut sketch, cx, cy, width, radius, radius, inner_radius)?;
            }
            "tapered_slot" => {
                add_tapered_slot(&mut sketch, cx, cy, width, radius, radius_b, inner_radius)?;
            }
            "polygon" => {
                let mut poly = Vec::with_capacity(sides);
                for i in 0..sides {
                    let ang = TAU * (i as f64) / (sides as f64);
                    poly.push([cx + radius * ang.cos(), cy + radius * ang.sin()]);
                }
                add_rounded_polygon_to_sketch(&mut sketch, &poly, corner_radius)?;
                if inner_radius > 1.0e-4 && inner_radius < radius - 1.0e-4 {
                    sketch
                        .add_circle(Vec2::new(cx, cy), inner_radius, None, None)
                        .map_err(|e| format!("Profile 2D polygon hole: {e}"))?;
                }
            }
            _ => {
                let hx = width * 0.5;
                let hy = height * 0.5;
                let poly = [
                    [cx - hx, cy - hy],
                    [cx + hx, cy - hy],
                    [cx + hx, cy + hy],
                    [cx - hx, cy + hy],
                ];
                add_rounded_polygon_to_sketch(&mut sketch, &poly, corner_radius)?;
                if inner_radius > 1.0e-4 && inner_radius < hx.min(hy) - 1.0e-4 {
                    sketch
                        .add_circle(Vec2::new(cx, cy), inner_radius, None, None)
                        .map_err(|e| format!("Profile 2D rect hole: {e}"))?;
                }
            }
        }

        let mut output = SketchOutput::new(sketch);
        if let Some(plane_part) = ctx.input_part(&["plane"])?
            && let Some(plane) = plane_part.datum_plane()
        {
            output = output.with_affine(super::frame::align_frames_affine(
                super::frame::world_xy_plane(),
                plane,
                [0.0; 3],
                false,
            ));
        }
        let arc = std::sync::Arc::new(output);
        ctx.publish_sketch(node, arc.clone());
        Ok(Part::from_sketch(arc))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn output_kind(&self) -> OutputKind {
        OutputKind::Sketch
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
        None
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(Vec::new())
    }
}

/// Build an exact analytical stadium or tapered link along X centered at `(cx, cy)`
/// with center-to-center distance `length_cc`, left radius `r_left`, right radius
/// `r_right`, and optional end holes of radius `hole_r`.
fn add_tapered_slot(
    sketch: &mut Sketch,
    cx: f64,
    cy: f64,
    length_cc: f64,
    r_left: f64,
    r_right: f64,
    hole_r: f64,
) -> Result<(), String> {
    if length_cc <= (r_left - r_right).abs() + 1.0e-3 {
        let r = r_left.max(r_right);
        sketch
            .add_circle(Vec2::new(cx, cy), r, None, None)
            .map_err(|e| format!("Profile 2D degenerate slot: {e}"))?;
        if hole_r > 1.0e-4 && hole_r < r - 1.0e-4 {
            sketch
                .add_circle(Vec2::new(cx, cy), hole_r, None, None)
                .map_err(|e| format!("Profile 2D slot hole: {e}"))?;
        }
        return Ok(());
    }

    let h = length_cc * 0.5;
    let sin_a = ((r_left - r_right) / length_cc).clamp(-0.98, 0.98);
    let cos_a = (1.0 - sin_a * sin_a).sqrt();

    let cl = Vec2::new(cx - h, cy);
    let cr = Vec2::new(cx + h, cy);
    let lt = Vec2::new(cl.x + r_left * sin_a, cy + r_left * cos_a);
    let lb = Vec2::new(cl.x + r_left * sin_a, cy - r_left * cos_a);
    let rb = Vec2::new(cr.x + r_right * sin_a, cy - r_right * cos_a);
    let rt = Vec2::new(cr.x + r_right * sin_a, cy + r_right * cos_a);

    let i_lt = sketch.add_point(lt, None).map_err(|e| format!("slot lt: {e}"))?;
    let i_lb = sketch.add_point(lb, None).map_err(|e| format!("slot lb: {e}"))?;
    let i_rb = sketch.add_point(rb, None).map_err(|e| format!("slot rb: {e}"))?;
    let i_rt = sketch.add_point(rt, None).map_err(|e| format!("slot rt: {e}"))?;

    sketch
        .add_arc(cl, lt, lb, [None, Some(i_lt), Some(i_lb)], None)
        .map_err(|e| format!("slot left arc: {e}"))?;
    sketch.add_line_pts(i_lb, i_rb, None).map_err(|e| format!("slot bottom: {e}"))?;
    sketch
        .add_arc(cr, rb, rt, [None, Some(i_rb), Some(i_rt)], None)
        .map_err(|e| format!("slot right arc: {e}"))?;
    sketch.add_line_pts(i_rt, i_lt, None).map_err(|e| format!("slot top: {e}"))?;

    if hole_r > 1.0e-4 {
        if hole_r < r_left - 1.0e-4 {
            sketch
                .add_circle(cl, hole_r, None, None)
                .map_err(|e| format!("slot left hole: {e}"))?;
        }
        if hole_r < r_right - 1.0e-4 {
            sketch
                .add_circle(cr, hole_r, None, None)
                .map_err(|e| format!("slot right hole: {e}"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;

    #[test]
    fn profile2d_slot_extrudes_cleanly_with_holes() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["ext"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "p",
                    "type": "profile2d",
                    "cache": {"key": "p"},
                    "values": {
                        "shape": "slot",
                        "width": 40.0,
                        "radius": 12.0,
                        "innerRadius": 4.0
                    }
                },
                {
                    "id": "ext",
                    "type": "extrude",
                    "cache": {"key": "ext"},
                    "values": {"amount": 8.0}
                }
            ],
            "connections": [
                {"from": "p", "out": "sketch", "to": "ext", "in": "profile"}
            ]
        }))
        .expect("request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(
            output.response.node_errors.is_empty(),
            "errors: {:?}",
            output.response.node_errors
        );
    }
}
