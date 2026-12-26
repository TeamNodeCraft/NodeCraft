//! Offset Curve: 2D sketch loop offsetter with optional tangent corner rounding.
//!
//! Offsets every closed profile in an input [`SketchOutput`] by `distance`
//! (negative = inward, positive = outward) using exact analytical
//! `scx_planar::offset_loop` first (preserving exact circular arcs and free
//! curves), falling back cleanly to integer-snapped `i_overlay::OutlineOffset`
//! for multi-island splits, hole merges, non-tangent arc corners, and rounded
//! polygon corners.

use super::{BuiltinNode, NodeView, OutputKind, PartEval};
use crate::{Part, RequestIndex, SketchOutput};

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
        let Some(realized) = super::first_curve("Offset Curve", &input_part, ctx) else {
            return Err("Offset Curve input has no sketch geometry".to_owned());
        };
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

/// Offset every closed profile in `input` by `distance` (negative = inward,
/// positive = outward) and optionally round polygon corners with `cornerRadius`
/// tangent circular arcs.
pub(crate) fn evaluate_offset_sketch(
    input: &SketchOutput,
    values: &serde_json::Value,
) -> Result<SketchOutput, String> {
    let distance = read_num(values, "distance", 0.0);
    let corner_radius = read_num(values, "cornerRadius", 0.0).max(0.0);
    super::planar2d::offset_sketch(input, distance, corner_radius)
}

fn read_num(values: &serde_json::Value, key: &str, default: f64) -> f64 {
    values
        .get(key)
        .and_then(serde_json::Value::as_f64)
        .or_else(|| nodecraft_node_contract::resolve_number("offsetcurve", values, key))
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sketch::{Seg2, Sketch, Vec2};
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

    #[test]
    fn dumbbell_inward_offset_splits_into_two_islands_via_i_overlay() {
        // Two 10x10 lobes connected by a 2 mm tall neck (y in -1..1).
        let pts = [
            (-15.0, -5.0),
            (-5.0, -5.0),
            (-5.0, -1.0),
            (5.0, -1.0),
            (5.0, -5.0),
            (15.0, -5.0),
            (15.0, 5.0),
            (5.0, 5.0),
            (5.0, 1.0),
            (-5.0, 1.0),
            (-5.0, 5.0),
            (-15.0, 5.0),
        ];
        let mut s = Sketch::new();
        let ids: Vec<_> =
            pts.iter().map(|&(x, y)| s.add_point(Vec2::new(x, y), None).unwrap()).collect();
        for i in 0..ids.len() {
            s.add_line_pts(ids[i], ids[(i + 1) % ids.len()], None).unwrap();
        }
        let input = SketchOutput::new(s);
        let split = evaluate_offset_sketch(&input, &json!({ "distance": -2.0 }))
            .expect("dumbbell inward offset");
        assert_eq!(
            split.profiles.len(),
            2,
            "insetting a 2mm neck by -2mm must cleanly split into 2 islands, got {}",
            split.profiles.len()
        );
        for profile in &split.profiles {
            // Each 10x10 lobe inset by 2mm becomes a ~6x6 square (area ~36).
            assert!(
                (profile.area - 36.0).abs() < 2.0,
                "expected each island area ~36, got {}",
                profile.area
            );
        }
    }
}
