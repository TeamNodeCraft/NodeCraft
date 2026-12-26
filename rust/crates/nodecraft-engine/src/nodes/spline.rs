//! Spline: a control/fit-point curve generator.
//!
//! The point list is data; `degree`, `control` and `periodic` come only from the
//! node contract. The node publishes the solved sketch for the overlay and
//! downstream features, and its Part carries the same sketch value.

use super::{BuiltinNode, NodeView, OutputKind, PartEval};
use crate::{Part, RequestIndex};

/// Registered for the `spline` contract id.
pub(crate) struct Spline;

impl BuiltinNode for Spline {
    fn node_types(&self) -> &'static [&'static str] {
        &["spline"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let output = std::sync::Arc::new(crate::spline_output_from_values(node.values)?);
        ctx.publish_sketch(node, output.clone());
        Ok(Part::from_sketch(output))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn output_kind(&self) -> OutputKind {
        OutputKind::Sketch
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
        // A spline is a generator: suppressing it turns it off.
        None
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        // A spline contributes no display body; the curve is an overlay/mesh
        // instance appended after the bodies.
        Some(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_protocol::Request;

    fn points() -> serde_json::Value {
        serde_json::json!([
            {"x": -40.0, "y": 0.0},
            {"x": -15.0, "y": 25.0},
            {"x": 15.0, "y": -25.0},
            {"x": 40.0, "y": 0.0}
        ])
    }

    fn request(control: Option<bool>) -> Request {
        let mut values = serde_json::json!({"points": points(), "degree": 3, "periodic": false});
        if let Some(control) = control {
            values["control"] = serde_json::json!(control);
        }
        serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["spline"], "meshTargets": [],
            "nodes": [
                {"id": "spline", "type": "spline", "values": values, "cache": {"key": "spline"}}
            ],
            "connections": []
        }))
        .expect("spline request")
    }

    fn spline_curve(values: &serde_json::Value) -> (bool, u8, bool) {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["spline"], "meshTargets": [],
            "nodes": [
                {"id": "spline", "type": "spline", "values": values, "cache": {"key": "spline"}}
            ],
            "connections": []
        }))
        .expect("spline request");
        let mut eval = crate::Eval::new(&request, None);
        let part = eval.evaluate_part("spline").expect("spline part");
        assert_eq!(part.sketches.len(), 1);
        assert!(eval.sketches.contains_key("spline"), "spline was not published");
        let curve = &part.sketches[0].output.sketch.curves[0].kind;
        match curve {
            crate::sketch::CurveKind::Spline { control, degree, periodic, .. } => {
                (*control, *degree, *periodic)
            }
            other => panic!("spline node made {other:?}"),
        }
    }

    /// Removing the registry entry makes this fail: the engine no longer knows
    /// the `spline` type. The test is the entry's fail proof.
    #[test]
    fn registry_routes_spline() {
        let builtin = crate::nodes::find("spline").expect("spline registered");
        assert_eq!(builtin.node_types(), &["spline"]);
        assert_eq!(builtin.output_kind(), OutputKind::Sketch);
        let values = serde_json::json!({});
        let view = NodeView::new("s", "spline", &values, false);
        assert_eq!(crate::nodes::output_kind(view), OutputKind::Sketch);
        assert_eq!(builtin.body_layout(view, &[]), Some(Vec::new()));
    }

    /// `control` and `degree` are read through the contract: an explicit switch
    /// makes a control-point B-spline, and an absent switch uses the contract
    /// default (fit points).
    #[test]
    fn spline_control_points_come_from_the_contract() {
        assert_eq!(
            spline_curve(&serde_json::json!({
                "points": points(), "degree": 3, "control": true, "periodic": false
            })),
            (true, 3, false),
        );
        assert_eq!(
            spline_curve(&serde_json::json!({"points": points()})),
            (false, 3, false),
            "the contract defaults are fit points and degree 3",
        );
    }

    /// The registered node still evaluates a real curve and publishes it for a
    /// downstream section consumer.
    #[test]
    fn spline_evaluates_through_the_registry() {
        let request = request(Some(false));
        let mut eval = crate::Eval::new(&request, None);
        let part = eval.evaluate_part("spline").expect("spline part");
        assert_eq!(part.sketches.len(), 1);
        assert!(!part.sketches[0].output.sketch.curves.is_empty());
    }

    #[test]
    fn spline_with_nonzero_z_evaluates_smooth_3d_path() {
        let values = serde_json::json!({
            "points": [
                {"x": 0.0, "y": 0.0, "z": 0.0},
                {"x": 20.0, "y": 15.0, "z": 12.0},
                {"x": 45.0, "y": -10.0, "z": 28.0},
                {"x": 70.0, "y": 5.0, "z": 40.0}
            ],
            "degree": 3,
            "control": false,
            "periodic": false
        });
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["spline"],
            "meshTargets": [],
            "nodes": [
                {"id": "spline", "type": "spline", "values": values, "cache": {"key": "spline"}}
            ],
            "connections": []
        }))
        .expect("3d spline request");
        let mut eval = crate::Eval::new(&req, None);
        let part = eval.evaluate_part("spline").expect("3d spline part");
        let pts =
            part.sketches[0].realized().path_3d_world().expect("3d spline should produce path_3d");
        assert!(pts.len() >= 25, "expected smooth sampled 3D curve, got {} pts", pts.len());
        let first = pts[0];
        let last = *pts.last().unwrap();
        assert!((first[0] - 0.0).abs() < 1e-6 && (first[2] - 0.0).abs() < 1e-6);
        assert!((last[0] - 70.0).abs() < 1e-6 && (last[2] - 40.0).abs() < 1e-6);
        // Interior fit point (20, 15, 12) should be closely interpolated by the curve.
        let min_dist_p1 = pts
            .iter()
            .map(|p| ((p[0] - 20.0).powi(2) + (p[1] - 15.0).powi(2) + (p[2] - 12.0).powi(2)).sqrt())
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_dist_p1 < 1.0,
            "3D fit spline should pass through interior fit point, min_dist={min_dist_p1}"
        );
    }
}

#[cfg(test)]
mod wired_points_tests {
    use crate::{EngineCache, evaluate_exact};
    use nodecraft_protocol::Request;

    /// The Spline's own points, which a wired `points` must replace.
    const OWN_POINTS: [[f64; 3]; 2] = [[500.0, 0.0, 0.0], [600.0, 0.0, 0.0]];

    /// A Value List with `items`, wired into the `points` input of a Spline (or not wired).
    fn request(items: &str, wired: bool) -> Request {
        let connections = if wired {
            serde_json::json!([{"from": "list", "out": "list", "to": "spline", "in": "points"}])
        } else {
            serde_json::json!([])
        };
        serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["spline"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "list", "type": "valuelist", "values": {"items": items}},
                {"id": "spline", "type": "spline", "cache": {"key": "spline"},
                 "values": {"points": OWN_POINTS, "degree": 3, "control": false, "periodic": false}}
            ],
            "connections": connections
        }))
        .expect("spline request")
    }

    /// The drawn curve's first and last point, from the evaluation of the Spline node.
    fn ends(request: Request) -> ([f64; 3], [f64; 3]) {
        let output = evaluate_exact(request, EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let curve = &output.node_curves["spline"][0];
        (curve[0], curve[curve.len() - 1])
    }

    fn assert_point(found: [f64; 3], expected: [f64; 3]) {
        for axis in 0..3 {
            assert!(
                (found[axis] - expected[axis]).abs() < 1.0e-9,
                "found {found:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn a_value_list_of_xyz_points_wired_in_is_the_curve_through_them() {
        let (first, last) = ends(request("[[0, 0, 0], [20, 15, 12], [70, 5, 40]]", true));
        assert_point(first, [0.0, 0.0, 0.0]);
        assert_point(last, [70.0, 5.0, 40.0]);
    }

    #[test]
    fn an_unwired_spline_keeps_its_own_points() {
        let (first, last) = ends(request("[[0, 0, 0], [20, 15, 12], [70, 5, 40]]", false));
        assert_point(first, OWN_POINTS[0]);
        assert_point(last, OWN_POINTS[1]);
    }
}
