//! Curve Pattern: repeat an exact Part along a 3D sketch, spline, or helix path.
//!
//! Every copy clones the source Part through the shared placement path, so
//! copies of one B-rep keep the source body's key and share one display plan.
//! Path frames come from [`super::sweep::path_frame_at`] and rigid alignment
//! goes through [`super::frame::frame_to_affine`] + [`super::frame::apply_rigid_affine`].

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex};

const MIN_COPIES: usize = 2;
const MAX_COPIES: usize = 200;

/// Registered for the `curvepattern` contract id.
pub(crate) struct CurvePattern;

impl BuiltinNode for CurvePattern {
    fn node_types(&self) -> &'static [&'static str] {
        &["curvepattern"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Curve Pattern has no source".into());
        };
        if source.bodies.is_empty() && source.sketches.is_empty() {
            return Err("Curve Pattern source Part is empty".into());
        }
        let Some(path_part) = ctx.input_part(&["path"])? else {
            return Err("Curve Pattern requires a path input.".into());
        };
        let Some(path_sketch) = super::first_curve("Curve Pattern path", &path_part, ctx) else {
            return Err(
                "Curve Pattern path input contains no sketch, spline, or helix curve.".into()
            );
        };

        let count = count_values(node.values);
        let align_tangent = crate::contract_bool("curvepattern", node.values, "alignTangent");
        let start_raw = crate::contract_number("curvepattern", node.values, "start");
        let end_raw = crate::contract_number("curvepattern", node.values, "end");
        if !start_raw.is_finite() || !end_raw.is_finite() {
            return Err("Curve Pattern start and end must be finite.".into());
        }
        let start = start_raw.clamp(0.0, 1.0);
        let end = end_raw.clamp(0.0, 1.0);

        let mut bodies = Vec::with_capacity(source.bodies.len() * count);
        let mut sketches = Vec::with_capacity(source.sketches.len() * count);
        for index in 0..count {
            let t = index as f64 / (count - 1) as f64;
            let fraction = start + (end - start) * t;
            let (frame, _) = super::sweep::path_frame_at(&path_sketch, fraction)?;
            let instance = if align_tangent {
                super::frame::apply_rigid_affine(
                    source.as_ref(),
                    super::frame::frame_to_affine(frame),
                )
            } else {
                source.translated(frame.origin, [0.0; 3])
            };
            bodies.extend(instance.bodies);
            sketches.extend(instance.sketches);
        }
        Ok(Part { bodies, sketches, datums: Vec::new(), physics: None, optics: None })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        8
    }

    fn mesh_bodies(&self, node: NodeView<'_>) -> usize {
        count_values(node.values)
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "profile"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        let input = super::input_layout(inputs, "shape")?;
        let count = count_values(node.values);
        let mut layout = Vec::with_capacity(input.len() * count);
        for _ in 0..count {
            layout.extend(input.iter().cloned());
        }
        Some(layout)
    }

    fn repeats_input_bodies(&self, _node: NodeView<'_>) -> bool {
        true
    }
}

fn count_values(values: &serde_json::Value) -> usize {
    let raw = crate::contract_number("curvepattern", values, "count");
    if !raw.is_finite() {
        return MIN_COPIES;
    }
    raw.round().clamp(MIN_COPIES as f64, MAX_COPIES as f64) as usize
}

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;

    fn line_sketch() -> serde_json::Value {
        serde_json::json!({
            "constraints": [],
            "curves": [
                {
                    "centerline": false,
                    "construction": false,
                    "id": "c1",
                    "infinite": false,
                    "kind": {"a": 1, "b": 2, "type": "line"}
                }
            ],
            "points": [
                {"fixed": true, "id": "origin", "pos": {"x": 0.0, "y": 0.0}},
                {"fixed": false, "id": "p1", "pos": {"x": 0.0, "y": 0.0}},
                {"fixed": false, "id": "p2", "pos": {"x": 30.0, "y": 0.0}}
            ],
            "view": {
                "hide_constraints": false,
                "hide_construction": false,
                "hide_dimensions": false,
                "hide_points": false,
                "hide_projected": false,
                "no_snap": false,
                "slice": false,
                "three_d": false
            }
        })
    }

    fn quarter_arc_sketch() -> serde_json::Value {
        serde_json::json!({
            "constraints": [],
            "curves": [
                {
                    "centerline": false,
                    "construction": false,
                    "id": "c1",
                    "infinite": false,
                    "kind": {"a": 2, "b": 3, "c": 1, "type": "arc"}
                }
            ],
            "points": [
                {"fixed": true, "id": "origin", "pos": {"x": 0.0, "y": 0.0}},
                {"fixed": false, "id": "p1", "pos": {"x": 0.0, "y": 0.0}},
                {"fixed": false, "id": "p2", "pos": {"x": 20.0, "y": 0.0}},
                {"fixed": false, "id": "p3", "pos": {"x": 0.0, "y": 20.0}}
            ],
            "view": {
                "hide_constraints": false,
                "hide_construction": false,
                "hide_dimensions": false,
                "hide_points": false,
                "hide_projected": false,
                "no_snap": false,
                "slice": false,
                "three_d": false
            }
        })
    }

    fn pattern_request(
        box_dims: (f64, f64, f64),
        sketch: serde_json::Value,
        values: serde_json::Value,
    ) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["pattern"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "box",
                    "type": "primitive",
                    "cache": {"key": "box"},
                    "values": {
                        "primitiveType": "box",
                        "length": box_dims.0,
                        "width": box_dims.1,
                        "height": box_dims.2
                    }
                },
                {
                    "id": "path",
                    "type": "sketch",
                    "cache": {"key": "path"},
                    "values": {"sketch": sketch}
                },
                {
                    "id": "pattern",
                    "type": "curvepattern",
                    "cache": {"key": "pattern"},
                    "values": values
                }
            ],
            "connections": [
                {"from": "box", "to": "pattern", "in": "shape", "out": "shape"},
                {"from": "path", "to": "pattern", "in": "path", "out": "sketch"}
            ]
        }))
        .expect("curve pattern request")
    }

    fn body_bounds(part: &nodecraft_exact::ExactPart) -> Vec<([f64; 3], [f64; 3])> {
        part.realized_breps()
            .expect("realized copies")
            .iter()
            .map(|brep| {
                let record = nodecraft_step::record_of_brep(brep).expect("copy record");
                nodecraft_step::record_bounds(&record).expect("copy bounds")
            })
            .collect()
    }

    fn centre((min, max): ([f64; 3], [f64; 3])) -> [f64; 3] {
        [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5]
    }

    fn extent((min, max): ([f64; 3], [f64; 3])) -> [f64; 3] {
        [max[0] - min[0], max[1] - min[1], max[2] - min[2]]
    }

    #[test]
    fn registry_routes_curve_pattern() {
        let builtin = crate::nodes::find("curvepattern").expect("curvepattern registered");
        assert_eq!(builtin.node_types(), &["curvepattern"]);
        let values = serde_json::json!({"count": 5});
        let view = crate::nodes::NodeView::new("pattern", "curvepattern", &values, false);
        assert!(builtin.repeats_input_bodies(view));
        assert_eq!(builtin.mesh_bodies(view), 5);
        assert_eq!(
            builtin.body_layout(view, &[("shape", vec!["box".to_owned()])]),
            Some(vec!["box".to_owned(); 5]),
        );
    }

    #[test]
    fn places_copies_along_line_without_and_with_subrange() {
        let output = crate::evaluate_exact(
            pattern_request(
                (4.0, 4.0, 4.0),
                line_sketch(),
                serde_json::json!({"count": 4, "alignTangent": false, "start": 0.0, "end": 1.0}),
            ),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("pattern").expect("pattern exact part");
        assert_eq!(part.bodies.len(), 4);
        let keys: std::collections::HashSet<_> = part.bodies.iter().map(|b| b.key).collect();
        assert_eq!(keys.len(), 1, "every copy shares its source body plan");

        let bounds = body_bounds(part);
        let expected = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]];
        for (b, exp) in bounds.iter().copied().zip(expected) {
            let c = centre(b);
            for axis in 0..3 {
                assert!(
                    (c[axis] - exp[axis]).abs() < 1.0e-4,
                    "copy centre {c:?} should be {exp:?}",
                );
            }
        }

        // Sub-range start=0.25..end=0.75 on a 30mm line spans x=7.5..22.5.
        let sub = crate::evaluate_exact(
            pattern_request(
                (4.0, 4.0, 4.0),
                line_sketch(),
                serde_json::json!({"count": 3, "alignTangent": false, "start": 0.25, "end": 0.75}),
            ),
            crate::EngineCache::new(),
            None,
        );
        assert!(sub.response.node_errors.is_empty(), "{:?}", sub.response.node_errors);
        let sub_bounds = body_bounds(sub.exact_parts.get("pattern").expect("subrange part"));
        assert_eq!(sub_bounds.len(), 3);
        for (b, exp_x) in sub_bounds.iter().copied().zip([7.5, 15.0, 22.5]) {
            let c = centre(b);
            assert!((c[0] - exp_x).abs() < 1.0e-4, "subrange x={} expected {exp_x}", c[0]);
        }
    }

    #[test]
    fn places_copies_along_arc_with_and_without_tangent_alignment() {
        // Asymmetric bar (2 x 2 x 10 along local +Z) along a 90-degree arc of radius 20 in XY:
        // at t=0 origin=(20,0,0) tangent=(0,1,0); at t=1 origin=(0,20,0) tangent=(-1,0,0).
        let aligned = crate::evaluate_exact(
            pattern_request(
                (2.0, 2.0, 10.0),
                quarter_arc_sketch(),
                serde_json::json!({"count": 3, "alignTangent": true}),
            ),
            crate::EngineCache::new(),
            None,
        );
        assert!(aligned.response.node_errors.is_empty(), "{:?}", aligned.response.node_errors);
        let aligned_bounds = body_bounds(aligned.exact_parts.get("pattern").expect("aligned part"));
        assert_eq!(aligned_bounds.len(), 3);

        let c0 = centre(aligned_bounds[0]);
        let e0 = extent(aligned_bounds[0]);
        assert!((c0[0] - 20.0).abs() < 0.1 && c0[1].abs() < 0.1, "start centre {c0:?}");
        assert!(
            e0[1] > 9.0 && e0[0] < 3.5 && e0[2] < 3.0,
            "aligned start copy should point along +Y tangent, got extent {e0:?}",
        );

        let c2 = centre(aligned_bounds[2]);
        let e2 = extent(aligned_bounds[2]);
        assert!(c2[0].abs() < 0.1 && (c2[1] - 20.0).abs() < 0.1, "end centre {c2:?}");
        assert!(
            e2[0] > 9.0 && e2[1] < 3.5 && e2[2] < 3.0,
            "aligned end copy should point along -X tangent, got extent {e2:?}",
        );

        // Without tangent alignment, all copies keep their original +Z orientation.
        let unaligned = crate::evaluate_exact(
            pattern_request(
                (2.0, 2.0, 10.0),
                quarter_arc_sketch(),
                serde_json::json!({"count": 3, "alignTangent": false}),
            ),
            crate::EngineCache::new(),
            None,
        );
        assert!(unaligned.response.node_errors.is_empty(), "{:?}", unaligned.response.node_errors);
        let unaligned_bounds =
            body_bounds(unaligned.exact_parts.get("pattern").expect("unaligned part"));
        assert_eq!(unaligned_bounds.len(), 3);
        for (i, b) in unaligned_bounds.iter().copied().enumerate() {
            let e = extent(b);
            assert!(
                e[2] > 9.0 && e[0] < 2.5 && e[1] < 2.5,
                "unaligned copy {i} should remain Z-aligned, got extent {e:?}",
            );
        }
    }
}
