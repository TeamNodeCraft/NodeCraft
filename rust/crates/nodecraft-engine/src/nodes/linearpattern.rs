//! Linear Pattern: repeat an exact Part in a 1D, 2D, or 3D grid.
//!
//! Every copy shares the source body's plan (`source`/`source_body` are
//! preserved because each instance clones the source Part), so copies of one
//! B-rep are one display plan. Copy `(0, 0, 0)` stays untouched; the drag
//! preview therefore anchors there (a repeater).

use super::{BuiltinNode, NodeView, PartEval};
use crate::{BodyTransform, Part, RequestIndex};

const MAX_COPIES: usize = 5000;

/// Registered for the `linearpattern` contract id.
pub(crate) struct LinearPattern;

impl BuiltinNode for LinearPattern {
    fn node_types(&self) -> &'static [&'static str] {
        &["linearpattern"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Linear Pattern has no source".into());
        };
        if source.bodies.is_empty() && source.sketches.is_empty() {
            return Err("Linear Pattern source Part is empty".into());
        }
        let count_x = axis_count(node.values, "countX");
        let count_y = axis_count(node.values, "countY");
        let count_z = axis_count(node.values, "countZ");
        let total = count_x
            .checked_mul(count_y)
            .and_then(|xy| xy.checked_mul(count_z))
            .filter(|&n| n <= MAX_COPIES)
            .ok_or_else(|| {
                format!(
                    "Linear Pattern produces too many copies ({count_x} x {count_y} x {count_z}; maximum is {MAX_COPIES})"
                )
            })?;

        let spacing_x = crate::contract_number("linearpattern", node.values, "spacingX");
        let spacing_y = crate::contract_number("linearpattern", node.values, "spacingY");
        let spacing_z = crate::contract_number("linearpattern", node.values, "spacingZ");
        if !spacing_x.is_finite() || !spacing_y.is_finite() || !spacing_z.is_finite() {
            return Err("Linear Pattern spacing must be finite".into());
        }

        let datum_axis = ctx.input_part(&["axis"])?.as_deref().and_then(Part::datum_axis);
        let axis_frame = datum_axis.and_then(|ax| {
            nodecraft_exact::DatumPlane::from_normal_and_x(ax.origin, ax.dir, None)
                .map(|p| (ax.dir, p.x, p.y))
        });

        let mut bodies = Vec::with_capacity(source.bodies.len() * total);
        let mut sketches = Vec::with_capacity(source.sketches.len() * total);
        for iz in 0..count_z {
            for iy in 0..count_y {
                for ix in 0..count_x {
                    let mut instance_bodies = source.bodies.clone();
                    let mut instance_sketches = source.sketches.clone();
                    if ix != 0 || iy != 0 || iz != 0 {
                        let offset = if let Some((dir, u, v)) = axis_frame {
                            let dx = ix as f64 * spacing_x;
                            let dy = iy as f64 * spacing_y;
                            let dz = iz as f64 * spacing_z;
                            [
                                dir[0] * dx + u[0] * dy + v[0] * dz,
                                dir[1] * dx + u[1] * dy + v[1] * dz,
                                dir[2] * dx + u[2] * dy + v[2] * dz,
                            ]
                        } else {
                            [ix as f64 * spacing_x, iy as f64 * spacing_y, iz as f64 * spacing_z]
                        };
                        for body in &mut instance_bodies {
                            body.push_transform(BodyTransform::Place {
                                offset,
                                rotation: [0.0; 3],
                            });
                        }
                        for sketch in &mut instance_sketches {
                            sketch.placement = sketch
                                .placement
                                .then(BodyTransform::Place { offset, rotation: [0.0; 3] });
                        }
                    }
                    bodies.extend(instance_bodies);
                    sketches.extend(instance_sketches);
                }
            }
        }
        Ok(Part { bodies, sketches, datums: Vec::new() })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        6
    }

    fn mesh_bodies(&self, node: NodeView<'_>) -> usize {
        total_count(node.values)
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
        let count = total_count(node.values);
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

fn axis_count(values: &serde_json::Value, key: &str) -> usize {
    let raw = crate::contract_number("linearpattern", values, key);
    if !raw.is_finite() {
        return 1;
    }
    raw.round().clamp(1.0, MAX_COPIES as f64) as usize
}

fn total_count(values: &serde_json::Value) -> usize {
    axis_count(values, "countX")
        .saturating_mul(axis_count(values, "countY"))
        .saturating_mul(axis_count(values, "countZ"))
        .min(MAX_COPIES)
}

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;

    fn pattern_request(values: serde_json::Value, suppressed: bool) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["pattern"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "box", "type": "primitive", "cache": {"key": "box"},
                 "values": {"primitiveType": "box", "length": 10, "width": 10, "height": 10}},
                {"id": "pattern", "type": "linearpattern", "cache": {"key": "pattern"},
                 "suppressed": suppressed,
                 "values": values}
            ],
            "connections": [
                {"from": "box", "to": "pattern", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("linear pattern request")
    }

    fn centres(part: &nodecraft_exact::ExactPart) -> Vec<[f64; 3]> {
        part.realized_breps()
            .expect("realized copies")
            .iter()
            .map(|brep| {
                let record = nodecraft_step::record_of_brep(brep).expect("copy record");
                let (min, max) = nodecraft_step::record_bounds(&record).expect("copy bounds");
                [(min[0] + max[0]) / 2.0, (min[1] + max[1]) / 2.0, (min[2] + max[2]) / 2.0]
            })
            .collect()
    }

    #[test]
    fn registry_routes_linear_pattern() {
        let builtin = crate::nodes::find("linearpattern").expect("linearpattern registered");
        assert_eq!(builtin.node_types(), &["linearpattern"]);
        let values = serde_json::json!({"countX": 3, "countY": 2, "countZ": 1});
        let view = crate::nodes::NodeView::new("pattern", "linearpattern", &values, false);
        assert!(builtin.repeats_input_bodies(view));
        assert_eq!(builtin.mesh_bodies(view), 6);
        assert_eq!(
            builtin.body_layout(view, &[("shape", vec!["box".to_owned()])]),
            Some(vec!["box".to_owned(); 6]),
        );
    }

    #[test]
    fn one_dimensional_array_places_copies_and_shares_plan_key() {
        let output = crate::evaluate_exact(
            pattern_request(serde_json::json!({"countX": 3, "spacingX": 20.0}), false),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("pattern").expect("pattern exact part");
        assert_eq!(part.bodies.len(), 3, "one body per copy");
        let keys: std::collections::HashSet<_> = part.bodies.iter().map(|body| body.key).collect();
        assert_eq!(keys.len(), 1, "every copy shares its source body plan");
        for (centre, expected) in
            centres(part).iter().zip([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [40.0, 0.0, 0.0]])
        {
            for axis in 0..3 {
                assert!(
                    (centre[axis] - expected[axis]).abs() < 1.0e-5,
                    "copy centre {centre:?} should be {expected:?}",
                );
            }
        }
    }

    #[test]
    fn three_dimensional_grid_places_all_copies() {
        let output = crate::evaluate_exact(
            pattern_request(
                serde_json::json!({
                    "countX": 2, "spacingX": 20.0,
                    "countY": 2, "spacingY": 30.0,
                    "countZ": 2, "spacingZ": 40.0,
                }),
                false,
            ),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("pattern").expect("pattern exact part");
        assert_eq!(part.bodies.len(), 8, "2x2x2 grid produces 8 copies");
        let keys: std::collections::HashSet<_> = part.bodies.iter().map(|body| body.key).collect();
        assert_eq!(keys.len(), 1, "every grid copy shares its source body plan");
        let expected = [
            [0.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],
            [0.0, 30.0, 0.0],
            [20.0, 30.0, 0.0],
            [0.0, 0.0, 40.0],
            [20.0, 0.0, 40.0],
            [0.0, 30.0, 40.0],
            [20.0, 30.0, 40.0],
        ];
        for (centre, expected) in centres(part).iter().zip(expected) {
            for axis in 0..3 {
                assert!(
                    (centre[axis] - expected[axis]).abs() < 1.0e-5,
                    "grid copy centre {centre:?} should be {expected:?}",
                );
            }
        }
    }

    #[test]
    fn suppressed_linear_pattern_passes_source_through() {
        let output = crate::evaluate_exact(
            pattern_request(serde_json::json!({"countX": 4, "spacingX": 25.0}), true),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("pattern").expect("suppressed pattern exact part");
        assert_eq!(part.bodies.len(), 1, "suppressed pattern returns only source body");
        let actual = centres(part);
        for axis in 0..3 {
            assert!(actual[0][axis].abs() < 1.0e-5, "suppressed centre {:?} != origin", actual[0]);
        }
    }

    #[test]
    fn missing_source_reports_error() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["pattern"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "pattern", "type": "linearpattern", "cache": {"key": "pattern"},
                 "values": {"countX": 3, "spacingX": 20.0}}
            ],
            "connections": []
        }))
        .expect("unconnected linear pattern request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        let error = output.response.node_errors.get("pattern").cloned().unwrap_or_default();
        assert!(!error.is_empty(), "expected error for missing source");
    }

    #[test]
    fn excessive_total_copies_reports_error() {
        let output = crate::evaluate_exact(
            pattern_request(serde_json::json!({"countX": 100, "countY": 100, "countZ": 1}), false),
            crate::EngineCache::new(),
            None,
        );
        let error = output.response.node_errors.get("pattern").cloned().unwrap_or_default();
        assert!(error.contains("5000"), "expected max copies error, got: {error}");
    }
}
