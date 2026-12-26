//! Point Pattern: instantiate an exact Part at every `[x, y]`, `[x, y, z]`,
//! or `{"x", "y", "z"}` coordinate in a `points` list plus an optional Z offset.
//!
//! Every copy clones the source Part through the shared `Part::translated`
//! placement path, so copies of one B-rep keep the source body's key and share
//! one display plan.

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex};

const MAX_COPIES: usize = 5000;

/// Registered for the `pointpattern` contract id.
pub(crate) struct PointPattern;

impl BuiltinNode for PointPattern {
    fn node_types(&self) -> &'static [&'static str] {
        &["pointpattern"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Point Pattern has no source".into());
        };
        if source.bodies.is_empty() && source.sketches.is_empty() {
            return Err("Point Pattern source Part is empty".into());
        }
        let z_offset = crate::contract_number("pointpattern", node.values, "z");
        if !z_offset.is_finite() {
            return Err("Point Pattern Z offset must be finite.".into());
        }
        let points = parse_points(node.values)?;
        if points.len() > MAX_COPIES {
            return Err(format!(
                "Point Pattern produces too many copies ({}; maximum is {MAX_COPIES})",
                points.len()
            ));
        }

        let mut bodies = Vec::with_capacity(source.bodies.len() * points.len());
        let mut sketches = Vec::with_capacity(source.sketches.len() * points.len());
        for [px, py, pz] in points {
            let instance = source.translated([px, py, pz + z_offset], [0.0; 3]);
            bodies.extend(instance.bodies);
            sketches.extend(instance.sketches);
        }
        Ok(Part { bodies, sketches, datums: Vec::new(), physics: None, optics: None })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        6
    }

    fn mesh_bodies(&self, node: NodeView<'_>) -> usize {
        point_count(node.values)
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
        let count = point_count(node.values);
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

fn point_count(values: &serde_json::Value) -> usize {
    values
        .get("points")
        .and_then(serde_json::Value::as_array)
        .map_or(0, |a| a.len().min(MAX_COPIES))
}

fn parse_points(values: &serde_json::Value) -> Result<Vec<[f64; 3]>, String> {
    let Some(raw) = values.get("points") else {
        return Err("Point Pattern requires a `points` list.".into());
    };
    let Some(items) = raw.as_array() else {
        return Err("Point Pattern `points` value must be a JSON array.".into());
    };
    if items.is_empty() {
        return Err("Point Pattern `points` list is empty.".into());
    }
    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let pt = match item {
            serde_json::Value::Array(coords) => {
                if coords.len() < 2 {
                    return Err(format!(
                        "Point Pattern point[{idx}] must have at least 2 coordinates."
                    ));
                }
                let x = coords[0].as_f64().ok_or_else(|| {
                    format!("Point Pattern point[{idx}][0] must be a finite number.")
                })?;
                let y = coords[1].as_f64().ok_or_else(|| {
                    format!("Point Pattern point[{idx}][1] must be a finite number.")
                })?;
                let z = match coords.get(2) {
                    Some(v) if !v.is_null() => v.as_f64().ok_or_else(|| {
                        format!("Point Pattern point[{idx}][2] must be a finite number.")
                    })?,
                    _ => 0.0,
                };
                [x, y, z]
            }
            serde_json::Value::Object(map) => {
                let x = map.get("x").and_then(serde_json::Value::as_f64).ok_or_else(|| {
                    format!("Point Pattern point[{idx}].x must be a finite number.")
                })?;
                let y = map.get("y").and_then(serde_json::Value::as_f64).ok_or_else(|| {
                    format!("Point Pattern point[{idx}].y must be a finite number.")
                })?;
                let z = match map.get("z") {
                    Some(v) if !v.is_null() => v.as_f64().ok_or_else(|| {
                        format!("Point Pattern point[{idx}].z must be a finite number.")
                    })?,
                    _ => 0.0,
                };
                [x, y, z]
            }
            _ => {
                return Err(format!(
                    "Point Pattern point[{idx}] must be [x, y], [x, y, z], or {{\"x\", \"y\", \"z\"}}."
                ));
            }
        };
        if !pt[0].is_finite() || !pt[1].is_finite() || !pt[2].is_finite() {
            return Err(format!("Point Pattern point[{idx}] contains non-finite coordinates."));
        }
        out.push(pt);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;

    fn pattern_request(values: serde_json::Value) -> Request {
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
                    "values": {"primitiveType": "box", "length": 4.0, "width": 4.0, "height": 4.0}
                },
                {
                    "id": "pattern",
                    "type": "pointpattern",
                    "cache": {"key": "pattern"},
                    "values": values
                }
            ],
            "connections": [
                {"from": "box", "to": "pattern", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("point pattern request")
    }

    fn centres(part: &nodecraft_exact::ExactPart) -> Vec<[f64; 3]> {
        part.realized_breps()
            .expect("realized copies")
            .iter()
            .map(|brep| {
                let record = nodecraft_step::record_of_brep(brep).expect("copy record");
                let (min, max) = nodecraft_step::record_bounds(&record).expect("copy bounds");
                [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5]
            })
            .collect()
    }

    #[test]
    fn registry_routes_point_pattern() {
        let builtin = crate::nodes::find("pointpattern").expect("pointpattern registered");
        assert_eq!(builtin.node_types(), &["pointpattern"]);
        let values = serde_json::json!({"points": [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]});
        let view = crate::nodes::NodeView::new("pattern", "pointpattern", &values, false);
        assert!(builtin.repeats_input_bodies(view));
        assert_eq!(builtin.mesh_bodies(view), 3);
        assert_eq!(
            builtin.body_layout(view, &[("shape", vec!["box".to_owned()])]),
            Some(vec!["box".to_owned(); 3]),
        );
    }

    #[test]
    fn places_copies_from_2d_points_with_z_offset() {
        let output = crate::evaluate_exact(
            pattern_request(serde_json::json!({
                "points": [[0.0, 0.0], [15.0, 5.0], [-10.0, 20.0]],
                "z": 7.5
            })),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("pattern").expect("pattern exact part");
        assert_eq!(part.bodies.len(), 3);
        let keys: std::collections::HashSet<_> = part.bodies.iter().map(|b| b.key).collect();
        assert_eq!(keys.len(), 1, "every copy shares its source body plan");

        let expected = [[0.0, 0.0, 7.5], [15.0, 5.0, 7.5], [-10.0, 20.0, 7.5]];
        for (actual, exp) in centres(part).iter().zip(expected) {
            for axis in 0..3 {
                assert!(
                    (actual[axis] - exp[axis]).abs() < 1.0e-5,
                    "2D copy centre {actual:?} should be {exp:?}",
                );
            }
        }
    }

    #[test]
    fn places_copies_from_3d_arrays_and_objects() {
        let output = crate::evaluate_exact(
            pattern_request(serde_json::json!({
                "points": [
                    [10.0, 20.0, 30.0],
                    {"x": -5.0, "y": 12.0, "z": 3.0},
                    {"x": 4.0, "y": -8.0}
                ],
                "z": 2.0
            })),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("pattern").expect("pattern exact part");
        assert_eq!(part.bodies.len(), 3);

        let expected = [[10.0, 20.0, 32.0], [-5.0, 12.0, 5.0], [4.0, -8.0, 2.0]];
        for (actual, exp) in centres(part).iter().zip(expected) {
            for axis in 0..3 {
                assert!(
                    (actual[axis] - exp[axis]).abs() < 1.0e-5,
                    "3D copy centre {actual:?} should be {exp:?}",
                );
            }
        }
    }
}
