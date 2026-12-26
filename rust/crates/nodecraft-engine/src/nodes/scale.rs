//! Scale: scale an exact Part uniformly or per axis about a center point.

use nodecraft_solidcore::SolidBody;
use nodecraft_solidcore::scx_num::math::Affine;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex};

/// Registered for the `scale` contract id.
pub(crate) struct Scale;

impl BuiltinNode for Scale {
    fn node_types(&self) -> &'static [&'static str] {
        &["scale"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Scale has no shape input".into());
        };
        if source.bodies.is_empty() && source.sketches.is_empty() {
            return Err("Scale source Part is empty".into());
        }

        let uniform = crate::contract_bool("scale", node.values, "uniform");
        let (sx, sy, sz) = if uniform {
            let factor = crate::contract_number("scale", node.values, "factor");
            (factor, factor, factor)
        } else {
            (
                crate::contract_number("scale", node.values, "scaleX"),
                crate::contract_number("scale", node.values, "scaleY"),
                crate::contract_number("scale", node.values, "scaleZ"),
            )
        };
        if !sx.is_finite()
            || !sy.is_finite()
            || !sz.is_finite()
            || sx <= 0.0
            || sy <= 0.0
            || sz <= 0.0
        {
            return Err(format!(
                "Scale factors must be finite and positive (got [{sx}, {sy}, {sz}])"
            ));
        }

        let cx = crate::contract_number("scale", node.values, "centerX");
        let cy = crate::contract_number("scale", node.values, "centerY");
        let cz = crate::contract_number("scale", node.values, "centerZ");
        if !cx.is_finite() || !cy.is_finite() || !cz.is_finite() {
            return Err(format!("Scale center must be finite (got [{cx}, {cy}, {cz}])"));
        }

        if (sx - 1.0).abs() < 1.0e-12 && (sy - 1.0).abs() < 1.0e-12 && (sz - 1.0).abs() < 1.0e-12 {
            return Ok((*source).clone());
        }

        let solids = source.realized_bodies()?;
        if solids.is_empty() {
            return Err("Scale requires at least one solid body".into());
        }

        let is_uniform = (sx - sy).abs() < 1.0e-12 && (sy - sz).abs() < 1.0e-12;
        let result = ctx.execute_warned(ExactNodeTask::custom(move |_kernel| {
            let affine = if is_uniform {
                Affine::uniform_scaling(Point3::new(cx, cy, cz), sx)
                    .map_err(|error| format!("scale: {error}"))?
            } else {
                Affine::from_axes(
                    Vec3::new(sx, 0.0, 0.0),
                    Vec3::new(0.0, sy, 0.0),
                    Vec3::new(0.0, 0.0, sz),
                    Point3::new(cx * (1.0 - sx), cy * (1.0 - sy), cz * (1.0 - sz)),
                )
            };
            let doc = nodecraft_kernel_profile::document();
            let mut scaled_bodies = Vec::with_capacity(solids.len());
            for solid in solids {
                let brep = solid.brep();
                let mut draft = brep.inner().edit();
                draft.transform(&affine, &doc).map_err(|error| format!("scale: {error}"))?;
                let (out, _) = draft.finish(&doc).map_err(|error| format!("scale: {error}"))?;
                scaled_bodies.push(SolidBody::new(brep.with_inner(out)));
            }
            Ok(TaskResult::from(NodeOutput::Shapes(scaled_bodies)))
        }))?;
        ctx.warn(result.warnings);
        let scaled = result
            .output
            .into_shapes()
            .ok_or_else(|| "Scale task returned no shapes".to_owned())?;
        let bodies = scaled
            .into_iter()
            .zip(source.bodies.iter())
            .map(|(body, orig)| crate::BodyInstance {
                body,
                placement: nodecraft_exact::Placement::identity(),
                realized: Default::default(),
                source: None,
                source_body: 0,
                name: orig.name.clone(),
                color: orig.color,
                material: orig.material,
                provenance: orig.provenance.clone(),
                face_origins: orig.face_origins.clone(),
            })
            .collect();
        Ok(Part { bodies, sketches: Vec::new(), datums: Vec::new(), physics: None, optics: None })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        2
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "profile"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }
}

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;

    fn scale_request(values: serde_json::Value, suppressed: bool) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["box", "scale"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "box", "type": "primitive", "cache": {"key": "box"},
                 "values": {"primitiveType": "box", "length": 10, "width": 10, "height": 10}},
                {"id": "scale", "type": "scale", "cache": {"key": "scale"},
                 "suppressed": suppressed,
                 "values": values}
            ],
            "connections": [
                {"from": "box", "to": "scale", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("scale request")
    }

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("brep record");
        nodecraft_step::record_volume(&record).expect("brep volume")
    }

    fn bounds(brep: &nodecraft_solidcore::Brep) -> ([f64; 3], [f64; 3]) {
        let record = nodecraft_step::record_of_brep(brep).expect("brep record");
        let (min, max) = nodecraft_step::record_bounds(&record).expect("brep bounds");
        ([min[0], min[1], min[2]], [max[0], max[1], max[2]])
    }

    #[test]
    fn registry_routes_scale() {
        let builtin = crate::nodes::find("scale").expect("scale registered");
        assert_eq!(builtin.node_types(), &["scale"]);
        let values = serde_json::json!({"uniform": true, "factor": 2.0});
        let view = crate::nodes::NodeView::new("scale", "scale", &values, false);
        assert_eq!(builtin.exact_weight(view), 2);
        assert_eq!(
            builtin.body_layout(view, &[("shape", vec!["a".to_owned(), "b".to_owned()])]),
            Some(vec!["a".to_owned(), "b".to_owned()]),
        );
    }

    #[test]
    fn uniform_scale_2x_multiplies_volume_by_8() {
        let output = crate::evaluate_exact(
            scale_request(serde_json::json!({"uniform": true, "factor": 2.0}), false),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("scale").expect("scaled exact part");
        assert_eq!(part.bodies.len(), 1);
        let vol = volume(&part.bodies[0].brep);
        assert!((vol - 8000.0).abs() < 1.0e-3, "expected volume 8000, got {vol}");
    }

    #[test]
    fn non_uniform_scale_multiplies_volume_by_product_of_factors() {
        let output = crate::evaluate_exact(
            scale_request(
                serde_json::json!({"uniform": false, "scaleX": 2.0, "scaleY": 3.0, "scaleZ": 1.0}),
                false,
            ),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("scale").expect("scaled exact part");
        assert_eq!(part.bodies.len(), 1);
        let vol = volume(&part.bodies[0].brep);
        assert!((vol - 6000.0).abs() < 1.0e-3, "expected volume 6000, got {vol}");
    }

    #[test]
    fn scale_about_non_origin_center_shifts_bounds_and_centroid() {
        // 10x10x10 box sits in [-5, 5]^3. Scaling by 2x about (5, 0, 0) keeps x=5 fixed,
        // so X moves to [-15, 5] (centroid -5) while Y and Z expand to [-10, 10] (centroid 0).
        let output = crate::evaluate_exact(
            scale_request(
                serde_json::json!({
                    "uniform": true,
                    "factor": 2.0,
                    "centerX": 5.0,
                    "centerY": 0.0,
                    "centerZ": 0.0,
                }),
                false,
            ),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("scale").expect("scaled exact part");
        let (min, max) = bounds(&part.bodies[0].brep);
        let centroid = [(min[0] + max[0]) / 2.0, (min[1] + max[1]) / 2.0, (min[2] + max[2]) / 2.0];
        let expected_min = [-15.0, -10.0, -10.0];
        let expected_max = [5.0, 10.0, 10.0];
        let expected_centroid = [-5.0, 0.0, 0.0];
        for axis in 0..3 {
            assert!(
                (min[axis] - expected_min[axis]).abs() < 1.0e-4,
                "min {min:?} != {expected_min:?}",
            );
            assert!(
                (max[axis] - expected_max[axis]).abs() < 1.0e-4,
                "max {max:?} != {expected_max:?}",
            );
            assert!(
                (centroid[axis] - expected_centroid[axis]).abs() < 1.0e-4,
                "centroid {centroid:?} != {expected_centroid:?}",
            );
        }
    }

    #[test]
    fn identity_scale_passes_source_through_unchanged() {
        let output = crate::evaluate_exact(
            scale_request(serde_json::json!({"uniform": true, "factor": 1.0}), false),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let box_part = output.exact_parts.get("box").expect("box exact part");
        let scale_part = output.exact_parts.get("scale").expect("scale exact part");
        assert_eq!(scale_part.bodies.len(), 1);
        assert_eq!(scale_part.bodies[0].key, box_part.bodies[0].key);
        let before = volume(&box_part.bodies[0].brep);
        let after = volume(&scale_part.bodies[0].brep);
        assert!((after - before).abs() < 1.0e-6, "identity volume {after} vs {before}");
    }

    #[test]
    fn non_positive_scale_reports_error() {
        for (label, values) in [
            ("zero uniform", serde_json::json!({"uniform": true, "factor": 0.0})),
            ("negative uniform", serde_json::json!({"uniform": true, "factor": -2.0})),
            (
                "zero axis",
                serde_json::json!({"uniform": false, "scaleX": 2.0, "scaleY": 0.0, "scaleZ": 1.0}),
            ),
        ] {
            let output = crate::evaluate_exact(
                scale_request(values, false),
                crate::EngineCache::new(),
                None,
            );
            let error = output.response.node_errors.get("scale").cloned().unwrap_or_default();
            assert!(!error.is_empty(), "{label}: expected node error");
            assert!(error.contains("positive"), "{label}: unexpected error {error}");
        }
    }

    #[test]
    fn suppressed_scale_passes_source_through() {
        let output = crate::evaluate_exact(
            scale_request(serde_json::json!({"uniform": true, "factor": 3.0}), true),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let box_part = output.exact_parts.get("box").expect("box exact part");
        let scale_part = output.exact_parts.get("scale").expect("scale exact part");
        assert_eq!(scale_part.bodies.len(), 1);
        let before = volume(&box_part.bodies[0].brep);
        let after = volume(&scale_part.bodies[0].brep);
        assert!((after - before).abs() < 1.0e-6, "suppressed volume {after} vs {before}");
    }
}
