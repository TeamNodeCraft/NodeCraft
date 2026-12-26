//! Offset Solid: uniformly expand or shrink every face of a solid Part along
//! its outward normals.
//!
//! Uses the shared `ExactNodeTask::OffsetFaces` (`OpsSession::offset_faces_body`)
//! path across all faces of each realized body. A near-zero distance
//! (`|distance| < 1e-6`) passes the input Part through unchanged.

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::ExactNodeTask;
use crate::{Part, RequestIndex};

/// Registered for the `offsetsolid` contract id.
pub(crate) struct OffsetSolid;

impl BuiltinNode for OffsetSolid {
    fn node_types(&self) -> &'static [&'static str] {
        &["offsetsolid"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Offset Solid has no shape input".into());
        };
        let distance = crate::contract_number("offsetsolid", node.values, "distance");
        if !distance.is_finite() {
            return Err("Offset Solid distance must be finite".into());
        }
        if distance.abs() < 1.0e-6 {
            return Ok((*source).clone());
        }
        let solids = source.realized_bodies()?;
        if solids.is_empty() {
            return Err("Offset Solid shape input has no solid bodies".into());
        }
        let mut bodies = Vec::with_capacity(solids.len());
        for (index, body) in solids.into_iter().enumerate() {
            let source_inst = source.bodies.get(index);
            let face_count = body.brep().faces().count();
            if face_count == 0 {
                bodies.push(crate::BodyInstance {
                    body,
                    placement: nodecraft_exact::Placement::identity(),
                    realized: Default::default(),
                    source: None,
                    source_body: 0,
                    name: source_inst.and_then(|u| u.name.clone()),
                    color: source_inst.and_then(|u| u.color),
                    material: source_inst.and_then(|u| u.material),
                    provenance: source_inst.map(|u| u.provenance.clone()).unwrap_or_default(),
                    face_origins: source_inst.map(|u| u.face_origins.clone()).unwrap_or_default(),
                });
                continue;
            }
            let faces: Vec<usize> = (0..face_count).collect();
            let result =
                ctx.execute_warned(ExactNodeTask::OffsetFaces { body, faces, distance })?;
            let crate::node_task::TaskResult { output, warnings } = result;
            ctx.warn(warnings);
            let offset = output
                .into_shape()
                .ok_or_else(|| "Offset Solid task returned no shape".to_owned())?;
            let new_face_count = offset.brep().faces().count();
            let face_origins = vec![Some(node.id.to_owned()); new_face_count];
            bodies.push(crate::BodyInstance {
                body: offset,
                placement: nodecraft_exact::Placement::identity(),
                realized: Default::default(),
                source: None,
                source_body: 0,
                name: source_inst.and_then(|u| u.name.clone()),
                color: source_inst.and_then(|u| u.color),
                material: source_inst.and_then(|u| u.material),
                provenance: source_inst.map(|u| u.provenance.clone()).unwrap_or_default(),
                face_origins,
            });
        }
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

    fn box_offset_request(distance: f64, suppressed: bool) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["box", "offset"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "box",
                    "type": "primitive",
                    "cache": {"key": "box"},
                    "values": {"primitiveType": "box", "length": 10.0, "width": 10.0, "height": 10.0}
                },
                {
                    "id": "offset",
                    "type": "offsetsolid",
                    "cache": {"key": "offset"},
                    "suppressed": suppressed,
                    "values": {"distance": distance}
                }
            ],
            "connections": [
                {"from": "box", "to": "offset", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("offset solid request")
    }

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("brep record");
        nodecraft_step::record_volume(&record).expect("brep volume")
    }

    #[test]
    fn registry_routes_offset_solid() {
        let builtin = crate::nodes::find("offsetsolid").expect("offsetsolid registered");
        assert_eq!(builtin.node_types(), &["offsetsolid"]);
        let values = serde_json::json!({"distance": 1.0});
        let view = crate::nodes::NodeView::new("offset", "offsetsolid", &values, false);
        assert_eq!(builtin.exact_weight(view), 2);
        assert_eq!(
            builtin.body_layout(view, &[("shape", vec!["box".to_owned()])]),
            Some(vec!["box".to_owned()]),
        );
    }

    #[test]
    fn offsets_ten_mm_box_by_one_mm_to_twelve_mm_cube() {
        let output =
            crate::evaluate_exact(box_offset_request(1.0, false), crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let offset_part = output.exact_parts.get("offset").expect("offset exact part");
        assert_eq!(offset_part.bodies.len(), 1);
        let brep = &offset_part.bodies[0].brep;
        let vol = volume(brep);
        assert!((vol - 1728.0).abs() < 1.0, "expected 12x12x12 volume ~1728 mm^3, got {vol}",);
        let record = nodecraft_step::record_of_brep(brep).expect("offset record");
        let (min, max) = nodecraft_step::record_bounds(&record).expect("offset bounds");
        for axis in 0..3 {
            let span = max[axis] - min[axis];
            assert!(
                (span - 12.0).abs() < 1.0e-3,
                "axis {axis} span {span} should be ~12.0 (bounds {min:?}..{max:?})",
            );
        }
    }

    #[test]
    fn zero_distance_passes_shape_through_unchanged() {
        let output =
            crate::evaluate_exact(box_offset_request(0.0, false), crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let box_part = output.exact_parts.get("box").expect("box exact part");
        let offset_part = output.exact_parts.get("offset").expect("offset exact part");
        let before = volume(&box_part.bodies[0].brep);
        let after = volume(&offset_part.bodies[0].brep);
        assert!((after - before).abs() < 1.0e-6, "zero-offset volume {after} vs {before}");
    }
}
