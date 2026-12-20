//! Split: split a solid by a plane or tool sheet, or imprint tool edges.

use nodecraft_solidcore::SolidBody;
use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::scx_surface::{Plane, Surface};

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex};

/// Registered for the `split` contract id.
pub(crate) struct Split;

fn world_split_plane(plane: &str, offset: f64) -> Result<Plane, String> {
    let (origin, normal, ref_x) = match plane {
        "xy" => (Point3::new(0.0, 0.0, offset), Vec3::Z, Vec3::X),
        "yz" => (Point3::new(offset, 0.0, 0.0), Vec3::X, Vec3::Y),
        "xz" => (Point3::new(0.0, offset, 0.0), Vec3::Y, Vec3::Z),
        other => return Err(format!("Split: unknown plane '{other}'")),
    };
    let frame = Frame::new(origin, normal, ref_x)
        .ok_or_else(|| format!("Split: degenerate plane frame for '{plane}'"))?;
    Ok(Plane::new(frame))
}

impl BuiltinNode for Split {
    fn node_types(&self) -> &'static [&'static str] {
        &["split"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Split has no shape input".into());
        };
        let tool_part = ctx.input_part(&["tool"])?;

        let mode = crate::contract_text("split", node.values, "mode").to_ascii_lowercase();
        if !matches!(mode.as_str(), "both" | "positive" | "negative" | "imprint") {
            return Err(format!("Split: unknown mode '{mode}'"));
        }
        let plane_name = crate::contract_text("split", node.values, "plane").to_ascii_lowercase();
        let offset = crate::contract_number("split", node.values, "offset");

        let mut merged_provenance =
            crate::merge_provenances(source.bodies.iter().map(|b| b.provenance.as_slice()));
        if let Some(tool) = &tool_part {
            for body in &tool.bodies {
                for id in &body.provenance {
                    crate::push_provenance(&mut merged_provenance, id);
                }
            }
        }
        let solids = source.realized_bodies()?;
        let tool_bodies = match tool_part {
            Some(part) => part.realized_bodies()?,
            None => Vec::new(),
        };

        if mode == "imprint" && tool_bodies.is_empty() {
            return Err("Split in Imprint mode requires a tool input".into());
        }

        if solids.is_empty() {
            return Ok(Part::empty());
        }

        let split_plane = if mode != "imprint" && tool_bodies.is_empty() {
            if let Some(p) = ctx.input_part(&["plane"])?.as_deref().and_then(Part::datum_plane) {
                let frame = Frame::new(
                    Point3::new(p.origin[0], p.origin[1], p.origin[2]),
                    Vec3::new(p.normal[0], p.normal[1], p.normal[2]),
                    Vec3::new(p.x[0], p.x[1], p.x[2]),
                )
                .ok_or_else(|| "Split: degenerate datum plane input".to_owned())?;
                Some(Plane::new(frame))
            } else {
                Some(world_split_plane(&plane_name, offset)?)
            }
        } else {
            None
        };

        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let mut result_bodies = Vec::new();
            if mode == "imprint" {
                for body in solids {
                    let mut current = body.brep().clone();
                    for tool in &tool_bodies {
                        let done = kernel
                            .with_cx(|cx| {
                                scx_boolean::imprint(
                                    current.inner(),
                                    tool.brep().inner(),
                                    scx_boolean::Imprint::EdgesAndFaces,
                                    cx,
                                )
                            })
                            .map_err(|error| format!("Split imprint failed: {error}"))?;
                        current = current.carry_changes(done.body, &done.changes, &[tool.brep()]);
                    }
                    result_bodies.push(SolidBody::new(current));
                }
            } else {
                let doc = nodecraft_solidcore::default_document();
                let surface = split_plane.map(Surface::Plane);
                let tool = if let Some(tool_body) = tool_bodies.first() {
                    let first_face = tool_body
                        .brep()
                        .faces()
                        .next()
                        .map(|face| face.id())
                        .ok_or_else(|| "Split tool has no faces".to_owned())?;
                    scx_boolean::Tool::Sheet { sheet: tool_body.brep().inner(), facing: first_face }
                } else {
                    let surface = surface
                        .as_ref()
                        .ok_or_else(|| "Split: missing plane surface".to_owned())?;
                    scx_boolean::Tool::Surface(surface)
                };

                let keep_front = matches!(mode.as_str(), "both" | "positive");
                let keep_back = matches!(mode.as_str(), "both" | "negative");

                for body in solids {
                    let sides = kernel
                        .with_cx(|cx| scx_boolean::split(body.brep().inner(), &tool, cx))
                        .map_err(|error| format!("Split failed: {error}"))?;
                    let cellular =
                        body.brep().carry_changes(sides.done.body, &sides.done.changes, &[]);

                    if keep_front && !sides.front.is_empty() {
                        let (front_raw, front_changes) = cellular
                            .inner()
                            .part(&sides.front, &doc)
                            .map_err(|error| format!("Split front extraction failed: {error}"))?;
                        let front = cellular.carry_changes(front_raw, &front_changes, &[]);
                        result_bodies.push(SolidBody::new(front));
                    }
                    if keep_back && !sides.back.is_empty() {
                        let (back_raw, back_changes) = cellular
                            .inner()
                            .part(&sides.back, &doc)
                            .map_err(|error| format!("Split back extraction failed: {error}"))?;
                        let back = cellular.carry_changes(back_raw, &back_changes, &[]);
                        result_bodies.push(SolidBody::new(back));
                    }
                }
            }
            Ok(TaskResult::from(NodeOutput::Shapes(result_bodies)))
        }))?;

        ctx.warn(result.warnings);
        let shapes = result
            .output
            .into_shapes()
            .ok_or_else(|| "Split task returned no shapes".to_owned())?;
        Ok(Part::from_bodies(shapes).with_provenance(merged_provenance))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        4
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "profile"]).map(|link| link.from.clone())
    }
}

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("brep record");
        nodecraft_step::record_volume(&record).expect("brep volume")
    }

    fn z_bounds(brep: &nodecraft_solidcore::Brep) -> (f64, f64) {
        let (min, max) = brep.bounds().expect("brep bounds");
        (min[2], max[2])
    }

    fn plane_split_request(mode: &str, plane: &str, offset: f64, suppressed: bool) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["box", "split"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "box", "type": "primitive", "cache": {"key": "box"},
                 "values": {"primitiveType": "box", "length": 20, "width": 20, "height": 20}},
                {"id": "split", "type": "split", "cache": {"key": "split"},
                 "suppressed": suppressed,
                 "values": {"mode": mode, "plane": plane, "offset": offset}}
            ],
            "connections": [
                {"from": "box", "to": "split", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("split request")
    }

    #[test]
    fn registry_routes_split() {
        let builtin = crate::nodes::find("split").expect("split registered");
        assert_eq!(builtin.node_types(), &["split"]);
        let values = serde_json::Value::Null;
        assert_eq!(
            builtin.exact_weight(crate::nodes::NodeView::new("s", "split", &values, false)),
            4
        );
    }

    #[test]
    fn split_box_both_mode_produces_two_equal_halves() {
        let output = crate::evaluate_exact(
            plane_split_request("both", "xy", 0.0, false),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let split_part = output.exact_parts.get("split").expect("split exact part");
        assert_eq!(split_part.bodies.len(), 2, "both mode must yield 2 bodies");
        for (i, body) in split_part.bodies.iter().enumerate() {
            let vol = volume(&body.brep);
            assert!((vol - 4000.0).abs() < 1.0e-3, "body {i} volume {vol} != 4000");
        }
    }

    #[test]
    fn split_box_positive_and_negative_keep_expected_halves() {
        let pos_out = crate::evaluate_exact(
            plane_split_request("positive", "xy", 0.0, false),
            crate::EngineCache::new(),
            None,
        );
        assert!(pos_out.response.node_errors.is_empty(), "{:?}", pos_out.response.node_errors);
        let pos_part = pos_out.exact_parts.get("split").expect("positive split part");
        assert_eq!(pos_part.bodies.len(), 1);
        let pos_vol = volume(&pos_part.bodies[0].brep);
        assert!((pos_vol - 4000.0).abs() < 1.0e-3, "positive volume {pos_vol} != 4000");
        let (pos_zmin, pos_zmax) = z_bounds(&pos_part.bodies[0].brep);
        assert!(
            pos_zmin.abs() < 1.0e-3 && (pos_zmax - 10.0).abs() < 1.0e-3,
            "pos z: ({pos_zmin}, {pos_zmax})"
        );

        let neg_out = crate::evaluate_exact(
            plane_split_request("negative", "xy", 0.0, false),
            crate::EngineCache::new(),
            None,
        );
        assert!(neg_out.response.node_errors.is_empty(), "{:?}", neg_out.response.node_errors);
        let neg_part = neg_out.exact_parts.get("split").expect("negative split part");
        assert_eq!(neg_part.bodies.len(), 1);
        let neg_vol = volume(&neg_part.bodies[0].brep);
        assert!((neg_vol - 4000.0).abs() < 1.0e-3, "negative volume {neg_vol} != 4000");
        let (neg_zmin, neg_zmax) = z_bounds(&neg_part.bodies[0].brep);
        assert!(
            (neg_zmin + 10.0).abs() < 1.0e-3 && neg_zmax.abs() < 1.0e-3,
            "neg z: ({neg_zmin}, {neg_zmax})"
        );
    }

    #[test]
    fn split_imprint_mode_preserves_volume_and_splits_faces() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 2, "targets": ["box", "split"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "box", "type": "primitive", "cache": {"key": "box"},
                 "values": {"primitiveType": "box", "length": 20, "width": 20, "height": 20}},
                {"id": "tool_box", "type": "primitive", "cache": {"key": "tool_box"},
                 "values": {"primitiveType": "box", "length": 10, "width": 10, "height": 10}},
                {"id": "tool_move", "type": "translate", "cache": {"key": "tool_move"},
                 "values": {"z": 10.0}},
                {"id": "split", "type": "split", "cache": {"key": "split"},
                 "values": {"mode": "imprint"}}
            ],
            "connections": [
                {"from": "box", "to": "split", "in": "shape", "out": "shape"},
                {"from": "tool_box", "to": "tool_move", "in": "shape", "out": "shape"},
                {"from": "tool_move", "to": "split", "in": "tool", "out": "shape"}
            ]
        }))
        .expect("imprint request");

        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let box_part = output.exact_parts.get("box").expect("box part");
        let split_part = output.exact_parts.get("split").expect("split part");
        assert_eq!(split_part.bodies.len(), 1);
        let before_vol = volume(&box_part.bodies[0].brep);
        let after_vol = volume(&split_part.bodies[0].brep);
        assert!(
            (after_vol - before_vol).abs() < 1.0e-3,
            "imprint volume {after_vol} vs {before_vol}"
        );
        let before_faces = box_part.bodies[0].brep.faces().count();
        let after_faces = split_part.bodies[0].brep.faces().count();
        assert!(
            after_faces > before_faces,
            "imprint should split faces: before={before_faces}, after={after_faces}"
        );
    }

    #[test]
    fn split_imprint_without_tool_is_an_error() {
        let output = crate::evaluate_exact(
            plane_split_request("imprint", "xy", 0.0, false),
            crate::EngineCache::new(),
            None,
        );
        let error = output.response.node_errors.get("split").cloned().unwrap_or_default();
        assert!(error.contains("tool"), "expected tool error, got: {error}");
    }

    #[test]
    fn suppressed_split_passes_source_part_through() {
        let output = crate::evaluate_exact(
            plane_split_request("both", "xy", 0.0, true),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let box_part = output.exact_parts.get("box").expect("box part");
        let split_part = output.exact_parts.get("split").expect("split part");
        assert_eq!(split_part.bodies.len(), 1);
        let before = volume(&box_part.bodies[0].brep);
        let after = volume(&split_part.bodies[0].brep);
        assert!((after - before).abs() < 1.0e-6, "suppressed volume {after} vs {before}");
    }

    #[test]
    fn missing_shape_is_an_error() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 3, "targets": ["split"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "split", "type": "split", "cache": {"key": "split"},
                 "values": {"mode": "both", "plane": "xy", "offset": 0.0}}
            ],
            "connections": []
        }))
        .expect("missing shape request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        let error = output.response.node_errors.get("split").cloned().unwrap_or_default();
        assert!(!error.is_empty(), "missing shape must produce a node error");
    }
}
