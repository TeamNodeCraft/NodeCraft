//! Offset Faces: move selected faces of an exact Part, either along their
//! normals (`mode` "normal") or by a vector in world space (`mode`
//! "direction").
//!
//! The normal move stays `node_task::ExactNodeTask::OffsetFaces`
//! (`OpsSession::offset_faces_body`). The direction move is the kernel's
//! `scx_offset::direct::move_faces`, wrapped here as a custom task. This module
//! owns the node-shaped parts: the shape input, the no-faces pass-through, the
//! `face:N` / `body:B:face:N` per-body filtering, the suppressed/source
//! pass-through and the display body layout. Both modes share that loop.

use super::{BuiltinNode, NodeView, PartEval};
use crate::kernel_pool::Kernel;
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex, contract_number, contract_text, contract_vec3};
use nodecraft_solidcore::scx_brep::FaceId;
use nodecraft_solidcore::scx_num::vector3d::Vec3;
use nodecraft_solidcore::{Brep, SolidBody};

/// Registered for the `offsetfaces` contract id.
pub(crate) struct OffsetFaces;

/// How the picked faces move (the node's `mode` setting).
#[derive(Clone, Copy)]
enum Move {
    /// Each face moves along its normal by this distance (mm).
    Normals(f64),
    /// Each face moves by this vector (mm, world space).
    Direction([f64; 3]),
}

/// The task that moves `faces` of `body` by `by`.
fn offset_task(by: Move, body: SolidBody, faces: Vec<usize>) -> ExactNodeTask {
    match by {
        Move::Normals(distance) => ExactNodeTask::OffsetFaces { body, faces, distance },
        Move::Direction(vector) => ExactNodeTask::custom(move |kernel| {
            let brep = move_faces_body(kernel, &body, &faces, vector)?;
            Ok(TaskResult { output: NodeOutput::Shape(SolidBody::new(brep)), warnings: Vec::new() })
        }),
    }
}

/// Move `faces` (indices into `body`'s faces) by `vector`, the kernel's direct
/// move: the body is closed around the moved faces. A zero vector returns the
/// body unchanged. The input is proved first, as for the normal offset.
fn move_faces_body(
    kernel: &mut Kernel,
    body: &SolidBody,
    faces: &[usize],
    vector: [f64; 3],
) -> Result<Brep, String> {
    if vector == [0.0; 3] {
        return Ok(body.brep().clone());
    }
    body.prove().map_err(|error| format!("Offset Faces: {error}"))?;
    let brep = body.brep();
    let face_ids: Vec<FaceId> = brep.faces().map(|face| face.id()).collect();
    let mut ids = Vec::with_capacity(faces.len());
    for &index in faces {
        let face = *face_ids
            .get(index)
            .ok_or_else(|| format!("Offset Faces: face {index} does not exist"))?;
        ids.push(face);
    }
    let motion = scx_local::Motion::Translate(Vec3::new(vector[0], vector[1], vector[2]));
    let done = kernel
        .with_cx(|cx| scx_offset::direct::move_faces(brep.inner(), &ids, motion, cx))
        .map_err(|error| format!("Offset Faces: {error}"))?;
    Ok(brep.carry_changes(done.body, &done.changes, &[]))
}

impl BuiltinNode for OffsetFaces {
    fn node_types(&self) -> &'static [&'static str] {
        &["offsetfaces"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Offset Faces has no shape input".into());
        };
        let solids = source.realized_bodies()?;
        let selected = super::selected_body_faces("Offset Faces", node.values, ctx, &source)?;
        // No selected faces is a pass-through, not a zero-distance offset.
        let Some(selected) = super::treated(selected) else {
            return Ok((*source).clone());
        };
        let by = match contract_text("offsetfaces", node.values, "mode").as_ref() {
            "normal" => Move::Normals(contract_number("offsetfaces", node.values, "distance")),
            "direction" => Move::Direction(contract_vec3("offsetfaces", node.values, "move")),
            other => {
                return Err(format!(
                    "Offset Faces: unknown mode {other:?}; expected \"normal\" or \"direction\""
                ));
            }
        };
        let mut bodies = Vec::with_capacity(solids.len());
        for (index, (body, faces)) in solids.into_iter().zip(selected).enumerate() {
            let source_inst = source.bodies.get(index);
            if faces.is_empty() {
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
            let modified_faces = faces.clone();
            let result = ctx.execute_warned(offset_task(by, body, faces))?;
            let crate::node_task::TaskResult { output, warnings } = result;
            ctx.warn(warnings);
            let offset = output
                .into_shape()
                .ok_or_else(|| "Offset Faces task returned no shape".to_owned())?;
            let new_face_count = offset.brep().faces().count();
            let mut face_origins = source_inst
                .map(|u| crate::inherited_face_origins(&u.face_origins, new_face_count, node.id))
                .unwrap_or_default();
            for face_idx in modified_faces {
                if let Some(slot) = face_origins.get_mut(face_idx) {
                    *slot = Some(node.id.to_owned());
                }
            }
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
        // Offset Faces had no workload arm before the port; the engine's
        // default feature weight is 2.
        2
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        // Offset Faces is a shape modifier: suppressing it passes the shape
        // through instead of turning it into a generator.
        index.first_incoming_any(&node.id, &["shape", "profile"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        // Every source body survives in order: edited bodies are replaced in
        // place, and a body with no matching face reference is unchanged.
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use nodecraft_protocol::Request;
    use nodecraft_solidcore::Brep;
    use nodecraft_solidcore::scx_surface::Surface;

    use crate::Part;
    use crate::nodes::testing;

    fn link(from: &str, to: &str) -> serde_json::Value {
        serde_json::json!({"from": from, "to": to, "in": "shape", "out": "shape"})
    }

    fn single_box_request(faces: serde_json::Value, suppressed: bool) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["box", "offset"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "box", "type": "primitive", "cache": {"key": "box"},
                 "values": {"primitiveType": "box", "length": 20, "width": 20, "height": 20}},
                {"id": "offset", "type": "offsetfaces", "cache": {"key": "offset"},
                 "suppressed": suppressed,
                 "values": {"distance": 2.0, "faces": faces}}
            ],
            "connections": [link("box", "offset")]
        }))
        .expect("offset faces request")
    }

    fn two_box_request(faces: serde_json::Value) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 2, "targets": ["part", "offset"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "big", "type": "primitive", "cache": {"key": "big"},
                 "values": {"primitiveType": "box", "length": 20, "width": 20, "height": 20}},
                {"id": "small", "type": "primitive", "cache": {"key": "small"},
                 "values": {"primitiveType": "box", "length": 10, "width": 10, "height": 10}},
                {"id": "move", "type": "translate", "cache": {"key": "move"},
                 "values": {"x": 30.0}},
                {"id": "part", "type": "combine", "cache": {"key": "part"}, "values": {}},
                {"id": "offset", "type": "offsetfaces", "cache": {"key": "offset"},
                 "values": {"distance": 2.0, "faces": faces}}
            ],
            "connections": [
                link("big", "part"),
                link("small", "move"),
                link("move", "part"),
                link("part", "offset")
            ]
        }))
        .expect("offset faces request")
    }

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("brep record");
        nodecraft_step::record_volume(&record).expect("brep volume")
    }

    /// Removing the registry entry makes the engine reject `offsetfaces`, so
    /// this test is the entry's fail proof. It also pins the moved cost.
    #[test]
    fn registry_routes_offset_faces() {
        let builtin = crate::nodes::find("offsetfaces").expect("offset faces registered");
        assert_eq!(builtin.node_types(), &["offsetfaces"]);
        let values = serde_json::Value::Null;
        assert_eq!(
            builtin.exact_weight(crate::nodes::NodeView::new("o", "offsetfaces", &values, false)),
            2
        );
    }

    /// No selected faces passes the source Part through unchanged.
    #[test]
    fn no_faces_passes_the_source_part_through() {
        let output = crate::evaluate_exact(
            single_box_request(serde_json::json!([]), false),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let box_part = output.exact_parts.get("box").expect("box exact part");
        let offset_part = output.exact_parts.get("offset").expect("offset exact part");
        assert_eq!(offset_part.bodies.len(), 1);
        let before = volume(&box_part.bodies[0].brep);
        let after = volume(&offset_part.bodies[0].brep);
        assert!((after - before).abs() < 1.0e-6, "pass-through volume {after} vs {before}");
    }

    /// Regression for the reviewer's decision: a suppressed Offset Faces is a
    /// shape modifier, so it passes its input Part through. Before the port it
    /// had no `suppression_source` arm and became an empty Part.
    #[test]
    fn suppressed_offset_faces_passes_the_source_part_through() {
        let output = crate::evaluate_exact(
            single_box_request(serde_json::json!([{"id": "body:0:face:1"}]), true),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let box_part = output.exact_parts.get("box").expect("box exact part");
        let offset_part = output.exact_parts.get("offset").expect("offset exact part");
        assert_eq!(
            offset_part.bodies.len(),
            1,
            "a suppressed shape modifier must not become an empty Part",
        );
        let before = volume(&box_part.bodies[0].brep);
        let after = volume(&offset_part.bodies[0].brep);
        assert!((after - before).abs() < 1.0e-6, "suppressed volume {after} vs {before}");
    }

    /// A body-scoped reference edits only that body; the other bodies pass
    /// through in order.
    #[test]
    fn body_scoped_face_references_are_filtered_per_body() {
        let closed = crate::evaluate_exact(
            two_box_request(serde_json::json!([])),
            crate::EngineCache::new(),
            None,
        );
        let opened = crate::evaluate_exact(
            two_box_request(serde_json::json!([{"id": "body:1:face:1"}])),
            crate::EngineCache::new(),
            None,
        );
        assert!(closed.response.node_errors.is_empty(), "{:?}", closed.response.node_errors);
        assert!(opened.response.node_errors.is_empty(), "{:?}", opened.response.node_errors);
        let closed = closed.exact_parts.get("offset").expect("closed part");
        let opened = opened.exact_parts.get("offset").expect("opened part");
        assert_eq!(opened.bodies.len(), 2, "both source bodies survive");
        let closed_first = volume(&closed.bodies[0].brep);
        let opened_first = volume(&opened.bodies[0].brep);
        assert!(
            (closed_first - opened_first).abs() < 1.0e-6,
            "body 0 must not be offset: {closed_first} vs {opened_first}"
        );
        let closed_second = volume(&closed.bodies[1].brep);
        let opened_second = volume(&opened.bodies[1].brep);
        assert!(
            (closed_second - opened_second).abs() > 1.0,
            "body 1 must be offset: {closed_second} vs {opened_second}"
        );
    }

    /// The node keeps the source display layout: it replaces bodies in place,
    /// it does not add or remove them. Before the port it had no `body_layout`
    /// arm and the session could not reproduce the layout.
    #[test]
    fn body_layout_is_the_source_layout() {
        let builtin = crate::nodes::find("offsetfaces").expect("offset faces registered");
        let values = serde_json::json!({"faces": [{"id": "face:1"}]});
        let view = crate::nodes::NodeView::new("offset", "offsetfaces", &values, false);
        assert_eq!(
            builtin.body_layout(view, &[("shape", vec!["big".to_owned(), "small".to_owned()])]),
            Some(vec!["big".to_owned(), "small".to_owned()]),
        );
    }

    /// Offset Faces shares the Shell face-reference resolver: a malformed body
    /// prefix or a non-list `faces` value is an error, not a skipped entry or a
    /// silent pass-through.
    #[test]
    fn malformed_face_references_are_errors_not_silent_passes() {
        for (case, faces, expected) in [
            ("malformed body", serde_json::json!([{"id": "body:x:face:1"}]), "body:x:face:1"),
            ("faces is not a list", serde_json::json!({"id": "face:0"}), "list"),
        ] {
            let output = crate::evaluate_exact(
                single_box_request(faces, false),
                crate::EngineCache::new(),
                None,
            );
            let error = output.response.node_errors.get("offset").cloned().unwrap_or_default();
            assert!(!error.is_empty(), "{case}: no node error");
            assert!(error.contains(expected), "{case}: {error}");
        }
    }

    /// The index of the face whose outward normal is `want`.
    fn face_with_normal(brep: &Brep, want: [f64; 3]) -> usize {
        brep.faces()
            .position(|face| {
                let (_, normal, _) =
                    crate::nodes::plane::surface_point_and_normal(face, None, 0.0, 0.0)
                        .expect("face normal");
                (0..3).all(|axis| (normal[axis] - want[axis]).abs() < 1.0e-9)
            })
            .expect("a face with that normal")
    }

    /// Offset Faces in `direction` mode on one face of `part`.
    fn move_face(part: &Arc<Part>, face: usize, by: [f64; 3]) -> Result<Part, String> {
        testing::run(
            "offsetfaces",
            serde_json::json!({"mode": "direction", "move": by, "faces": [{"id": format!("face:{face}")}]}),
            &[("shape", part)],
        )
        .part
    }

    /// A 20 x 20 x 10 mm block with a 6 mm hole through it, its axis at (10, 10).
    fn holed_block() -> Arc<Part> {
        let block = testing::block([0.0; 3], [20.0, 20.0, 10.0]);
        let cylinder = testing::run(
            "primitive",
            serde_json::json!({"primitiveType": "cylinder", "radius": 3.0, "height": 20.0}),
            &[],
        )
        .part
        .expect("cylinder");
        let placed = testing::run(
            "translate",
            serde_json::json!({"pos": [10.0, 10.0, 0.0]}),
            &[("shape", &Arc::new(cylinder))],
        )
        .part
        .expect("place cylinder");
        let holed = testing::run(
            "boolean",
            serde_json::json!({"mode": "subtract"}),
            &[("a", &block), ("b", &Arc::new(placed))],
        )
        .part
        .expect("hole the block");
        Arc::new(holed)
    }

    /// Moving the top of a 10 mm cube up by 5 mm adds a 10 x 10 x 5 slab: 1500 mm³.
    #[test]
    fn direction_move_raises_the_top_face() {
        let block = testing::block([0.0; 3], [10.0; 3]);
        let top = face_with_normal(&testing::body(&block), [0.0, 0.0, 1.0]);
        let part = move_face(&block, top, [0.0, 0.0, 5.0]).expect("raise the top");
        testing::close(testing::volume(&testing::body(&part)), 1500.0, 1.0e-6);
    }

    /// Moving the +X face of a 10 mm cube out by 3 mm adds a 3 x 10 x 10 slab: 1300 mm³.
    #[test]
    fn direction_move_of_a_side_face_adds_its_travel() {
        let block = testing::block([0.0; 3], [10.0; 3]);
        let side = face_with_normal(&testing::body(&block), [1.0, 0.0, 0.0]);
        let part = move_face(&block, side, [3.0, 0.0, 0.0]).expect("push the +X face");
        testing::close(testing::volume(&testing::body(&part)), 1300.0, 1.0e-6);
    }

    /// Moving the hole's wall sideways keeps the block's volume (the hole only moves) and
    /// moves its axis by the same vector: 4000 - 9 pi * 10 mm³, axis at x = 12.
    #[test]
    fn direction_move_of_a_hole_wall_moves_the_hole() {
        let holed = holed_block();
        let brep = testing::body(&holed);
        let wall = brep
            .faces()
            .position(|face| matches!(face.surface(), Surface::Cylinder(_)))
            .expect("hole wall");
        let before = testing::volume(&brep);
        testing::close(before, 4000.0 - 90.0 * std::f64::consts::PI, 1.0e-3);
        let part = move_face(&holed, wall, [2.0, 0.0, 0.0]).expect("move the hole wall");
        let moved = testing::body(&part);
        testing::close(testing::volume(&moved), before, 1.0e-6);
        let axis = moved
            .faces()
            .find_map(|face| match face.surface() {
                Surface::Cylinder(cylinder) => {
                    Some(crate::nodes::plane::p3(cylinder.frame().origin()))
                }
                _ => None,
            })
            .expect("moved hole wall");
        testing::close(axis[0], 12.0, 1.0e-6);
        testing::close(axis[1], 10.0, 1.0e-6);
    }

    /// Normal mode is unchanged: the top of a 10 mm cube offset by 5 mm is 1500 mm³.
    #[test]
    fn normal_mode_offset_is_unchanged() {
        let block = testing::block([0.0; 3], [10.0; 3]);
        let top = face_with_normal(&testing::body(&block), [0.0, 0.0, 1.0]);
        let part = testing::run(
            "offsetfaces",
            serde_json::json!({"mode": "normal", "distance": 5.0, "faces": [{"id": format!("face:{top}")}]}),
            &[("shape", &block)],
        )
        .part
        .expect("normal offset");
        testing::close(testing::volume(&testing::body(&part)), 1500.0, 1.0e-6);
    }

    /// A zero vector passes the body through unchanged: 1000 mm³.
    #[test]
    fn zero_direction_passes_the_body_through() {
        let block = testing::block([0.0; 3], [10.0; 3]);
        let top = face_with_normal(&testing::body(&block), [0.0, 0.0, 1.0]);
        let part = move_face(&block, top, [0.0; 3]).expect("zero move");
        testing::close(testing::volume(&testing::body(&part)), 1000.0, 1.0e-6);
    }

    /// A mode that is neither "normal" nor "direction" is an error, not a silent default.
    #[test]
    fn unknown_mode_is_an_error() {
        let block = testing::block([0.0; 3], [10.0; 3]);
        let error = testing::run(
            "offsetfaces",
            serde_json::json!({"mode": "sideways", "faces": [{"id": "face:0"}]}),
            &[("shape", &block)],
        )
        .part
        .expect_err("unknown mode");
        assert!(error.contains("unknown mode"), "{error}");
    }
    /// A top face moved sideways in its plane shears the block: the side walls tilt
    /// (they are not extended) and the volume stays base area x height, 10 x 10 x 10 = 1000 mm³.
    /// The body stays one solid of six faces.
    #[test]
    fn direction_move_of_top_face_sideways_shears_the_block() {
        let block = testing::block([0.0; 3], [10.0; 3]);
        let top = face_with_normal(&testing::body(&block), [0.0, 0.0, 1.0]);
        let part = move_face(&block, top, [2.0, 0.0, 0.0]).expect("shear the top sideways");
        let brep = testing::body(&part);
        assert!(brep.is_solid(), "the sheared block is still a solid");
        assert_eq!(brep.faces().count(), 6, "walls tilt; no face is added or lost");
        testing::close(testing::volume(&brep), 1000.0, 1.0e-6);
    }

    /// Moving the top up 5 mm and sideways 2 mm: the sheared block has base 100 mm² and
    /// height 15 mm, so 1500 mm³.
    #[test]
    fn direction_move_of_top_face_up_and_sideways_shears_the_block() {
        let block = testing::block([0.0; 3], [10.0; 3]);
        let top = face_with_normal(&testing::body(&block), [0.0, 0.0, 1.0]);
        let part = move_face(&block, top, [2.0, 0.0, 5.0]).expect("shear the top");
        testing::close(testing::volume(&testing::body(&part)), 1500.0, 1.0e-6);
    }
}
