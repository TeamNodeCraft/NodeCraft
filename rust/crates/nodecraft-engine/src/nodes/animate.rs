//! Strictly-realtime animation nodes (`time`, `wave`, `keyframe`, `sceneTransform`,
//! `animjoint`).
//!
//! These nodes NEVER trigger B-rep rebuilds or re-tessellation during playback:
//! - Driver nodes (`time`, `wave`, `keyframe`) evaluate to an empty `Part` in
//!   the CAD engine; their scalar channels are evaluated on the dedicated
//!   realtime animation thread.
//! - `sceneTransform` passes its incoming `Part` through unchanged and stamps
//!   its node ID into body provenance so the animation thread can drive GPU
//!   instance matrices directly.
//! - `animjoint` performs only the rest-pose frame mate (`parentFrame *
//!   childFrame^-1`) on `child` bodies and stamps `<node_id>:child` into child
//!   body provenance; all dynamic rotation/translation runs strictly on the
//!   realtime animation thread.

use super::frame::{apply_rigid_affine, frame_to_affine, world_xy_plane};
use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex};

/// Provenance tag suffix used to mark articulated child bodies of an `animjoint`.
pub const ANIM_JOINT_CHILD_SUFFIX: &str = ":child";

/// Driver nodes (`time`, `wave`, `keyframe`) produce no CAD geometry.
pub(crate) struct AnimDriverNode;

impl BuiltinNode for AnimDriverNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["time", "wave", "keyframe"]
    }

    fn evaluate(&self, _node: NodeView<'_>, _ctx: &mut dyn PartEval) -> Result<Part, String> {
        Ok(Part::empty())
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        0
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
        None
    }
}

/// Strictly-realtime scene-graph transform passthrough (`sceneTransform`).
pub(crate) struct SceneTransformNode;

impl BuiltinNode for SceneTransformNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["sceneTransform"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(input) = ctx.input_part(&["shape"])? else {
            return Err("Animate Transform requires a shape input.".into());
        };
        let mut out = input.as_ref().clone();
        out.stamp_node(node.id);
        Ok(out)
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        0
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }
}

/// Strictly-realtime kinematic joint (`animjoint`).
pub(crate) struct AnimJointNode;

impl BuiltinNode for AnimJointNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["animjoint"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(child) = ctx.input_part(&["child"])? else {
            return Err("Animate Joint requires a child input.".into());
        };
        let parent = ctx.input_part(&["parent"])?;
        let parent_frame = ctx
            .input_part(&["parentFrame"])?
            .as_deref()
            .and_then(Part::datum_plane)
            .unwrap_or_else(world_xy_plane);
        let child_frame = ctx
            .input_part(&["childFrame"])?
            .as_deref()
            .and_then(Part::datum_plane)
            .unwrap_or_else(world_xy_plane);

        // Apply only the rest-pose frame alignment in the CAD graph; all live
        // angle/travel articulation runs strictly on the realtime animation thread.
        let rest_mate =
            frame_to_affine(parent_frame).compose(frame_to_affine(child_frame).inverse());
        let mut mated_child = apply_rigid_affine(child.as_ref(), rest_mate);
        let child_tag = format!("{}{ANIM_JOINT_CHILD_SUFFIX}", node.id);
        mated_child.stamp_node(&child_tag);

        let mut bodies = Vec::new();
        let mut sketches = Vec::new();
        let mut datums = Vec::new();
        if let Some(parent_part) = parent {
            bodies.extend(parent_part.bodies.clone());
            sketches.extend(parent_part.sketches.clone());
            datums.extend(parent_part.datums.clone());
        }
        bodies.extend(mated_child.bodies);
        sketches.extend(mated_child.sketches);
        datums.extend(mated_child.datums);
        Ok(Part { bodies, sketches, datums })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        0
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["child", "parent"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        let mut layout = Vec::new();
        if let Some(parent) = super::input_layout(inputs, "parent") {
            layout.extend(parent.iter().cloned());
        }
        if let Some(child) = super::input_layout(inputs, "child") {
            layout.extend(child.iter().cloned());
        }
        Some(layout)
    }
}

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;

    use crate::{EngineCache, evaluate_exact};

    #[test]
    fn anim_driver_nodes_evaluate_to_empty_without_errors() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["t", "w", "k"],
            "nodes": [
                {"id": "t", "type": "time", "values": {"duration": 4.0}},
                {"id": "w", "type": "wave", "values": {"waveform": "sine", "amplitude": 45.0}},
                {"id": "k", "type": "keyframe", "values": {"keyframes": "0:0, 2:90, 4:0"}}
            ],
            "connections": [
                {"from": "t", "to": "w", "in": "time", "out": "time"},
                {"from": "t", "to": "k", "in": "time", "out": "time"}
            ]
        }))
        .expect("valid request");
        let cache = EngineCache::default();
        let output = evaluate_exact(request, cache, None);
        assert!(
            output.response.node_errors.is_empty(),
            "errors: {:?}",
            output.response.node_errors
        );
    }

    #[test]
    fn scene_transform_and_anim_joint_preserve_bodies_and_stamp_provenance() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 2,
            "targets": ["aj"],
            "nodes": [
                {"id": "base", "type": "primitive", "cache": {"key": "base"}, "values": {"primitiveType": "box", "length": 20, "width": 20, "height": 10}},
                {"id": "arm", "type": "primitive", "cache": {"key": "arm"}, "values": {"primitiveType": "box", "length": 40, "width": 8, "height": 8}},
                {"id": "st", "type": "sceneTransform", "cache": {"key": "st"}, "values": {"driveChannel": "rz"}},
                {"id": "aj", "type": "animjoint", "cache": {"key": "aj"}, "values": {"kind": "revolute", "angle": 30.0}}
            ],
            "connections": [
                {"from": "arm", "to": "st", "in": "shape", "out": "shape"},
                {"from": "base", "to": "aj", "in": "parent", "out": "shape"},
                {"from": "st", "to": "aj", "in": "child", "out": "shape"}
            ]
        }))
        .expect("valid request");
        let cache = EngineCache::default();
        let output = evaluate_exact(request, cache, None);
        assert!(
            output.response.node_errors.is_empty(),
            "errors: {:?}",
            output.response.node_errors
        );
        let part = output.exact_parts.get("aj").expect("animjoint exact part");
        assert_eq!(part.bodies.len(), 2, "parent + child bodies");
        // Parent body must NOT have aj:child tag; child body MUST have both st and aj:child.
        assert!(
            !part.bodies[0].provenance.iter().any(|p| p == "aj:child"),
            "parent body must not be tagged as animjoint child: {:?}",
            part.bodies[0].provenance
        );
        assert!(
            part.bodies[1].provenance.iter().any(|p| p == "st"),
            "child body must carry sceneTransform provenance: {:?}",
            part.bodies[1].provenance
        );
        assert!(
            part.bodies[1].provenance.iter().any(|p| p == "aj:child"),
            "child body must carry animjoint:child provenance: {:?}",
            part.bodies[1].provenance
        );
    }
}
