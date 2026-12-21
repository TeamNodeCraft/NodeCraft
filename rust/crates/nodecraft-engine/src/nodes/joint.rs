//! Joint: kinematic articulation between an optional parent Part and a child
//! Part via `parentFrame` and `childFrame` datums (`revolute`, `prismatic`,
//! `rigid`, `cylindrical`, `ball`).

use nodecraft_exact::{Affine3, DatumPlane};

use super::frame::{apply_rigid_affine, frame_to_affine, world_xy_plane};
use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_number, contract_text};

/// Registered for the `joint` contract id.
pub(crate) struct JointNode;

/// Compute the clamped `(angle_deg, travel_mm)` DOF values for a joint `kind`.
fn resolve_joint_dof(
    kind: &str,
    angle: f64,
    travel: f64,
    min_limit: f64,
    max_limit: f64,
) -> Result<(f64, f64), String> {
    let (lo, hi) =
        if min_limit <= max_limit { (min_limit, max_limit) } else { (max_limit, min_limit) };
    match kind.to_ascii_lowercase().as_str() {
        "revolute" | "ball" => Ok((angle.clamp(lo, hi), 0.0)),
        "prismatic" => Ok((0.0, travel.clamp(lo, hi))),
        "cylindrical" => Ok((angle.clamp(lo, hi), travel.clamp(lo, hi))),
        "rigid" => Ok((0.0, 0.0)),
        other => Err(format!("Joint: unknown kind {other:?}")),
    }
}

/// Exact rigid [`Affine3`] mapping `child_frame` onto `parent_frame` composed
/// with rotation by `angle_deg` about `parent_frame`'s Z normal and translation
/// by `travel_mm` along `parent_frame`'s Z normal.
fn joint_transform(
    parent_frame: DatumPlane,
    child_frame: DatumPlane,
    angle_deg: f64,
    travel_mm: f64,
) -> Affine3 {
    let m_parent = frame_to_affine(parent_frame);
    let m_child = frame_to_affine(child_frame);
    let m_dof = Affine3::from_place([0.0, 0.0, travel_mm], [0.0, 0.0, angle_deg]);
    m_parent.compose(m_dof).compose(m_child.inverse())
}

impl BuiltinNode for JointNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["joint"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(child) = ctx.input_part(&["child"])? else {
            return Err("Joint requires a child input.".into());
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

        let kind = contract_text("joint", node.values, "kind");
        let angle = contract_number("joint", node.values, "angle");
        let travel = contract_number("joint", node.values, "travel");
        let min_limit = contract_number("joint", node.values, "minLimit");
        let max_limit = contract_number("joint", node.values, "maxLimit");

        let (clamped_angle, clamped_travel) =
            resolve_joint_dof(&kind, angle, travel, min_limit, max_limit)?;
        let affine = joint_transform(parent_frame, child_frame, clamped_angle, clamped_travel);
        let articulated_child = apply_rigid_affine(child.as_ref(), affine);

        let mut bodies = Vec::new();
        let mut sketches = Vec::new();
        let mut datums = Vec::new();
        if let Some(parent_part) = parent {
            bodies.extend(parent_part.bodies.clone());
            sketches.extend(parent_part.sketches.clone());
            datums.extend(parent_part.datums.clone());
        }
        bodies.extend(articulated_child.bodies);
        sketches.extend(articulated_child.sketches);
        datums.extend(articulated_child.datums);
        Ok(Part { bodies, sketches, datums })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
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

    fn body_bounds(part: &nodecraft_exact::ExactPart, index: usize) -> ([f64; 3], [f64; 3]) {
        let breps = part.realized_breps().expect("realized bodies");
        breps[index].bounds().expect("body bounds")
    }

    fn approx3(actual: [f64; 3], expected: [f64; 3], tol: f64, label: &str) {
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() <= tol,
                "{label}: axis {axis}: got {actual:?}, expected {expected:?}",
            );
        }
    }

    #[test]
    fn revolute_joint_rotates_child_90_degrees_about_parent_z() {
        // Child is a 10x2x2 bar shifted to x=5 (bounds [0..10, -1..1, -1..1]).
        // Revolute 90 deg about world Z maps it to [-1..1, 0..10, -1..1].
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["j"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "bar",
                    "type": "primitive",
                    "cache": {"key": "bar"},
                    "values": {"primitiveType": "box", "length": 10.0, "width": 2.0, "height": 2.0}
                },
                {
                    "id": "shifted",
                    "type": "translate",
                    "cache": {"key": "shifted"},
                    "values": {"x": 5.0}
                },
                {
                    "id": "j",
                    "type": "joint",
                    "cache": {"key": "j"},
                    "values": {"kind": "revolute", "angle": 90.0}
                }
            ],
            "connections": [
                {"from": "bar", "out": "shape", "to": "shifted", "in": "shape"},
                {"from": "shifted", "out": "shape", "to": "j", "in": "child"}
            ]
        }))
        .expect("revolute request");

        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let part = out.exact_parts.get("j").expect("joint part");
        assert_eq!(part.bodies.len(), 1);
        let (lo, hi) = body_bounds(part, 0);
        approx3(lo, [-1.0, 0.0, -1.0], 1.0e-4, "revolute min");
        approx3(hi, [1.0, 10.0, 1.0], 1.0e-4, "revolute max");
    }

    #[test]
    fn prismatic_joint_translates_child_along_parent_z_and_clamps_limits() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["j_slide", "j_clamped"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "cube",
                    "type": "primitive",
                    "cache": {"key": "cube"},
                    "values": {"primitiveType": "box", "length": 4.0, "width": 4.0, "height": 4.0}
                },
                {
                    "id": "j_slide",
                    "type": "joint",
                    "cache": {"key": "j_slide"},
                    "values": {"kind": "prismatic", "travel": 15.0, "minLimit": -50.0, "maxLimit": 50.0}
                },
                {
                    "id": "j_clamped",
                    "type": "joint",
                    "cache": {"key": "j_clamped"},
                    "values": {"kind": "prismatic", "travel": 100.0, "minLimit": 0.0, "maxLimit": 25.0}
                }
            ],
            "connections": [
                {"from": "cube", "out": "shape", "to": "j_slide", "in": "child"},
                {"from": "cube", "out": "shape", "to": "j_clamped", "in": "child"}
            ]
        }))
        .expect("prismatic request");

        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);

        let (lo, hi) = body_bounds(out.exact_parts.get("j_slide").expect("j_slide"), 0);
        approx3(lo, [-2.0, -2.0, 13.0], 1.0e-4, "prismatic travel min");
        approx3(hi, [2.0, 2.0, 17.0], 1.0e-4, "prismatic travel max");

        let (lo, hi) = body_bounds(out.exact_parts.get("j_clamped").expect("j_clamped"), 0);
        approx3(lo, [-2.0, -2.0, 23.0], 1.0e-4, "clamped travel min");
        approx3(hi, [2.0, 2.0, 27.0], 1.0e-4, "clamped travel max");
    }

    #[test]
    fn revolute_limit_clamping_and_parent_child_combination() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["j"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "base",
                    "type": "primitive",
                    "cache": {"key": "base"},
                    "values": {"primitiveType": "box", "length": 6.0, "width": 6.0, "height": 6.0}
                },
                {
                    "id": "arm",
                    "type": "primitive",
                    "cache": {"key": "arm"},
                    "values": {"primitiveType": "box", "length": 10.0, "width": 2.0, "height": 2.0}
                },
                {
                    "id": "arm_shifted",
                    "type": "translate",
                    "cache": {"key": "arm_shifted"},
                    "values": {"x": 5.0}
                },
                {
                    "id": "p_frame",
                    "type": "frame",
                    "cache": {"key": "p_frame"},
                    "values": {"mode": "world", "z": 10.0}
                },
                {
                    "id": "j",
                    "type": "joint",
                    "cache": {"key": "j"},
                    "values": {
                        "kind": "revolute",
                        "angle": 180.0,
                        "minLimit": -45.0,
                        "maxLimit": 90.0
                    }
                }
            ],
            "connections": [
                {"from": "base", "out": "shape", "to": "j", "in": "parent"},
                {"from": "arm", "out": "shape", "to": "arm_shifted", "in": "shape"},
                {"from": "arm_shifted", "out": "shape", "to": "j", "in": "child"},
                {"from": "p_frame", "out": "plane", "to": "j", "in": "parentFrame"}
            ]
        }))
        .expect("combined joint request");

        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let part = out.exact_parts.get("j").expect("combined joint part");
        assert_eq!(part.bodies.len(), 2, "parent + articulated child must combine into 2 bodies");

        // Body 0 is untouched parent base: [-3..3, -3..3, -3..3].
        let (p_lo, p_hi) = body_bounds(part, 0);
        approx3(p_lo, [-3.0, -3.0, -3.0], 1.0e-4, "parent min");
        approx3(p_hi, [3.0, 3.0, 3.0], 1.0e-4, "parent max");

        // Body 1 is arm clamped to 90 deg about Z and placed at parentFrame z=10:
        // [-1..1, 0..10, 9..11].
        let (c_lo, c_hi) = body_bounds(part, 1);
        approx3(c_lo, [-1.0, 0.0, 9.0], 1.0e-4, "clamped child min");
        approx3(c_hi, [1.0, 10.0, 11.0], 1.0e-4, "clamped child max");
    }
}
