//! Boolean and Fuse: exact n-ary boolean over two Part operands.
//!
//! `boolean` and `fuse` are two contract ids for one implementation. Both read
//! the same contract `mode`/`op` selector, evaluate operands through the Part
//! path, and run the shared `ExactNodeTask::BooleanLists` task. A foldable run
//! of Union nodes reaches this module as one `UnionRun` plan: the engine skips
//! the intermediates and the node runs one `union_all` over the leaf Parts.

use std::collections::HashSet;

use nodecraft_protocol::Connection;

use super::{BuiltinNode, InputState, MergeProvenance, NodeView, PartEval};
use crate::node_task::ExactNodeTask;
use crate::{Part, RequestIndex};

/// Registered for the `boolean` and `fuse` contract ids.
pub(crate) struct Boolean;

/// One connected operand, in the order the node reports it.
fn operand<'a>(node: NodeView<'_>, connections: &'a [Connection], port: &str) -> Option<&'a str> {
    connections
        .iter()
        .find(|link| link.to == node.id && link.input == port)
        .map(|link| link.from.as_str())
}

impl BuiltinNode for Boolean {
    fn node_types(&self) -> &'static [&'static str] {
        &["boolean", "fuse"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let a_state = ctx.input_state("a");
        let b_state = ctx.input_state("b");
        // Resolve the shared fusion plan before reading A/B: evaluating an
        // intermediate Union here would compute the very node the engine
        // skipped on purpose. The plan carries the leaf Parts only.
        if let Some(run) = ctx.union_run(node) {
            let mut operands = Vec::new();
            let mut merged_provenance = Vec::new();
            let mut saw_3d = false;
            let mut saw_2d = false;
            for operand in run.into_operands() {
                let part = operand?;
                if !part.bodies.is_empty() {
                    saw_3d = true;
                }
                if !part.sketches.is_empty() {
                    saw_2d = true;
                }
                if saw_3d && saw_2d {
                    return Err(
                        "Boolean requires matching operand kinds: port A and port B cannot mix 3D solids and 2D sketches"
                            .to_owned(),
                    );
                }
                for body in &part.bodies {
                    for id in &body.provenance {
                        crate::push_provenance(&mut merged_provenance, id);
                    }
                }
                operands.extend(part.realized_bodies()?);
            }
            let result = ctx.execute_warned(ExactNodeTask::BooleanLists {
                op: scx_boolean::BooleanOp::Union,
                a: operands,
                b: Vec::new(),
            })?;
            ctx.warn(result.warnings);
            let shapes = result
                .output
                .into_shapes()
                .ok_or_else(|| "fused Union task returned no shapes".to_owned())?;
            return Ok(Part::from_bodies(shapes).with_provenance(merged_provenance));
        }

        // Read all live operands on `a` and `b` (multiple connections on either
        // port are collected directly without requiring an intermediate Combine).
        let collect_port = |ctx: &mut dyn PartEval,
                            port: &str,
                            state: InputState|
         -> Result<Option<Part>, String> {
            if state != InputState::Active {
                return Ok(None);
            }
            let mut bodies = Vec::new();
            let mut sketches = Vec::new();
            let mut datums = Vec::new();
            for operand in ctx.input_parts(port) {
                let part = operand?;
                bodies.extend(part.bodies.clone());
                sketches.extend(part.sketches.clone());
                datums.extend(part.datums.clone());
            }
            if bodies.is_empty() && sketches.is_empty() && datums.is_empty() {
                Ok(None)
            } else {
                Ok(Some(Part { bodies, sketches, datums, physics: None, optics: None }))
            }
        };
        let a = collect_port(ctx, "a", a_state)?;
        let b = collect_port(ctx, "b", b_state)?;

        // Operand kind validation: Boolean is polymorphic over 3D solids and
        // 2D sketches, but both operands must be the same kind.
        let has_3d = a.as_ref().is_some_and(|p| !p.bodies.is_empty())
            || b.as_ref().is_some_and(|p| !p.bodies.is_empty());
        let has_2d = a.as_ref().is_some_and(|p| !p.sketches.is_empty())
            || b.as_ref().is_some_and(|p| !p.sketches.is_empty());
        if has_3d && has_2d {
            return Err(
                "Boolean requires matching operand kinds: port A and port B cannot mix 3D solids and 2D sketches"
                    .to_owned(),
            );
        }
        if !has_3d && has_2d {
            return evaluate_2d_sketch_boolean(node, ctx, a, b);
        }

        let (a, b) = match (a, b) {
            (Some(a), Some(b)) => (a, b),
            (Some(a), None) => {
                // Multi-input union on port `a` alone unions all connected bodies.
                let (op, _) = crate::boolean_mode(node.values)?;
                if op == scx_boolean::BooleanOp::Union && a.bodies.len() > 1 {
                    let merged_provenance = crate::merge_provenances(
                        a.bodies.iter().map(|body| body.provenance.as_slice()),
                    );
                    let result = ctx.execute_warned(ExactNodeTask::BooleanLists {
                        op,
                        a: a.realized_bodies()?,
                        b: Vec::new(),
                    })?;
                    ctx.warn(result.warnings);
                    let shapes = result
                        .output
                        .into_shapes()
                        .ok_or_else(|| "Boolean task returned no shapes".to_owned())?;
                    return Ok(Part::from_bodies(shapes).with_provenance(merged_provenance));
                }
                return Ok(a);
            }
            (None, Some(b)) => return Ok(b),
            (None, None)
                if a_state == InputState::Unconnected && b_state == InputState::Unconnected =>
            {
                return Err("Part Boolean has no connected operand".into());
            }
            (None, None) if a_state == InputState::Inactive && b_state == InputState::Inactive => {
                return Err("Part Boolean has no active operand".into());
            }
            // One port is connected but inactive (it evaluated to an empty Part
            // before) and the other is unconnected.
            (None, None) => return Ok(Part::empty()),
        };
        let (op, reverse) = crate::boolean_mode(node.values)?;
        let (a, b) = if reverse { (b, a) } else { (a, b) };
        for (operand, part) in [("A", &a), ("B", &b)] {
            if part.bodies.len() > crate::MAX_BOOLEAN_SOLIDS {
                return Err(format!(
                    "Boolean operand {operand} contains {} solids (for example a Scatter with Combine on). Combine groups the instances into one Part; a Boolean still needs an exact union of every solid, and supports at most {}. Reduce the scatter count or boolean a smaller Part.",
                    part.bodies.len(),
                    crate::MAX_BOOLEAN_SOLIDS
                ));
            }
        }
        let merged_provenance = crate::merge_provenances(
            a.bodies.iter().chain(b.bodies.iter()).map(|body| body.provenance.as_slice()),
        );
        let result = ctx.execute_warned(ExactNodeTask::BooleanLists {
            op,
            a: a.realized_bodies()?,
            b: b.realized_bodies()?,
        })?;
        ctx.warn(result.warnings);
        let shapes = result
            .output
            .into_shapes()
            .ok_or_else(|| "Boolean task returned no shapes".to_owned())?;
        Ok(Part::from_bodies(shapes).with_provenance(merged_provenance))
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        8
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        // A suppressed Boolean passes operand A through, or B when A is absent.
        index
            .first_incoming(&node.id, "a")
            .or_else(|| index.first_incoming(&node.id, "b"))
            .map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        let a = super::input_layout(inputs, "a");
        let b = super::input_layout(inputs, "b");
        match (a, b) {
            // Both operands are merged into one result body; provenance is lost
            // inside it, so the body is the node's own.
            (Some(_), Some(_)) => Some(vec![node.id.to_owned()]),
            // A missing operand passes the other through, including its layout.
            (Some(a), None) => Some(a.to_vec()),
            (None, Some(b)) => Some(b.to_vec()),
            (None, None) => None,
        }
    }

    fn merge_provenance(
        &self,
        node: NodeView<'_>,
        connections: &[Connection],
        affected: &HashSet<String>,
    ) -> MergeProvenance {
        // A merge only loses provenance when both operands are present and at
        // least one is outside the edited branch. One-operand Boolean is a
        // pass-through, so it preserves the source layout.
        let (Some(a), Some(b)) = (operand(node, connections, "a"), operand(node, connections, "b"))
        else {
            return MergeProvenance::Preserved;
        };
        if !affected.contains(a) || !affected.contains(b) {
            MergeProvenance::LosesProvenance
        } else {
            MergeProvenance::Preserved
        }
    }
}

/// Exact 2D planar boolean over Sketch inputs (`Union`, `Subtract`, `Intersect`,
/// including multi-input Union All on port `a`).
///
/// Delegates to `planar2d::boolean_sketches` (`scx_planar::boolean_chorded`
/// with an integer-snapped `i_overlay` fallback for dense or degenerate inputs).
fn evaluate_2d_sketch_boolean(
    node: NodeView<'_>,
    ctx: &mut dyn PartEval,
    a: Option<Part>,
    b: Option<Part>,
) -> Result<Part, String> {
    let (op, reverse) = crate::boolean_mode(node.values)?;
    let region_op = match op {
        scx_boolean::BooleanOp::Union => scx_planar::RegionOp::Union,
        scx_boolean::BooleanOp::Subtract => scx_planar::RegionOp::Subtract,
        scx_boolean::BooleanOp::Intersect => scx_planar::RegionOp::Intersect,
    };

    let (a_realized, b_realized): (Vec<crate::SketchOutput>, Vec<crate::SketchOutput>) =
        match (a, b) {
            (Some(a), Some(b)) => {
                let (a, b) = if reverse { (b, a) } else { (a, b) };
                (
                    a.sketches.iter().map(|s| s.realized()).collect(),
                    b.sketches.iter().map(|s| s.realized()).collect(),
                )
            }
            (Some(a), None) => {
                if op == scx_boolean::BooleanOp::Union && a.sketches.len() > 1 {
                    (a.sketches.iter().map(|s| s.realized()).collect(), Vec::new())
                } else {
                    return Ok(a);
                }
            }
            (None, Some(b)) => return Ok(b),
            (None, None) => return Ok(Part::empty()),
        };

    let a_refs: Vec<&crate::SketchOutput> = a_realized.iter().collect();
    let b_refs: Vec<&crate::SketchOutput> = b_realized.iter().collect();
    let output =
        std::sync::Arc::new(super::planar2d::boolean_sketches(&a_refs, &b_refs, region_op)?);
    ctx.publish_sketch(node, output.clone());
    Ok(Part::from_sketch(output))
}

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;

    use super::*;

    fn part(id: &str, node_type: &str, values: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "id": id,
            "type": node_type,
            "values": values,
            "cache": {"key": id}
        })
    }

    fn request(node_type: &str, mode: &str) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["u"],
            "meshTargets": [],
            "nodes": [
                part("a", "primitive", serde_json::json!({"primitiveType": "box", "length": 20.0, "width": 20.0, "height": 20.0})),
                part("b", "primitive", serde_json::json!({"primitiveType": "box", "length": 20.0, "width": 20.0, "height": 20.0})),
                part("move", "translate", serde_json::json!({"x": 10.0})),
                part("u", node_type, serde_json::json!({"mode": mode}))
            ],
            "connections": [
                {"from": "a", "to": "u", "in": "a", "out": "shape"},
                {"from": "b", "to": "move", "in": "shape", "out": "shape"},
                {"from": "move", "to": "u", "in": "b", "out": "shape"}
            ]
        }))
        .expect("boolean request")
    }

    fn volume(part: &nodecraft_exact::ExactPart) -> f64 {
        part.bodies
            .iter()
            .map(|body| nodecraft_layers::kernel_volume(&body.brep).expect("volume"))
            .sum()
    }

    fn evaluate(request: Request) -> crate::EngineOutput {
        crate::evaluate_exact(request, crate::EngineCache::new(), None)
    }

    #[test]
    fn registry_routes_boolean_and_fuse() {
        let boolean = crate::nodes::find("boolean").expect("boolean registered");
        let fuse = crate::nodes::find("fuse").expect("fuse registered");
        assert_eq!(boolean.node_types(), &["boolean", "fuse"]);
        assert!(std::ptr::eq(boolean, fuse));
        let values = serde_json::json!({});
        let view = crate::nodes::NodeView::new("u", "boolean", &values, false);
        assert_eq!(boolean.exact_weight(view), 8);
    }

    /// Union adds the overlap once, difference removes B, intersection keeps it.
    /// All three run through the registry entry.
    #[test]
    fn union_subtract_and_intersect_have_their_exact_volumes() {
        for (mode, expected) in [("union", 12_000.0), ("subtract", 4_000.0), ("intersect", 4_000.0)]
        {
            let output = evaluate(request("boolean", mode));
            assert!(
                output.response.node_errors.is_empty(),
                "{mode}: {:?}",
                output.response.node_errors
            );
            let part = output.exact_parts.get("u").expect("boolean exact part");
            let volume = volume(part);
            assert!((volume - expected).abs() < 1.0, "{mode} volume {volume} vs {expected}");
        }
    }

    /// `fuse` is the same implementation and reads the same contract mode.
    #[test]
    fn fuse_uses_the_shared_boolean_path() {
        let output = evaluate(request("fuse", "intersect"));
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("u").expect("fuse exact part");
        assert!((volume(part) - 4_000.0).abs() < 1.0);
    }

    /// A suppressed operand drops out; the active one is the result, not a
    /// merged body and not an error.
    #[test]
    fn a_suppressed_operand_passes_the_other_through() {
        let mut request = request("boolean", "union");
        request.nodes[0].suppressed = true;
        let output = evaluate(request);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("u").expect("boolean exact part");
        assert_eq!(part.bodies.len(), 1);
        assert!((volume(part) - 8_000.0).abs() < 1.0, "only B survives");
    }

    /// Both operands suppressed is the one Boolean error state.
    #[test]
    fn two_suppressed_operands_report_no_active_operand() {
        let mut request = request("boolean", "union");
        request.nodes[0].suppressed = true;
        request.nodes[1].suppressed = true;
        let output = evaluate(request);
        assert_eq!(
            output.response.node_errors.get("u").map(String::as_str),
            Some("Part Boolean has no active operand"),
        );
    }

    /// The fused plan makes one `union_all` over the leaves and leaves the
    /// intermediate Parts uncomputed, while the final geometry is the chain's.
    #[test]
    fn a_union_chain_fuses_through_the_registry_entry() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["u3"], "meshTargets": [],
            "nodes": [
                {"id": "a", "type": "primitive", "values": {"primitiveType": "box", "length": 10, "width": 10, "height": 10}, "cache": {"key": "a"}},
                {"id": "b", "type": "primitive", "values": {"primitiveType": "box", "length": 10, "width": 10, "height": 10}, "cache": {"key": "b"}},
                {"id": "c", "type": "primitive", "values": {"primitiveType": "box", "length": 10, "width": 10, "height": 10}, "cache": {"key": "c"}},
                {"id": "d", "type": "primitive", "values": {"primitiveType": "box", "length": 10, "width": 10, "height": 10}, "cache": {"key": "d"}},
                {"id": "t", "type": "translate", "values": {"x": 10.0}, "cache": {"key": "t"}},
                {"id": "u1", "type": "boolean", "values": {"mode": "union"}, "cache": {"key": "u1"}},
                {"id": "u2", "type": "boolean", "values": {"mode": "union"}, "cache": {"key": "u2"}},
                {"id": "u3", "type": "boolean", "values": {"mode": "union"}, "cache": {"key": "u3"}}
            ],
            "connections": [
                {"from": "a", "to": "u1", "in": "a", "out": "shape"},
                {"from": "b", "to": "u1", "in": "b", "out": "shape"},
                {"from": "u1", "to": "u2", "in": "a", "out": "shape"},
                {"from": "c", "to": "u2", "in": "b", "out": "shape"},
                {"from": "u2", "to": "u3", "in": "a", "out": "shape"},
                {"from": "t", "to": "u3", "in": "b", "out": "shape"},
                {"from": "d", "to": "t", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("fused union request");
        let output = evaluate(request);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        assert!(output.exact_parts.get("u1").is_none(), "u1 was folded away");
        assert!(output.exact_parts.get("u2").is_none(), "u2 was folded away");
        let part = output.exact_parts.get("u3").expect("fused target");
        assert_eq!(part.bodies.len(), 1);
        let volume = volume(part);
        assert!((volume - 2_000.0).abs() < 1.0, "volume {volume}");
    }

    /// The three-state input declaration is what makes this possible: an
    /// inactive operand is skipped instead of being evaluated only to discover
    /// that it contributes an empty Part.
    #[test]
    fn an_inactive_operand_is_not_evaluated() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["u"],
            "meshTargets": [],
            "nodes": [
                part("dead", "primitive", serde_json::json!({"primitiveType": "box", "length": 10.0, "width": 10.0, "height": 10.0})),
                part("live", "primitive", serde_json::json!({"primitiveType": "box", "length": 20.0, "width": 20.0, "height": 20.0})),
                part("u", "boolean", serde_json::json!({"mode": "union"}))
            ],
            "connections": [
                {"from": "dead", "to": "u", "in": "a", "out": "shape"},
                {"from": "live", "to": "u", "in": "b", "out": "shape"}
            ]
        }))
        .expect("inactive operand request");
        let mut dead = request.nodes.iter().find(|node| node.id == "dead").expect("dead").clone();
        dead.suppressed = true;
        let mut request = request;
        request.nodes[0] = dead;
        let mut eval = crate::Eval::new(&request, None);
        let target = request.nodes.iter().find(|node| node.id == "u").expect("target").clone();
        let boolean = crate::nodes::find("boolean").expect("boolean registered");
        let values = serde_json::json!({"mode": "union"});
        let view = crate::nodes::NodeView::new("u", "boolean", &values, false);
        let part = {
            let mut ctx = crate::nodes::EnginePartEval::new(&mut eval, &target);
            boolean.evaluate(view, &mut ctx).expect("B is the result")
        };
        assert_eq!(part.bodies.len(), 1);
        assert!(
            !eval.parts.contains_key("dead"),
            "the inactive operand was evaluated to an empty Part",
        );
        assert!(eval.parts.contains_key("live"), "the live operand was evaluated");
    }

    /// Body layout: both operands merge into the node's body; one operand keeps
    /// its upstream layout; none is unknown.
    #[test]
    fn body_layout_follows_the_operand_count() {
        let builtin = crate::nodes::find("boolean").expect("boolean registered");
        let values = serde_json::json!({});
        let view = crate::nodes::NodeView::new("u", "boolean", &values, false);
        let a = vec!["a".to_owned()];
        let b = vec!["b0".to_owned(), "b1".to_owned()];
        assert_eq!(
            builtin.body_layout(view, &[("a", a.clone()), ("b", b.clone())]),
            Some(vec!["u".to_owned()]),
        );
        assert_eq!(builtin.body_layout(view, &[("a", a.clone())]), Some(a));
        assert_eq!(builtin.body_layout(view, &[("b", b.clone())]), Some(b));
        assert_eq!(builtin.body_layout(view, &[]), None);
    }

    /// Both operands outside the edit lose provenance; both inside preserve it;
    /// a one-operand pass-through preserves it.
    #[test]
    fn merge_provenance_tracks_both_operands() {
        let builtin = crate::nodes::find("boolean").expect("boolean registered");
        let values = serde_json::json!({});
        let view = crate::nodes::NodeView::new("u", "boolean", &values, false);
        let connections = [
            Connection { from: "a".into(), to: "u".into(), input: "a".into(), out: "shape".into() },
            Connection { from: "b".into(), to: "u".into(), input: "b".into(), out: "shape".into() },
        ];
        let selected: HashSet<String> = ["selected".to_owned()].into_iter().collect();
        assert_eq!(
            builtin.merge_provenance(view, &connections, &selected),
            MergeProvenance::LosesProvenance,
        );
        let branch: HashSet<String> = ["a".to_owned(), "b".to_owned()].into_iter().collect();
        assert_eq!(
            builtin.merge_provenance(view, &connections, &branch),
            MergeProvenance::Preserved,
        );
        assert_eq!(
            builtin.merge_provenance(view, &connections[..1], &selected),
            MergeProvenance::Preserved,
        );
    }

    #[test]
    fn boolean_rejects_mixed_solid_and_sketch_operands() {
        for (a_port, b_port) in [("a", "b"), ("b", "a")] {
            let req: Request = serde_json::from_value(serde_json::json!({
                "requestId": 1,
                "targets": ["u"],
                "meshTargets": [],
                "nodes": [
                    part("solid_a", "primitive", serde_json::json!({"primitiveType": "box", "length": 20.0, "width": 20.0, "height": 20.0})),
                    part("sketch_b", "profile2d", serde_json::json!({"shape": "polygon", "sides": 4, "radius": 10.0})),
                    part("u", "boolean", serde_json::json!({"mode": "union"}))
                ],
                "connections": [
                    {"from": "solid_a", "to": "u", "in": a_port, "out": "shape"},
                    {"from": "sketch_b", "to": "u", "in": b_port, "out": "sketch"}
                ]
            }))
            .expect("mixed boolean request");
            let output = evaluate(req);
            let err = output
                .response
                .node_errors
                .get("u")
                .expect("mixing 3D solid and 2D sketch on Boolean must produce a node error");
            assert!(
                err.contains("cannot mix 3D solids and 2D sketches"),
                "unexpected mixed-kind error ({a_port}/{b_port}): {err}"
            );
        }
    }

    #[test]
    fn boolean_2d_sketches_uses_exact_scx_planar_and_preserves_arcs() {
        let make_rect = |half: f64| {
            let mut s = crate::sketch::Sketch::new();
            let a = s.add_point(crate::sketch::Vec2::new(-half, -half), None).unwrap();
            let b = s.add_point(crate::sketch::Vec2::new(half, -half), None).unwrap();
            let c = s.add_point(crate::sketch::Vec2::new(half, half), None).unwrap();
            let d = s.add_point(crate::sketch::Vec2::new(-half, half), None).unwrap();
            s.add_line_pts(a, b, None).unwrap();
            s.add_line_pts(b, c, None).unwrap();
            s.add_line_pts(c, d, None).unwrap();
            s.add_line_pts(d, a, None).unwrap();
            crate::SketchOutput::new(s)
        };
        let make_circle = |cx: f64, cy: f64, r: f64| {
            let mut s = crate::sketch::Sketch::new();
            s.add_circle(crate::sketch::Vec2::new(cx, cy), r, None, None).unwrap();
            crate::SketchOutput::new(s)
        };

        let rect = make_rect(10.0); // 20 x 20 = 400
        let hole = make_circle(0.0, 0.0, 4.0); // pi * 16 ~= 50.2655
        let sub = super::super::planar2d::boolean_sketches(
            &[&rect],
            &[&hole],
            scx_planar::RegionOp::Subtract,
        )
        .expect("2D subtract");
        assert_eq!(sub.profiles.len(), 1);
        assert_eq!(sub.profiles[0].region.holes.len(), 1, "subtracted circle should remain a hole");
        let expected_sub = 400.0 - std::f64::consts::PI * 16.0;
        assert!(
            (sub.profiles[0].area - expected_sub).abs() < 0.5,
            "subtract area = {}, expected ~{expected_sub}",
            sub.profiles[0].area
        );

        let side_circle = make_circle(10.0, 0.0, 5.0);
        let union = super::super::planar2d::boolean_sketches(
            &[&rect],
            &[&side_circle],
            scx_planar::RegionOp::Union,
        )
        .expect("2D union");
        assert_eq!(union.profiles.len(), 1);
        let has_exact_arc = union.profiles[0]
            .region
            .outer
            .segs
            .iter()
            .any(|s| matches!(s, crate::sketch::Seg2::Arc { .. }));
        assert!(has_exact_arc, "exact scx_planar 2D union must preserve circular arc segments");
        let expected_union = 400.0 + 0.5 * std::f64::consts::PI * 25.0;
        assert!(
            (union.profiles[0].area - expected_union).abs() < 0.5,
            "union area = {}, expected ~{expected_union}",
            union.profiles[0].area
        );
    }

    #[test]
    fn g2_fillet_sketch_scale_boolean_extrude_stays_smooth_exact_nurbs() {
        let mut sk = crate::sketch::Sketch::new();
        let p0 = sk.add_point(crate::sketch::Vec2::new(-20.0, -20.0), None).unwrap();
        let p1 = sk.add_point(crate::sketch::Vec2::new(20.0, -20.0), None).unwrap();
        let p2 = sk.add_point(crate::sketch::Vec2::new(20.0, 20.0), None).unwrap();
        let p3 = sk.add_point(crate::sketch::Vec2::new(-20.0, 20.0), None).unwrap();
        let l0 = sk.add_line_pts(p0, p1, None).unwrap();
        let l1 = sk.add_line_pts(p1, p2, None).unwrap();
        let _l2 = sk.add_line_pts(p2, p3, None).unwrap();
        let _l3 = sk.add_line_pts(p3, p0, None).unwrap();
        crate::sketch::g2_fillet_corner(&mut sk, l0, l1, 8.0, crate::sketch::DEFAULT_G2_SMOOTHNESS)
            .expect("g2 fillet");

        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["ext"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {"id": "sk", "type": "sketch", "cache": {"key": "sk"},
                 "values": {"sketch": serde_json::to_value(&sk).unwrap()}},
                {"id": "sc", "type": "scale", "cache": {"key": "sc"},
                 "values": {"uniform": true, "factor": 0.8}},
                {"id": "bool", "type": "boolean", "cache": {"key": "bool"},
                 "values": {"mode": "subtract"}},
                {"id": "ext", "type": "extrude", "cache": {"key": "ext"},
                 "values": {"distance": 15.0}}
            ],
            "connections": [
                {"from": "sk", "to": "sc", "in": "shape", "out": "shape"},
                {"from": "sk", "to": "bool", "in": "a", "out": "shape"},
                {"from": "sc", "to": "bool", "in": "b", "out": "shape"},
                {"from": "bool", "to": "ext", "in": "profile", "out": "shape"}
            ]
        }))
        .expect("g2 boolean extrude request");
        let output = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let ext = output.exact_parts.get("ext").expect("extruded part");
        assert_eq!(ext.bodies.len(), 1);

        // Verify the 2D Boolean sketch itself kept exact degree-5 Bezier G2 curves on
        // both outer boundary and subtracted hole (not 24-segment polylines).
        let sk_out = crate::SketchOutput::new(sk.clone());
        let mut sc_sk = sk.clone();
        for pt in &mut sc_sk.points {
            pt.pos = crate::sketch::Vec2::new(pt.pos.x * 0.8, pt.pos.y * 0.8);
        }
        let sc_out = crate::SketchOutput::new(sc_sk);
        let sub = super::super::planar2d::boolean_sketches(
            &[&sk_out],
            &[&sc_out],
            scx_planar::RegionOp::Subtract,
        )
        .expect("2D subtract with G2 fillet");
        assert_eq!(sub.profiles.len(), 1);
        assert_eq!(sub.profiles[0].region.holes.len(), 1);
        assert_eq!(sub.profiles[0].region.outer.segs.len(), 5);
        assert_eq!(sub.profiles[0].region.holes[0].segs.len(), 5);
        assert!(
            sub.profiles[0]
                .region
                .outer
                .segs
                .iter()
                .any(|s| matches!(s, crate::sketch::Seg2::Bezier(_))),
            "outer boundary must preserve exact Bezier G2 fillet"
        );
        assert!(
            sub.profiles[0].region.holes[0]
                .segs
                .iter()
                .any(|s| matches!(s, crate::sketch::Seg2::Bezier(_))),
            "subtracted hole must preserve exact Bezier G2 fillet"
        );

        // Verify the extruded hollow solid has exact hollow volume and smooth NURBS walls:
        // 2 planar caps + 2 straight outer walls + 1 G2-joined NURBS outer wall
        //               + 2 straight inner walls + 1 G2-joined NURBS inner wall = 8 faces.
        // Previously planar2d chopped each G2 Bezier into 24 planar facets (~58 faces).
        let vol = volume(ext);
        let expected_vol = sub.profiles[0].area * 15.0;
        assert!(
            (vol - expected_vol).abs() < 5.0,
            "hollow extruded volume {vol} vs expected ~{expected_vol}"
        );
        let face_count = ext.bodies[0].brep.faces().count();
        assert_eq!(
            face_count, 8,
            "G2 fillet through Scale -> 2D Boolean -> Extrude must keep smooth NURBS walls (8 total faces), got {face_count}"
        );
        let nurbs_walls = ext.bodies[0]
            .brep
            .faces()
            .filter(|f| matches!(f.surface(), nodecraft_solidcore::scx_surface::Surface::Nurbs(_)))
            .count();
        assert_eq!(nurbs_walls, 2, "expected 2 seamless NURBS walls (outer + inner G2 fillet)");
    }

    #[test]
    fn g2_fillet_intersecting_2d_boolean_preserves_smooth_curve() {
        let mut sk = crate::sketch::Sketch::new();
        let p0 = sk.add_point(crate::sketch::Vec2::new(-20.0, -20.0), None).unwrap();
        let p1 = sk.add_point(crate::sketch::Vec2::new(20.0, -20.0), None).unwrap();
        let p2 = sk.add_point(crate::sketch::Vec2::new(20.0, 20.0), None).unwrap();
        let p3 = sk.add_point(crate::sketch::Vec2::new(-20.0, 20.0), None).unwrap();
        let l0 = sk.add_line_pts(p0, p1, None).unwrap();
        let l1 = sk.add_line_pts(p1, p2, None).unwrap();
        let _l2 = sk.add_line_pts(p2, p3, None).unwrap();
        let _l3 = sk.add_line_pts(p3, p0, None).unwrap();
        crate::sketch::g2_fillet_corner(&mut sk, l0, l1, 8.0, crate::sketch::DEFAULT_G2_SMOOTHNESS)
            .expect("g2 fillet");
        let a = crate::SketchOutput::new(sk);

        // Box that cuts right through the middle of the G2 fillet at x = 15..25, y = -25..-14.
        let mut cut = crate::sketch::Sketch::new();
        let c0 = cut.add_point(crate::sketch::Vec2::new(15.0, -25.0), None).unwrap();
        let c1 = cut.add_point(crate::sketch::Vec2::new(25.0, -25.0), None).unwrap();
        let c2 = cut.add_point(crate::sketch::Vec2::new(25.0, -14.0), None).unwrap();
        let c3 = cut.add_point(crate::sketch::Vec2::new(15.0, -14.0), None).unwrap();
        cut.add_line_pts(c0, c1, None).unwrap();
        cut.add_line_pts(c1, c2, None).unwrap();
        cut.add_line_pts(c2, c3, None).unwrap();
        cut.add_line_pts(c3, c0, None).unwrap();
        let b = crate::SketchOutput::new(cut);

        let sub =
            super::super::planar2d::boolean_sketches(&[&a], &[&b], scx_planar::RegionOp::Subtract)
                .expect("intersecting 2D subtract");
        assert_eq!(sub.profiles.len(), 1);
        let curve_count = sub.profiles[0]
            .region
            .outer
            .segs
            .iter()
            .filter(|s| {
                matches!(s, crate::sketch::Seg2::Bezier(_) | crate::sketch::Seg2::Cubic { .. })
            })
            .count();
        assert!(
            curve_count >= 1 && sub.profiles[0].region.outer.segs.len() <= 12,
            "trimming through a G2 fillet must preserve smooth exact Bezier/Cubic spans, got {:?}",
            sub.profiles[0].region.outer.segs
        );
    }
}
