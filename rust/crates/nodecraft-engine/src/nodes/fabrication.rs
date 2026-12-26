//! Fabrication: CNC dogbone inside-corner reliefs and interlocking laser-cut
//! finger joints via `scx-fabrication`.

use nodecraft_solidcore::SolidBody;
use scx_fabrication::{Dogbone, FingerJoint, MAX_FINGERS, Style, dogbone, finger_joint};

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_number, contract_text};

/// Registered for the `fabrication` contract id.
pub(crate) struct FabricationNode;

impl BuiltinNode for FabricationNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["fabrication"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Fabrication has no shape input.".into());
        };

        let mode = contract_text("fabrication", node.values, "mode");
        let tool_radius = contract_number("fabrication", node.values, "toolRadius");
        let depth = contract_number("fabrication", node.values, "depth").max(0.0);
        let finger_count = contract_number("fabrication", node.values, "fingerCount");
        let tab_width = contract_number("fabrication", node.values, "tabWidth").max(0.0);

        match mode.as_ref() {
            "dogbone" => {
                if !tool_radius.is_finite() || tool_radius <= 1.0e-3 {
                    return Err("Fabrication (dogbone): toolRadius must be positive.".into());
                }
                if source.bodies.is_empty() {
                    return Ok((*source).clone());
                }
                let selected =
                    super::selected_body_edges("Fabrication", node.values, ctx, &source)?;
                let style =
                    if depth > 1.0e-6 { Style::Minimal { gap: depth } } else { Style::Normal };

                let mut result = (*source).clone();
                for (index, instance) in source.bodies.iter().enumerate() {
                    let chosen = selected.as_ref().map(|bodies| &bodies[index]);
                    if chosen.is_some_and(Vec::is_empty) {
                        continue;
                    }
                    let body = instance.realized_body()?;
                    // With nothing selected at all, every edge is offered for relief.
                    let edges = body
                        .brep()
                        .edges()
                        .enumerate()
                        .filter(|(ordinal, _)| chosen.is_none_or(|edges| edges.contains(ordinal)))
                        .map(|(_, edge)| edge.id())
                        .collect();

                    let params = Dogbone {
                        edges,
                        faces: Vec::new(),
                        radius: tool_radius,
                        style,
                        max_angle: std::f64::consts::PI,
                        along: None,
                    };
                    let fabricated = nodecraft_solidcore::with_cx(|cx| {
                        dogbone(body.brep().inner(), &params, cx)
                    })
                    .map_err(|error| {
                        super::on_body(
                            &source,
                            index,
                            format!("Fabrication dogbone failed: {error}"),
                        )
                    })?;

                    let carried = body.brep().carry_changes(
                        fabricated.body.into_body(),
                        &fabricated.changes,
                        &[],
                    );
                    let relieved = &mut result.bodies[index];
                    *relieved = crate::BodyInstance {
                        name: instance.name.clone(),
                        color: instance.color,
                        material: instance.material,
                        provenance: instance.provenance.clone(),
                        ..Part::from_bodies([SolidBody::new(carried)]).bodies.remove(0)
                    };
                }
                Ok(result)
            }
            "fingerJoint" => {
                let mate_part = ctx.input_part(&["mate"])?;
                let mut shape_bodies = source.realized_bodies()?;
                let (first, second, first_meta, second_meta) = if let Some(mate) = &mate_part {
                    let mut mate_bodies = mate.realized_bodies()?;
                    if shape_bodies.is_empty() || mate_bodies.is_empty() {
                        return Err(
                            "Fabrication (fingerJoint): both shape and mate must contain a solid body."
                                .into(),
                        );
                    }
                    (
                        shape_bodies.remove(0),
                        mate_bodies.remove(0),
                        source.bodies.first(),
                        mate.bodies.first(),
                    )
                } else if shape_bodies.len() >= 2 {
                    let first = shape_bodies.remove(0);
                    let second = shape_bodies.remove(0);
                    (first, second, source.bodies.first(), source.bodies.get(1))
                } else {
                    return Err(
                        "Fabrication (fingerJoint): connect a second plate to 'mate' or pass a 2-body Part."
                            .into(),
                    );
                };

                let count = (finger_count.round() as i64).clamp(1, i64::from(MAX_FINGERS)) as u32;
                let params = FingerJoint {
                    count,
                    clearance: depth,
                    edge_offset: tab_width,
                    inverted: false,
                };
                let jointed = nodecraft_solidcore::with_cx(|cx| {
                    finger_joint(first.brep().inner(), second.brep().inner(), &params, cx)
                })
                .map_err(|error| format!("Fabrication finger joint failed: {error}"))?;

                let first_carried = first.brep().carry_changes(
                    jointed.first.body.into_body(),
                    &jointed.first.changes,
                    &[],
                );
                let second_carried = second.brep().carry_changes(
                    jointed.second.body.into_body(),
                    &jointed.second.changes,
                    &[],
                );

                let mut result = Part::from_bodies(vec![
                    SolidBody::new(first_carried),
                    SolidBody::new(second_carried),
                ]);
                if let (Some(dst), Some(src)) = (result.bodies.get_mut(0), first_meta) {
                    dst.name = src.name.clone();
                    dst.color = src.color;
                    dst.material = src.material;
                    dst.provenance = src.provenance.clone();
                }
                if let (Some(dst), Some(src)) = (result.bodies.get_mut(1), second_meta) {
                    dst.name = src.name.clone();
                    dst.color = src.color;
                    dst.material = src.material;
                    dst.provenance = src.provenance.clone();
                }
                Ok(result)
            }
            other => Err(format!("Fabrication: unknown mode '{other}'.")),
        }
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        10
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

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("brep record");
        nodecraft_step::record_volume(&record).expect("brep volume")
    }

    #[test]
    fn fabrication_dogbone_relieves_pocket_inside_corners() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["cut", "fab"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "outer",
                    "type": "primitive",
                    "cache": {"key": "outer"},
                    "values": {"primitiveType": "box", "length": 40, "width": 40, "height": 10}
                },
                {
                    "id": "slot",
                    "type": "primitive",
                    "cache": {"key": "slot"},
                    "values": {"primitiveType": "box", "length": 16, "width": 16, "height": 12}
                },
                {
                    "id": "cut",
                    "type": "boolean",
                    "cache": {"key": "cut"},
                    "values": {"mode": "subtract"}
                },
                {
                    "id": "fab",
                    "type": "fabrication",
                    "cache": {"key": "fab"},
                    "values": {"mode": "dogbone", "toolRadius": 2.0, "depth": 0.0}
                }
            ],
            "connections": [
                {"from": "outer", "to": "cut", "in": "a", "out": "shape"},
                {"from": "slot", "to": "cut", "in": "b", "out": "shape"},
                {"from": "cut", "to": "fab", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("dogbone request");

        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let before = volume(&out.exact_parts.get("cut").expect("cut").bodies[0].brep);
        let after = volume(&out.exact_parts.get("fab").expect("fab").bodies[0].brep);
        assert!(
            after < before - 1.0,
            "dogbone corner reliefs should remove material: {after} vs {before}"
        );
    }

    #[test]
    fn fabrication_finger_joint_cuts_two_crossing_plates() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 2,
            "targets": ["p1", "p2", "fj"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "p1",
                    "type": "primitive",
                    "cache": {"key": "p1"},
                    "values": {"primitiveType": "box", "length": 60, "width": 30, "height": 4}
                },
                {
                    "id": "p2_raw",
                    "type": "primitive",
                    "cache": {"key": "p2_raw"},
                    "values": {"primitiveType": "box", "length": 60, "width": 4, "height": 30}
                },
                {
                    "id": "p2",
                    "type": "translate",
                    "cache": {"key": "p2"},
                    "values": {"pos": [0.0, 13.0, 13.0]}
                },
                {
                    "id": "fj",
                    "type": "fabrication",
                    "cache": {"key": "fj"},
                    "values": {"mode": "fingerJoint", "fingerCount": 3, "depth": 0.0, "tabWidth": 0.0}
                }
            ],
            "connections": [
                {"from": "p2_raw", "to": "p2", "in": "shape", "out": "shape"},
                {"from": "p1", "to": "fj", "in": "shape", "out": "shape"},
                {"from": "p2", "to": "fj", "in": "mate", "out": "shape"}
            ]
        }))
        .expect("finger joint request");

        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let part = out.exact_parts.get("fj").expect("finger joint part");
        assert_eq!(part.bodies.len(), 2, "finger joint outputs both cut plates");
        let orig1 = volume(&out.exact_parts.get("p1").expect("p1").bodies[0].brep);
        let orig2 = volume(&out.exact_parts.get("p2").expect("p2").bodies[0].brep);
        let cut1 = volume(&part.bodies[0].brep);
        let cut2 = volume(&part.bodies[1].brep);
        assert!(cut1 < orig1 - 1.0, "first plate must have slots cut: {cut1} vs {orig1}");
        assert!(cut2 < orig2 - 1.0, "second plate must have slots cut: {cut2} vs {orig2}");
    }

    /// Two pocketed plates: a pick relieves the corner of the plate it names only, and a wired
    /// selection that matches nothing relieves nothing and warns.
    #[test]
    fn a_dogbone_selection_is_resolved_per_body() {
        let node = |id: &str, kind: &str, values: serde_json::Value| serde_json::json!({"id": id, "type": kind, "cache": {"key": id}, "values": values});
        let evaluate = |selection: serde_json::Value, edges: serde_json::Value| {
            let request: Request = serde_json::from_value(serde_json::json!({
                "requestId": 3, "targets": ["cut", "row", "sel", "fab"], "meshTargets": [],
                "binaryMesh": false,
                "nodes": [
                    node("outer", "primitive", serde_json::json!(
                        {"primitiveType": "box", "length": 40, "width": 40, "height": 10})),
                    node("slot", "primitive", serde_json::json!(
                        {"primitiveType": "box", "length": 16, "width": 16, "height": 12})),
                    node("cut", "boolean", serde_json::json!({"mode": "subtract"})),
                    node("row", "linearpattern", serde_json::json!(
                        {"count": [2, 1, 1], "spacing": [60, 0, 0]})),
                    node("sel", "selectedges", selection),
                    node("fab", "fabrication", serde_json::json!(
                        {"mode": "dogbone", "toolRadius": 2.0, "depth": 0.0, "edges": edges})),
                ],
                "connections": [
                    {"from": "outer", "to": "cut", "in": "a", "out": "shape"},
                    {"from": "slot", "to": "cut", "in": "b", "out": "shape"},
                    {"from": "cut", "to": "row", "in": "shape", "out": "shape"},
                    {"from": "row", "to": "sel", "in": "shape", "out": "shape"},
                    {"from": "sel", "to": "fab", "in": "shape", "out": "shape"}
                ]
            }))
            .expect("dogbone request");
            let out = crate::evaluate_exact(request, crate::EngineCache::new(), None);
            assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
            let volumes: Vec<f64> =
                out.exact_parts["fab"].bodies.iter().map(|body| volume(&body.brep)).collect();
            assert_eq!(volumes.len(), 2);
            (out, volumes)
        };
        let plate = 40.0 * 40.0 * 10.0 - 16.0 * 16.0 * 10.0;

        let (out, all) = evaluate(serde_json::json!({"mode": "concave"}), serde_json::json!([]));
        assert_eq!(out.response.node_reports["sel"]["matched_edges"], 8);
        assert!((all[0] - all[1]).abs() < 1.0e-6 && all[0] < plate - 1.0, "{all:?}");

        let corner = crate::nodes::select_topo::query_edges(
            &out.exact_parts["cut"].bodies[0].brep,
            &serde_json::json!({"mode": "concave"}),
        )[0];
        let pick = serde_json::json!([{"id": format!("body:1:edge:{corner}")}]);
        let (_, one) = evaluate(serde_json::json!({"mode": "concave"}), pick);
        assert!((one[0] - plate).abs() < 1.0e-6, "the first plate is not picked: {one:?}");
        let relief = (plate - all[1]) / 4.0;
        assert!((one[1] - (plate - relief)).abs() < 1.0e-6, "one corner of four: {one:?}");

        let (out, none) = evaluate(serde_json::json!({"mode": "circular"}), serde_json::json!([]));
        assert!(none.iter().all(|volume| (volume - plate).abs() < 1.0e-6), "{none:?}");
        let warnings = &out.response.node_warnings["fab"];
        assert!(warnings.iter().any(|text| text.contains("matches no edge")), "{warnings:?}");
    }
}
