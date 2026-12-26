//! Weld: exact fillet weld beads along selected inside-corner edges via `scx-weld`.
//!
//! Consumes viewport edge picks in `values["edges"]` or a wired upstream
//! `SelectEdges` node, per body, through the `selected_body_edges` helper it
//! shares with Fillet and Chamfer. Passes the input through unchanged when no
//! edges are selected yet.

use nodecraft_solidcore::scx_num::units::Length;
use nodecraft_solidcore::{Brep, SolidBody};
use scx_weld::{BeadJoint, BeadRun, Crown, Joint, Legs, Weld, beads};

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_number};

/// Registered for the `weld` contract id.
pub(crate) struct WeldNode;

impl BuiltinNode for WeldNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["weld"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source_part) = ctx.input_part(&["shape"])? else {
            return Err("Weld has no shape input.".into());
        };
        let selected = super::selected_body_edges("Weld", node.values, ctx, &source_part)?;
        let Some(selected) = super::treated(selected) else {
            return Ok((*source_part).clone());
        };

        let leg1 = contract_number("weld", node.values, "leg1");
        let leg2 = contract_number("weld", node.values, "leg2");
        let crown_mm = contract_number("weld", node.values, "crown");

        if !leg1.is_finite() || leg1 <= 1.0e-3 {
            return Err("Weld: leg1 must be positive.".into());
        }
        if !leg2.is_finite() || leg2 <= 1.0e-3 {
            return Err("Weld: leg2 must be positive.".into());
        }
        if !crown_mm.is_finite() {
            return Err("Weld: crown must be finite.".into());
        }

        let legs = Legs::Distances([Length::from_mm(leg1), Length::from_mm(leg2)]);
        let crown = if crown_mm.abs() <= 1.0e-6 {
            Crown::Flat
        } else if crown_mm > 0.0 {
            Crown::Convex(Length::from_mm(crown_mm))
        } else {
            Crown::Concave(Length::from_mm(-crown_mm))
        };

        // The welded bodies are unchanged and keep their place; every bead follows them.
        let mut result = (*source_part).clone();
        for (index, edges) in selected.iter().enumerate().filter(|(_, edges)| !edges.is_empty()) {
            let body = source_part.bodies[index].realized_body()?;
            let selections = crate::blend::select_edges_by_ordinals(body.brep(), edges)
                .map_err(|error| format!("Weld edge selection failed: {error}"))?;
            let joints: Vec<BeadJoint> = selections
                .into_iter()
                .map(|selection| BeadJoint::Edge {
                    part: 0,
                    joint: Joint { edge: selection.edge, legs, along: None, across: None },
                })
                .collect();
            let welds = nodecraft_solidcore::with_cx(|cx| {
                beads(&[body.brep().inner()], &joints, crown, &BeadRun::whole(), cx)
            })
            .map_err(|error| {
                super::on_body(&source_part, index, format!("Weld bead generation failed: {error}"))
            })?;
            let made = Part::from_bodies(welds.into_iter().map(|weld| {
                SolidBody::new(Brep::new(match weld {
                    Weld::Alone { bead, .. } => bead.done.body,
                    Weld::Corners { done, .. } => done.body,
                }))
            }));
            result.bodies.extend(made.bodies);
        }
        for (i, bead) in result.bodies.iter_mut().skip(source_part.bodies.len()).enumerate() {
            bead.name = Some(format!("Weld Bead {}", i + 1));
        }
        Ok(result)
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        10
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        let input = super::input_layout(inputs, "shape")?;
        if super::has_edges(node.values) {
            // The welded bodies are followed by the beads, and only the geometry says how many
            // beads the edges make.
            None
        } else {
            Some(input.to_vec())
        }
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
    fn weld_creates_fillet_bead_on_concave_l_bracket_edge() {
        // Build an L-shaped union of two overlapping boxes so there is a clean
        // 90° concave inside-corner edge, then find that edge's ordinal via
        // SelectEdges (mode: "concave") and wire it into Weld.
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["l_bracket", "weld"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "base",
                    "type": "primitive",
                    "cache": {"key": "base"},
                    "values": {"primitiveType": "box", "length": 40, "width": 30, "height": 10}
                },
                {
                    "id": "wall_raw",
                    "type": "primitive",
                    "cache": {"key": "wall_raw"},
                    "values": {"primitiveType": "box", "length": 10, "width": 30, "height": 30}
                },
                {
                    "id": "wall",
                    "type": "translate",
                    "cache": {"key": "wall"},
                    "values": {"pos": [-15.0, 0.0, 15.0]}
                },
                {
                    "id": "l_bracket",
                    "type": "boolean",
                    "cache": {"key": "l_bracket"},
                    "values": {"mode": "union"}
                },
                {
                    "id": "sel",
                    "type": "selectedges",
                    "cache": {"key": "sel"},
                    "values": {"mode": "concave"}
                },
                {
                    "id": "weld",
                    "type": "weld",
                    "cache": {"key": "weld"},
                    "values": {"leg1": 4.0, "leg2": 4.0, "crown": 0.5}
                }
            ],
            "connections": [
                {"from": "wall_raw", "to": "wall", "in": "shape", "out": "shape"},
                {"from": "base", "to": "l_bracket", "in": "a", "out": "shape"},
                {"from": "wall", "to": "l_bracket", "in": "b", "out": "shape"},
                {"from": "l_bracket", "to": "sel", "in": "shape", "out": "shape"},
                {"from": "sel", "to": "weld", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("weld request");

        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let weld_part = out.exact_parts.get("weld").expect("weld part");
        assert!(
            weld_part.bodies.len() >= 2,
            "weld output should contain base body + weld bead(s), got {}",
            weld_part.bodies.len()
        );
        let bead_vol = volume(&weld_part.bodies[1].brep);
        assert!(bead_vol > 100.0, "expected realistic weld bead volume, got {bead_vol}");
    }

    /// Every copy of a patterned bracket gets its own bead, and the brackets stay as they were.
    #[test]
    fn weld_beads_every_body_of_a_pattern() {
        let node = |id: &str, kind: &str, values: serde_json::Value| serde_json::json!({"id": id, "type": kind, "cache": {"key": id}, "values": values});
        let evaluate = |mode: &str| {
            let request: Request = serde_json::from_value(serde_json::json!({
                "requestId": 2, "targets": ["row", "weld"], "meshTargets": [],
                "binaryMesh": false,
                "nodes": [
                    node("base", "primitive", serde_json::json!(
                        {"primitiveType": "box", "length": 40, "width": 30, "height": 10})),
                    node("post", "primitive", serde_json::json!(
                        {"primitiveType": "box", "length": 10, "width": 30, "height": 30})),
                    node("wall", "translate", serde_json::json!({"pos": [-15, 0, 15]})),
                    node("bracket", "boolean", serde_json::json!({"mode": "union"})),
                    node("row", "linearpattern", serde_json::json!(
                        {"count": [3, 1, 1], "spacing": [60, 0, 0]})),
                    node("sel", "selectedges", serde_json::json!({"mode": mode})),
                    node("weld", "weld", serde_json::json!({"leg1": 4, "leg2": 4, "crown": 0})),
                ],
                "connections": [
                    {"from": "post", "to": "wall", "in": "shape", "out": "shape"},
                    {"from": "base", "to": "bracket", "in": "a", "out": "shape"},
                    {"from": "wall", "to": "bracket", "in": "b", "out": "shape"},
                    {"from": "bracket", "to": "row", "in": "shape", "out": "shape"},
                    {"from": "row", "to": "sel", "in": "shape", "out": "shape"},
                    {"from": "sel", "to": "weld", "in": "shape", "out": "shape"}
                ]
            }))
            .expect("weld request");
            let out = crate::evaluate_exact(request, crate::EngineCache::new(), None);
            assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
            out
        };

        let out = evaluate("concave");
        let (row, weld) = (&out.exact_parts["row"], &out.exact_parts["weld"]);
        assert_eq!(weld.bodies.len(), 6, "three brackets and three beads");
        for copy in 0..3 {
            assert!(std::sync::Arc::ptr_eq(&row.bodies[copy].brep, &weld.bodies[copy].brep));
            assert_eq!(row.bodies[copy].placement, weld.bodies[copy].placement);
            let bead = &weld.bodies[3 + copy];
            let bead_volume = volume(&bead.brep);
            assert!((bead_volume - 0.5 * 4.0 * 4.0 * 30.0).abs() < 1.0e-6, "{bead_volume}");
            let (lo, hi) = bead.brep.bounds().expect("bead bounds");
            let centre = 60.0 * copy as f64;
            assert!(lo[0] > centre - 20.0 && hi[0] < centre + 20.0, "bead {copy}: {lo:?} {hi:?}");
        }

        let out = evaluate("circular");
        assert_eq!(out.exact_parts["weld"].bodies.len(), 3);
        let warnings = &out.response.node_warnings["weld"];
        assert!(warnings.iter().any(|text| text.contains("matches no edge")), "{warnings:?}");
    }
}
