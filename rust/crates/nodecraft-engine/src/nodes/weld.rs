//! Weld: exact fillet weld beads along selected inside-corner edges via `scx-weld`.
//!
//! Consumes viewport edge picks in `values["edges"]` or a wired upstream
//! `SelectEdges` node (sharing the same `merge_edge_values` +
//! `select_edges_from_values` invariant as Fillet and Chamfer). Passes the
//! input through unchanged when no edges are selected yet.

use std::collections::HashSet;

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
        let mut solids = source_part.realized_bodies()?;
        if solids.len() != 1 {
            if !super::has_edges(node.values) {
                return Ok((*source_part).clone());
            }
            return Err(format!("Weld requires exactly one solid body, got {}", solids.len()));
        }
        let source = solids.pop().expect("one solid body");

        let Some(merged) = super::merge_edge_values(node.values, ctx, source.brep()) else {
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

        let selections = crate::blend::edge::select_edges_from_values(source.brep(), &merged)
            .map_err(|error| format!("Weld edge selection failed: {error}"))?;
        let mut seen = HashSet::new();
        let mut edge_ids = Vec::new();
        for sel in selections {
            if seen.insert(sel.edge) {
                edge_ids.push(sel.edge);
            }
        }
        if edge_ids.is_empty() {
            return Ok((*source_part).clone());
        }

        let legs = Legs::Distances([Length::from_mm(leg1), Length::from_mm(leg2)]);
        let crown = if crown_mm.abs() <= 1.0e-6 {
            Crown::Flat
        } else if crown_mm > 0.0 {
            Crown::Convex(Length::from_mm(crown_mm))
        } else {
            Crown::Concave(Length::from_mm(-crown_mm))
        };

        let joints: Vec<BeadJoint> = edge_ids
            .into_iter()
            .map(|edge| BeadJoint::Edge {
                part: 0,
                joint: Joint { edge, legs, along: None, across: None },
            })
            .collect();

        let run = BeadRun::whole();
        let welds = nodecraft_solidcore::with_cx(|cx| {
            beads(&[source.brep().inner()], &joints, crown, &run, cx)
        })
        .map_err(|error| format!("Weld bead generation failed: {error}"))?;

        let mut bodies = Vec::with_capacity(1 + welds.len());
        bodies.push(source);
        for weld in welds {
            let bead_brep = match weld {
                Weld::Alone { bead, .. } => bead.done.body,
                Weld::Corners { done, .. } => done.body,
            };
            bodies.push(SolidBody::new(Brep::new(bead_brep)));
        }

        let mut result = Part::from_bodies(bodies);
        if let (Some(dst), Some(src)) = (result.bodies.first_mut(), source_part.bodies.first()) {
            dst.name = src.name.clone();
            dst.color = src.color;
            dst.material = src.material;
            dst.provenance = src.provenance.clone();
        }
        for (i, bead_inst) in result.bodies.iter_mut().skip(1).enumerate() {
            bead_inst.name = Some(format!("Weld Bead {}", i + 1));
        }
        result.sketches = source_part.sketches.clone();
        result.datums = source_part.datums.clone();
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
            Some(vec![node.id.to_owned()])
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
}
