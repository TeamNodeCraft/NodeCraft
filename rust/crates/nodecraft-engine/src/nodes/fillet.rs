//! Fillet: round selected edges of every exact body through `OpsSession::blend`.
//!
//! The blend itself stays `node_task::run_edge_session`: it proves the input
//! body, validates the `EdgeTreatment` from the contract fields, resolves the
//! tangent chain and calls `OpsSession`. The body loop, the edge selection, the
//! pass-through and the warnings are `nodes::blend_bodies`, shared with Chamfer
//! and Variable Fillet.

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::ExactNodeTask;
use crate::{Part, RequestIndex};

/// Registered for the `fillet` contract id.
pub(crate) struct Fillet;

impl BuiltinNode for Fillet {
    fn node_types(&self) -> &'static [&'static str] {
        &["fillet"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Fillet has no shape input".into());
        };
        let values = |edges: &[usize]| super::edge_treatment_values(node.values, "fillet", edges);
        super::blend_bodies(node, "Fillet", ctx, &source, false, |body, edges| {
            ExactNodeTask::Fillet { body, values: values(edges) }
        })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        12
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(&node.id, &["shape", "profile"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        // One body per input body, in the same order, whether it was blended or not.
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }
}

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;

    fn request(edges: serde_json::Value) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["box", "fillet"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "box", "type": "primitive", "cache": {"key": "box"},
                 "values": {"primitiveType": "box", "length": 40, "width": 30, "height": 20}},
                {"id": "fillet", "type": "fillet", "cache": {"key": "fillet"},
                 "values": {"continuity": "", "length": 2, "edges": edges}}
            ],
            "connections": [{"from": "box", "to": "fillet", "in": "shape", "out": "shape"}]
        }))
        .expect("fillet request")
    }

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("brep record");
        nodecraft_step::record_volume(&record).expect("brep volume")
    }

    #[test]
    fn registry_routes_fillet() {
        let builtin = crate::nodes::find("fillet").expect("fillet registered");
        assert_eq!(builtin.node_types(), &["fillet"]);
        assert_eq!(
            crate::nodes::find("fillet").map(|node| node.exact_weight(
                crate::nodes::NodeView::new("f", "fillet", &serde_json::Value::Null, false,)
            )),
            Some(12)
        );
    }

    /// Rounding a box edge removes material: the fillet's exact volume is
    /// strictly below the box's, and both are built through the registry.
    #[test]
    fn fillet_volume_is_below_the_source_box_volume() {
        let output = crate::evaluate_exact(
            request(serde_json::json!([{"ordinal": 0}])),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let box_part = output.exact_parts.get("box").expect("box exact part");
        let fillet_part = output.exact_parts.get("fillet").expect("fillet exact part");
        assert_eq!(box_part.bodies.len(), 1);
        assert_eq!(fillet_part.bodies.len(), 1, "one blended body");
        let before = volume(&box_part.bodies[0].brep);
        let after = volume(&fillet_part.bodies[0].brep);
        assert!((before - 24_000.0).abs() < 1.0, "box volume {before}");
        assert!(after > 0.0, "fillet volume {after}");
        assert!(after < before - 1.0, "a fillet removes material: {after} vs {before}");
    }

    /// No selected edges is a pass-through, not an error or a zero-radius blend.
    #[test]
    fn no_edges_passes_the_source_part_through() {
        let output =
            crate::evaluate_exact(request(serde_json::json!([])), crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let box_part = output.exact_parts.get("box").expect("box exact part");
        let fillet_part = output.exact_parts.get("fillet").expect("fillet exact part");
        let before = volume(&box_part.bodies[0].brep);
        let after = volume(&fillet_part.bodies[0].brep);
        assert!((after - before).abs() < 1.0e-6, "pass-through volume {after} vs {before}");
    }

    /// The trait's warning channel writes to the node's `node_warnings` entry;
    /// the blend's warnings come back from `execute_exact_warned` this way.
    #[test]
    fn warnings_are_recorded_on_the_node() {
        use super::super::PartEval as _;
        let request = request(serde_json::json!([{"ordinal": 0}]));
        let node =
            request.nodes.iter().find(|node| node.id == "fillet").expect("fillet node").clone();
        let mut eval = crate::Eval::new(&request, None);
        {
            let mut ctx = crate::nodes::EnginePartEval::new(&mut eval, &node);
            ctx.warn(vec!["rounded past the adjacent face".to_owned()]);
        }
        assert_eq!(
            eval.warnings.get("fillet").map(Vec::as_slice),
            Some(["rounded past the adjacent face".to_owned()].as_slice()),
        );
    }

    /// Wiring `SelectEdges -> Fillet` applies the parametric edge query with
    /// zero manually picked edges.
    #[test]
    fn fillet_consumes_wired_select_edges_query() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["box", "fillet"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {"id": "box", "type": "primitive", "cache": {"key": "box"},
                 "values": {"primitiveType": "box", "length": 40, "width": 30, "height": 20}},
                {"id": "sel", "type": "selectedges", "cache": {"key": "sel"},
                 "values": {"mode": "topmost"}},
                {"id": "fillet", "type": "fillet", "cache": {"key": "fillet"},
                 "values": {"continuity": "", "length": 2}}
            ],
            "connections": [
                {"from": "box", "to": "sel", "in": "shape", "out": "shape"},
                {"from": "sel", "to": "fillet", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("select edges fillet request");
        let output = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let before = volume(&output.exact_parts.get("box").expect("box").bodies[0].brep);
        let after = volume(&output.exact_parts.get("fillet").expect("fillet").bodies[0].brep);
        assert!(
            after < before - 1.0,
            "wired SelectEdges fillet must remove material: {after} vs {before}"
        );
        assert!(
            output.response.node_reports.contains_key("sel"),
            "SelectEdges publishes node_report"
        );
    }

    /// Fillet, Chamfer and Variable Fillet run one shared body loop (`nodes::blend_bodies`), so
    /// the multi-body tests below run all three. Each entry is the node type and the
    /// cross-section area its size-2 treatment takes off a square edge.
    const TREATMENTS: [(&str, f64); 3] = [
        ("fillet", (1.0 - std::f64::consts::FRAC_PI_4) * 4.0),
        ("chamfer", 2.0),
        ("variable_fillet", (1.0 - std::f64::consts::FRAC_PI_4) * 4.0),
    ];

    /// Values that ask one of the [`TREATMENTS`] for size 2.
    fn size_two(kind: &str) -> serde_json::Value {
        if kind == "variable_fillet" {
            serde_json::json!({"startRadius": 2, "endRadius": 2})
        } else {
            serde_json::json!({"length": 2})
        }
    }

    fn node(id: &str, node_type: &str, values: serde_json::Value) -> serde_json::Value {
        serde_json::json!({"id": id, "type": node_type, "cache": {"key": id}, "values": values})
    }

    fn block(id: &str, size: [f64; 3]) -> serde_json::Value {
        node(
            id,
            "primitive",
            serde_json::json!({
                "primitiveType": "box", "length": size[0], "width": size[1], "height": size[2]
            }),
        )
    }

    /// A graph that asks for every node, with links that all feed `shape` ports.
    fn graph(nodes: &[serde_json::Value], links: &[(&str, &str)]) -> Request {
        let targets: Vec<&serde_json::Value> = nodes.iter().map(|node| &node["id"]).collect();
        let connections: Vec<serde_json::Value> = links
            .iter()
            .map(|(from, to)| {
                serde_json::json!({"from": from, "to": to, "in": "shape", "out": "shape"})
            })
            .collect();
        serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": targets, "meshTargets": [], "binaryMesh": false,
            "nodes": nodes, "connections": connections
        }))
        .expect("blend request")
    }

    fn run(nodes: &[serde_json::Value], links: &[(&str, &str)]) -> crate::EngineOutput {
        crate::evaluate_exact(graph(nodes, links), crate::EngineCache::new(), None)
    }

    fn volumes(output: &crate::EngineOutput, id: &str) -> Vec<f64> {
        output.exact_parts[id].bodies.iter().map(|body| volume(&body.brep)).collect()
    }

    /// World bounds of each body, placement applied.
    fn bounds(output: &crate::EngineOutput, id: &str) -> Vec<([f64; 3], [f64; 3])> {
        output.exact_parts[id]
            .bodies
            .iter()
            .map(|body| {
                nodecraft_exact::realize_brep(&body.brep, &body.placement)
                    .expect("placed body")
                    .bounds()
                    .expect("bounds")
            })
            .collect()
    }

    fn assert_volumes(actual: &[f64], expected: &[f64], context: &str) {
        assert_eq!(actual.len(), expected.len(), "{context}: body count, volumes {actual:?}");
        for (body, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < 1.0e-3,
                "{context}: body {body} volume {actual}, expected {expected}"
            );
        }
    }

    /// Box -> Linear Pattern (3) -> SelectEdges (vertical) -> blend treats the four 20 mm
    /// uprights of every copy, in place, and the copies still share one B-rep.
    #[test]
    fn a_wired_selection_treats_every_pattern_copy() {
        for (kind, area) in TREATMENTS {
            let output = run(
                &[
                    block("box", [40.0, 30.0, 20.0]),
                    node(
                        "row",
                        "linearpattern",
                        serde_json::json!({"count": [3, 1, 1], "spacing": [60, 0, 0]}),
                    ),
                    node("sel", "selectedges", serde_json::json!({"mode": "vertical"})),
                    node("blend", kind, size_two(kind)),
                ],
                &[("box", "row"), ("row", "sel"), ("sel", "blend")],
            );
            assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
            assert!(!output.response.node_warnings.contains_key("blend"), "{kind}");
            let expected = 24_000.0 - 4.0 * area * 20.0;
            assert_volumes(&volumes(&output, "blend"), &[expected; 3], kind);
            for (copy, (lo, hi)) in bounds(&output, "blend").into_iter().enumerate() {
                let centre = 60.0 * copy as f64;
                assert!((lo[0] - (centre - 20.0)).abs() < 1.0e-4, "{kind} copy {copy}: {lo:?}");
                assert!((hi[0] - (centre + 20.0)).abs() < 1.0e-4, "{kind} copy {copy}: {hi:?}");
            }
            assert_eq!(
                output.response.node_reports["sel"]["matched_edges"], 12,
                "the report counts the edges the {kind} consumed"
            );
            let bodies = &output.exact_parts["blend"].bodies;
            for body in &bodies[1..] {
                assert!(
                    std::sync::Arc::ptr_eq(&bodies[0].brep, &body.brep),
                    "{kind}: copies of one body are blended once"
                );
                assert_eq!(bodies[0].key, body.key, "{kind}: and share one display plan");
            }
        }
    }

    fn moved(id: &str, values: serde_json::Value) -> serde_json::Value {
        node(id, "translate", values)
    }

    /// Two different bodies: each is searched in its placed position, so a box turned on its
    /// side offers the edges that are vertical now, and a body with no match is handed on
    /// untouched. Names, colours and provenance stay with their body.
    #[test]
    fn a_wired_selection_is_resolved_on_each_placed_body() {
        for (kind, area) in TREATMENTS {
            let output = run(
                &[
                    block("upright", [40.0, 30.0, 20.0]),
                    block("bar", [40.0, 30.0, 20.0]),
                    moved("turned", serde_json::json!({"pos": [100, 0, 0], "rot": [0, 90, 0]})),
                    node("ball", "primitive", serde_json::json!({"primitiveType": "sphere"})),
                    moved("aside", serde_json::json!({"pos": [0, 200, 0]})),
                    node("part", "combine", serde_json::json!({})),
                    node("sel", "selectedges", serde_json::json!({"mode": "vertical"})),
                    node("blend", kind, size_two(kind)),
                ],
                &[
                    ("bar", "turned"),
                    ("ball", "aside"),
                    ("upright", "part"),
                    ("turned", "part"),
                    ("aside", "part"),
                    ("part", "sel"),
                    ("sel", "blend"),
                ],
            );
            assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
            let ball = volumes(&output, "ball")[0];
            assert_volumes(
                &volumes(&output, "blend"),
                &[24_000.0 - 4.0 * area * 20.0, 24_000.0 - 4.0 * area * 40.0, ball],
                kind,
            );
            assert_eq!(output.response.node_reports["sel"]["matched_edges"], 8, "{kind}");

            let (before, after) = (&output.exact_parts["sel"], &output.exact_parts["blend"]);
            for (body, (was, is)) in
                bounds(&output, "sel").iter().zip(bounds(&output, "blend")).enumerate()
            {
                for axis in 0..3 {
                    assert!((was.0[axis] - is.0[axis]).abs() < 1.0e-6, "{kind} body {body} moved");
                    assert!((was.1[axis] - is.1[axis]).abs() < 1.0e-6, "{kind} body {body} moved");
                }
            }
            for (body, source) in ["upright", "bar", "ball"].iter().enumerate() {
                let chain = &after.bodies[body].provenance;
                assert_eq!(chain.first().map(String::as_str), Some(*source), "{kind}: {chain:?}");
                assert_eq!(chain.last().map(String::as_str), Some("blend"), "{kind}: {chain:?}");
                let made = after.bodies[body]
                    .face_origins
                    .iter()
                    .filter(|origin| origin.as_deref() == Some("blend"))
                    .count();
                assert_eq!(made, if body == 2 { 0 } else { 4 }, "{kind}: faces made on {source}");
            }
            assert_eq!(after.bodies[2].key, before.bodies[2].key, "{kind}: untouched body");
            assert_ne!(after.bodies[0].key, before.bodies[0].key, "{kind}: new geometry");
        }
    }

    /// Everything a body carries besides its geometry survives the blend, on every body.
    #[test]
    fn each_body_keeps_its_name_colour_and_material() {
        for (kind, _) in TREATMENTS {
            let request = graph(
                &[
                    block("box", [40.0, 30.0, 20.0]),
                    node("steel", "part", serde_json::json!({"partName": "Bracket"})),
                    node(
                        "row",
                        "linearpattern",
                        serde_json::json!({"count": [2, 1, 1], "spacing": [60, 0, 0]}),
                    ),
                    node("sel", "selectedges", serde_json::json!({"mode": "vertical"})),
                    node("blend", kind, size_two(kind)),
                ],
                &[("box", "steel"), ("steel", "row"), ("row", "sel"), ("sel", "blend")],
            );
            let mut eval = crate::Eval::new(&request, None);
            let part = eval.evaluate_part("blend").expect("blended part");
            assert_eq!(part.bodies.len(), 2, "{kind}");
            for (body, source) in part.bodies.iter().zip(&eval.parts["sel"].bodies) {
                assert!(source.name.as_deref().is_some_and(|name| name.contains("Bracket")));
                assert_eq!(body.name, source.name, "{kind}");
                assert_eq!(body.color, source.color, "{kind}");
                assert_eq!(body.material, source.material, "{kind}");
                assert_eq!(body.placement, source.placement, "{kind}");
                let painted = body.body.brep().face_colors();
                assert!(source.color.is_some() && painted.len() >= 6, "{kind}: {painted:?}");
            }
        }
    }

    /// A wired query that matches nothing is not the same as an unconfigured node: the shape
    /// is unchanged, and the node says why. With nothing picked or wired it stays silent.
    #[test]
    fn a_selection_that_matches_nothing_warns_and_no_selection_does_not() {
        for (kind, _) in TREATMENTS {
            for copies in [1, 3] {
                let row = serde_json::json!({"count": [copies, 1, 1], "spacing": [60, 0, 0]});
                let wired = run(
                    &[
                        block("box", [40.0, 30.0, 20.0]),
                        node("row", "linearpattern", row.clone()),
                        node("sel", "selectedges", serde_json::json!({"mode": "concave"})),
                        node("blend", kind, size_two(kind)),
                    ],
                    &[("box", "row"), ("row", "sel"), ("sel", "blend")],
                );
                assert!(wired.response.node_errors.is_empty(), "{:?}", wired.response.node_errors);
                assert_volumes(&volumes(&wired, "blend"), &vec![24_000.0; copies], kind);
                let warnings =
                    wired.response.node_warnings.get("blend").cloned().unwrap_or_default();
                assert_eq!(warnings.len(), 1, "{kind} x{copies}: {warnings:?}");
                assert!(warnings[0].contains("matches no edge"), "{kind}: {warnings:?}");
                assert_eq!(wired.response.node_reports["sel"]["matched_edges"], 0);

                let fresh = run(
                    &[
                        block("box", [40.0, 30.0, 20.0]),
                        node("row", "linearpattern", row),
                        node("blend", kind, size_two(kind)),
                    ],
                    &[("box", "row"), ("row", "blend")],
                );
                assert!(fresh.response.node_errors.is_empty(), "{:?}", fresh.response.node_errors);
                assert!(!fresh.response.node_warnings.contains_key("blend"), "{kind} x{copies}");
                assert_volumes(&volumes(&fresh, "blend"), &vec![24_000.0; copies], kind);
            }
        }
    }

    /// A feature reads the selection node directly on its input. One further up the wire used to
    /// be ignored without a word; a selection another feature already took is not meant for it.
    #[test]
    fn a_selection_that_does_not_reach_the_node_warns() {
        let sel = || node("sel", "selectedges", serde_json::json!({"mode": "vertical"}));
        let size = [40.0, 30.0, 20.0];
        for (kind, _) in TREATMENTS {
            let blocked = run(
                &[
                    block("box", size),
                    sel(),
                    node("paint", "look", serde_json::json!({})),
                    node("blend", kind, size_two(kind)),
                ],
                &[("box", "sel"), ("sel", "paint"), ("paint", "blend")],
            );
            assert!(blocked.response.node_errors.is_empty(), "{:?}", blocked.response.node_errors);
            assert_volumes(&volumes(&blocked, "blend"), &[24_000.0], kind);
            let warnings = blocked.response.node_warnings.get("blend").cloned().unwrap_or_default();
            assert_eq!(warnings.len(), 1, "{kind}: {warnings:?}");
            assert!(warnings[0].contains("wire sel directly"), "{kind}: {warnings:?}");

            let taken = run(
                &[
                    block("box", size),
                    sel(),
                    node("first", kind, size_two(kind)),
                    node("blend", kind, size_two(kind)),
                ],
                &[("box", "sel"), ("sel", "first"), ("first", "blend")],
            );
            assert!(taken.response.node_errors.is_empty(), "{:?}", taken.response.node_errors);
            assert!(taken.response.node_warnings.is_empty(), "{:?}", taken.response.node_warnings);
        }
    }

    fn picked_row(kind: &str, edges: serde_json::Value) -> crate::EngineOutput {
        let mut values = size_two(kind);
        values["edges"] = edges;
        run(
            &[
                block("box", [40.0, 30.0, 20.0]),
                node(
                    "row",
                    "linearpattern",
                    serde_json::json!({"count": [3, 1, 1], "spacing": [60, 0, 0]}),
                ),
                node("blend", kind, values),
            ],
            &[("box", "row"), ("row", "blend")],
        )
    }

    /// The viewport saves a multi-body pick as `body:B:edge:N`: each one goes to its own body.
    #[test]
    fn viewport_picks_treat_the_body_they_name() {
        let brep = crate::scx_test_box([-20.0, -15.0, 0.0], [20.0, 15.0, 20.0]);
        let vertical =
            crate::nodes::select_topo::query_edges(&brep, &serde_json::json!({"mode": "vertical"}));
        let (first, second) = (vertical[0], vertical[1]);
        for (kind, area) in TREATMENTS {
            let output = picked_row(
                kind,
                serde_json::json!([
                    {"id": format!("body:1:edge:{first}")},
                    {"id": format!("body:2:edge:{first}")},
                    {"id": format!("body:2:edge:{second}")}
                ]),
            );
            assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
            assert_volumes(
                &volumes(&output, "blend"),
                &[24_000.0, 24_000.0 - area * 20.0, 24_000.0 - 2.0 * area * 20.0],
                kind,
            );
        }
    }

    /// A pick that does not say which of several bodies it is on, or names one the Part does
    /// not have, is an error on the node, never a guess.
    #[test]
    fn a_pick_without_a_usable_body_is_an_error() {
        for (kind, _) in TREATMENTS {
            for (edges, expected) in [
                (serde_json::json!([{"id": "edge:0"}]), "which of the 3 bodies"),
                (serde_json::json!([{"ordinal": 0}]), "which of the 3 bodies"),
                (serde_json::json!([{"id": "body:7:edge:0"}]), "names body 7"),
                (serde_json::json!([{"id": "body:x:edge:0"}]), "body:x:edge:0"),
                (serde_json::json!([{"id": "body:1:edge:99"}]), "body:1"),
            ] {
                let output = picked_row(kind, edges.clone());
                let error = output.response.node_errors.get("blend").cloned().unwrap_or_default();
                assert!(error.contains(expected), "{kind} {edges}: {error:?}");
            }
        }
    }

    /// Every copy fails or none does: a 1 mm square post cannot take a 2 mm treatment on all
    /// four uprights, so the node reports that body instead of handing on the block alone.
    #[test]
    fn one_body_failing_names_it_and_blends_nothing() {
        for (kind, _) in TREATMENTS {
            let output = run(
                &[
                    block("block", [40.0, 30.0, 20.0]),
                    block("post", [1.0, 1.0, 20.0]),
                    moved("aside", serde_json::json!({"pos": [60, 0, 0]})),
                    node("part", "combine", serde_json::json!({})),
                    node("sel", "selectedges", serde_json::json!({"mode": "vertical"})),
                    node("blend", kind, size_two(kind)),
                ],
                &[
                    ("block", "part"),
                    ("post", "aside"),
                    ("aside", "part"),
                    ("part", "sel"),
                    ("sel", "blend"),
                ],
            );
            let error = output.response.node_errors.get("blend").cloned().unwrap_or_default();
            assert!(error.contains("body:1"), "{kind}: {error:?}");
            assert_volumes(&volumes(&output, "blend"), &[24_000.0, 20.0], kind);
        }
    }

    /// A two-distance chamfer measures its first distance on the face that looks up in the
    /// world, so a body lying on its side may not be blended in its own frame.
    #[test]
    fn a_two_distance_chamfer_reads_up_from_the_world_on_turned_copies() {
        let chamfer = serde_json::json!({
            "chamferType": "two-distance", "length": 4, "distance2": 1, "tangentChain": false
        });
        let output = run(
            &[
                block("box", [40.0, 30.0, 20.0]),
                moved("turned", serde_json::json!({"pos": [100, 0, 0], "rot": [90, 0, 0]})),
                node("part", "combine", serde_json::json!({})),
                node("sel", "selectedges", serde_json::json!({"mode": "topmost"})),
                node("blend", "chamfer", chamfer),
            ],
            &[
                ("box", "turned"),
                ("box", "part"),
                ("turned", "part"),
                ("part", "sel"),
                ("sel", "blend"),
            ],
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        for (body, width) in [(0usize, 30.0), (1, 20.0)] {
            let placed = &output.exact_parts["blend"].bodies[body];
            let brep =
                nodecraft_exact::realize_brep(&placed.brep, &placed.placement).expect("placed");
            let (_, hi) = brep.bounds().expect("bounds");
            let top: Vec<_> = brep
                .inner()
                .vertices()
                .map(|vertex| vertex.point())
                .filter(|point| (point.z - hi[2]).abs() < 1.0e-4)
                .collect();
            let span = |axis: fn(&nodecraft_solidcore::scx_num::vector3d::Point3) -> f64| {
                top.iter().map(axis).fold(f64::MIN, f64::max)
                    - top.iter().map(axis).fold(f64::MAX, f64::min)
            };
            assert!((span(|p| p.x) - 32.0).abs() < 1.0e-6, "body {body}: 4 mm in on the top face");
            assert!((span(|p| p.y) - (width - 8.0)).abs() < 1.0e-6, "body {body}: {top:?}");
        }
    }

    /// The worker path answers the wired query itself (`ParallelPartEval`); it must treat the
    /// same bodies, and warn the same way, as the serial walk.
    #[test]
    fn parallel_evaluation_treats_the_same_bodies() {
        let mut nodes = Vec::new();
        let mut links = Vec::new();
        let ids: Vec<[String; 4]> = ["vertical", "horizontal", "concave"]
            .iter()
            .map(|mode| ["box", "row", "sel", "blend"].map(|part| format!("{part}-{mode}")))
            .collect();
        for (mode, [solid, row, sel, blend]) in
            ["vertical", "horizontal", "concave"].iter().zip(&ids)
        {
            nodes.extend([
                block(solid, [40.0, 30.0, 20.0]),
                node(
                    row,
                    "linearpattern",
                    serde_json::json!({"count": [2, 1, 1], "spacing": [60, 0, 0]}),
                ),
                node(sel, "selectedges", serde_json::json!({"mode": mode})),
                node(blend, "chamfer", serde_json::json!({"length": 2})),
            ]);
            links.extend([
                serde_json::json!({"from": solid, "to": row, "in": "shape", "out": "shape"}),
                serde_json::json!({"from": row, "to": sel, "in": "shape", "out": "shape"}),
                serde_json::json!({"from": sel, "to": blend, "in": "shape", "out": "shape"}),
            ]);
        }
        let targets: Vec<&String> = ids.iter().map(|ids| &ids[3]).collect();
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": targets, "meshTargets": [], "binaryMesh": false,
            "nodes": nodes, "connections": links
        }))
        .expect("parallel request");
        let order = crate::evaluation_order_for_targets(&request);
        let mut parallel = crate::Eval::new(&request, None);
        let ran = parallel.try_evaluate_exact_parallel(&order);
        assert!(ran || crate::kernel_pool::shared_pool().workers() <= 1);
        let mut serial = crate::Eval::new(&request, None);
        for id in &order {
            serial.evaluate_part_only(id);
        }
        for eval in [&parallel, &serial] {
            assert!(eval.errors.is_empty(), "{:?}", eval.errors);
            for [_, _, _, blend] in &ids {
                let volumes: Vec<f64> = eval.parts[blend]
                    .bodies
                    .iter()
                    .map(|body| body.body.volume().expect("volume"))
                    .collect();
                let warned = eval.warnings.contains_key(blend);
                if blend.ends_with("concave") {
                    assert_volumes(&volumes, &[24_000.0; 2], blend);
                    assert!(warned, "{blend} must warn");
                } else {
                    assert!(volumes.iter().all(|volume| *volume < 23_900.0), "{blend} {volumes:?}");
                    assert!((volumes[0] - volumes[1]).abs() < 1.0e-6, "{blend} {volumes:?}");
                    assert!(!warned, "{blend}: {:?}", eval.warnings.get(blend));
                }
            }
        }
    }

    /// The displayed mesh shows the rounds on every copy and at that copy's place. The enclosed
    /// volume of one copy's triangles is taken from the triangles right of the copy before it.
    #[test]
    fn the_displayed_mesh_shows_every_blended_copy() {
        let mut request = graph(
            &[
                block("box", [40.0, 30.0, 20.0]),
                node(
                    "row",
                    "linearpattern",
                    serde_json::json!({"count": [3, 1, 1], "spacing": [60, 0, 0]}),
                ),
                node("sel", "selectedges", serde_json::json!({"mode": "vertical"})),
                node("blend", "chamfer", serde_json::json!({"length": 2})),
            ],
            &[("box", "row"), ("row", "sel"), ("sel", "blend")],
        );
        request.mesh_targets = Some(vec!["blend".to_owned()]);
        let output = crate::evaluate(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let mesh = &output.meshes["blend"].mesh;
        let mut enclosed = [0.0_f64; 3];
        for face in &mesh.faces {
            let [a, b, c] = face.map(|vertex| mesh.vertices[vertex as usize].map(f64::from));
            let copy = ((a[0] + b[0] + c[0]) / 3.0 / 60.0).round() as usize;
            enclosed[copy] += (a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
                / 6.0;
        }
        for (copy, enclosed) in enclosed.into_iter().enumerate() {
            let expected = 24_000.0 - 4.0 * 2.0 * 20.0;
            assert!((enclosed - expected).abs() < 0.1, "copy {copy}: {enclosed}, not {expected}");
        }
    }

    /// A mirrored copy is not a rigid placement, so it is blended as placed geometry.
    #[test]
    fn a_mirrored_copy_is_blended_too() {
        for (kind, area) in TREATMENTS {
            let output = run(
                &[
                    block("box", [40.0, 30.0, 20.0]),
                    moved("right", serde_json::json!({"pos": [50, 0, 0]})),
                    node(
                        "pair",
                        "mirror",
                        serde_json::json!({"plane": "yz", "offset": 0, "combine": true}),
                    ),
                    node("sel", "selectedges", serde_json::json!({"mode": "vertical"})),
                    node("blend", kind, size_two(kind)),
                ],
                &[("box", "right"), ("right", "pair"), ("pair", "sel"), ("sel", "blend")],
            );
            assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
            assert_volumes(&volumes(&output, "blend"), &[24_000.0 - 4.0 * area * 20.0; 2], kind);
            for (body, (was, is)) in
                bounds(&output, "sel").iter().zip(bounds(&output, "blend")).enumerate()
            {
                assert!((was.0[0] - is.0[0]).abs() < 1.0e-6, "{kind} body {body} moved");
                assert!((was.1[0] - is.1[0]).abs() < 1.0e-6, "{kind} body {body} moved");
            }
        }
    }

    /// Picks saved while the input had several bodies still work after the bodies are joined
    /// into one: the saved centre finds the edge.
    #[test]
    fn a_pick_saved_on_a_second_body_survives_joining_the_bodies() {
        for (kind, area) in TREATMENTS {
            let mut values = size_two(kind);
            values["edges"] =
                serde_json::json!([{"id": "body:1:edge:3", "center": [20.0, 15.0, 0.0]}]);
            let output = run(
                &[block("box", [40.0, 30.0, 20.0]), node("blend", kind, values)],
                &[("box", "blend")],
            );
            assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
            assert_volumes(&volumes(&output, "blend"), &[24_000.0 - area * 20.0], kind);
        }
    }

    /// A G2 fillet on an extruded G2-rounded frame must tessellate cleanly with
    /// zero inverted triangles and well-aligned geometric/surface normals at
    /// display tolerances (no sawtooth sliver pinches along the blend rim).
    #[test]
    fn g2_fillet_on_g2_extruded_frame_has_no_inverted_or_sliver_triangles() {
        let mut sk = crate::sketch::Sketch::new();
        let p0 = sk.add_point(crate::sketch::Vec2::new(-57.0, -49.0), None).unwrap();
        let p1 = sk.add_point(crate::sketch::Vec2::new(57.0, -49.0), None).unwrap();
        let p2 = sk.add_point(crate::sketch::Vec2::new(57.0, 49.0), None).unwrap();
        let p3 = sk.add_point(crate::sketch::Vec2::new(-57.0, 49.0), None).unwrap();
        let l0 = sk.add_line_pts(p0, p1, None).unwrap();
        let l1 = sk.add_line_pts(p1, p2, None).unwrap();
        let l2 = sk.add_line_pts(p2, p3, None).unwrap();
        let l3 = sk.add_line_pts(p3, p0, None).unwrap();
        for (a, b) in [(l0, l1), (l1, l2), (l2, l3), (l3, l0)] {
            crate::sketch::g2_fillet_corner(
                &mut sk,
                a,
                b,
                18.0,
                crate::sketch::DEFAULT_G2_SMOOTHNESS,
            )
            .expect("g2 corner");
        }
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["fillet"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {"id": "sketch", "type": "sketch", "cache": {"key": "sketch"},
                 "values": {"sketch": serde_json::to_value(&sk).unwrap()}},
                {"id": "scale", "type": "scale", "cache": {"key": "scale"},
                 "values": {"factor": 0.75}},
                {"id": "boolean", "type": "boolean", "cache": {"key": "boolean"},
                 "values": {"mode": "subtract"}},
                {"id": "extrude", "type": "extrude", "cache": {"key": "extrude"},
                 "values": {"operation": "new", "amount": 10.0}},
                {"id": "fillet", "type": "fillet", "cache": {"key": "fillet"},
                 "values": {"continuity": "G2", "length": 2.0, "edges": [{"center": [0.0, 49.0, 10.0], "id": "edge:0"}]}}
            ],
            "connections": [
                {"from": "sketch", "to": "boolean", "in": "a", "out": "sketch"},
                {"from": "sketch", "to": "scale", "in": "shape", "out": "sketch"},
                {"from": "scale", "to": "boolean", "in": "b", "out": "shape"},
                {"from": "boolean", "to": "extrude", "in": "profile", "out": "shape"},
                {"from": "extrude", "to": "fillet", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("g2 fillet frame request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let body = &out.exact_parts["fillet"].bodies[0];
        for tol in [0.35, 0.10] {
            let display = nodecraft_layers::tessellate_kernel(&body.brep, tol).expect("tess");
            let m = &display.mesh;
            assert!(m.exact_normals);
            let mut inverted = 0usize;
            let mut min_dot_tn = 1.0_f32;
            for tri in &m.faces {
                let pa = m.vertices[tri[0] as usize];
                let pb = m.vertices[tri[1] as usize];
                let pc = m.vertices[tri[2] as usize];
                let u = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                let v = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
                let cx = u[1] * v[2] - u[2] * v[1];
                let cy = u[2] * v[0] - u[0] * v[2];
                let cz = u[0] * v[1] - u[1] * v[0];
                let len = (cx * cx + cy * cy + cz * cz).sqrt();
                if len < 1.0e-10 {
                    continue;
                }
                let tn = [cx / len, cy / len, cz / len];
                let na = m.normals[tri[0] as usize];
                let nb = m.normals[tri[1] as usize];
                let nc = m.normals[tri[2] as usize];
                let avg = [na[0] + nb[0] + nc[0], na[1] + nb[1] + nc[1], na[2] + nb[2] + nc[2]];
                let alen = (avg[0] * avg[0] + avg[1] * avg[1] + avg[2] * avg[2]).sqrt().max(1e-12);
                let dot_tn = (tn[0] * avg[0] + tn[1] * avg[1] + tn[2] * avg[2]) / alen;
                if dot_tn < 0.0 {
                    inverted += 1;
                }
                min_dot_tn = min_dot_tn.min(dot_tn);
            }
            assert_eq!(inverted, 0, "tol={tol}: G2 fillet mesh must have zero inverted triangles");
            assert!(
                min_dot_tn > 0.75,
                "tol={tol}: G2 fillet triangle normals must align with surface normals (min_dot={min_dot_tn:.4})"
            );
        }
    }
}
