//! Script: procedural CAD node running a sandboxed Rhai script over `ScxHost`.
//!
//! Parameters come from the node's declared controls (`fn controls()` via
//! [`crate::script_rhai::resolve_script_controls`]) overlaid with any
//! non-reserved values on the node. Declared input ports (`fn inputs()` via
//! [`crate::script_rhai::resolve_script_inputs`], defaulting to `["shape"]`)
//! provide upstream solid bodies accessible by port name (`scx.input("name")`,
//! `scx.inputs("name")`, `scx.has_input("name")`) or flat index (`scx.input(0)`).

use std::sync::Arc;

use nodecraft_node_contract::{
    DEFAULT_SCRIPT_CODE, DEFAULT_SCRIPT_LANGUAGE, is_reserved_script_field,
};

use super::{BuiltinNode, InputState, NodeView, PartEval};
use crate::node_task::ExactNodeTask;
use crate::{Part, RequestIndex, SketchInstance, SketchOutput};

/// Registered for the `script` contract id.
pub(crate) struct ScriptNode;

fn build_script_params(
    language: &str,
    values: &serde_json::Value,
    default_code: Option<&str>,
) -> serde_json::Map<String, serde_json::Value> {
    let mut controls = crate::script_rhai::resolve_script_controls(values);
    if controls.is_empty()
        && let Some(code) = default_code
    {
        controls = if language == "partdown" {
            crate::script_partdown::describe_partdown_controls(code)
        } else {
            crate::script_rhai::describe_script_controls(code).unwrap_or_default()
        };
    }

    let mut params = serde_json::Map::new();
    for control in controls {
        params.insert(control.key, control.default);
    }
    if let Some(obj) = values.as_object() {
        for (key, value) in obj {
            if is_reserved_script_field(key) {
                continue;
            }
            if value.is_null() && params.contains_key(key) {
                continue;
            }
            params.insert(key.clone(), value.clone());
        }
    }
    params
}

impl BuiltinNode for ScriptNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["script"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let language = node
            .values
            .get("language")
            .and_then(serde_json::Value::as_str)
            .filter(|lang| !lang.is_empty())
            .unwrap_or(DEFAULT_SCRIPT_LANGUAGE)
            .to_owned();
        let explicit_code = node.values.get("code").and_then(serde_json::Value::as_str);
        let fallback_code = if language == "partdown" {
            crate::script_partdown::DEFAULT_PARTDOWN_CODE
        } else {
            DEFAULT_SCRIPT_CODE
        };
        let code = explicit_code.unwrap_or(fallback_code).to_owned();
        let default_code = explicit_code.is_none().then_some(code.as_str());
        let params = build_script_params(&language, node.values, default_code);

        let input_ports = crate::script_rhai::resolve_script_inputs(node.values);
        let mut named_inputs = Vec::with_capacity(input_ports.len());
        let mut merged_provenance = Vec::new();
        for port in &input_ports {
            let bodies = match ctx.input_state(port) {
                InputState::Active => match ctx.input_part(&[port.as_str()])? {
                    Some(part) => {
                        for body in &part.bodies {
                            for id in &body.provenance {
                                crate::push_provenance(&mut merged_provenance, id);
                            }
                        }
                        part.realized_bodies()?
                    }
                    None => Vec::new(),
                },
                InputState::Unconnected | InputState::Inactive => Vec::new(),
            };
            named_inputs.push((port.clone(), bodies));
        }

        let result =
            ctx.execute_warned(ExactNodeTask::Script { language, code, params, named_inputs })?;
        let crate::node_task::TaskResult { output, warnings } = result;
        ctx.warn(warnings);
        let (shapes, paths) =
            output.into_script().ok_or_else(|| "Script task returned no output".to_owned())?;
        let mut part = Part::from_bodies(shapes).with_provenance(merged_provenance);
        if !paths.is_empty() {
            let sketches: Vec<Arc<SketchOutput>> = paths
                .into_iter()
                .map(|path| Arc::new(SketchOutput::from_spline_3d(path.points, path.fit_points)))
                .collect();
            ctx.publish_sketch(node, sketches[0].clone());
            part.sketches = sketches
                .into_iter()
                .map(|output| SketchInstance {
                    placement: nodecraft_exact::Placement::from_matrix(
                        nodecraft_exact::Affine3::from_linear_translation(
                            output.rotation,
                            output.offset,
                        ),
                    ),
                    output,
                })
                .collect();
        }
        Ok(part)
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        8
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        crate::script_rhai::resolve_script_inputs(node.values)
            .into_iter()
            .find_map(|port| index.first_incoming(node.id, &port).map(|link| link.from.clone()))
    }
}

#[cfg(test)]
mod tests {
    use nodecraft_node_contract::DEFAULT_SCRIPT_CODE;
    use nodecraft_protocol::Request;

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("brep record");
        nodecraft_step::record_volume(&record).expect("brep volume")
    }

    fn script_request(values: serde_json::Value) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["script"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {"id": "script", "type": "script", "cache": {"key": "s"}, "values": values}
            ],
            "connections": []
        }))
        .expect("script request")
    }

    #[test]
    fn registry_routes_script_node() {
        let builtin = crate::nodes::find("script").expect("script registered");
        assert_eq!(builtin.node_types(), &["script"]);
        assert!(builtin.export_terminal());
        assert_eq!(
            builtin.exact_weight(crate::nodes::NodeView::new(
                "s",
                "script",
                &serde_json::Value::Null,
                false,
            )),
            8
        );
    }

    #[test]
    fn partdown_default_script_evaluates_with_no_errors_through_full_engine() {
        let request = script_request(serde_json::json!({
            "language": "partdown",
            "code": crate::script_partdown::DEFAULT_PARTDOWN_CODE,
        }));
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("script").expect("partdown exact part");
        assert_eq!(part.bodies.len(), 1);
        let vol = volume(&part.bodies[0].brep);
        assert!(vol > 10_000.0 && vol < 30_000.0, "unexpected shelf bracket volume {vol}");
    }

    #[test]
    fn default_script_evaluates_through_eval_and_pool() {
        let request = script_request(serde_json::json!({
            "language": "rhai",
            "code": DEFAULT_SCRIPT_CODE,
        }));
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("script").expect("script exact part");
        assert_eq!(part.bodies.len(), 1);
        let vol = volume(&part.bodies[0].brep);
        let box_minus_hole = 30.0 * 30.0 * 20.0 - std::f64::consts::PI * 36.0 * 20.0;
        assert!(vol > 0.0 && vol < box_minus_hole, "unexpected default script volume {vol}");
    }

    #[test]
    fn overriding_script_parameters_changes_output_volume() {
        let base_out = crate::evaluate_exact(
            script_request(serde_json::json!({ "code": DEFAULT_SCRIPT_CODE })),
            crate::EngineCache::new(),
            None,
        );
        assert!(base_out.response.node_errors.is_empty(), "{:?}", base_out.response.node_errors);
        let base_vol = volume(&base_out.exact_parts["script"].bodies[0].brep);

        let wide_out = crate::evaluate_exact(
            script_request(serde_json::json!({
                "code": DEFAULT_SCRIPT_CODE,
                "width": 50.0,
                "hole_radius": 4.0,
                "fillet_radius": 0.0,
            })),
            crate::EngineCache::new(),
            None,
        );
        assert!(wide_out.response.node_errors.is_empty(), "{:?}", wide_out.response.node_errors);
        let wide_vol = volume(&wide_out.exact_parts["script"].bodies[0].brep);

        let expected_wide = 50.0 * 50.0 * 20.0 - std::f64::consts::PI * 16.0 * 20.0;
        assert!(
            (wide_vol - expected_wide).abs() < 2.0,
            "expected ~{expected_wide}, got {wide_vol}"
        );
        assert!(wide_vol > base_vol, "wider box with smaller hole must have larger volume");
    }

    #[test]
    fn modifier_script_reads_upstream_primitive_and_subtracts_cylinder() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["script"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "box",
                    "type": "primitive",
                    "cache": {"key": "box"},
                    "values": {"primitiveType": "box", "length": 20, "width": 20, "height": 20}
                },
                {
                    "id": "script",
                    "type": "script",
                    "cache": {"key": "script"},
                    "values": {
                        "code": r#"
                            let base = scx.input(0);
                            let hole = scx.cylinder(5.0, 30.0);
                            scx.subtract(base, hole)
                        "#
                    }
                }
            ],
            "connections": [
                {"from": "box", "to": "script", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("modifier script request");

        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("script").expect("script exact part");
        assert_eq!(part.bodies.len(), 1);
        let vol = volume(&part.bodies[0].brep);
        let expected = 8000.0 - std::f64::consts::PI * 25.0 * 20.0;
        assert!((vol - expected).abs() < 2.0, "expected ~{expected}, got {vol}");
    }

    #[test]
    fn suppression_source_passes_through_shape_only_when_connected() {
        let connected: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["script"],
            "meshTargets": [],
            "nodes": [
                {"id": "box", "type": "primitive", "values": {"primitiveType": "box"}},
                {"id": "script", "type": "script", "suppressed": true, "values": {}}
            ],
            "connections": [{"from": "box", "to": "script", "in": "shape", "out": "shape"}]
        }))
        .expect("connected request");
        let index = crate::RequestIndex::new(&connected);
        let builtin = crate::nodes::find("script").expect("script");
        let node = connected.nodes.iter().find(|n| n.id == "script").expect("script node");
        assert_eq!(
            builtin.suppression_source(crate::nodes::NodeView::from(node), &index).as_deref(),
            Some("box")
        );

        let unconnected = script_request(serde_json::json!({}));
        let index = crate::RequestIndex::new(&unconnected);
        assert_eq!(
            builtin.suppression_source(crate::nodes::NodeView::from(&unconnected.nodes[0]), &index),
            None
        );

        let multi_second_only: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["script"],
            "meshTargets": [],
            "nodes": [
                {"id": "item_box", "type": "primitive", "values": {"primitiveType": "box"}},
                {
                    "id": "script",
                    "type": "script",
                    "suppressed": true,
                    "values": {
                        "code": "fn inputs() { [\"target\", \"item\"] }\nscx.box(5, 5, 5)"
                    }
                }
            ],
            "connections": [{"from": "item_box", "to": "script", "in": "item", "out": "shape"}]
        }))
        .expect("multi second only request");
        let index = crate::RequestIndex::new(&multi_second_only);
        let node = multi_second_only.nodes.iter().find(|n| n.id == "script").expect("script node");
        assert_eq!(
            builtin.suppression_source(crate::nodes::NodeView::from(node), &index).as_deref(),
            Some("item_box")
        );
    }

    #[test]
    fn multi_input_script_scatters_item_onto_target_through_eval() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["script"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "target_sphere",
                    "type": "primitive",
                    "cache": {"key": "target"},
                    "values": {"primitiveType": "sphere", "radius": 12.0}
                },
                {
                    "id": "item_cone",
                    "type": "primitive",
                    "cache": {"key": "item"},
                    "values": {"primitiveType": "cone", "bottomRadius": 1.2, "topRadius": 0.0, "height": 3.0}
                },
                {
                    "id": "script",
                    "type": "script",
                    "cache": {"key": "script"},
                    "values": {
                        "code": r#"
                            fn inputs() { ["target", "item"] }
                            fn outputs() { ["shape"] }
                            if !scx.has_input("target") || !scx.has_input("item") {
                                throw "missing required input";
                            }
                            let target = scx.input("target");
                            let item = scx.input("item");
                            let samples = scx.sample_surface(target, 6, 42);
                            let out = [target];
                            for s in samples {
                                let placed = scx.place_on_normal(item, s);
                                if !scx.check(placed) {
                                    throw "scattered body failed check";
                                }
                                out.push(placed);
                            }
                            out
                        "#
                    }
                }
            ],
            "connections": [
                {"from": "target_sphere", "to": "script", "in": "target", "out": "shape"},
                {"from": "item_cone", "to": "script", "in": "item", "out": "shape"}
            ]
        }))
        .expect("multi-input script request");

        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("script").expect("script exact part");
        assert_eq!(part.bodies.len(), 7);
        for body in &part.bodies {
            assert!(volume(&body.brep) > 0.0, "scattered body must have positive volume");
        }
    }

    #[test]
    fn zero_input_generator_script_ignores_unrequested_ports_and_evaluates() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["script"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "unused_box",
                    "type": "primitive",
                    "cache": {"key": "unused"},
                    "values": {"primitiveType": "box", "length": 10, "width": 10, "height": 10}
                },
                {
                    "id": "script",
                    "type": "script",
                    "cache": {"key": "script"},
                    "values": {
                        "code": r#"
                            fn inputs() { [] }
                            if scx.input_count() != 0 || scx.has_input("shape") {
                                throw "expected zero inputs";
                            }
                            scx.box(4.0, 5.0, 6.0)
                        "#
                    }
                }
            ],
            "connections": [
                {"from": "unused_box", "to": "script", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("zero-input script request");

        let index = crate::RequestIndex::new(&request);
        let builtin = crate::nodes::find("script").expect("script");
        let script_node = request.nodes.iter().find(|n| n.id == "script").expect("script node");
        assert_eq!(
            builtin.suppression_source(crate::nodes::NodeView::from(script_node), &index),
            None
        );

        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("script").expect("script exact part");
        assert_eq!(part.bodies.len(), 1);
        let vol = volume(&part.bodies[0].brep);
        assert!((vol - 120.0).abs() < 1.0e-3, "expected 120.0, got {vol}");
    }

    #[test]
    fn rhai_and_partdown_script_paths_drive_downstream_pipe_node() {
        for (lang, code) in [
            (
                "rhai",
                r#"
                    scx.spline([[0.0, 0.0, 0.0], [20.0, 0.0, 10.0], [40.0, 0.0, 0.0]]);
                "#,
            ),
            (
                "partdown",
                r#"
                    spine = curve(along: [[0, 0, 0], [20, 0, 10], [40, 0, 0]], samples: 8)
                "#,
            ),
        ] {
            let request: Request = serde_json::from_value(serde_json::json!({
                "requestId": 1,
                "targets": ["pipe"],
                "meshTargets": [],
                "binaryMesh": false,
                "nodes": [
                    {
                        "id": "script",
                        "type": "script",
                        "cache": {"key": format!("script-{lang}")},
                        "values": {
                            "language": lang,
                            "code": code
                        }
                    },
                    {
                        "id": "pipe",
                        "type": "pipe",
                        "cache": {"key": format!("pipe-{lang}")},
                        "values": {
                            "diameter": 4.0
                        }
                    }
                ],
                "connections": [
                    {"from": "script", "to": "pipe", "in": "path", "out": "shape"}
                ]
            }))
            .expect("script->pipe request");

            let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
            assert!(
                output.response.node_errors.is_empty(),
                "{lang} script->pipe errors: {:?}",
                output.response.node_errors
            );
            let part = output.exact_parts.get("pipe").expect("pipe exact part");
            assert_eq!(part.bodies.len(), 1, "{lang} pipe should produce 1 solid body");
            let vol = volume(&part.bodies[0].brep);
            assert!(vol > 300.0, "{lang} pipe volume should be positive, got {vol}");
        }
    }
}
