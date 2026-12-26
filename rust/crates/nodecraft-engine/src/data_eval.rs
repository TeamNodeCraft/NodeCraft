//! Dataflow facade wiring [`nodecraft_data`] with Sketch boundary resolution,
//! Rhai script data evaluation and the measured values of geometry nodes.

use std::collections::{BTreeMap, HashMap};

pub use nodecraft_data::*;
use nodecraft_node_contract::OutputPortKind;
use serde_json::Value;

/// Key of a node report that holds the node's data output values by port name. The Inspector
/// lists no report key that starts with `_`.
pub const OUTPUTS_REPORT_KEY: &str = "_outputs";

/// Reports of an evaluation, by node id ([`crate::Response::node_reports`]).
pub type NodeReports = BTreeMap<String, BTreeMap<String, Value>>;

/// What a wire brings to the node that reads it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum WireKind {
    /// A Part, sketch, datum or selection, resolved by the reader itself.
    Geometry,
    /// The value of a data node or a script.
    Value,
    /// A value of an evaluated geometry node, such as a volume.
    Measured,
    /// The reader wants a value and this wire can never have one; the reason.
    Missing(String),
}

/// Whether `node` is evaluated by the data evaluator. A script counts when its code can give
/// values; it is a geometry node as well.
pub(crate) fn computes_values(node: &DataNodeRef<'_>) -> bool {
    is_data_node(node.node_type)
        || matches!(node.node_type, "time" | "wave" | "keyframe" | "motionplan")
        || (node.node_type == "script" && {
            let code = node.values.get("code").and_then(Value::as_str).unwrap_or("");
            crate::script_rhai::may_compute_data(code, node.values)
        })
}

/// Classify the wire from output `out` of `source` to `input` of `reader`.
pub(crate) fn wire_kind(
    source: &DataNodeRef<'_>,
    out: &str,
    reader: &DataNodeRef<'_>,
    input: &str,
) -> WireKind {
    use nodecraft_node_contract as contract;
    let animated = contract::is_realtime_animation_node;
    // `shape` is also what a document stores when it names no output.
    let unnamed = matches!(out, "" | "shape");
    let is_driver_port =
        (animated(reader.node_type) || reader.node_type == "joint") && input == "driver";
    let takes_geometry = contract::is_geometry_input(reader.node_type, input)
        || (reader.node_type == "populate" && input == "boundary")
        || is_driver_port;
    if animated(source.node_type) && animated(reader.node_type) {
        return WireKind::Geometry;
    }
    if animated(source.node_type) {
        return if matches!(reader.node_type, "ik" | "script") {
            WireKind::Value
        } else if takes_geometry {
            WireKind::Geometry
        } else {
            WireKind::Missing(format!(
                "{} is an animation, whose values exist only during playback",
                source.id
            ))
        };
    }
    if computes_values(source) {
        return if takes_geometry && (unnamed || is_driver_port) && source.node_type != "script" {
            WireKind::Geometry
        } else if is_driver_port {
            WireKind::Geometry
        } else {
            WireKind::Value
        };
    }
    if takes_geometry {
        return WireKind::Geometry;
    }
    let kind = contract::output_port_kind(source.node_type, out);
    if kind == Some(OutputPortKind::Data) {
        return WireKind::Measured;
    }
    let wants_value = is_data_node(reader.node_type)
        || contract::scalar_field(reader.node_type, reader.values, input).is_some();
    if !wants_value {
        return WireKind::Geometry;
    }
    WireKind::Missing(match contract::output_ports(source.node_type) {
        Some(ports) if kind.is_none() && !unnamed => no_output(source.id, out, ports),
        _ => geometry_output(source.id),
    })
}

/// Values of `populate` nodes with the sketch wired to their `boundary` merged in, by node id.
pub(crate) fn populate_boundaries(
    nodes: &[DataNodeRef<'_>],
    connections: &[DataConnectionRef<'_>],
) -> HashMap<String, Value> {
    let mut populate_boundaries: HashMap<String, Value> = HashMap::new();
    for conn in connections {
        if conn.input != "boundary" {
            continue;
        }
        let Some(target) = nodes.iter().find(|n| n.id == conn.to) else {
            continue;
        };
        if target.node_type != "populate" {
            continue;
        }
        let Some(source) = nodes.iter().find(|n| n.id == conn.from) else {
            continue;
        };
        if source.node_type == "sketch"
            && let Some(sketch_val) = source.values.get("sketch")
            && let Ok(sketch) = serde_json::from_value::<crate::sketch::Sketch>(sketch_val.clone())
        {
            let sketch_out = crate::SketchOutput::new(sketch);
            if let Some(region) = crate::nodes::voronoi::BoundaryRegion::from_sketch(&sketch_out) {
                let mut merged = target.values.clone();
                if let Some(obj) = merged.as_object_mut() {
                    obj.insert("_boundary_outer".to_owned(), serde_json::json!(region.outer));
                    obj.insert("_boundary_holes".to_owned(), serde_json::json!(region.holes));
                }
                populate_boundaries.insert(target.id.to_owned(), merged);
            }
        }
    }
    populate_boundaries
}

/// Evaluate all dataflow nodes, resolving any `boundary` Sketch connected to a
/// `populate` node and delegating `"script"` data nodes to Rhai, without the
/// measured values of geometry nodes: a node that reads one reports an error.
#[must_use]
pub fn evaluate_data_nodes_with_boundaries(
    nodes: &[DataNodeRef<'_>],
    connections: &[DataConnectionRef<'_>],
) -> DataEvalOutput {
    evaluate_data_nodes_with_reports(nodes, connections, &NodeReports::new())
}

/// [`evaluate_data_nodes_with_boundaries`] with the measured values of the last
/// evaluation, taken from its node reports, for the Inspector's live preview.
#[must_use]
pub fn evaluate_data_nodes_with_reports(
    nodes: &[DataNodeRef<'_>],
    connections: &[DataConnectionRef<'_>],
    reports: &NodeReports,
) -> DataEvalOutput {
    let boundaries = populate_boundaries(nodes, connections);
    let by_id: HashMap<&str, DataNodeRef<'_>> = nodes.iter().map(|n| (n.id, *n)).collect();
    let mut missing: HashMap<(&str, &str), String> = HashMap::new();
    let wires: Vec<DataConnectionRef<'_>> = connections
        .iter()
        .filter(|wire| {
            let (Some(source), Some(reader)) = (by_id.get(wire.from), by_id.get(wire.to)) else {
                return false;
            };
            let kind = wire_kind(source, wire.out, reader, wire.input);
            if let WireKind::Missing(cause) = &kind {
                missing.insert((wire.from, wire.out), cause.clone());
            }
            kind != WireKind::Geometry
        })
        .copied()
        .collect();
    let nodes: Vec<DataNodeRef<'_>> = nodes
        .iter()
        .map(|n| DataNodeRef { values: boundaries.get(n.id).unwrap_or(n.values), ..*n })
        .collect();
    let mut evaluator = data_evaluator(&nodes, &wires);
    evaluator.evaluate_all(&|from, out| {
        if let Some(cause) = missing.get(&(from, out)) {
            return Some(Err(cause.clone()));
        }
        if by_id.get(from).is_some_and(|node| node.node_type == "script") {
            return None;
        }
        let outputs = reports.get(from).and_then(|report| report.get(OUTPUTS_REPORT_KEY));
        Some(
            outputs
                .and_then(|outputs| DataValue::from_json(outputs.get(out)?))
                .ok_or_else(|| format!("{from} has not been evaluated")),
        )
    });
    evaluator.into_output()
}

/// The evaluator both the engine and the Inspector preview use.
pub(crate) fn data_evaluator<'a>(
    nodes: &[DataNodeRef<'a>],
    connections: &[DataConnectionRef<'a>],
) -> DataEvaluator<'a> {
    DataEvaluator::new(nodes, connections, Some(crate::script_rhai::evaluate_script_data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn script_node_accepts_list_inputs_and_outputs_nested_lists_and_maps() {
        let range_vals = json!({ "mode": "linspace", "start": 1.0, "end": 3.0, "n": 3.0 });
        let script_vals = json!({
            "code": "let out = []; for x in items { out.push([x, x * 10]); } #{ pairs: out, total: 6 }"
        });
        let watch_vals = json!({ "items": "[]" });
        let math_vals = json!({ "expression": "a + 4" });
        let nodes = [
            DataNodeRef { id: "r", node_type: "range", values: &range_vals, suppressed: false },
            DataNodeRef { id: "s", node_type: "script", values: &script_vals, suppressed: false },
            DataNodeRef { id: "w", node_type: "valuelist", values: &watch_vals, suppressed: false },
            DataNodeRef { id: "m", node_type: "math", values: &math_vals, suppressed: false },
        ];
        let conns = [
            DataConnectionRef { from: "r", out: "list", to: "s", input: "items" },
            DataConnectionRef { from: "s", out: "pairs", to: "w", input: "list" },
            DataConnectionRef { from: "s", out: "total", to: "m", input: "a" },
        ];
        let out = evaluate_data_nodes_with_boundaries(&nodes, &conns);
        assert!(out.errors.is_empty(), "{:?}", out.errors);
        assert_eq!(
            out.values.get("w"),
            Some(&DataValue::List(vec![
                DataValue::List(vec![DataValue::Number(1.0), DataValue::Number(10.0)]),
                DataValue::List(vec![DataValue::Number(2.0), DataValue::Number(20.0)]),
                DataValue::List(vec![DataValue::Number(3.0), DataValue::Number(30.0)]),
            ]))
        );
        assert_eq!(out.values.get("m"), Some(&DataValue::Number(10.0)));
    }
}
