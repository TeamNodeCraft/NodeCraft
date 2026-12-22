//! Dataflow facade wiring [`nodecraft_data`] with Sketch boundary resolution
//! and Rhai script data evaluation.

use std::collections::HashMap;

pub use nodecraft_data::*;
use serde_json::Value;

/// Evaluate all dataflow nodes, resolving any `boundary` Sketch connected to a
/// `populate` node and delegating `"script"` data nodes to Rhai so both the 3D
/// engine (`resolve_dataflow_wires`) and the Inspector live preview
/// (`sync_data_eval`) share one evaluation path.
#[must_use]
pub fn evaluate_data_nodes_with_boundaries(
    nodes: &[DataNodeRef<'_>],
    connections: &[DataConnectionRef<'_>],
) -> DataEvalOutput {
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
    let script_eval: Option<ScriptDataEvaluator> = Some(crate::script_rhai::evaluate_script_data);
    if populate_boundaries.is_empty() {
        return evaluate_data_nodes_with_script_eval(nodes, connections, script_eval);
    }
    let adjusted: Vec<DataNodeRef<'_>> = nodes
        .iter()
        .map(|n| DataNodeRef {
            id: n.id,
            node_type: n.node_type,
            values: populate_boundaries.get(n.id).unwrap_or(n.values),
            suppressed: n.suppressed,
        })
        .collect();
    evaluate_data_nodes_with_script_eval(&adjusted, connections, script_eval)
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
