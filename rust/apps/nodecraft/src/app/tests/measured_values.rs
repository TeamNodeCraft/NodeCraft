//! Data nodes that read a value measured on geometry, as the Inspector shows them.

use super::*;
use nodecraft_session::GraphConnection;

#[test]
fn the_inspector_shows_a_formula_over_a_measured_value() {
    let node = |id: &str, node_type: &str, values: Value| GraphNode {
        expressions: Default::default(),
        id: id.into(),
        node_type: node_type.into(),
        values,
        suppressed: false,
        x: 0.0,
        y: 0.0,
    };
    let block = |id: &str| {
        let size = json!({"primitiveType": "box", "length": 20.0, "width": 20.0, "height": 20.0});
        node(id, "primitive", size)
    };
    let wire = |from: &str, out: &str, to: &str, input: &str| GraphConnection {
        from: from.into(),
        out: out.into(),
        to: to.into(),
        input: input.into(),
    };
    let mut document = GraphDocument::new("measured");
    document.nodes = vec![
        block("source"),
        node("measured", "measure", json!({})),
        node("formula", "math", json!({"expression": "a / 100"})),
        block("driven"),
    ];
    document.connections = vec![
        wire("source", "shape", "measured", "shape"),
        wire("measured", "volume", "formula", "a"),
        wire("formula", "value", "driven", "length"),
    ];

    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1200.0, 800.0));
    let ctx = egui::Context::default();
    egui_extras::install_image_loaders(&ctx);
    let cc = eframe::CreationContext::_new_kittest(ctx.clone());
    let mut frame = eframe::Frame::_new_kittest();
    let mut app = NodeCraftApp::new(&cc, None, None, false, false);
    app.open_session(Session::new(document), None, "measured".to_owned());

    // Nothing is measured yet, and the formula says so instead of using a stand-in number.
    app.sync_data_eval();
    let error = app.data_eval.errors.get("formula").expect("no value before the evaluation");
    assert!(error.contains("has not been evaluated"), "{error}");

    app.selected_nodes = ["driven".to_owned()].into();
    app.evaluate();
    settle_app(&mut app, &ctx, &mut frame, screen);
    assert_eq!(app.data_eval.errors.get("formula"), None);
    let value = app.data_eval.values.get("formula").and_then(|value| value.as_number());
    assert!(value.is_some_and(|value| (value - 80.0).abs() < 1.0e-3), "{value:?}");

    // A result that is not on screen, such as a validation pass, refreshes the formula too.
    let mut reports = app.node_reports.clone();
    let outputs = reports.get_mut("measured").and_then(|report| report.get_mut("_outputs"));
    outputs.expect("measured outputs")["volume"] = json!(500.0);
    app.merge_node_reports(None, &reports);
    let value = app.data_eval.values.get("formula").and_then(|value| value.as_number());
    assert_eq!(value, Some(5.0));
}
