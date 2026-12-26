//! 2D Drawing `BuiltinNode` wrapper backed by [`nodecraft_drawing`].

pub use nodecraft_drawing::{
    DrawingAutoDim, DrawingLayoutOverrides, DrawingReport, DrawingSheet, DrawingUserDimension,
    DrawingUserNote, DrawingViewData, render_sheet_svg, write_drawing_file,
};

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_number, contract_text};

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn generate_drawing(
    part: &Part,
    views: &str,
    scale: f64,
    title: &str,
) -> Result<DrawingReport, String> {
    generate_drawing_with_overrides(part, views, scale, title, &DrawingLayoutOverrides::default())
}

pub(crate) fn generate_drawing_with_overrides(
    part: &Part,
    views: &str,
    scale: f64,
    title: &str,
    overrides: &DrawingLayoutOverrides,
) -> Result<DrawingReport, String> {
    let realized = part.realized_bodies()?;
    nodecraft_drawing::generate_drawing_with_overrides(&realized, views, scale, title, overrides)
}

/// Registered for the `drawing` contract id.
pub(crate) struct DrawingNode;

impl BuiltinNode for DrawingNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["drawing"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape", "a"])? else {
            return Err("2D Drawing has no shape input".into());
        };

        let output_folder = contract_text("drawing", node.values, "outputFolder");
        if !output_folder.trim().is_empty() {
            let views =
                nodecraft_node_contract::resolve_choice_value("drawing", node.values, "views")?;
            let scale = contract_number("drawing", node.values, "scale");
            let title = contract_text("drawing", node.values, "title");
            let output_file = contract_text("drawing", node.values, "outputFile");
            let overrides = DrawingLayoutOverrides::from_node_values(node.values);

            let report = generate_drawing_with_overrides(
                source.as_ref(),
                views,
                scale,
                title.as_ref(),
                &overrides,
            )?;
            write_drawing_file(output_folder.as_ref(), output_file.as_ref(), &report.svg)?;
        }

        Ok((*source).clone())
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        2
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "a"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }

    fn data_outputs(
        &self,
        node: NodeView<'_>,
        part: &Part,
        _ctx: &mut dyn PartEval,
    ) -> Result<super::DataOutputs, String> {
        let views = nodecraft_node_contract::resolve_choice_value("drawing", node.values, "views")?;
        let scale = contract_number("drawing", node.values, "scale");
        let title = contract_text("drawing", node.values, "title");
        let overrides = DrawingLayoutOverrides::from_node_values(node.values);
        let report = generate_drawing_with_overrides(part, views, scale, &title, &overrides)?;
        Ok(report.data_outputs().into_iter().collect())
    }

    fn node_report(
        &self,
        node: NodeView<'_>,
        part: &Part,
    ) -> Option<std::collections::BTreeMap<String, serde_json::Value>> {
        let views =
            nodecraft_node_contract::resolve_choice_value("drawing", node.values, "views").ok()?;
        let scale = contract_number("drawing", node.values, "scale");
        let title = contract_text("drawing", node.values, "title");
        let overrides = DrawingLayoutOverrides::from_node_values(node.values);
        let report =
            generate_drawing_with_overrides(part, views, scale, title.as_ref(), &overrides).ok()?;
        let mut out = std::collections::BTreeMap::new();
        out.insert("views".into(), serde_json::json!(views));
        out.insert("edge_count".into(), serde_json::json!(report.edge_count));
        out.insert(
            "svg_kb".into(),
            serde_json::json!(((report.svg.len() as f64) / 102.4).round() / 10.0),
        );
        if let Ok(sheet_val) = serde_json::to_value(&report.sheet) {
            out.insert("_drawing_sheet".into(), sheet_val);
        }
        out.insert("_drawing_svg".into(), serde_json::Value::String(report.svg));
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use nodecraft_drawing::hlr::PreparedScene;
    use nodecraft_drawing::{ViewKind, collect_drawing_displays};

    use super::*;
    use crate::data_eval::DataValue;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestDrawingEval {
        input: Option<Arc<Part>>,
    }

    impl PartEval for TestDrawingEval {
        fn input_part(&mut self, _ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            Ok(self.input.clone())
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in DrawingNode tests")
        }

        fn input_state(&mut self, _port: &str) -> InputState {
            if self.input.is_some() { InputState::Active } else { InputState::Unconnected }
        }

        fn union_run(&mut self, _node: NodeView<'_>) -> Option<UnionRun> {
            None
        }

        fn input_parts(&mut self, _port: &str) -> Vec<Result<Arc<Part>, String>> {
            Vec::new()
        }

        fn input_sketch(
            &mut self,
            _port: &str,
        ) -> Result<Option<Arc<crate::SketchOutput>>, String> {
            Ok(None)
        }

        fn input_sections(&mut self, _port: &str) -> Vec<InputSection> {
            Vec::new()
        }

        fn input_profile(&mut self, _ports: &[&str]) -> Result<ProfileInput, String> {
            Err("unused".into())
        }

        fn publish_sketch(&mut self, _node: NodeView<'_>, _sketch: Arc<crate::SketchOutput>) {}

        fn cached_brep(
            &mut self,
            _node: NodeView<'_>,
        ) -> Result<Arc<nodecraft_solidcore::Brep>, String> {
            Err("unused".into())
        }

        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "drawing-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, _warnings: Vec<String>) {}

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    #[test]
    fn generates_four_view_svg_with_title_block_and_dimensions() {
        let part = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [40.0, 20.0, 10.0]));
        let report = generate_drawing(&part, "ortho4", 1.0, "Mount Plate").expect("drawing");

        assert!(report.edge_count > 0, "expected extracted edges, got 0");
        assert!(report.svg.contains("<svg"), "missing <svg root");
        assert!(report.svg.contains("</svg>"), "missing </svg> closing tag");
        assert!(report.svg.contains("Mount Plate"), "missing title text");
        assert!(report.svg.contains("FRONT"), "missing FRONT view label");
        assert!(report.svg.contains("TOP"), "missing TOP view label");
        assert!(report.svg.contains("RIGHT"), "missing RIGHT view label");
        assert!(report.svg.contains("ISO"), "missing ISO view label");
        assert!(report.svg.contains("40.0 mm"), "missing width dimension");
        assert!(report.svg.contains("20.0 mm"), "missing depth dimension");
        assert!(report.svg.contains("10.0 mm"), "missing height dimension");

        let outputs = report.data_outputs();
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].0, "svg");
        assert_eq!(
            outputs[1],
            ("edgeCount".to_owned(), DataValue::Number(report.edge_count as f64))
        );
    }

    #[test]
    fn generates_top_view_only_svg() {
        let part = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [30.0, 15.0, 8.0]));
        let report = generate_drawing(&part, "top", 1.5, "Top Cover").expect("top drawing");

        assert!(report.edge_count > 0);
        assert!(report.svg.contains("<svg"));
        assert!(report.svg.contains("Top Cover"));
        assert!(report.svg.contains("TOP"));
        assert!(!report.svg.contains("id=\"view-iso\""));
        assert!(!report.svg.contains("id=\"view-right\""));
        assert!(report.svg.contains("30.0 mm"));
        assert!(report.svg.contains("15.0 mm"));
    }

    #[test]
    fn drawing_node_writes_svg_to_temp_dir_and_passes_part_through() {
        let dir = std::env::temp_dir().join(format!("sn-drawing-node-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let part = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [40.0, 20.0, 10.0]));
        let mut ctx = TestDrawingEval { input: Some(Arc::new(part)) };
        let values = serde_json::json!({
            "views": "ortho4",
            "scale": 1.0,
            "title": "Bracket Rev A",
            "outputFile": "bracket.svg",
            "outputFolder": dir.to_string_lossy()
        });
        let view = NodeView::new("drw-1", "drawing", &values, false);
        let out = DrawingNode.evaluate(view, &mut ctx).expect("drawing evaluate");

        assert_eq!(out.bodies.len(), 1, "input Part must pass through unchanged");

        let written = dir.join("bracket.svg");
        assert!(written.is_file(), "expected SVG file at {}", written.display());
        let contents = std::fs::read_to_string(&written).expect("read written svg");
        assert!(contents.contains("<svg"));
        assert!(contents.contains("Bracket Rev A"));
        assert!(contents.contains("40.0 mm"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn drawing_overrides_round_trip_into_sheet_and_svg() {
        let part = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [40.0, 20.0, 10.0]));
        let values = serde_json::json!({
            "views": "ortho4",
            "scale": 1.0,
            "title": "Spider Chassis",
            "viewOffsets": { "front": [30.0, -15.0] },
            "dimensions": [
                { "p1": [100.0, 100.0], "p2": [200.0, 100.0], "offset": 20.0, "label": "42.0 mm" }
            ],
            "notes": [
                { "anchor": [150.0, 150.0], "pos": [210.0, 120.0], "text": "M4 TAP" }
            ]
        });
        let view = NodeView::new("drw-2", "drawing", &values, false);
        let report_map = DrawingNode.node_report(view, &part).expect("node report");
        let sheet: DrawingSheet =
            serde_json::from_value(report_map.get("_drawing_sheet").expect("sheet").clone())
                .expect("parse sheet");
        let svg = report_map.get("_drawing_svg").and_then(serde_json::Value::as_str).expect("svg");

        let front = sheet.views.iter().find(|v| v.id == "front").expect("front view");
        assert_eq!(front.offset, [30.0, -15.0]);
        assert!((front.x - 70.0).abs() < 1e-6);
        assert!((front.y - 375.0).abs() < 1e-6);
        assert_eq!(sheet.user_dimensions.len(), 1);
        assert_eq!(sheet.user_notes.len(), 1);
        assert!(svg.contains("42.0 mm"));
        assert!(svg.contains("M4 TAP"));
    }

    #[test]
    fn mesh_hlr_extracts_cylinder_side_silhouettes_and_occludes_back_box() {
        // 1. Cylinder viewed from Front: must emit left & right vertical
        //    silhouette lines at x = ±10, spanning z = 0..30 (not just caps).
        let cyl_brep = nodecraft_solidcore::with_cx(|cx| {
            let made = scx_make::cylinder(
                &scx_num::frame::Frame::WORLD,
                scx_num::units::Length::from_mm(10.0),
                scx_num::units::Length::from_mm(30.0),
                cx,
            )
            .expect("cylinder");
            nodecraft_solidcore::Brep::new(made.body)
        });
        let cyl_part = Part::from_brep(cyl_brep);
        let cyl_realized = cyl_part.realized_bodies().expect("realized");
        let (cyl_displays, _, _, _) = collect_drawing_displays(&cyl_realized);
        let cyl_scene = PreparedScene::new(&cyl_displays);
        let (vis, _hid) = cyl_scene.project_view(ViewKind::Front.ortho_view());

        let has_left_sil = vis.iter().any(|(a, b)| {
            (a[0] + 10.0).abs() < 0.25 && (b[0] + 10.0).abs() < 0.25 && (a[1] - b[1]).abs() > 10.0
        });
        let has_right_sil = vis.iter().any(|(a, b)| {
            (a[0] - 10.0).abs() < 0.25 && (b[0] - 10.0).abs() < 0.25 && (a[1] - b[1]).abs() > 10.0
        });
        assert!(has_left_sil, "missing left vertical silhouette on cylinder front view");
        assert!(has_right_sil, "missing right vertical silhouette on cylinder front view");

        // 2. Small back box completely hidden behind a larger front box in Front view:
        //    its edges must be classified as hidden, not visible!
        let front_box = crate::scx_test_box([-20.0, -5.0, -20.0], [40.0, 10.0, 40.0]);
        let back_box = crate::scx_test_box([-5.0, 20.0, -5.0], [10.0, 10.0, 10.0]);
        let mut combined = Part::from_brep(front_box);
        combined.bodies.extend(Part::from_brep(back_box).bodies);
        let realized = combined.realized_bodies().expect("realized");
        let (displays, _, _, _) = collect_drawing_displays(&realized);
        let scene = PreparedScene::new(&displays);
        let (vis, hid) = scene.project_view(ViewKind::Front.ortho_view());

        let inner_visible = vis.iter().any(|(a, b)| {
            a[0].abs() < 15.0 && b[0].abs() < 15.0 && a[1].abs() < 15.0 && b[1].abs() < 15.0
        });
        let inner_hidden = hid.iter().any(|(a, b)| {
            a[0].abs() < 15.0 && b[0].abs() < 15.0 && a[1].abs() < 15.0 && b[1].abs() < 15.0
        });
        assert!(!inner_visible, "occluded back box edges must not appear as visible lines");
        assert!(inner_hidden, "occluded back box edges must appear as hidden lines");
    }
}
