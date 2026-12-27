//! Variable Fillet: variable-radius, chordal-width, G2 curvature-continuous,
//! and face-to-face fillets using native `scx_blend` laws (`EdgeLaw`, `Size::Law`,
//! `Size::ChordWidth`, `Section::Smooth`) and `scx_make::fillet_sheets`.

use std::borrow::Cow;
use std::sync::Arc;

use nodecraft_solidcore::{BlendFaceKind, Brep, SolidBody};
use scx_blend::{BlendAsk, BlendOptions, EdgeLaw, Order2Fill, Size};
use scx_brep::op::{Removal, WarningKind};
use scx_brep::{EdgeId, FaceId};
use scx_num::units::Length;
use scx_surface::blend::{Fullness, LawRound, Measure, Section, SmoothOrder};

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex};

/// Registered for the `variable_fillet` contract id.
pub(crate) struct VariableFilletNode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FilletMode {
    Variable,
    Chordal,
    Face,
}

impl FilletMode {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "variable" => Ok(Self::Variable),
            "chordal" => Ok(Self::Chordal),
            "face" => Ok(Self::Face),
            other => Err(format!(
                "Variable Fillet: unknown mode {other:?}; expected \"variable\", \"chordal\", or \"face\""
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FilletContinuity {
    G1,
    G2,
}

impl FilletContinuity {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "g1" | "circular" | "" => Ok(Self::G1),
            "g2" | "curvature" => Ok(Self::G2),
            other => Err(format!(
                "Variable Fillet: unknown continuity {other:?}; expected \"g1\" or \"g2\""
            )),
        }
    }

    fn section(self) -> Section {
        match self {
            Self::G1 => Section::Circle,
            Self::G2 => Section::Smooth { order: SmoothOrder::G2, fullness: Fullness::Unimodal },
        }
    }
}

fn field_number(node_type: &str, values: &serde_json::Value, key: &str, default: f64) -> f64 {
    nodecraft_node_contract::resolve_number(node_type, values, key)
        .or_else(|| values.get(key).and_then(serde_json::Value::as_f64))
        .unwrap_or(default)
}

fn field_text<'a>(
    node_type: &str,
    values: &'a serde_json::Value,
    key: &str,
    default: &'a str,
) -> Cow<'a, str> {
    nodecraft_node_contract::resolve_text(node_type, values, key).unwrap_or_else(|| {
        match values.get(key).and_then(serde_json::Value::as_str) {
            Some(s) => Cow::Borrowed(s),
            None => Cow::Borrowed(default),
        }
    })
}

/// Build an `EdgeLaw` for one edge from `(start, mid, end)` radii/chord widths.
fn build_edge_law(
    brep: &Brep,
    edge_id: EdgeId,
    measure: Measure,
    start: f64,
    mid: f64,
    end: f64,
) -> Result<EdgeLaw, String> {
    let edge = brep
        .inner()
        .edge(edge_id)
        .ok_or_else(|| "Variable Fillet: selected edge is not on the body".to_owned())?;
    let from = edge.start().id();

    if mid > 0.0 {
        // Quadratic Bézier B(0.5) = 0.25*b0 + 0.5*b1 + 0.25*b2 = mid => b1 = 2*mid - 0.5*(start + end).
        let b1 = 2.0 * mid - 0.5 * (start + end);
        if b1 > 1.0e-6 {
            EdgeLaw::new(
                measure,
                LawRound::CrossSection,
                &[Length::from_mm(start), Length::from_mm(b1), Length::from_mm(end)],
                from,
            )
            .map_err(|error| format!("Variable Fillet law: {error}"))
        } else {
            // Fall back to clamped piecewise-linear B-spline hitting start, mid, end exactly.
            EdgeLaw::bspline(
                measure,
                LawRound::CrossSection,
                1,
                &[0.0, 0.0, 0.5, 1.0, 1.0],
                &[Length::from_mm(start), Length::from_mm(mid), Length::from_mm(end)],
                from,
            )
            .map_err(|error| format!("Variable Fillet B-spline law: {error}"))
        }
    } else {
        EdgeLaw::new(
            measure,
            LawRound::CrossSection,
            &[Length::from_mm(start), Length::from_mm(end)],
            from,
        )
        .map_err(|error| format!("Variable Fillet linear law: {error}"))
    }
}

fn build_asks(
    brep: &Brep,
    edge_ids: &[EdgeId],
    mode: FilletMode,
    start: f64,
    mid: f64,
    end: f64,
    section: Section,
) -> Result<Vec<BlendAsk>, String> {
    let varies = (start - end).abs() > 1.0e-9 || mid > 0.0;
    match mode {
        FilletMode::Variable => {
            if !varies {
                return Ok(vec![BlendAsk {
                    edges: edge_ids.to_vec(),
                    size: Size::Radius(Length::from_mm(start)),
                    section,
                }]);
            }
            let mut asks = Vec::with_capacity(edge_ids.len());
            for &edge_id in edge_ids {
                let law = build_edge_law(brep, edge_id, Measure::Radius, start, mid, end)?;
                asks.push(BlendAsk {
                    edges: vec![edge_id],
                    size: Size::Law(Arc::new(law)),
                    section,
                });
            }
            Ok(asks)
        }
        FilletMode::Chordal => {
            if !varies {
                return Ok(vec![BlendAsk {
                    edges: edge_ids.to_vec(),
                    size: Size::ChordWidth(Length::from_mm(start)),
                    section,
                }]);
            }
            let mut asks = Vec::with_capacity(edge_ids.len());
            for &edge_id in edge_ids {
                let law = build_edge_law(brep, edge_id, Measure::ChordWidth, start, mid, end)?;
                asks.push(BlendAsk {
                    edges: vec![edge_id],
                    size: Size::Law(Arc::new(law)),
                    section,
                });
            }
            Ok(asks)
        }
        FilletMode::Face => {
            if varies {
                let mut asks = Vec::with_capacity(edge_ids.len());
                for &edge_id in edge_ids {
                    let law = build_edge_law(brep, edge_id, Measure::Radius, start, mid, end)?;
                    asks.push(BlendAsk {
                        edges: vec![edge_id],
                        size: Size::Law(Arc::new(law)),
                        section,
                    });
                }
                Ok(asks)
            } else {
                Ok(vec![BlendAsk {
                    edges: edge_ids.to_vec(),
                    size: Size::Radius(Length::from_mm(start)),
                    section,
                }])
            }
        }
    }
}

fn collect_blend_warnings(blended: &scx_blend::Blended) -> Vec<String> {
    blended
        .done
        .report
        .warnings
        .iter()
        .filter_map(|warning| match warning.kind {
            WarningKind::FeatureRemoved { how: Removal::Rounded } => {
                Some("a feature was taken whole by a larger round".to_owned())
            }
            WarningKind::FeatureRemoved { .. } => {
                Some("a feature thinner than the resolution was left out".to_owned())
            }
            _ => None,
        })
        .collect()
}

fn finish_blended(source: &Brep, blended: scx_blend::Blended) -> (Brep, Vec<String>) {
    let warnings = collect_blend_warnings(&blended);
    let mut marks: Vec<(FaceId, BlendFaceKind)> =
        blended.made.iter().map(|f| (f.face(), BlendFaceKind::Round)).collect();
    for fill in blended.fills() {
        for &face in fill.faces() {
            marks.push((face, BlendFaceKind::Corner));
        }
    }
    let carried = source.carry_changes(blended.done.body, &blended.done.changes, &[]);
    (carried.with_added_blend_marks(marks), warnings)
}

impl BuiltinNode for VariableFilletNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["variable_fillet"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source_part) = ctx.input_part(&["shape"])? else {
            return Err("Variable Fillet has no shape input".into());
        };

        let start_radius = field_number("variable_fillet", node.values, "startRadius", 2.0);
        let end_radius = field_number("variable_fillet", node.values, "endRadius", 6.0);
        let mid_radius = field_number("variable_fillet", node.values, "midRadius", 0.0);
        if !(start_radius.is_finite() && start_radius > 0.0) {
            return Err("Variable Fillet startRadius must be finite and positive".into());
        }
        if !(end_radius.is_finite() && end_radius > 0.0) {
            return Err("Variable Fillet endRadius must be finite and positive".into());
        }
        if !(mid_radius.is_finite() && mid_radius >= 0.0) {
            return Err("Variable Fillet midRadius must be finite and non-negative".into());
        }

        let continuity = FilletContinuity::parse(
            field_text("variable_fillet", node.values, "continuity", "g1").as_ref(),
        )?;
        let mode = FilletMode::parse(
            field_text("variable_fillet", node.values, "mode", "variable").as_ref(),
        )?;

        // Face-to-face sheet fillet when given two open sheet bodies in `face` mode.
        if mode == FilletMode::Face
            && let [first, second] = source_part.bodies.as_slice()
            && !first.body.brep().is_solid()
            && !second.body.brep().is_solid()
        {
            let first = first.realized_body()?;
            let second = second.realized_body()?;
            let section = continuity.section();
            let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
                let avg = if mid_radius > 0.0 {
                    (start_radius + mid_radius + end_radius) / 3.0
                } else {
                    0.5 * (start_radius + end_radius)
                };
                let size = scx_surface::blend::Size::Constant(Length::from_mm(avg));
                let filleted = kernel
                    .with_cx(|cx| {
                        scx_make::fillet_sheets(
                            first.brep().inner(),
                            second.brep().inner(),
                            size,
                            section,
                            cx,
                        )
                    })
                    .map_err(|error| {
                        format!("Variable Fillet face-to-face sheets failed: {error}")
                    })?;
                let [s0, s1] = filleted.sheets;
                let stitched = kernel
                    .with_cx(|cx| {
                        scx_stitch::stitch(
                            &[&s0, &filleted.fillet.made.body, &s1],
                            scx_stitch::Want::Sheets,
                            cx,
                        )
                    })
                    .map_err(|error| {
                        format!("Variable Fillet face-to-face stitch failed: {error}")
                    })?;
                Ok(TaskResult::from(NodeOutput::Shape(SolidBody::new(Brep::new(
                    stitched.done.body,
                )))))
            }))?;
            ctx.warn(result.warnings);
            return super::edge_blend_part(
                result.output,
                "variable_fillet",
                node.id,
                source_part.bodies.first(),
            );
        }

        super::blend_bodies(node, "Variable Fillet", ctx, &source_part, false, |body, edges| {
            let edges = edges.to_vec();
            ExactNodeTask::custom(move |kernel| {
                body.prove().map_err(|error| format!("Variable Fillet: {error}"))?;
                let brep = body.brep();
                let edge_ids: Vec<EdgeId> = crate::blend::select_edges_by_ordinals(brep, &edges)
                    .map_err(|error| format!("Variable Fillet edge selection: {error}"))?
                    .iter()
                    .map(|selection| selection.edge)
                    .collect();

                let opts = if continuity == FilletContinuity::G2 {
                    BlendOptions {
                        order2_fill: Order2Fill::MinimumVariation,
                        ..BlendOptions::default()
                    }
                } else {
                    BlendOptions::default()
                };
                let primary_asks = build_asks(
                    brep,
                    &edge_ids,
                    mode,
                    start_radius,
                    mid_radius,
                    end_radius,
                    continuity.section(),
                )?;

                if let Ok(blended) = kernel
                    .with_cx(|cx| scx_blend::blend_with(brep.inner(), &primary_asks, &opts, cx))
                {
                    let (out_brep, warnings) = finish_blended(brep, blended);
                    return Ok(TaskResult {
                        output: NodeOutput::Shape(SolidBody::new(out_brep)),
                        warnings,
                    });
                }

                // Fallback 1: if G2 continuity failed, retry the same variable/chordal law with G1 circular.
                let mut diag_warnings = Vec::new();
                if continuity == FilletContinuity::G2 {
                    let g1_asks = build_asks(
                        brep,
                        &edge_ids,
                        mode,
                        start_radius,
                        mid_radius,
                        end_radius,
                        Section::Circle,
                    )?;
                    if let Ok(blended) = kernel
                        .with_cx(|cx| scx_blend::blend_with(brep.inner(), &g1_asks, &opts, cx))
                    {
                        let (out_brep, mut warnings) = finish_blended(brep, blended);
                        warnings.push(
                        "Variable Fillet: G2 continuity was not supported on the selected edges; fell back to G1 circular section".to_owned(),
                    );
                        return Ok(TaskResult {
                            output: NodeOutput::Shape(SolidBody::new(out_brep)),
                            warnings,
                        });
                    }
                }

                // Fallback 2: constant radius/chord width at the mean requested size.
                let avg = if mid_radius > 0.0 {
                    (start_radius + mid_radius + end_radius) / 3.0
                } else {
                    0.5 * (start_radius + end_radius)
                };
                let fallback_size = match mode {
                    FilletMode::Chordal => Size::ChordWidth(Length::from_mm(avg)),
                    FilletMode::Variable | FilletMode::Face => Size::Radius(Length::from_mm(avg)),
                };
                let fallback_asks = vec![BlendAsk {
                    edges: edge_ids,
                    size: fallback_size,
                    section: Section::Circle,
                }];
                let blended = kernel
                    .with_cx(|cx| scx_blend::blend_with(brep.inner(), &fallback_asks, &opts, cx))
                    .map_err(|error| {
                        format!("Variable Fillet failed (including constant fallback): {error}")
                    })?;
                let (out_brep, mut warnings) = finish_blended(brep, blended);
                diag_warnings.push(format!(
                "Variable Fillet: variable law could not be applied on the selected edges; fell back to constant fillet (size {avg:.3} mm)"
            ));
                warnings.extend(diag_warnings);
                Ok(TaskResult { output: NodeOutput::Shape(SolidBody::new(out_brep)), warnings })
            })
        })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        16
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "profile"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        let input = super::input_layout(inputs, "shape")?;
        // Two open sheets in `face` mode are joined into one body; two solids are not, and the
        // layout alone cannot tell which these are.
        let mode = field_text("variable_fillet", node.values, "mode", "variable");
        if input.len() == 2 && FilletMode::parse(&mode) == Ok(FilletMode::Face) {
            return None;
        }
        // Otherwise one body per input body, in the same order, whether it was blended or not.
        Some(input.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::SketchOutput;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestVarFilletEval {
        shape: Option<Arc<Part>>,
        warnings: Vec<String>,
    }

    impl PartEval for TestVarFilletEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"shape") { Ok(self.shape.clone()) } else { Ok(None) }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in variable_fillet tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            if port == "shape" && self.shape.is_some() {
                InputState::Active
            } else {
                InputState::Unconnected
            }
        }

        fn union_run(&mut self, _node: NodeView<'_>) -> Option<UnionRun> {
            None
        }

        fn input_parts(&mut self, _port: &str) -> Vec<Result<Arc<Part>, String>> {
            Vec::new()
        }

        fn input_sketch(&mut self, _port: &str) -> Result<Option<Arc<SketchOutput>>, String> {
            Ok(None)
        }

        fn input_sections(&mut self, _port: &str) -> Vec<InputSection> {
            Vec::new()
        }

        fn input_profile(&mut self, _ports: &[&str]) -> Result<ProfileInput, String> {
            Err("unused".into())
        }

        fn publish_sketch(&mut self, _node: NodeView<'_>, _sketch: Arc<SketchOutput>) {}

        fn cached_brep(
            &mut self,
            _node: NodeView<'_>,
        ) -> Result<Arc<nodecraft_solidcore::Brep>, String> {
            Err("unused".into())
        }

        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact_warned(task, "var-fillet-test", 0)
        }

        fn warn(&mut self, warnings: Vec<String>) {
            self.warnings.extend(warnings);
        }

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn volume(brep: &Brep) -> f64 {
        SolidBody::new(brep.clone()).volume().expect("volume")
    }

    #[test]
    fn variable_fillet_removes_material_between_start_and_end_radii() {
        let boxed = crate::scx_test_box([0.0, 0.0, 0.0], [40.0, 30.0, 20.0]);
        let before = volume(&boxed);

        let eval_var = |start: f64, end: f64, mid: f64| {
            let mut ctx = TestVarFilletEval {
                shape: Some(Arc::new(Part::from_brep(boxed.clone()))),
                warnings: Vec::new(),
            };
            let vals = serde_json::json!({
                "edges": [{"ordinal": 0}],
                "startRadius": start,
                "endRadius": end,
                "midRadius": mid,
                "continuity": "g1",
                "mode": "variable"
            });
            let part = VariableFilletNode
                .evaluate(NodeView::new("vf", "variable_fillet", &vals, false), &mut ctx)
                .expect("variable fillet");
            (part, ctx.warnings)
        };

        let (var_part, warnings) = eval_var(2.0, 6.0, 0.0);
        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
        assert_eq!(var_part.bodies.len(), 1);
        let var_vol = volume(var_part.bodies[0].body.brep());

        let (small_part, _) = eval_var(2.0, 2.0, 0.0);
        let (large_part, _) = eval_var(6.0, 6.0, 0.0);
        let small_vol = volume(small_part.bodies[0].body.brep());
        let large_vol = volume(large_part.bodies[0].body.brep());

        assert!(var_vol < before - 1.0, "variable fillet must remove material");
        assert!(
            var_vol < small_vol && var_vol > large_vol,
            "variable fillet volume {var_vol} should lie between R=6 ({large_vol}) and R=2 ({small_vol})"
        );
    }

    #[test]
    fn variable_fillet_with_mid_radius_and_chordal_and_g2_modes_succeed() {
        let boxed = crate::scx_test_box([0.0, 0.0, 0.0], [40.0, 30.0, 20.0]);
        let before = volume(&boxed);

        for (label, vals) in [
            (
                "midRadius",
                serde_json::json!({
                    "edges": [{"ordinal": 0}],
                    "startRadius": 2.0,
                    "midRadius": 5.0,
                    "endRadius": 2.0,
                    "continuity": "g1",
                    "mode": "variable"
                }),
            ),
            (
                "chordal",
                serde_json::json!({
                    "edges": [{"ordinal": 0}],
                    "startRadius": 4.0,
                    "endRadius": 4.0,
                    "midRadius": 0.0,
                    "continuity": "g1",
                    "mode": "chordal"
                }),
            ),
            (
                "g2",
                serde_json::json!({
                    "edges": [{"ordinal": 0}],
                    "startRadius": 2.0,
                    "endRadius": 4.0,
                    "midRadius": 0.0,
                    "continuity": "g2",
                    "mode": "variable"
                }),
            ),
        ] {
            let mut ctx = TestVarFilletEval {
                shape: Some(Arc::new(Part::from_brep(boxed.clone()))),
                warnings: Vec::new(),
            };
            let part = VariableFilletNode
                .evaluate(NodeView::new(label, "variable_fillet", &vals, false), &mut ctx)
                .unwrap_or_else(|e| panic!("{label} failed: {e}"));
            assert_eq!(part.bodies.len(), 1, "{label}");
            let after = volume(part.bodies[0].body.brep());
            assert!(
                after < before - 1.0,
                "{label}: expected material removal ({after} vs {before})"
            );
        }
    }

    #[test]
    fn variable_fillet_no_edges_passes_source_through() {
        let boxed = crate::scx_test_box([0.0, 0.0, 0.0], [20.0, 20.0, 20.0]);
        let before = volume(&boxed);
        let mut ctx = TestVarFilletEval {
            shape: Some(Arc::new(Part::from_brep(boxed))),
            warnings: Vec::new(),
        };
        let vals = serde_json::json!({ "edges": [], "startRadius": 2.0, "endRadius": 6.0 });
        let part = VariableFilletNode
            .evaluate(NodeView::new("vf-pass", "variable_fillet", &vals, false), &mut ctx)
            .expect("pass-through");
        assert_eq!(part.bodies.len(), 1);
        let after = volume(part.bodies[0].body.brep());
        assert!((after - before).abs() < 1e-6);
    }

    /// Only `face` mode on two inputs can change the body count (two open sheets become one).
    #[test]
    fn body_layout_is_the_source_layout_unless_two_sheets_may_join() {
        let edges = serde_json::json!([{"id": "body:1:edge:0"}]);
        let layout = |mode: &str, bodies: &[&str]| {
            let values = serde_json::json!({"mode": mode, "edges": edges});
            let bodies = bodies.iter().map(|body| (*body).to_owned()).collect();
            VariableFilletNode.body_layout(
                NodeView::new("vf", "variable_fillet", &values, false),
                &[("shape", bodies)],
            )
        };
        let two = Some(vec!["a".to_owned(), "b".to_owned()]);
        assert_eq!(layout("variable", &["a", "b"]), two);
        assert_eq!(layout("face", &["a", "b"]), None);
        assert_eq!(layout("face", &["a"]), Some(vec!["a".to_owned()]));
    }
}
