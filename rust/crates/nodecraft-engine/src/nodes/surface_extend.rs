//! Surface Extend: extend free boundary edges of a sheet body outward
//! tangentially or smoothly by a distance using `scx_local::extend_sheet`.

use std::borrow::Cow;

use nodecraft_solidcore::scx_make;
use nodecraft_solidcore::scx_num::units::Length;
use nodecraft_solidcore::scx_num::vector2d::Point2;
use nodecraft_solidcore::scx_nurbs_surface::{Net, ParamAxis, fit};
use nodecraft_solidcore::scx_surface::Surface;
use nodecraft_solidcore::{Brep, SolidBody};
use scx_brep::EdgeId;
use scx_local::Continuation;

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex};

/// Registered for the `surface_extend` contract id.
pub(crate) struct SurfaceExtendNode;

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

fn parse_continuation(raw: &str) -> Result<Continuation, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "linear" => Ok(Continuation::Tangent),
        "smooth" => Ok(Continuation::Curvature),
        "natural" => Ok(Continuation::Natural),
        other => Err(format!(
            "Surface Extend: unknown mode {other:?}; expected \"linear\" or \"smooth\""
        )),
    }
}

/// The free boundary edges to extend: the `selected` ordinals, or every open edge when
/// nothing is selected.
fn resolve_boundary_edges(brep: &Brep, selected: Option<&[usize]>) -> Result<Vec<EdgeId>, String> {
    if let Some(ordinals) = selected {
        let selections = crate::blend::select_edges_by_ordinals(brep, ordinals)
            .map_err(|error| format!("Surface Extend edge selection: {error}"))?;
        let boundary: Vec<EdgeId> = selections
            .into_iter()
            .filter(|sel| brep.inner().edge(sel.edge).is_some_and(|edge| edge.fins().len() == 1))
            .map(|sel| sel.edge)
            .collect();
        if boundary.is_empty() {
            return Err(
                "Surface Extend: none of the selected edges are free boundary edges of the sheet"
                    .into(),
            );
        }
        return Ok(boundary);
    }

    let open = scx_stitch::open_edges(brep.inner());
    if open.is_empty() {
        return Err("Surface Extend: sheet body has no open boundary edges to extend".into());
    }
    Ok(open)
}

/// When `scx_local::extend_sheet` extends an untrimmed NURBS sheet, the
/// resulting knot vector / extrapolated margins can become overly dense or
/// ill-conditioned for downstream `scx_offset::thicken` (causing 200x+
/// slowdowns). Re-fitting a single untrimmed 4-edge NURBS face onto a clean
/// uniform `[0, 1] x [0, 1]` degree-3x3 surface preserves the extended
/// geometry while keeping downstream thickening and trimming sub-second.
fn try_refit_clean_extended_nurbs(
    brep: &Brep,
    kernel: &mut crate::kernel_pool::Kernel,
) -> Option<Brep> {
    let mut faces = brep.faces();
    let face = faces.next()?;
    if faces.next().is_some() {
        return None;
    }
    if face.loops().count() != 1 || scx_stitch::open_edges(brep.inner()).len() != 4 {
        return None;
    }
    let Surface::Nurbs(nurbs) = face.surface() else {
        return None;
    };
    let uk = nurbs.knots(ParamAxis::U);
    let vk = nurbs.knots(ParamAxis::V);
    let (&u0, &u1, &v0, &v1) = (uk.first()?, uk.last()?, vk.first()?, vk.last()?);
    if !(u1 > u0 + 1.0e-9 && v1 > v0 + 1.0e-9) {
        return None;
    }

    // Verify the natural domain corners lie on the extended face's bounding box
    // (skip refit if the face is trimmed to a strict sub-region of its UV domain).
    let (lo, hi) = brep.bounds()?;
    let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2))
        .sqrt()
        .max(1.0);
    let corner_tol = diag * 0.02 + 0.5;
    for &(u, v) in &[(u0, v0), (u1, v0), (u1, v1), (u0, v1)] {
        let p = face.surface().point(Point2::new(u, v));
        if p.x < lo[0] - corner_tol
            || p.x > hi[0] + corner_tol
            || p.y < lo[1] - corner_tol
            || p.y > hi[1] + corner_tol
            || p.z < lo[2] - corner_tol
            || p.z > hi[2] + corner_tol
        {
            return None;
        }
    }

    let u_count = nurbs.points().nrows().clamp(8, 20);
    let v_count = nurbs.points().ncols().clamp(8, 20);
    let mut grid = Vec::with_capacity(u_count * v_count);
    for iu in 0..u_count {
        let su = iu as f64 / (u_count - 1) as f64;
        let u = u0 + (u1 - u0) * su;
        for iv in 0..v_count {
            let sv = iv as f64 / (v_count - 1) as f64;
            let v = v0 + (v1 - v0) * sv;
            let p = face.surface().point(Point2::new(u, v));
            grid.push([p.x, p.y, p.z]);
        }
    }

    let net = Net::new(u_count, v_count, grid).ok()?;
    let u_params: Vec<f64> = (0..u_count).map(|i| i as f64 / (u_count - 1) as f64).collect();
    let v_params: Vec<f64> = (0..v_count).map(|i| i as f64 / (v_count - 1) as f64).collect();
    let deg_u = (u_count - 1).min(3);
    let deg_v = (v_count - 1).min(3);
    let surface = fit::interpolate(&net, &u_params, &v_params, (deg_u, deg_v)).ok()?;
    let made = kernel.with_cx(|cx| scx_make::nurbs_sheet(surface, None, cx)).ok()?;
    Some(Brep::new(made.body))
}

impl BuiltinNode for SurfaceExtendNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["surface_extend"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Surface Extend has no shape input".into());
        };
        if source.bodies.is_empty() {
            return Err("Surface Extend source Part is empty".into());
        }

        let distance = field_number("surface_extend", node.values, "distance", 10.0);
        if !(distance.is_finite() && distance > 0.0) {
            return Err("Surface Extend distance must be a finite positive number".into());
        }
        let mode_raw = field_text("surface_extend", node.values, "mode", "linear");
        let continuation = parse_continuation(mode_raw.as_ref())?;

        let selected = super::selected_body_edges("Surface Extend", node.values, ctx, &source)?;
        let mut bodies = Vec::with_capacity(source.bodies.len());
        for (index, instance) in source.bodies.iter().enumerate() {
            let selected = selected.as_ref().map(|bodies| bodies[index].as_slice());
            if selected.is_some_and(<[usize]>::is_empty) {
                bodies.push(instance.clone());
                continue;
            }
            let solid = instance.realized_body()?;
            if solid.brep().is_solid() {
                return Err("Surface Extend requires an open sheet body, not a closed solid".into());
            }
            let edge_ids = resolve_boundary_edges(solid.brep(), selected)
                .map_err(|error| super::on_body(&source, index, error))?;

            let task = ExactNodeTask::custom(move |kernel| {
                let brep = solid.brep();
                let by = Length::from_mm(distance);
                let mut warnings = Vec::new();

                let extended_brep = match kernel.with_cx(|cx| {
                    scx_local::extend_sheet(
                        brep.inner(),
                        &edge_ids,
                        by,
                        continuation,
                        scx_local::Measure::AtMiddle,
                        cx,
                    )
                }) {
                    Ok(done) => brep.carry_changes(done.body, &done.changes, &[]),
                    Err(batch_err) if edge_ids.len() > 1 => {
                        // Some NURBS sheets only accept one boundary edge per extend_sheet call:
                        // fall back to sequential per-edge extension when batch fails.
                        let mut current = brep.clone();
                        let mut extended_any = false;
                        for idx in 0..edge_ids.len() {
                            let open_now = scx_stitch::open_edges(current.inner());
                            let Some(&edge) = open_now.get(idx) else {
                                break;
                            };
                            match kernel.with_cx(|cx| {
                                scx_local::extend_sheet(
                                    current.inner(),
                                    &[edge],
                                    by,
                                    continuation,
                                    scx_local::Measure::AtMiddle,
                                    cx,
                                )
                            }) {
                                Ok(done) => {
                                    current = current.carry_changes(done.body, &done.changes, &[]);
                                    extended_any = true;
                                }
                                Err(err) => {
                                    warnings.push(format!(
                                        "Surface Extend: skipped boundary edge {idx} ({err})"
                                    ));
                                }
                            }
                        }
                        if !extended_any {
                            return Err(format!("Surface Extend failed: {batch_err}"));
                        }
                        current
                    }
                    Err(err) => return Err(format!("Surface Extend failed: {err}")),
                };

                let extended_brep =
                    try_refit_clean_extended_nurbs(&extended_brep, kernel).unwrap_or(extended_brep);

                Ok(TaskResult {
                    output: NodeOutput::Shape(SolidBody::new(extended_brep)),
                    warnings,
                })
            });
            let TaskResult { output, warnings } =
                ctx.execute_warned(task).map_err(|error| super::on_body(&source, index, error))?;
            ctx.warn(warnings);
            let body = output
                .into_shape()
                .ok_or_else(|| "Surface Extend task returned no shape".to_owned())?;
            let new_face_count = body.brep().faces().count();
            let face_origins =
                crate::inherited_face_origins(&instance.face_origins, new_face_count, node.id);
            bodies.push(crate::BodyInstance {
                body,
                placement: nodecraft_exact::Placement::identity(),
                realized: Default::default(),
                source: None,
                source_body: 0,
                name: instance.name.clone(),
                color: instance.color,
                material: instance.material,
                provenance: instance.provenance.clone(),
                face_origins,
            });
        }

        Ok(Part { bodies, sketches: Vec::new(), datums: Vec::new(), physics: None, optics: None })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        4
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "profile"]).map(|link| link.from.clone())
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
    use std::sync::Arc;

    use super::*;
    use crate::SketchOutput;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestExtendEval {
        shape: Option<Arc<Part>>,
        warnings: Vec<String>,
    }

    impl PartEval for TestExtendEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"shape") { Ok(self.shape.clone()) } else { Ok(None) }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in surface_extend tests")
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
            crate::node_task::execute_exact_warned(task, "surface-extend-test", 0)
        }

        fn warn(&mut self, warnings: Vec<String>) {
            self.warnings.extend(warnings);
        }

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    #[test]
    fn extend_planar_sheet_all_edges_grows_bounding_box() {
        // 10x10 sheet on XY from [0..10, 0..10].
        let sheet = Part::from_brep(crate::scx_test_sheet([0.0, 0.0, 0.0], [10.0, 10.0]));
        let mut ctx = TestExtendEval { shape: Some(Arc::new(sheet)), warnings: Vec::new() };
        let vals = serde_json::json!({ "distance": 5.0, "mode": "linear" });
        let out = SurfaceExtendNode
            .evaluate(NodeView::new("ext-all", "surface_extend", &vals, false), &mut ctx)
            .expect("extend all edges");

        assert_eq!(out.bodies.len(), 1);
        let brep = out.bodies[0].body.brep();
        assert!(!brep.is_solid(), "extended sheet must remain an open sheet");
        let (lo, hi) = brep.bounds().expect("extended bounds");
        assert!((lo[0] - (-5.0)).abs() < 1e-3, "expected min x = -5, got {}", lo[0]);
        assert!((hi[0] - 15.0).abs() < 1e-3, "expected max x = 15, got {}", hi[0]);
        assert!((lo[1] - (-5.0)).abs() < 1e-3, "expected min y = -5, got {}", lo[1]);
        assert!((hi[1] - 15.0).abs() < 1e-3, "expected max y = 15, got {}", hi[1]);
    }

    #[test]
    fn extend_planar_sheet_single_edge_grows_only_selected_side() {
        let sheet = Part::from_brep(crate::scx_test_sheet([0.0, 0.0, 0.0], [10.0, 10.0]));
        let mut ctx = TestExtendEval { shape: Some(Arc::new(sheet)), warnings: Vec::new() };
        let vals = serde_json::json!({
            "distance": 4.0,
            "mode": "smooth",
            "edges": [{"ordinal": 0}]
        });
        let out = SurfaceExtendNode
            .evaluate(NodeView::new("ext-one", "surface_extend", &vals, false), &mut ctx)
            .expect("extend single edge");

        assert_eq!(out.bodies.len(), 1);
        let (lo, hi) = out.bodies[0].body.brep().bounds().expect("extended bounds");
        let width_x = hi[0] - lo[0];
        let width_y = hi[1] - lo[1];
        assert!(
            ((width_x - 14.0).abs() < 1e-3 && (width_y - 10.0).abs() < 1e-3)
                || ((width_x - 10.0).abs() < 1e-3 && (width_y - 14.0).abs() < 1e-3),
            "expected exactly one dimension to grow from 10 to 14, got ({width_x}, {width_y})"
        );
    }

    #[test]
    fn extend_rejects_closed_solid_and_non_positive_distance() {
        let solid = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let mut ctx = TestExtendEval { shape: Some(Arc::new(solid)), warnings: Vec::new() };
        let vals = serde_json::json!({ "distance": 5.0, "mode": "linear" });
        let err = SurfaceExtendNode
            .evaluate(NodeView::new("ext-solid", "surface_extend", &vals, false), &mut ctx)
            .expect_err("solid must be rejected");
        assert!(err.contains("sheet"), "{err}");

        let sheet = Part::from_brep(crate::scx_test_sheet([0.0, 0.0, 0.0], [10.0, 10.0]));
        let mut ctx2 = TestExtendEval { shape: Some(Arc::new(sheet)), warnings: Vec::new() };
        let bad_vals = serde_json::json!({ "distance": 0.0, "mode": "linear" });
        let err2 = SurfaceExtendNode
            .evaluate(NodeView::new("ext-zero", "surface_extend", &bad_vals, false), &mut ctx2)
            .expect_err("zero distance must be rejected");
        assert!(err2.contains("positive"), "{err2}");
    }

    /// A pick belongs to one sheet of a multi-body Part; the other sheet is handed on as it is.
    #[test]
    fn a_pick_extends_only_the_sheet_it_names() {
        let sheets = Part::from_bodies(
            [0.0, 50.0].map(|x| SolidBody::new(crate::scx_test_sheet([x, 0.0, 0.0], [10.0, 10.0]))),
        );
        let size = |part: &Part, body: usize| {
            let (lo, hi) = part.bodies[body].body.brep().bounds().expect("bounds");
            (hi[0] - lo[0]) + (hi[1] - lo[1])
        };
        let mut ctx = TestExtendEval { shape: Some(Arc::new(sheets)), warnings: Vec::new() };
        let vals = serde_json::json!({"distance": 4.0, "mode": "linear", "edges": [{"id": "body:1:edge:0"}]});
        let out = SurfaceExtendNode
            .evaluate(NodeView::new("ext", "surface_extend", &vals, false), &mut ctx)
            .expect("extend the second sheet");
        assert_eq!(out.bodies.len(), 2);
        assert!((size(&out, 0) - 20.0).abs() < 1e-3, "first sheet {}", size(&out, 0));
        assert!((size(&out, 1) - 24.0).abs() < 1e-3, "second sheet {}", size(&out, 1));

        let unscoped =
            serde_json::json!({"distance": 4.0, "mode": "linear", "edges": [{"ordinal": 0}]});
        let error = SurfaceExtendNode
            .evaluate(NodeView::new("ext", "surface_extend", &unscoped, false), &mut ctx)
            .expect_err("a pick must name its sheet");
        assert!(error.contains("which of the 2 bodies"), "{error}");
    }
}
