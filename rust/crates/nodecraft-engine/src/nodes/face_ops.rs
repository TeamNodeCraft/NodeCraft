//! Direct face editing operations:
//! - [`DeleteFaceNode`] (`delete_face`): remove selected faces from a body,
//!   either opening the solid into a sheet (`heal = false`) or healing the
//!   opening by extending neighbouring faces / patching (`heal = true`).
//! - [`ReplaceFaceNode`] (`replace_face`): replace selected face(s) of a solid
//!   with a replacement surface/sheet body via `scx_local::replace_faces` (with
//!   split-and-sew fallback when topology changes).

use nodecraft_solidcore::scx_num::vector3d::Point3;
use nodecraft_solidcore::{Brep, SolidBody};
use scx_brep::op::Outcome as _;
use scx_brep::{EdgeShape, FaceId};
use scx_stitch::Want;
use scx_surface::Surface;
use scx_surfacing::fill::{Continuity, PatchSpec, patch_edges};

use super::{BuiltinNode, NodeView, PartEval};
use crate::face_ref::{parse_face_references, resolve_face_references};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex};

/// Registered for the `delete_face` contract id.
pub(crate) struct DeleteFaceNode;

/// Registered for the `replace_face` contract id.
pub(crate) struct ReplaceFaceNode;

fn field_bool(node_type: &str, values: &serde_json::Value, key: &str, default: bool) -> bool {
    nodecraft_node_contract::resolve_bool(node_type, values, key)
        .or_else(|| values.get(key).and_then(serde_json::Value::as_bool))
        .unwrap_or(default)
}

fn open_edge_midpoints(brep: &Brep) -> Vec<Point3> {
    let open = scx_stitch::open_edges(brep.inner());
    let mut pts = Vec::with_capacity(open.len());
    for edge_id in open {
        if let Some(edge) = brep.inner().edge(edge_id)
            && let EdgeShape::Curve { curve, interval } = edge.shape()
        {
            pts.push(curve.point(0.5 * (interval.min() + interval.max())));
        }
    }
    pts
}

impl BuiltinNode for DeleteFaceNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["delete_face"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Delete Face has no shape input".into());
        };
        let solids = source.realized_bodies()?;
        let references = match solids.first() {
            Some(first) => super::merge_face_references(node.values, ctx, first.brep())?,
            None => parse_face_references(node.values)?,
        };
        // No selected faces is a pass-through until the user picks faces.
        if references.is_empty() {
            return Ok((*source).clone());
        }

        let heal = field_bool("delete_face", node.values, "heal", false);
        let body_faces: Vec<usize> =
            solids.iter().map(|solid| solid.brep().faces().count()).collect();
        let per_body_faces = resolve_face_references(&references, &body_faces)?;

        let mut bodies = Vec::with_capacity(solids.len());
        for (index, (body, faces)) in solids.into_iter().zip(per_body_faces).enumerate() {
            let source_inst = source.bodies.get(index);
            if faces.is_empty() {
                bodies.push(crate::BodyInstance {
                    body,
                    placement: nodecraft_exact::Placement::identity(),
                    realized: Default::default(),
                    source: None,
                    source_body: 0,
                    name: source_inst.and_then(|u| u.name.clone()),
                    color: source_inst.and_then(|u| u.color),
                    material: source_inst.and_then(|u| u.material),
                    provenance: source_inst.map(|u| u.provenance.clone()).unwrap_or_default(),
                    face_origins: source_inst.map(|u| u.face_origins.clone()).unwrap_or_default(),
                });
                continue;
            }

            let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
                let brep = body.brep();
                let all_face_ids: Vec<FaceId> = brep.faces().map(|f| f.id()).collect();
                let mut face_ids = Vec::with_capacity(faces.len());
                for &idx in &faces {
                    let id = *all_face_ids
                        .get(idx)
                        .ok_or_else(|| format!("Delete Face: face {idx} does not exist"))?;
                    face_ids.push(id);
                }

                let mut warnings = Vec::new();
                let result_brep = if !heal {
                    let removed = kernel
                        .with_cx(|cx| scx_local::remove_faces(brep.inner(), &face_ids, cx))
                        .map_err(|error| format!("Delete Face: {error}"))?;
                    brep.carry_changes(removed.done.body, &removed.done.changes, &[])
                } else {
                    match kernel.with_cx(|cx| scx_local::delete_faces(brep.inner(), &face_ids, cx))
                    {
                        Ok(done) => brep.carry_changes(done.body, &done.changes, &[]),
                        Err(delete_err) => {
                            // Fallback: remove faces, patch the open loop, and sew back into a solid.
                            let removed = kernel
                                .with_cx(|cx| scx_local::remove_faces(brep.inner(), &face_ids, cx))
                                .map_err(|error| {
                                    format!(
                                        "Delete Face heal failed ({delete_err}); open removal failed ({error})"
                                    )
                                })?;
                            let open_brep =
                                brep.carry_changes(removed.done.body, &removed.done.changes, &[]);
                            let pick_pts = open_edge_midpoints(&open_brep);
                            let spec = PatchSpec {
                                continuity: Continuity::G0,
                                edges: Vec::new(),
                                points: Vec::new(),
                                crown: 0.0,
                            };
                            let patched = kernel.with_cx(|cx| {
                                patch_edges(open_brep.inner(), &pick_pts, &spec, cx)
                            });
                            match patched {
                                Ok(patch_out) => {
                                    let patch_body = patch_out.body.into_body();
                                    let stitched = kernel.with_cx(|cx| {
                                        scx_stitch::stitch(
                                            &[open_brep.inner(), &patch_body],
                                            Want::Solid,
                                            cx,
                                        )
                                    });
                                    match stitched {
                                        Ok(stitched_out) => {
                                            warnings.push(format!(
                                                "Delete Face: direct neighbour heal did not close ({delete_err}); healed opening with boundary patch"
                                            ));
                                            Brep::new(stitched_out.done.body)
                                        }
                                        Err(stitch_err) => {
                                            return Err(format!(
                                                "Delete Face heal failed ({delete_err}); patch stitch failed ({stitch_err})"
                                            ));
                                        }
                                    }
                                }
                                Err(patch_err) => {
                                    return Err(format!(
                                        "Delete Face heal failed ({delete_err}); patch fallback failed ({patch_err})"
                                    ));
                                }
                            }
                        }
                    }
                };

                Ok(TaskResult {
                    output: NodeOutput::Shape(SolidBody::new(result_brep)),
                    warnings,
                })
            }))?;

            let TaskResult { output, warnings } = result;
            ctx.warn(warnings);
            let edited = output
                .into_shape()
                .ok_or_else(|| "Delete Face task returned no shape".to_owned())?;
            let new_face_count = edited.brep().faces().count();
            let face_origins = source_inst
                .map(|u| crate::inherited_face_origins(&u.face_origins, new_face_count, node.id))
                .unwrap_or_default();
            bodies.push(crate::BodyInstance {
                body: edited,
                placement: nodecraft_exact::Placement::identity(),
                realized: Default::default(),
                source: None,
                source_body: 0,
                name: source_inst.and_then(|u| u.name.clone()),
                color: source_inst.and_then(|u| u.color),
                material: source_inst.and_then(|u| u.material),
                provenance: source_inst.map(|u| u.provenance.clone()).unwrap_or_default(),
                face_origins,
            });
        }

        Ok(Part { bodies, sketches: Vec::new(), datums: Vec::new() })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        3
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

impl BuiltinNode for ReplaceFaceNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["replace_face"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Replace Face has no shape input".into());
        };
        let Some(surface_part) = ctx.input_part(&["surface"])? else {
            return Err("Replace Face requires a replacement surface input".into());
        };

        let solids = source.realized_bodies()?;
        let references = match solids.first() {
            Some(first) => super::merge_face_references(node.values, ctx, first.brep())?,
            None => parse_face_references(node.values)?,
        };
        if references.is_empty() {
            return Ok((*source).clone());
        }

        let flip = field_bool("replace_face", node.values, "flip", false);
        let surface_bodies = surface_part.realized_bodies()?;
        let datum_plane = surface_part.datum_plane();
        if surface_bodies.is_empty() && datum_plane.is_none() {
            return Err("Replace Face surface input contains no surface body or datum plane".into());
        }

        let body_faces: Vec<usize> =
            solids.iter().map(|solid| solid.brep().faces().count()).collect();
        let per_body_faces = resolve_face_references(&references, &body_faces)?;

        let mut bodies = Vec::with_capacity(solids.len());
        for (index, (body, faces)) in solids.into_iter().zip(per_body_faces).enumerate() {
            let source_inst = source.bodies.get(index);
            if faces.is_empty() {
                bodies.push(crate::BodyInstance {
                    body,
                    placement: nodecraft_exact::Placement::identity(),
                    realized: Default::default(),
                    source: None,
                    source_body: 0,
                    name: source_inst.and_then(|u| u.name.clone()),
                    color: source_inst.and_then(|u| u.color),
                    material: source_inst.and_then(|u| u.material),
                    provenance: source_inst.map(|u| u.provenance.clone()).unwrap_or_default(),
                    face_origins: source_inst.map(|u| u.face_origins.clone()).unwrap_or_default(),
                });
                continue;
            }

            let rep_sheet_body = surface_bodies.first().cloned();
            let rep_datum = datum_plane;

            let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
                let brep = body.brep();
                let all_face_ids: Vec<FaceId> = brep.faces().map(|f| f.id()).collect();
                let mut face_ids = Vec::with_capacity(faces.len());
                for &idx in &faces {
                    let id = *all_face_ids
                        .get(idx)
                        .ok_or_else(|| format!("Replace Face: face {idx} does not exist"))?;
                    face_ids.push(id);
                }

                let rep_surface: Surface = if let Some(ref sheet) = rep_sheet_body {
                    sheet
                        .brep()
                        .faces()
                        .next()
                        .map(|f| f.surface().clone())
                        .ok_or_else(|| "Replace Face: surface input has no faces".to_owned())?
                } else if let Some(ref p) = rep_datum {
                    let normal = if flip {
                        nodecraft_solidcore::scx_num::vector3d::Vec3::new(
                            -p.normal[0],
                            -p.normal[1],
                            -p.normal[2],
                        )
                    } else {
                        nodecraft_solidcore::scx_num::vector3d::Vec3::new(
                            p.normal[0],
                            p.normal[1],
                            p.normal[2],
                        )
                    };
                    let frame = nodecraft_solidcore::scx_num::frame::Frame::new(
                        Point3::new(p.origin[0], p.origin[1], p.origin[2]),
                        normal,
                        nodecraft_solidcore::scx_num::vector3d::Vec3::new(p.x[0], p.x[1], p.x[2]),
                    )
                    .ok_or_else(|| "Replace Face: degenerate datum plane".to_owned())?;
                    Surface::Plane(nodecraft_solidcore::scx_surface::Plane::new(frame))
                } else {
                    return Err("Replace Face: no replacement surface available".into());
                };

                let with: Vec<(FaceId, Surface)> =
                    face_ids.iter().map(|&id| (id, rep_surface.clone())).collect();
                let mut warnings = Vec::new();

                let replaced_brep = match kernel
                    .with_cx(|cx| scx_local::replace_faces(brep.inner(), &with, cx))
                {
                    Ok(done) => brep.carry_changes(done.body, &done.changes, &[]),
                    Err(local_err) => {
                        // Fallback: split solid by the replacement sheet/surface and keep one side.
                        let doc = nodecraft_solidcore::default_document();
                        let split_res = if let Some(ref sheet) = rep_sheet_body {
                            let facing = sheet
                                .brep()
                                .faces()
                                .next()
                                .map(|f| f.id())
                                .ok_or_else(|| "Replace Face: surface has no faces".to_owned())?;
                            let tool = scx_boolean::Tool::Sheet {
                                sheet: sheet.brep().inner(),
                                facing,
                            };
                            kernel.with_cx(|cx| scx_boolean::split(brep.inner(), &tool, cx))
                        } else {
                            let tool = scx_boolean::Tool::Surface(&rep_surface);
                            kernel.with_cx(|cx| scx_boolean::split(brep.inner(), &tool, cx))
                        };

                        let sides = split_res.map_err(|split_err| {
                            format!(
                                "Replace Face failed: local replace ({local_err}); split fallback ({split_err})"
                            )
                        })?;
                        let cellular =
                            brep.carry_changes(sides.done.body, &sides.done.changes, &[]);
                        let chosen = if flip { &sides.front } else { &sides.back };
                        let cells = if !chosen.is_empty() {
                            chosen
                        } else if !sides.back.is_empty() {
                            &sides.back
                        } else {
                            &sides.front
                        };
                        if cells.is_empty() {
                            return Err(format!(
                                "Replace Face failed: local replace ({local_err}) and split produced no solid region"
                            ));
                        }
                        let (raw, changes) = cellular
                            .inner()
                            .part(cells, &doc)
                            .map_err(|e| format!("Replace Face split extraction failed: {e}"))?;
                        warnings.push(format!(
                            "Replace Face: direct replace_faces did not apply ({local_err}); used split replacement"
                        ));
                        cellular.carry_changes(raw, &changes, &[])
                    }
                };

                Ok(TaskResult {
                    output: NodeOutput::Shape(SolidBody::new(replaced_brep)),
                    warnings,
                })
            }))?;

            let TaskResult { output, warnings } = result;
            ctx.warn(warnings);
            let replaced = output
                .into_shape()
                .ok_or_else(|| "Replace Face task returned no shape".to_owned())?;
            let new_face_count = replaced.brep().faces().count();
            let face_origins = source_inst
                .map(|u| crate::inherited_face_origins(&u.face_origins, new_face_count, node.id))
                .unwrap_or_default();
            bodies.push(crate::BodyInstance {
                body: replaced,
                placement: nodecraft_exact::Placement::identity(),
                realized: Default::default(),
                source: None,
                source_body: 0,
                name: source_inst.and_then(|u| u.name.clone()),
                color: source_inst.and_then(|u| u.color),
                material: source_inst.and_then(|u| u.material),
                provenance: source_inst.map(|u| u.provenance.clone()).unwrap_or_default(),
                face_origins,
            });
        }

        Ok(Part { bodies, sketches: Vec::new(), datums: Vec::new() })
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

    struct TestFaceOpsEval {
        shape: Option<Arc<Part>>,
        surface: Option<Arc<Part>>,
        warnings: Vec<String>,
    }

    impl PartEval for TestFaceOpsEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"shape") {
                Ok(self.shape.clone())
            } else if ports.contains(&"surface") {
                Ok(self.surface.clone())
            } else {
                Ok(None)
            }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in face_ops tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            match port {
                "shape" if self.shape.is_some() => InputState::Active,
                "surface" if self.surface.is_some() => InputState::Active,
                _ => InputState::Unconnected,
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
            crate::node_task::execute_exact_warned(task, "face-ops-test", 0)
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
    fn delete_face_unhealed_opens_solid_into_sheet() {
        let solid = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [20.0, 20.0, 20.0]));
        let mut ctx =
            TestFaceOpsEval { shape: Some(Arc::new(solid)), surface: None, warnings: Vec::new() };
        let vals = serde_json::json!({ "faces": [{"id": "face:0"}], "heal": false });
        let out = DeleteFaceNode
            .evaluate(NodeView::new("del-open", "delete_face", &vals, false), &mut ctx)
            .expect("delete face unhealed");
        assert_eq!(out.bodies.len(), 1);
        let brep = out.bodies[0].body.brep();
        assert!(!brep.is_solid(), "unhealed delete_face must open solid into a sheet");
        assert_eq!(brep.faces().count(), 5, "box minus 1 face has 5 faces");
    }

    #[test]
    fn delete_face_healed_closes_chamfered_edge_back_to_solid() {
        let boxed = crate::scx_test_box([0.0, 0.0, 0.0], [20.0, 20.0, 20.0]);
        let chamfer_vals = serde_json::json!({
            "mode": "chamfer",
            "length": 2.0,
            "edges": [{"ordinal": 0}]
        });
        let chamfered = crate::blend::fillet_brep_exact(&boxed, &chamfer_vals).expect("chamfer");
        assert_eq!(chamfered.faces().count(), 7, "chamfered box should have 7 faces");
        // The newly created chamfer face is the last face (index 6).
        let chamfer_face_idx = chamfered.faces().count() - 1;

        let mut ctx = TestFaceOpsEval {
            shape: Some(Arc::new(Part::from_brep(chamfered))),
            surface: None,
            warnings: Vec::new(),
        };
        let vals = serde_json::json!({
            "faces": [{"id": format!("face:{chamfer_face_idx}")}],
            "heal": true
        });
        let out = DeleteFaceNode
            .evaluate(NodeView::new("del-heal", "delete_face", &vals, false), &mut ctx)
            .expect("delete face healed");
        assert_eq!(out.bodies.len(), 1);
        let brep = out.bodies[0].body.brep();
        assert!(brep.is_solid(), "healed delete_face must remain a closed solid");
        let vol = volume(brep);
        assert!((vol - 8000.0).abs() < 1e-2, "expected healed box volume 8000, got {vol}");
    }

    #[test]
    fn replace_face_shifts_box_top_face_to_replacement_sheet() {
        let boxed = crate::scx_test_box([0.0, 0.0, 0.0], [20.0, 20.0, 20.0]);
        // Find the top face (+Z normal, z ≈ 20).
        let top_idx = boxed
            .faces()
            .enumerate()
            .find(|(_, f)| {
                if let Surface::Plane(p) = f.surface() {
                    (p.frame().origin().z - 20.0).abs() < 1e-3
                } else {
                    false
                }
            })
            .map(|(i, _)| i)
            .expect("top face");

        // Replacement planar sheet at z = 25.
        let sheet = Part::from_brep(crate::scx_test_sheet([-5.0, -5.0, 25.0], [30.0, 30.0]));
        let mut ctx = TestFaceOpsEval {
            shape: Some(Arc::new(Part::from_brep(boxed))),
            surface: Some(Arc::new(sheet)),
            warnings: Vec::new(),
        };
        let vals = serde_json::json!({
            "faces": [{"id": format!("face:{top_idx}")}],
            "flip": false
        });
        let out = ReplaceFaceNode
            .evaluate(NodeView::new("rep-top", "replace_face", &vals, false), &mut ctx)
            .expect("replace top face");
        assert_eq!(out.bodies.len(), 1);
        let brep = out.bodies[0].body.brep();
        assert!(brep.is_solid(), "replace_face result must be a valid solid");
        let (lo, hi) = brep.bounds().expect("bounds");
        assert!((lo[2] - 0.0).abs() < 1e-3 && (hi[2] - 25.0).abs() < 1e-3);
        let vol = volume(brep);
        assert!((vol - 10_000.0).abs() < 1e-1, "expected 20*20*25 = 10000, got {vol}");
    }
}
