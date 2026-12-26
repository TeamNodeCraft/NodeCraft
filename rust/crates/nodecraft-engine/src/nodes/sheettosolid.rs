//! Sheet to Solid: sew open sheets into a closed solid or thicken them.

use nodecraft_solidcore::{Brep, SolidBody};
use scx_num::Length;
use scx_stitch::{StitchError, StitchRefusal, StitchUnsupported, Want};

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex};

/// Registered for the `sheettosolid` contract id.
pub(crate) struct SheetToSolid;

fn format_stitch_error(error: StitchError) -> String {
    match error {
        StitchError::Refused(StitchRefusal::NotSolid { .. }) => {
            "Sheet to Solid: open edges remain — sheets do not enclose a closed volume".into()
        }
        StitchError::Unsupported(StitchUnsupported::SolidOperand { .. }) => {
            "Sheet to Solid: input is already a closed solid (expected open sheet bodies)".into()
        }
        other => format!("Sheet to Solid: {other}"),
    }
}

impl BuiltinNode for SheetToSolid {
    fn node_types(&self) -> &'static [&'static str] {
        &["sheettosolid"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Sheet to Solid has no shape input".into());
        };
        let solids = source.realized_bodies()?;
        if solids.is_empty() {
            return Err("Sheet to Solid source Part is empty".into());
        }

        let method =
            nodecraft_node_contract::resolve_choice_value("sheettosolid", node.values, "method")
                .map_err(|error| format!("Sheet to Solid: {error}"))?;

        match method {
            "sew" => {
                let tolerance = crate::contract_number("sheettosolid", node.values, "tolerance");
                if !(tolerance.is_finite() && tolerance > 0.0) {
                    return Err("Sheet to Solid tolerance must be positive".into());
                }
                // Refuse already-solid inputs consistently across single-body (`sew_within`)
                // and multi-body (`stitch`) paths so wiring a solid into Sew reports a clear
                // error instead of silently passing through in one case and failing in the other.
                if solids.iter().any(|s| s.brep().is_solid()) {
                    return Err(
                        "Sheet to Solid: input is already a closed solid (expected open sheet bodies)"
                            .into(),
                    );
                }

                let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
                    let body = if solids.len() > 1 {
                        let inners: Vec<&scx_brep::Brep> =
                            solids.iter().map(|s| s.brep().inner()).collect();
                        let stitched = kernel
                            .with_cx(|cx| scx_stitch::stitch(&inners, Want::Solid, cx))
                            .map_err(format_stitch_error)?;
                        Brep::new(stitched.done.body)
                    } else {
                        let brep = solids[0].brep();
                        let sewn = kernel
                            .with_cx(|cx| {
                                scx_stitch::sew_within(
                                    brep.inner(),
                                    Length::from_mm(tolerance),
                                    Want::Solid,
                                    cx,
                                )
                            })
                            .map_err(format_stitch_error)?;
                        brep.carry_changes(sewn.done.body, &sewn.done.changes, &[])
                    };
                    Ok(TaskResult::from(NodeOutput::Shape(SolidBody::new(body))))
                }))?;

                let TaskResult { output, warnings } = result;
                ctx.warn(warnings);
                let body = output
                    .into_shape()
                    .ok_or_else(|| "Sheet to Solid task returned no shape".to_owned())?;
                let merged_provenance =
                    crate::merge_provenances(source.bodies.iter().map(|b| b.provenance.as_slice()));
                let new_face_count = body.brep().faces().count();
                let face_origins = if source.bodies.len() == 1 {
                    crate::inherited_face_origins(
                        &source.bodies[0].face_origins,
                        new_face_count,
                        node.id,
                    )
                } else {
                    Vec::new()
                };
                Ok(Part {
                    bodies: vec![crate::BodyInstance {
                        body,
                        placement: nodecraft_exact::Placement::identity(),
                        realized: Default::default(),
                        source: None,
                        source_body: 0,
                        name: None,
                        color: None,
                        material: None,
                        provenance: merged_provenance,
                        face_origins,
                    }],
                    sketches: Vec::new(),
                    datums: Vec::new(),
                    physics: None,
                    optics: None,
                })
            }
            "thicken" => {
                let thickness = crate::contract_number("sheettosolid", node.values, "thickness");
                if !(thickness.is_finite() && thickness > 0.0) {
                    return Err("Sheet to Solid thickness must be positive".into());
                }

                let mut bodies = Vec::with_capacity(solids.len());
                for (index, solid) in solids.into_iter().enumerate() {
                    let source_inst = source.bodies.get(index);
                    let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
                        let brep = solid.brep();
                        let done = kernel
                            .with_cx(|cx| {
                                scx_offset::thicken(
                                    brep.inner(),
                                    scx_offset::Thicken::Out(Length::from_mm(thickness)),
                                    scx_offset::Join::Extend,
                                    cx,
                                )
                            })
                            .map_err(|error| format!("Sheet to Solid thicken: {error}"))?;
                        let thickened = brep.carry_changes(done.body, &done.changes, &[]);
                        Ok(TaskResult::from(NodeOutput::Shape(SolidBody::new(thickened))))
                    }))?;
                    let TaskResult { output, warnings } = result;
                    ctx.warn(warnings);
                    let body = output
                        .into_shape()
                        .ok_or_else(|| "Sheet to Solid task returned no shape".to_owned())?;
                    let new_face_count = body.brep().faces().count();
                    let face_origins = source_inst
                        .map(|u| {
                            crate::inherited_face_origins(&u.face_origins, new_face_count, node.id)
                        })
                        .unwrap_or_default();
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
                        face_origins,
                    });
                }
                Ok(Part {
                    bodies,
                    sketches: Vec::new(),
                    datums: Vec::new(),
                    physics: None,
                    optics: None,
                })
            }
            other => Err(format!(
                "Sheet to Solid method {other:?} is not supported; expected sew or thicken."
            )),
        }
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        3
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "profile"]).map(|link| link.from.clone())
    }
}

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;
    use nodecraft_solidcore::SolidBody;

    fn line_spline_values(y: f64) -> serde_json::Value {
        serde_json::json!({
            "points": [
                {"x": 0.0, "y": y},
                {"x": 3.0, "y": y},
                {"x": 7.0, "y": y},
                {"x": 10.0, "y": y}
            ],
            "degree": 3,
            "periodic": false
        })
    }

    fn open_sheet_request(values: serde_json::Value, suppressed: bool) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["s2s"],
            "meshTargets": [],
            "nodes": [
                {
                    "id": "s1",
                    "type": "spline",
                    "values": line_spline_values(0.0),
                    "cache": {"key": "s1"}
                },
                {
                    "id": "s2",
                    "type": "spline",
                    "values": line_spline_values(10.0),
                    "cache": {"key": "s2"}
                },
                {
                    "id": "sheet",
                    "type": "loft",
                    "values": {"ruled": 1.0, "result": "surface"},
                    "cache": {"key": "sheet"}
                },
                {
                    "id": "s2s",
                    "type": "sheettosolid",
                    "values": values,
                    "suppressed": suppressed,
                    "cache": {"key": "s2s"}
                }
            ],
            "connections": [
                {"from": "s1", "to": "sheet", "in": "bottom", "out": "sketch"},
                {"from": "s2", "to": "sheet", "in": "top", "out": "sketch"},
                {"from": "sheet", "to": "s2s", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("sheet to solid request")
    }

    /// Build a 10x10x10 cube from 6 independent planar sheet faces using
    /// `loft` + `translate` + `combine`, then sew them via `sheettosolid`.
    fn six_faces_cube_request() -> Request {
        // Base 10x10 planar sheet on XY from (0,0,0) to (10,10,0).
        // Six faces positioned around the [0, 10]^3 cube:
        // - bottom: z = 0
        // - top: z = 10
        // - front (y = 0): rotate +90° around X -> maps (x, y, 0) to (x, 0, y) => [0,10] x {0} x [0,10]
        // - back (y = 10): rotate +90° around X, translate y = 10 => [0,10] x {10} x [0,10]
        // - left (x = 0): rotate -90° around Y -> maps (x, y, 0) to (0, y, x) => {0} x [0,10] x [0,10]
        // - right (x = 10): rotate -90° around Y, translate x = 10 => {10} x [0,10] x [0,10]
        serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["s2s"],
            "meshTargets": [],
            "nodes": [
                {
                    "id": "s1",
                    "type": "spline",
                    "values": line_spline_values(0.0),
                    "cache": {"key": "s1"}
                },
                {
                    "id": "s2",
                    "type": "spline",
                    "values": line_spline_values(10.0),
                    "cache": {"key": "s2"}
                },
                {
                    "id": "bottom",
                    "type": "loft",
                    "values": {"ruled": 1.0, "result": "surface"},
                    "cache": {"key": "bottom"}
                },
                {
                    "id": "top",
                    "type": "translate",
                    "values": {"z": 10.0},
                    "cache": {"key": "top"}
                },
                {
                    "id": "front",
                    "type": "translate",
                    "values": {"rx": 90.0},
                    "cache": {"key": "front"}
                },
                {
                    "id": "back",
                    "type": "translate",
                    "values": {"y": 10.0, "rx": 90.0},
                    "cache": {"key": "back"}
                },
                {
                    "id": "left",
                    "type": "translate",
                    "values": {"ry": -90.0},
                    "cache": {"key": "left"}
                },
                {
                    "id": "right",
                    "type": "translate",
                    "values": {"x": 10.0, "ry": -90.0},
                    "cache": {"key": "right"}
                },
                {
                    "id": "all_faces",
                    "type": "combine",
                    "values": {},
                    "cache": {"key": "all_faces"}
                },
                {
                    "id": "s2s",
                    "type": "sheettosolid",
                    "values": {"method": "sew", "tolerance": 0.01},
                    "cache": {"key": "s2s"}
                }
            ],
            "connections": [
                {"from": "s1", "to": "bottom", "in": "bottom", "out": "sketch"},
                {"from": "s2", "to": "bottom", "in": "top", "out": "sketch"},
                {"from": "bottom", "to": "top", "in": "shape", "out": "shape"},
                {"from": "bottom", "to": "front", "in": "shape", "out": "shape"},
                {"from": "bottom", "to": "back", "in": "shape", "out": "shape"},
                {"from": "bottom", "to": "left", "in": "shape", "out": "shape"},
                {"from": "bottom", "to": "right", "in": "shape", "out": "shape"},
                {"from": "bottom", "to": "all_faces", "in": "shape", "out": "shape"},
                {"from": "top", "to": "all_faces", "in": "shape", "out": "shape"},
                {"from": "front", "to": "all_faces", "in": "shape", "out": "shape"},
                {"from": "back", "to": "all_faces", "in": "shape", "out": "shape"},
                {"from": "left", "to": "all_faces", "in": "shape", "out": "shape"},
                {"from": "right", "to": "all_faces", "in": "shape", "out": "shape"},
                {"from": "all_faces", "to": "s2s", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("six faces cube request")
    }

    #[test]
    fn registry_routes_sheet_to_solid() {
        let builtin = crate::nodes::find("sheettosolid").expect("sheettosolid registered");
        assert_eq!(builtin.node_types(), &["sheettosolid"]);
    }

    #[test]
    fn sew_six_planar_faces_into_closed_cube_solid() {
        let output =
            crate::evaluate_exact(six_faces_cube_request(), crate::EngineCache::new(), None);
        assert!(
            output.response.node_errors.is_empty(),
            "unexpected errors: {:?}",
            output.response.node_errors
        );
        let part = output.exact_parts.get("s2s").expect("sheettosolid part");
        assert_eq!(part.bodies.len(), 1);
        let brep = &part.bodies[0].brep;
        assert!(brep.is_solid(), "sewn 6-face cube must be a closed solid");
        let volume = SolidBody::new((**brep).clone()).volume().expect("volume");
        assert!(
            (volume - 1000.0).abs() < 1e-2,
            "expected cube volume 10*10*10 = 1000.0, got {volume}"
        );
    }

    #[test]
    fn thicken_method_turns_open_sheet_into_solid() {
        let request =
            open_sheet_request(serde_json::json!({"method": "thicken", "thickness": 2.5}), false);
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(
            output.response.node_errors.is_empty(),
            "unexpected errors: {:?}",
            output.response.node_errors
        );
        let part = output.exact_parts.get("s2s").expect("sheettosolid part");
        assert_eq!(part.bodies.len(), 1);
        let brep = &part.bodies[0].brep;
        assert!(brep.is_solid(), "thickened sheet must be a solid");
        let volume = SolidBody::new((**brep).clone()).volume().expect("volume");
        assert!((volume - 250.0).abs() < 1e-3, "expected volume 10*10*2.5 = 250.0, got {volume}");
    }

    #[test]
    fn sew_method_errors_on_unclosed_sheet() {
        let request =
            open_sheet_request(serde_json::json!({"method": "sew", "tolerance": 0.01}), false);
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        let error = output.response.node_errors.get("s2s").expect("unclosed sheet error");
        assert!(error.contains("open edges remain"), "{error}");
    }

    #[test]
    fn sew_method_errors_on_already_solid_input() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["s2s"],
            "meshTargets": [],
            "nodes": [
                {"id": "box", "type": "primitive", "values": {"primitiveType": "box", "width": 10.0, "height": 10.0, "length": 10.0}, "cache": {"key": "box"}},
                {"id": "s2s", "type": "sheettosolid", "values": {"method": "sew"}, "cache": {"key": "s2s"}}
            ],
            "connections": [
                {"from": "box", "to": "s2s", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("already solid request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        let error = output.response.node_errors.get("s2s").expect("already solid error");
        assert!(error.contains("already a closed solid"), "{error}");
    }

    #[test]
    fn sheet_to_solid_suppression_passes_upstream_sheet_through() {
        let request =
            open_sheet_request(serde_json::json!({"method": "thicken", "thickness": 2.0}), true);
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(
            output.response.node_errors.is_empty(),
            "unexpected errors: {:?}",
            output.response.node_errors
        );
        let part = output.exact_parts.get("s2s").expect("suppressed part");
        assert_eq!(part.bodies.len(), 1);
        assert!(
            !part.bodies[0].brep.is_solid(),
            "suppressed node must pass through original sheet"
        );
    }

    #[test]
    fn sheet_to_solid_errors_on_missing_shape() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["s2s"],
            "meshTargets": [],
            "nodes": [
                {"id": "s2s", "type": "sheettosolid", "values": {}, "cache": {"key": "s2s"}}
            ],
            "connections": []
        }))
        .expect("missing shape request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        let error = output.response.node_errors.get("s2s").expect("missing shape error");
        assert!(error.contains("no shape input"), "{error}");
    }
}
