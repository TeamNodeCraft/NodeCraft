//! Extrude: a sketch profile (one or more) or one selected body face.
//!
//! The profile Part is the source of truth. A Part carrying sketches extrudes
//! every sketch with its placement chain baked in; the body/face path runs only
//! for a Part that has a body and a selected face. Mixed and empty inputs are
//! errors from the shared section validation, never a silent pass-through.

use crate::face_ref::{parse_face_references, resolve_face_references};
use crate::node_task::ExactNodeTask;
use crate::{Part, RequestIndex, contract_number, contract_text};

use super::{BuiltinNode, NodeView, PartEval, ProfileInput};

/// Resolve the extrusion depth from `node.values`.
///
/// Orange data wires may target either `distance` (the data-port name) or
/// `amount` (the contract field name). When `distance` is explicitly provided
/// as a finite number, it takes precedence over a stored default `amount`;
/// otherwise we fall back to the `extrude.amount` contract field.
fn extrude_amount(values: &serde_json::Value) -> f64 {
    if let Some(distance) = values
        .get("distance")
        .and_then(|value| {
            value.as_f64().or_else(|| value.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
        })
        .filter(|value| value.is_finite())
    {
        return distance;
    }
    contract_number("extrude", values, "amount")
}

/// Registered for the `extrude` contract id.
pub(crate) struct Extrude;

impl BuiltinNode for Extrude {
    fn node_types(&self) -> &'static [&'static str] {
        &["extrude"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let profile = ctx.input_profile(&["profile", "shape"])?;
        let amount = extrude_amount(node.values);
        let start_offset = contract_number("extrude", node.values, "startOffset");
        let target_frame = ctx.input_part(&["frame"])?.as_deref().and_then(Part::datum_plane);
        match profile {
            ProfileInput::Sketches(sketches) => {
                let mut bodies = Vec::with_capacity(sketches.len());
                for output in sketches {
                    if output.profiles.len() <= 1 {
                        let brep = ctx
                            .execute_warned(ExactNodeTask::ExtrudeSketch { output, amount })?
                            .output
                            .into_brep()
                            .ok_or_else(|| "sketch extrude task returned no shape".to_owned())?;
                        bodies.push(nodecraft_solidcore::SolidBody::new(brep));
                    } else {
                        // `find_profiles` already attaches nested inner loops as holes on
                        // their enclosing `Profile`, while disjoint closed loops become
                        // separate `Profile` entries. Extrude each profile into its own
                        // solid body through the shared `ExtrudeSketch` path.
                        bodies.reserve(output.profiles.len());
                        for profile in &output.profiles {
                            let mut single = (*output).clone();
                            single.profiles = vec![profile.clone()];
                            let brep = ctx
                                .execute_warned(ExactNodeTask::ExtrudeSketch {
                                    output: std::sync::Arc::new(single),
                                    amount,
                                })?
                                .output
                                .into_brep()
                                .ok_or_else(|| {
                                    "sketch extrude task returned no shape".to_owned()
                                })?;
                            bodies.push(nodecraft_solidcore::SolidBody::new(brep));
                        }
                    }
                }
                let mut tool_part = Part::from_bodies(bodies);
                if start_offset.is_finite() && start_offset.abs() > 1.0e-12 {
                    for body in &mut tool_part.bodies {
                        body.push_transform(crate::BodyTransform::Place {
                            offset: [0.0, 0.0, start_offset],
                            rotation: [0.0; 3],
                        });
                    }
                }
                if let Some(plane) = target_frame {
                    let aff = super::frame::align_frames_affine(
                        super::frame::world_xy_plane(),
                        plane,
                        [0.0; 3],
                        false,
                    );
                    for body in &mut tool_part.bodies {
                        body.placement = nodecraft_exact::Placement::from_matrix(
                            aff.compose(*body.placement.matrix()),
                        );
                        body.realized = Default::default();
                    }
                }
                let operation = contract_text("extrude", node.values, "operation");
                if operation != "new"
                    && let Some(target) = ctx.input_part(&["shape"])?
                    && !target.bodies.is_empty()
                {
                    let op = match operation.as_ref() {
                        "join" => scx_boolean::BooleanOp::Union,
                        "cut" => scx_boolean::BooleanOp::Subtract,
                        "intersect" => scx_boolean::BooleanOp::Intersect,
                        _ => return Ok(tool_part),
                    };
                    let merged_provenance = crate::merge_provenances(
                        target
                            .bodies
                            .iter()
                            .chain(tool_part.bodies.iter())
                            .map(|body| body.provenance.as_slice()),
                    );
                    let result = ctx.execute_warned(ExactNodeTask::BooleanLists {
                        op,
                        a: target.realized_bodies()?,
                        b: tool_part.realized_bodies()?,
                    })?;
                    ctx.warn(result.warnings);
                    let shapes = result
                        .output
                        .into_shapes()
                        .ok_or_else(|| "Extrude boolean task returned no shapes".to_owned())?;
                    return Ok(Part::from_bodies(shapes).with_provenance(merged_provenance));
                }
                Ok(tool_part)
            }
            ProfileInput::Body(source) => {
                // The same face-reference resolver Shell and Offset Faces use:
                // a malformed or unknown reference is an error, not a skipped
                // entry. Extrude uses the first resolved face.
                let references = parse_face_references(node.values)?;
                if references.is_empty() {
                    return Err(format!(
                        "Extrude {}: profile input is a body; select a face to extrude or connect a sketch profile.",
                        node.id
                    ));
                }
                let mut solids = source.realized_bodies()?;
                if solids.len() != 1 {
                    return Err(format!(
                        "Extrude requires exactly one solid body, got {}",
                        solids.len()
                    ));
                }
                let profile = solids.pop().ok_or("Extrude source Part is empty")?;
                let face_count = profile.brep().faces().count();
                let openings = resolve_face_references(&references, &[face_count])?;
                let index = *openings[0]
                    .first()
                    .ok_or("Extrude needs a selected face reference (face:N).")?;
                let tool = ctx
                    .execute_warned(ExactNodeTask::Extrude {
                        body: profile.clone(),
                        face_index: index,
                        amount,
                    })?
                    .output
                    .into_brep()
                    .ok_or_else(|| "extrude task returned no shape".to_owned())?;
                let operation = contract_text("extrude", &node.values, "operation");
                if operation == "new" {
                    return Ok(Part::from_brep(tool));
                }
                let result = ctx
                    .execute_warned(ExactNodeTask::ExtrudeFeature {
                        body: profile,
                        face_index: index,
                        amount,
                        operation: operation.into_owned(),
                    })?
                    .output
                    .into_brep()
                    .ok_or_else(|| "Extrude feature task returned no shape".to_owned())?;
                Ok(Part::from_brep(result))
            }
        }
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        6
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        // Extrude passes the first connected shape/profile input through when
        // suppressed, in connection order, exactly as the dispatch arm did.
        index.first_incoming_any(&node.id, &["shape", "profile"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(vec![node.id.to_owned()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_protocol::Request;

    fn square_sketch() -> crate::sketch::Sketch {
        let mut sketch = crate::sketch::Sketch::new();
        let a = sketch.add_point(crate::sketch::Vec2::new(-10.0, -10.0), None).expect("a");
        let b = sketch.add_point(crate::sketch::Vec2::new(10.0, -10.0), None).expect("b");
        let c = sketch.add_point(crate::sketch::Vec2::new(10.0, 10.0), None).expect("c");
        let d = sketch.add_point(crate::sketch::Vec2::new(-10.0, 10.0), None).expect("d");
        sketch.add_line_pts(a, b, None).expect("ab");
        sketch.add_line_pts(b, c, None).expect("bc");
        sketch.add_line_pts(c, d, None).expect("cd");
        sketch.add_line_pts(d, a, None).expect("da");
        sketch
    }

    fn sketch_extrude_request() -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["extrude"], "meshTargets": [],
            "nodes": [
                {"id": "sketch", "type": "sketch", "values": {"sketch": serde_json::to_value(square_sketch()).unwrap()}, "cache": {"key": "sketch"}},
                {"id": "extrude", "type": "extrude", "values": {"amount": 10.0, "operation": "new"}, "cache": {"key": "extrude"}}
            ],
            "connections": [{"from": "sketch", "to": "extrude", "in": "profile", "out": "sketch"}]
        }))
        .expect("sketch extrude request")
    }

    fn body_extrude_request(values: serde_json::Value) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["extrude"], "meshTargets": [],
            "nodes": [
                {"id": "box", "type": "primitive", "values": {"primitiveType": "box", "length": 10.0, "width": 10.0, "height": 10.0}, "cache": {"key": "box"}},
                {"id": "extrude", "type": "extrude", "values": values, "cache": {"key": "extrude"}}
            ],
            "connections": [{"from": "box", "to": "extrude", "in": "profile", "out": "shape"}]
        }))
        .expect("body extrude request")
    }

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("record");
        nodecraft_step::record_volume(&record).expect("volume")
    }

    /// Removing the registry entry makes this fail: the engine no longer knows
    /// the `extrude` type. The test is the entry's fail proof.
    #[test]
    fn registry_routes_extrude() {
        let builtin = crate::nodes::find("extrude").expect("extrude registered");
        assert_eq!(builtin.node_types(), &["extrude"]);
        let values = serde_json::json!({});
        let view = NodeView::new("x", "extrude", &values, false);
        assert_eq!(builtin.body_layout(view, &[]), Some(vec!["x".to_owned()]),);
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "nodes": [{"id": "x", "type": "extrude", "values": {}}],
            "connections": [
                {"from": "box", "to": "x", "in": "shape", "out": "shape"},
                {"from": "sketch", "to": "x", "in": "profile", "out": "sketch"}
            ]
        }))
        .expect("extrude registry request");
        let index = RequestIndex::new(&request);
        assert_eq!(
            builtin.suppression_source(view, &index),
            Some("box".into()),
            "suppression uses the first connected shape/profile input",
        );
    }

    /// A sketch profile extrudes every sketch through the Part path.
    #[test]
    fn extrude_from_sketch_profiles() {
        let output =
            crate::evaluate_exact(sketch_extrude_request(), crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("extrude").expect("extrude exact part");
        assert_eq!(part.bodies.len(), 1);
        assert!((volume(&part.bodies[0].brep) - 4_000.0).abs() < 1.0, "20 x 20 x 10");
        exact_bounds(part, [-10.0, -10.0, 0.0], [10.0, 10.0, 10.0]);
    }

    /// A body with a selected face extrudes along that face.
    #[test]
    fn extrude_from_a_body_face() {
        let request = body_extrude_request(serde_json::json!({
            "amount": 5.0, "operation": "new", "faces": [{"id": "face:0"}]
        }));
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("extrude").expect("extrude exact part");
        assert_eq!(part.bodies.len(), 1);
        assert!((volume(&part.bodies[0].brep) - 500.0).abs() < 1.0, "10 x 10 x 5");
    }

    /// A body without a face selection is refused with the existing hint.
    #[test]
    fn extrude_from_a_body_without_a_face_is_refused() {
        let output = crate::evaluate_exact(
            body_extrude_request(serde_json::json!({"amount": 5.0})),
            crate::EngineCache::new(),
            None,
        );
        let error = output.response.node_errors.get("extrude").expect("body face error");
        assert!(error.contains("select a face"), "{error}");
    }

    /// A profile Part carrying both a sketch and a body is the shared mixed
    /// input error, not a first-item guess.
    #[test]
    fn extrude_refuses_a_profile_with_both_inputs() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["extrude"], "meshTargets": [],
            "nodes": [
                {"id": "sketch", "type": "sketch", "values": {"sketch": serde_json::to_value(square_sketch()).unwrap()}, "cache": {"key": "sketch"}},
                {"id": "box", "type": "primitive", "values": {"primitiveType": "box", "length": 10.0, "width": 10.0, "height": 10.0}, "cache": {"key": "box"}},
                {"id": "combine", "type": "combine", "values": {}, "cache": {"key": "combine"}},
                {"id": "extrude", "type": "extrude", "values": {"amount": 10.0, "operation": "new"}, "cache": {"key": "extrude"}}
            ],
            "connections": [
                {"from": "sketch", "to": "combine", "in": "shape", "out": "sketch"},
                {"from": "box", "to": "combine", "in": "shape", "out": "shape"},
                {"from": "combine", "to": "extrude", "in": "profile", "out": "shape"}
            ]
        }))
        .expect("mixed extrude request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        let error = output.response.node_errors.get("extrude").expect("mixed input error");
        assert!(error.contains("both bodies and sketches"), "{error}");
    }

    /// Extrude shares the Shell face-reference resolver: a malformed body
    /// prefix is an error, not a downgrade to face 1 of the only body.
    #[test]
    fn malformed_face_reference_is_an_error() {
        let output = crate::evaluate_exact(
            body_extrude_request(serde_json::json!({
                "amount": 5.0,
                "operation": "new",
                "faces": [{"id": "body:x:face:1"}]
            })),
            crate::EngineCache::new(),
            None,
        );
        let error = output.response.node_errors.get("extrude").cloned().unwrap_or_default();
        assert!(!error.is_empty(), "malformed face reference was accepted");
        assert!(error.contains("body:x:face:1"), "{error}");
    }

    fn exact_bounds(
        part: &nodecraft_exact::ExactPart,
        expected_min: [f64; 3],
        expected_max: [f64; 3],
    ) {
        let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for body in &part.bodies {
            for vertex in body.brep.vertices() {
                let point = vertex.point();
                for (axis, value) in [point.x, point.y, point.z].into_iter().enumerate() {
                    min[axis] = min[axis].min(value);
                    max[axis] = max[axis].max(value);
                }
            }
        }
        for axis in 0..3 {
            assert!((min[axis] - expected_min[axis]).abs() < 1.0e-6, "min[{axis}] = {}", min[axis]);
            assert!((max[axis] - expected_max[axis]).abs() < 1.0e-6, "max[{axis}] = {}", max[axis]);
        }
    }

    /// The z range of an exact Part's vertices.
    fn z_range(part: &nodecraft_exact::ExactPart) -> (f64, f64) {
        let mut range = (f64::INFINITY, f64::NEG_INFINITY);
        for body in &part.bodies {
            for vertex in body.brep.vertices() {
                let z = vertex.point().z;
                range = (range.0.min(z), range.1.max(z));
            }
        }
        range
    }

    /// A face extrude joined onto a rounded body keeps the round exact: the feature's Boolean
    /// copies its operands with their blend definitions, so the round reaches the result as a
    /// blend, not a NURBS fit. A cylinder r 20, z -20..20, its bottom rim rounded r 10.3, gets a
    /// boss extruded 5 up from its top face.
    #[test]
    fn a_face_extrude_keeps_the_body_s_round_exact() {
        let request = |values: serde_json::Value| -> Request {
            serde_json::from_value(serde_json::json!({
                "requestId": 1, "targets": ["extrude"], "meshTargets": [],
                "nodes": [
                    {"id": "cyl", "type": "solid", "cache": {"key": "cyl"},
                     "values": {"primitiveType": "cylinder"}},
                    {"id": "round", "type": "fillet", "cache": {"key": "round"},
                     "values": {"length": 10.3, "edges": [{"center": [-20.0, 0.0, -20.0]}]}},
                    {"id": "extrude", "type": "extrude", "values": values, "cache": {"key": "extrude"}}
                ],
                "connections": [
                    {"from": "cyl", "to": "round", "in": "shape", "out": "shape"},
                    {"from": "round", "to": "extrude", "in": "profile", "out": "shape"}
                ]
            }))
            .expect("rounded body extrude request")
        };
        // The top face: the one whose own extrusion spans z 20..25.
        let top = (0..8)
            .find(|face| {
                let output = crate::evaluate_exact(
                    request(serde_json::json!({
                        "amount": 5.0, "operation": "new", "faces": [{"id": format!("face:{face}")}]
                    })),
                    crate::EngineCache::new(),
                    None,
                );
                output.exact_parts.get("extrude").is_some_and(|part| {
                    let (low, high) = z_range(part);
                    (low - 20.0).abs() < 1.0e-6 && (high - 25.0).abs() < 1.0e-6
                })
            })
            .expect("the cylinder's top face");
        let output = crate::evaluate_exact(
            request(serde_json::json!({
                "amount": 5.0, "operation": "add", "faces": [{"id": format!("face:{top}")}]
            })),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("extrude").expect("extrude exact part");
        assert_eq!(part.bodies.len(), 1);
        let (low, high) = z_range(part);
        assert!((low + 20.0).abs() < 1.0e-6 && (high - 25.0).abs() < 1.0e-6, "z {low}..{high}");
        // The copy keeps the exact blend marks; the round must stay one exact blend.
        let copy = part.bodies[0].brep.clone();
        let kinds: Vec<String> =
            copy.blend_marks().values().map(|kind| format!("{kind:?}")).collect();
        let blends = copy.blend_marks().len();
        assert_eq!(blends, 1, "the round stays an exact blend: {kinds:?}");
    }

    /// Multiple disjoint closed loops in a single `SketchOutput` each extrude
    /// into their own solid body in the returned `Part`.
    #[test]
    fn extrude_disjoint_loops_produces_multiple_bodies() {
        let mut sketch = crate::sketch::Sketch::new();
        for offset_x in [-30.0, 0.0, 30.0] {
            let a = sketch.add_point(crate::sketch::Vec2::new(offset_x - 5.0, -5.0), None).unwrap();
            let b = sketch.add_point(crate::sketch::Vec2::new(offset_x + 5.0, -5.0), None).unwrap();
            let c = sketch.add_point(crate::sketch::Vec2::new(offset_x + 5.0, 5.0), None).unwrap();
            let d = sketch.add_point(crate::sketch::Vec2::new(offset_x - 5.0, 5.0), None).unwrap();
            sketch.add_line_pts(a, b, None).unwrap();
            sketch.add_line_pts(b, c, None).unwrap();
            sketch.add_line_pts(c, d, None).unwrap();
            sketch.add_line_pts(d, a, None).unwrap();
        }
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["extrude"], "meshTargets": [],
            "nodes": [
                {"id": "sketch", "type": "sketch", "values": {"sketch": serde_json::to_value(&sketch).unwrap()}, "cache": {"key": "sketch"}},
                {"id": "extrude", "type": "extrude", "values": {"amount": 8.0, "operation": "new"}, "cache": {"key": "extrude"}}
            ],
            "connections": [{"from": "sketch", "to": "extrude", "in": "profile", "out": "sketch"}]
        }))
        .expect("multi-loop extrude request");

        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("extrude").expect("extrude exact part");
        assert_eq!(part.bodies.len(), 3, "three disjoint squares must produce three solid bodies");
        for (idx, body) in part.bodies.iter().enumerate() {
            let vol = volume(&body.brep);
            assert!((vol - 800.0).abs() < 1.0, "body {idx}: 10 x 10 x 8 = 800, got {vol}");
        }
    }

    /// An outer loop with a nested inner hole loop still produces a single
    /// hollow solid body (preserving flange / bolt-hole behavior).
    #[test]
    fn extrude_outer_loop_with_inner_hole_produces_one_hollow_body() {
        let mut sketch = square_sketch();
        // Inner circular hole of radius 4 inside the 20 x 20 square.
        sketch.add_circle(crate::sketch::Vec2::ZERO, 4.0, None, None).unwrap();
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["extrude"], "meshTargets": [],
            "nodes": [
                {"id": "sketch", "type": "sketch", "values": {"sketch": serde_json::to_value(&sketch).unwrap()}, "cache": {"key": "sketch"}},
                {"id": "extrude", "type": "extrude", "values": {"amount": 10.0, "operation": "new"}, "cache": {"key": "extrude"}}
            ],
            "connections": [{"from": "sketch", "to": "extrude", "in": "profile", "out": "sketch"}]
        }))
        .expect("hollow extrude request");

        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("extrude").expect("extrude exact part");
        assert_eq!(part.bodies.len(), 1, "outer + nested hole must produce one hollow body");
        let expected_volume = (400.0 - std::f64::consts::PI * 16.0) * 10.0;
        let actual_volume = volume(&part.bodies[0].brep);
        assert!(
            (actual_volume - expected_volume).abs() < 2.0,
            "expected hollow volume {expected_volume}, got {actual_volume}"
        );
    }

    /// Both `distance` (data-wire port) and `amount` (contract field) drive the
    /// extrusion depth cleanly.
    #[test]
    fn extrude_accepts_distance_parameter_fallback() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["extrude"], "meshTargets": [],
            "nodes": [
                {"id": "sketch", "type": "sketch", "values": {"sketch": serde_json::to_value(square_sketch()).unwrap()}, "cache": {"key": "sketch"}},
                {"id": "extrude", "type": "extrude", "values": {"amount": 10.0, "distance": 15.0, "operation": "new"}, "cache": {"key": "extrude"}}
            ],
            "connections": [{"from": "sketch", "to": "extrude", "in": "profile", "out": "sketch"}]
        }))
        .expect("distance extrude request");

        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("extrude").expect("extrude exact part");
        assert_eq!(part.bodies.len(), 1);
        assert!((volume(&part.bodies[0].brep) - 6_000.0).abs() < 1.0, "20 x 20 x 15");
        exact_bounds(part, [-10.0, -10.0, 0.0], [10.0, 10.0, 15.0]);
    }
}
