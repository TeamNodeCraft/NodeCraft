//! Extrude: a sketch profile (one or more) or one selected body face.
//!
//! The profile Part is the source of truth. A Part carrying sketches extrudes
//! every sketch with its placement chain baked in; the body/face path runs only
//! for a Part that has a body and a selected face. Mixed and empty inputs are
//! errors from the shared section validation, never a silent pass-through.

use std::sync::Arc;

use crate::extrude_run::{Run, Side};
use crate::face_ref::{parse_face_references, resolve_face_references};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex, SketchOutput, contract_bool, contract_number, contract_text};
use nodecraft_exact::Placement;
use nodecraft_solidcore::SolidBody;
use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use scx_boolean::BooleanOp;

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

/// How the extrusion joins the part it is on, or `None` to make a new part of it. The one
/// reading of `operation`, for a sketch profile and for a picked face.
fn extrude_operation(values: &serde_json::Value) -> Result<Option<BooleanOp>, String> {
    match contract_text("extrude", values, "operation").as_ref() {
        "new" => Ok(None),
        // Older documents say "add" and "remove".
        "join" | "add" => Ok(Some(BooleanOp::Union)),
        "cut" | "remove" => Ok(Some(BooleanOp::Subtract)),
        "intersect" => Ok(Some(BooleanOp::Intersect)),
        other => Err(format!("Extrude: unsupported operation {other:?}")),
    }
}

const MISSED_CUT: &str = "The cut removes nothing: it doesn't reach the part";

/// How the extrusion runs. Only one that works on a part can take its ends from that part.
fn extrude_run(
    values: &serde_json::Value,
    amount: f64,
    operation: Option<BooleanOp>,
) -> Result<Run, String> {
    let side = match contract_text("extrude", values, "side").as_ref() {
        "forward" => Side::Forward,
        "reverse" => Side::Reverse,
        "both" => Side::Both,
        other => return Err(format!("Extrude: unsupported direction {other:?}")),
    };
    let on_part = |key| operation.is_some() && contract_bool("extrude", values, key);
    let from_surface =
        on_part("fromSurface").then(|| contract_number("extrude", values, "startOffset"));
    Ok(Run { side, amount, through_all: on_part("throughAll"), from_surface })
}

/// Where the solids made on the sketch's own plane go: up by the start offset, then onto the
/// `frame` input's plane if there is one.
fn tool_placement(start_offset: f64, frame: Option<nodecraft_exact::DatumPlane>) -> Placement {
    let mut placement = Placement::identity();
    if start_offset.is_finite() && start_offset.abs() > 1.0e-12 {
        placement = placement.then(crate::BodyTransform::Place {
            offset: [0.0, 0.0, start_offset],
            rotation: [0.0; 3],
        });
    }
    if let Some(plane) = frame {
        let onto = super::frame::align_frames_affine(
            super::frame::world_xy_plane(),
            plane,
            [0.0; 3],
            false,
        );
        placement = Placement::from_matrix(onto.compose(*placement.matrix()));
    }
    placement
}

/// `frame` moved by `placement`, a rigid motion.
fn placed_frame(frame: &Frame, placement: &Placement) -> Result<Frame, String> {
    let matrix = placement.matrix();
    let point = |p: Point3| {
        let [x, y, z] = matrix.apply_point([p.x, p.y, p.z]);
        Point3::new(x, y, z)
    };
    let origin = point(frame.origin());
    let direction = |v: Vec3| point(frame.origin() + v) - origin;
    Frame::new(origin, direction(frame.z().as_vec()), direction(frame.x().as_vec()))
        .ok_or_else(|| "Extrude: the sketch plane is degenerate".to_owned())
}

/// One sketch per profile, since each profile makes a solid of its own. `find_profiles` attaches
/// nested inner loops as holes on their enclosing profile, while disjoint closed loops become
/// separate profiles.
fn single_profiles(sketch: Arc<SketchOutput>) -> Vec<Arc<SketchOutput>> {
    if sketch.profiles.len() <= 1 {
        return vec![sketch];
    }
    let single = |profile: &crate::sketch::Profile| {
        let mut single = (*sketch).clone();
        single.profiles = vec![profile.clone()];
        Arc::new(single)
    };
    sketch.profiles.iter().map(single).collect()
}

/// The part an extrusion works on, and how it joins it.
#[derive(Clone)]
struct Target {
    op: BooleanOp,
    bodies: Vec<SolidBody>,
}

/// The solid that the one profile of `sketch` sweeps, on the sketch's own plane. `None` when the
/// target has nothing there for it, as [`Run::span_on`] says.
fn sweep_profile(
    ctx: &mut dyn PartEval,
    sketch: Arc<SketchOutput>,
    run: Run,
    placement: &Placement,
    target: Option<&Target>,
) -> Result<Option<SolidBody>, String> {
    let task = match target.filter(|_| run.needs_part()) {
        None => ExactNodeTask::ExtrudeSketch { output: sketch, span: run.span(1.0) },
        Some(target) => {
            let (target, placement) = (target.clone(), placement.clone());
            ExactNodeTask::custom(move |kernel| {
                let geometry = sketch.record_geometry()?;
                let frame = crate::record_plane_to_frame(&geometry.plane)?;
                let region = crate::record_region_to_scx(&geometry.region)?;
                let run = Run { amount: run.amount * geometry.scale, ..run };
                let there = placed_frame(&frame, &placement)?;
                let span =
                    run.span_on(kernel, (&there, &region), 1.0, &target.bodies, target.op)?;
                let made = span
                    .map(|span| crate::extrude_region(kernel, &frame, &region, span))
                    .transpose()?;
                Ok(TaskResult::from(made.map_or(NodeOutput::Empty, NodeOutput::Shape)))
            })
        }
    };
    match ctx.execute_warned(task)?.output {
        NodeOutput::Shape(solid) => Ok(Some(solid)),
        NodeOutput::Empty => Ok(None),
        _ => Err("sketch extrude task returned no shape".to_owned()),
    }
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
        let operation = extrude_operation(node.values)?;
        let run = extrude_run(node.values, amount, operation)?;
        let target_frame = ctx.input_part(&["frame"])?.as_deref().and_then(Part::datum_plane);
        match profile {
            ProfileInput::Sketches(sketches) => {
                // A sketch says which way it faces, so its amount has no sign.
                let run = Run { amount: run.amount.abs(), ..run };
                // From the part's surface, the offset is part of the run.
                let start_offset = match run.surface() {
                    Some(_) => 0.0,
                    None => contract_number("extrude", node.values, "startOffset"),
                };
                let placement = tool_placement(start_offset, target_frame);
                let part = match operation {
                    Some(_) => {
                        ctx.input_part(&["shape"])?.filter(|target| !target.bodies.is_empty())
                    }
                    None => None,
                };
                let target = match (operation, &part) {
                    (Some(op), Some(part)) => Some(Target { op, bodies: part.realized_bodies()? }),
                    _ => None,
                };
                if run.needs_part() && target.is_none() {
                    return Err(
                        "Extrude: connect a part to Shape to go through all of it or to start at its surface."
                            .to_owned(),
                    );
                }
                let bodies = sketches
                    .into_iter()
                    .flat_map(single_profiles)
                    .map(|single| sweep_profile(ctx, single, run, &placement, target.as_ref()))
                    .collect::<Result<Vec<_>, _>>()?;
                let cuts = operation == Some(BooleanOp::Subtract);
                if !cuts && bodies.iter().any(Option::is_none) {
                    return Err(
                        "Extrude: the part has no surface inside the sketch's outline to start at."
                            .to_owned(),
                    );
                }
                let mut tool_part = Part::from_bodies(bodies.into_iter().flatten());
                if !placement.is_identity() {
                    for body in &mut tool_part.bodies {
                        body.placement = placement.clone();
                    }
                }
                let (Some(Target { op, bodies: part }), Some(source)) = (target, part) else {
                    return Ok(tool_part);
                };
                let merged_provenance = crate::merge_provenances(
                    source
                        .bodies
                        .iter()
                        .chain(tool_part.bodies.iter())
                        .map(|body| body.provenance.as_slice()),
                );
                let result = ctx.execute_warned(ExactNodeTask::BooleanLists {
                    op,
                    a: part.clone(),
                    b: tool_part.realized_bodies()?,
                })?;
                ctx.warn(result.warnings);
                let shapes = result
                    .output
                    .into_shapes()
                    .ok_or_else(|| "Extrude boolean task returned no shapes".to_owned())?;
                if cuts && super::feature::untouched(&shapes, &part) {
                    ctx.warn(vec![MISSED_CUT.to_owned()]);
                }
                let shapes = shapes
                    .iter()
                    .map(|shape| super::feature::in_part_colour(shape, &part))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Part::from_bodies(shapes).with_provenance(merged_provenance))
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
                // A picked face is the part's surface already. A cut goes into the part from it
                // whichever sign the amount has.
                let cuts = operation == Some(BooleanOp::Subtract);
                let signed = matches!(operation, None | Some(BooleanOp::Union));
                let amount = if signed { run.amount } else { run.amount.abs() };
                let run = Run { amount, from_surface: None, ..run };
                let body = profile.clone();
                let task = match operation {
                    None => ExactNodeTask::Extrude { body, face_index: index, run },
                    Some(op) => ExactNodeTask::ExtrudeFeature { body, face_index: index, run, op },
                };
                let result = ctx
                    .execute_warned(task)?
                    .output
                    .into_shape()
                    .ok_or_else(|| "Extrude task returned no shape".to_owned())?;
                if cuts && result.is_same(&profile) {
                    ctx.warn(vec![MISSED_CUT.to_owned()]);
                }
                Ok(Part::from_bodies([result]))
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
        // Suppressed, Extrude passes on the part it changes, or without one its profile.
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

    /// The Extrude `values` of `part`, a node, with `sketch` as its profile if there is one,
    /// wired in the order `ports` gives.
    fn extruded(
        part: serde_json::Value,
        sketch: Option<&crate::sketch::Sketch>,
        ports: &[&str],
        values: serde_json::Value,
        suppressed: bool,
    ) -> crate::EngineOutput {
        let mut nodes = vec![part];
        nodes.extend(sketch.map(|sketch| {
            serde_json::json!({"id": "sketch", "type": "sketch",
                "values": {"sketch": serde_json::to_value(sketch).expect("sketch")}})
        }));
        nodes.push(serde_json::json!({
            "id": "extrude", "type": "extrude", "values": values, "suppressed": suppressed}));
        let links: Vec<_> = ports
            .iter()
            .map(|port| {
                let from = if sketch.is_some() && *port == "profile" { "sketch" } else { "part" };
                serde_json::json!({"from": from, "to": "extrude", "in": port, "out": "shape"})
            })
            .collect();
        let request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["extrude"], "meshTargets": [],
            "nodes": nodes, "connections": links
        }))
        .expect("request");
        crate::evaluate_exact(request, crate::EngineCache::new(), None)
    }

    /// The volume and the least and greatest z of the one body Extrude made.
    fn volume_and_span(output: &crate::EngineOutput) -> (f64, [f64; 2]) {
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("extrude").expect("extrude exact part");
        assert_eq!(part.bodies.len(), 1);
        let brep = &part.realized_breps().expect("placed")[0];
        let (low, high) = brep.bounds().expect("bounds");
        (nodecraft_layers::kernel_volume(brep).expect("volume"), [low[2], high[2]])
    }

    /// On a picked face, Join adds the material outside it; Cut and Intersect work on the
    /// material behind it, whatever the shape of the face.
    #[test]
    fn a_cut_from_a_picked_face_goes_into_the_part() {
        let pi = std::f64::consts::PI;
        let solid =
            |values| serde_json::json!({"id": "part", "type": "primitive", "values": values});
        let parts = [
            (
                solid(serde_json::json!({
                "primitiveType": "box", "length": 20, "width": 20, "height": 10})),
                400.0,
            ),
            (
                solid(serde_json::json!({
                "primitiveType": "cylinder", "radius": 10, "height": 10})),
                100.0 * pi,
            ),
        ];
        for (part, area) in parts {
            let run = |face: usize, operation: &str| {
                let values = serde_json::json!({
                    "amount": 4.0, "operation": operation, "faces": [{"id": format!("face:{face}")}]});
                extruded(part.clone(), None, &["profile"], values, false)
            };
            let top = (0..6)
                .find(|&face| {
                    let output = run(face, "new");
                    output.response.node_errors.is_empty()
                        && (volume_and_span(&output).1[1] - 9.0).abs() < 1.0e-3
                })
                .expect("the top face");
            for (operation, height, span) in [
                ("join", 14.0, [-5.0, 9.0]),
                ("cut", 6.0, [-5.0, 1.0]),
                ("intersect", 4.0, [1.0, 5.0]),
                // What older documents call Cut.
                ("remove", 6.0, [-5.0, 1.0]),
            ] {
                let (volume, found) = volume_and_span(&run(top, operation));
                assert!((volume - area * height).abs() < 0.1, "{operation}: volume {volume}");
                let off = (found[0] - span[0]).abs().max((found[1] - span[1]).abs());
                assert!(off < 1.0e-3, "{operation}: z {found:?}, expected {span:?}");
            }
        }
    }

    /// The sketch on `profile` is the profile and the body on `shape` is the part, whichever was
    /// wired first.
    #[test]
    fn the_order_of_the_wires_does_not_matter() {
        let mut sketch = crate::sketch::Sketch::new();
        let corners = [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)]
            .map(|(x, y)| sketch.add_point(crate::sketch::Vec2::new(x, y), None).expect("point"));
        for k in 0..4 {
            sketch.add_line_pts(corners[k], corners[(k + 1) % 4], None).expect("line");
        }
        let part = serde_json::json!({"id": "part", "type": "primitive", "values": {
            "primitiveType": "box", "length": 20, "width": 20, "height": 10}});
        for ports in [["profile", "shape"], ["shape", "profile"]] {
            for (operation, suppressed, expected) in [
                ("join", false, 4000.0 + 100.0 * 15.0),
                ("cut", false, 4000.0 - 100.0 * 5.0),
                ("cut", true, 4000.0),
            ] {
                let values = serde_json::json!({"amount": 20.0, "operation": operation});
                let output = extruded(part.clone(), Some(&sketch), &ports, values, suppressed);
                let (volume, _) = volume_and_span(&output);
                assert!(
                    (volume - expected).abs() < 0.1,
                    "{ports:?} {operation}, suppressed {suppressed}: volume {volume}"
                );
            }
        }
    }

    fn square(x: f64, y: f64, half: f64) -> crate::sketch::Sketch {
        let mut sketch = crate::sketch::Sketch::new();
        let corners = [(-half, -half), (half, -half), (half, half), (-half, half)]
            .map(|(dx, dy)| crate::sketch::Vec2::new(x + dx, y + dy))
            .map(|at| sketch.add_point(at, None).expect("point"));
        for k in 0..4 {
            sketch.add_line_pts(corners[k], corners[(k + 1) % 4], None).expect("line");
        }
        sketch
    }

    fn sketch_node(id: &str, sketch: &crate::sketch::Sketch) -> serde_json::Value {
        serde_json::json!({"id": id, "type": "sketch",
            "values": {"sketch": serde_json::to_value(sketch).expect("sketch")}})
    }

    fn link(from: &str, to: &str, port: &str) -> serde_json::Value {
        serde_json::json!({"from": from, "to": to, "in": port, "out": "shape"})
    }

    /// Extrude with `values`, the sketch node `profile` and the last of the `part` nodes.
    fn on_part(
        part: &(Vec<serde_json::Value>, Vec<serde_json::Value>),
        profile: serde_json::Value,
        values: serde_json::Value,
    ) -> crate::EngineOutput {
        let (mut nodes, mut links) = part.clone();
        links.push(link(
            nodes.last().expect("a part")["id"].as_str().expect("id"),
            "extrude",
            "shape",
        ));
        links.push(link(profile["id"].as_str().expect("id"), "extrude", "profile"));
        nodes.push(profile);
        nodes.push(serde_json::json!({"id": "extrude", "type": "extrude", "values": values}));
        let request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["extrude"], "meshTargets": [],
            "nodes": nodes, "connections": links
        }))
        .expect("request");
        crate::evaluate_exact(request, crate::EngineCache::new(), None)
    }

    /// A 60 by 60 by 10 plate about the origin.
    fn plate() -> (Vec<serde_json::Value>, Vec<serde_json::Value>) {
        let values = serde_json::json!({
            "primitiveType": "box", "length": 60, "width": 60, "height": 10});
        (vec![serde_json::json!({"id": "plate", "type": "primitive", "values": values})], vec![])
    }

    /// The plate with a 10 by 10 tower on it at (-20, -20), up to z = 16.
    fn plate_with_a_tower() -> (Vec<serde_json::Value>, Vec<serde_json::Value>) {
        let (mut nodes, mut links) = plate();
        nodes.push(sketch_node("base", &square(-20.0, -20.0, 5.0)));
        nodes.push(serde_json::json!({"id": "tower", "type": "extrude",
            "values": {"operation": "join", "amount": 16.0}}));
        links.extend([link("base", "tower", "profile"), link("plate", "tower", "shape")]);
        (nodes, links)
    }

    fn warnings(output: &crate::EngineOutput) -> Vec<String> {
        output.response.node_warnings.get("extrude").cloned().unwrap_or_default()
    }

    const PLATE: f64 = 36_000.0;
    const TOWER: f64 = 1_100.0;

    /// Forward is the way the sketch faces, and both sides share the amount. A `direction` that
    /// an older document holds is not this field: Extrude never read it.
    #[test]
    fn direction_is_the_side_of_the_sketch() {
        for (values, expected) in [
            (serde_json::json!({}), [0.0, 4.0]),
            (serde_json::json!({"side": "forward"}), [0.0, 4.0]),
            (serde_json::json!({"side": "reverse"}), [-4.0, 0.0]),
            (serde_json::json!({"side": "both"}), [-2.0, 2.0]),
            (serde_json::json!({"side": "reverse", "startOffset": 3.0}), [-1.0, 3.0]),
            (serde_json::json!({"direction": "symmetric"}), [0.0, 4.0]),
            // Without a part to work on, neither of these means anything.
            (serde_json::json!({"throughAll": true, "fromSurface": true}), [0.0, 4.0]),
        ] {
            let mut all = values.clone();
            all["amount"] = 4.0.into();
            let (volume, span) =
                volume_and_span(&on_part(&plate(), sketch_node("s", &square(0.0, 0.0, 5.0)), all));
            let off = (span[0] - expected[0]).abs().max((span[1] - expected[1]).abs());
            assert!(off < 1.0e-3, "{values}: z {span:?}, expected {expected:?}");
            assert!((volume - 400.0).abs() < 1.0e-6, "{values}: volume {volume}");
        }
    }

    /// Through all goes to the end of the part: past it to cut, and no further to join.
    #[test]
    fn through_all_reaches_the_end_of_the_part() {
        for (operation, side, expected) in [
            // The sketch is at the plate's middle, z = 0.
            ("cut", "forward", PLATE + TOWER - 100.0 * 5.0),
            ("cut", "reverse", PLATE + TOWER - 100.0 * 5.0),
            ("cut", "both", PLATE + TOWER - 100.0 * 10.0),
            ("join", "forward", PLATE + TOWER + 100.0 * 11.0),
            ("join", "reverse", PLATE + TOWER),
            ("intersect", "both", 100.0 * 10.0),
        ] {
            let values = serde_json::json!({
                "amount": 0.5, "operation": operation, "side": side, "throughAll": true});
            let output =
                on_part(&plate_with_a_tower(), sketch_node("s", &square(10.0, 10.0, 5.0)), values);
            let (volume, _) = volume_and_span(&output);
            assert!((volume - expected).abs() < 1.0e-6, "{operation} {side}: volume {volume}");
            assert!(warnings(&output).is_empty(), "{operation} {side}: {:?}", warnings(&output));
        }
    }

    /// Start at surface measures from the part inside the outline. The tower beside it, and how
    /// high the sketch is, make no difference.
    #[test]
    fn start_at_surface_measures_from_the_part_under_the_sketch() {
        for (values, change, removed) in [
            // 4 deep from the top of the plate, and from its underside.
            (serde_json::json!({"operation": "cut", "side": "reverse"}), -400.0, [1.0, 5.0]),
            (serde_json::json!({"operation": "cut", "side": "forward"}), -400.0, [-5.0, -1.0]),
            // 4 out from the same two faces.
            (serde_json::json!({"operation": "join", "side": "forward"}), 400.0, [5.0, 9.0]),
            (serde_json::json!({"operation": "join", "side": "reverse"}), 400.0, [-9.0, -5.0]),
            // The start offset is from the surface.
            (
                serde_json::json!({"operation": "cut", "side": "reverse", "startOffset": 1.0}),
                -300.0,
                [2.0, 5.0],
            ),
            (
                serde_json::json!({"operation": "cut", "side": "reverse", "throughAll": true}),
                -1000.0,
                [-5.0, 5.0],
            ),
        ] {
            for height in [0.0, 100.0, -100.0] {
                let mut all = values.clone();
                all["amount"] = 4.0.into();
                all["fromSurface"] = true.into();
                let mut part = plate_with_a_tower();
                part.0.insert(0, sketch_node("drawn", &square(10.0, 10.0, 5.0)));
                part.1.push(link("drawn", "moved", "shape"));
                let moved = serde_json::json!({"id": "moved", "type": "translate", "values": {"z": height}});
                let output = on_part(&part, moved, all);
                let (volume, _) = volume_and_span(&output);
                let found = volume - PLATE - TOWER;
                assert!(
                    (found - change).abs() < 1.0e-6,
                    "{values} from {height}: changed by {found}"
                );
                let brep = &output.exact_parts["extrude"].bodies[0].brep;
                let inside = |p: nodecraft_solidcore::scx_num::vector3d::Point3| {
                    (p.x - 10.0).abs() < 5.0 && (p.y - 10.0).abs() < 5.0
                };
                let points = brep.faces().filter_map(|face| face.inner_point());
                let heights: Vec<f64> = points.filter(|&p| inside(p)).map(|p| p.z).collect();
                for z in removed {
                    let flat = heights.iter().any(|height| (height - z).abs() < 1.0e-9);
                    // An open end has no face of its own inside the outline.
                    let open = z.abs() == 5.0;
                    assert!(flat || open, "{values} from {height}: no face at z = {z}");
                }
            }
        }
    }

    /// The start is the highest the part comes inside the outline, wherever that is on it.
    #[test]
    fn start_at_surface_finds_the_top_of_a_round_part() {
        let ball = serde_json::json!({"id": "ball", "type": "primitive",
            "values": {"primitiveType": "sphere", "radius": 10}});
        // Inside |x - 5| < 2, |y| < 2 the ball is highest at (3, 0).
        let values = serde_json::json!({
            "operation": "cut", "side": "reverse", "fromSurface": true, "amount": 2.0});
        let output =
            on_part(&(vec![ball], vec![]), sketch_node("s", &square(5.0, 0.0, 2.0)), values);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let floor = output.exact_parts["extrude"].bodies[0]
            .brep
            .faces()
            .filter_map(|face| face.inner_point())
            .find(|p| (p.x - 5.0).abs() < 1.9 && p.y.abs() < 1.9 && p.z > 0.0)
            .expect("the floor of the cut");
        assert!((floor.z - (91.0_f64.sqrt() - 2.0)).abs() < 1.0e-6, "floor at {}", floor.z);
    }

    /// The same on a sketch that faces another way: here +x.
    #[test]
    fn the_ends_follow_the_way_the_sketch_faces() {
        for (side, through, expected) in
            [("reverse", false, 400.0), ("forward", true, 6000.0), ("both", true, 6000.0)]
        {
            let mut part = plate();
            part.0.insert(0, sketch_node("drawn", &square(0.0, 0.0, 5.0)));
            part.1.push(link("drawn", "turned", "shape"));
            let turned =
                serde_json::json!({"id": "turned", "type": "translate", "values": {"ry": 90.0}});
            let values = serde_json::json!({"operation": "cut", "side": side, "amount": 4.0,
                "throughAll": through, "fromSurface": true});
            let (volume, _) = volume_and_span(&on_part(&part, turned, values));
            let removed = PLATE - volume;
            assert!((removed - expected).abs() < 1.0e-6, "{side}, through {through}: {removed}");
        }
    }

    /// On a sketch facing +x, a start offset from the surface is along x and moves nothing
    /// sideways.
    #[test]
    fn an_offset_from_the_surface_is_along_the_way_the_sketch_faces() {
        let mut part = plate();
        part.0.insert(0, sketch_node("drawn", &square(0.0, 0.0, 2.0)));
        part.1.push(link("drawn", "turned", "shape"));
        let turned =
            serde_json::json!({"id": "turned", "type": "translate", "values": {"ry": 90.0}});
        // The hole runs from the +x side, x = 30, towards -x, starting 6 out from it.
        let values = serde_json::json!({"operation": "cut", "side": "reverse", "amount": 10.0,
            "fromSurface": true, "startOffset": 6.0});
        let output = on_part(&part, turned, values);
        let (volume, _) = volume_and_span(&output);
        assert!((PLATE - volume - 64.0).abs() < 1.0e-6, "removed {}", PLATE - volume);
        let floor = output.exact_parts["extrude"].bodies[0]
            .brep
            .faces()
            .filter_map(|face| face.inner_point())
            .find(|p| p.x > -29.0 && p.x < 29.0 && p.y.abs() < 1.9 && p.z.abs() < 1.9)
            .expect("the floor of the cut");
        assert!((floor.x - 26.0).abs() < 1.0e-9, "floor at {floor:?}");
    }

    /// A picked face runs out of the part to join and into it to cut, and Reverse turns that
    /// over. It is the part's surface already.
    #[test]
    fn a_picked_face_takes_the_same_options() {
        let (nodes, links) = plate_with_a_tower();
        let run = |face: usize, mut values: serde_json::Value| {
            values["faces"] = serde_json::json!([{"id": format!("face:{face}")}]);
            values["fromSurface"] = true.into();
            let mut nodes = nodes.clone();
            nodes.push(serde_json::json!({"id": "extrude", "type": "extrude", "values": values}));
            let mut links = links.clone();
            links.push(link("tower", "extrude", "profile"));
            let request = serde_json::from_value(serde_json::json!({
                "requestId": 1, "targets": ["extrude"], "meshTargets": [],
                "nodes": nodes, "connections": links
            }))
            .expect("request");
            crate::evaluate_exact(request, crate::EngineCache::new(), None)
        };
        let new = serde_json::json!({"operation": "new", "amount": 4.0});
        let top = (0..12)
            .find(|&face| {
                let output = run(face, new.clone());
                output.response.node_errors.is_empty()
                    && (volume_and_span(&output).1[1] - 20.0).abs() < 1.0e-3
            })
            .expect("the top of the tower");
        for (operation, side, through, expected, missed) in [
            ("join", "forward", false, PLATE + TOWER + 400.0, false),
            ("join", "both", false, PLATE + TOWER + 200.0, false),
            ("cut", "forward", false, PLATE + TOWER - 400.0, false),
            ("cut", "both", false, PLATE + TOWER - 200.0, false),
            ("cut", "forward", true, PLATE - 1000.0, false),
            ("cut", "reverse", false, PLATE + TOWER, true),
        ] {
            let values = serde_json::json!({
                "amount": 4.0, "operation": operation, "side": side, "throughAll": through});
            let output = run(top, values);
            let (volume, _) = volume_and_span(&output);
            let case = format!("{operation} {side}, through {through}");
            assert!((volume - expected).abs() < 1.0e-6, "{case}: volume {volume}");
            assert_eq!(!warnings(&output).is_empty(), missed, "{case}: {:?}", warnings(&output));
        }
        let up = serde_json::json!({"operation": "join", "amount": 4.0, "throughAll": true});
        let error = run(top, up).response.node_errors.remove("extrude").expect("an error");
        assert!(error.contains("doesn't go on past"), "{error}");
    }

    /// A cut that takes nothing off the part leaves it as it was, and says so.
    #[test]
    fn a_cut_that_misses_warns() {
        let plate = plate_with_a_tower();
        for (x, values, missed) in [
            (10.0, serde_json::json!({}), false),
            // Off the side of the plate.
            (50.0, serde_json::json!({}), true),
            // Over the plate, beside the tower.
            (10.0, serde_json::json!({"startOffset": 10.0}), true),
            // On the plate's top, going up.
            (10.0, serde_json::json!({"startOffset": 5.0}), true),
            // No surface to start at.
            (50.0, serde_json::json!({"fromSurface": true}), true),
            (50.0, serde_json::json!({"throughAll": true}), true),
            // Up from above the part, near it and far off.
            (10.0, serde_json::json!({"throughAll": true, "startOffset": 20.0}), true),
            (10.0, serde_json::json!({"throughAll": true, "startOffset": 200.0}), true),
        ] {
            let mut all = values.clone();
            all["operation"] = "cut".into();
            all["amount"] = 4.0.into();
            let output = on_part(&plate, sketch_node("s", &square(x, 0.0, 5.0)), all);
            let (volume, _) = volume_and_span(&output);
            let expected = if missed { vec![super::MISSED_CUT.to_owned()] } else { vec![] };
            assert_eq!(warnings(&output), expected, "{values} at x = {x}");
            assert_eq!(volume > PLATE + TOWER - 1.0e-6, missed, "{values} at x = {x}: {volume}");
        }
    }

    #[test]
    fn options_that_need_a_part_say_so() {
        let sketch = sketch_node("sketch", &square(0.0, 0.0, 5.0));
        for option in ["throughAll", "fromSurface"] {
            let request = serde_json::from_value(serde_json::json!({
                "requestId": 1, "targets": ["extrude"], "meshTargets": [],
                "nodes": [sketch, {"id": "extrude", "type": "extrude",
                    "values": {"operation": "cut", "amount": 4.0, option: true}}],
                "connections": [link("sketch", "extrude", "profile")]
            }))
            .expect("request");
            let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
            let error = output.response.node_errors.get("extrude").expect("an error");
            assert!(error.contains("connect a part to Shape"), "{option}: {error}");
        }
        let values = serde_json::json!({"operation": "join", "amount": 4.0, "fromSurface": true});
        let output = on_part(&plate(), sketch_node("s", &square(50.0, 0.0, 5.0)), values);
        let error = output.response.node_errors.get("extrude").expect("an error");
        assert!(error.contains("no surface inside the sketch's outline"), "{error}");
        let values = serde_json::json!({"amount": 4.0, "side": "sideways"});
        let output = on_part(&plate(), sketch_node("s", &square(0.0, 0.0, 5.0)), values);
        let error = output.response.node_errors.get("extrude").expect("an error");
        assert!(error.contains("sideways"), "{error}");
    }

    #[test]
    fn an_unknown_operation_is_an_error() {
        let part = serde_json::json!({"id": "part", "type": "primitive", "values": {
            "primitiveType": "box", "length": 20, "width": 20, "height": 10}});
        let values = serde_json::json!({
            "amount": 4.0, "operation": "carve", "faces": [{"id": "face:0"}]});
        let output = extruded(part, None, &["profile"], values, false);
        let error = output.response.node_errors.get("extrude").expect("an error");
        assert!(error.contains("carve"), "{error}");
    }
}
