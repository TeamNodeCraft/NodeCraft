//! Draft: apply a taper draft angle to selected faces along a pull axis.

use nodecraft_solidcore::SolidBody;
use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::vector3d::{Point3, UnitVec3, Vec3};
use nodecraft_solidcore::scx_surface::Plane;

use super::{BuiltinNode, NodeView, PartEval};
use crate::face_ref::{parse_face_references, resolve_face_references};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex};

/// Registered for the `draft` contract id.
pub(crate) struct Draft;

fn pull_and_neutral_plane(
    pull_axis: &str,
    neutral_offset: f64,
) -> Result<(UnitVec3, Plane), String> {
    let (origin, normal, ref_x) = match pull_axis {
        "x" => (Point3::new(neutral_offset, 0.0, 0.0), Vec3::X, Vec3::Y),
        "y" => (Point3::new(0.0, neutral_offset, 0.0), Vec3::Y, Vec3::Z),
        "z" => (Point3::new(0.0, 0.0, neutral_offset), Vec3::Z, Vec3::X),
        other => return Err(format!("Draft: unknown pullAxis '{other}'")),
    };
    let frame = Frame::new(origin, normal, ref_x)
        .ok_or_else(|| format!("Draft: degenerate neutral plane frame for '{pull_axis}'"))?;
    Ok((frame.z(), Plane::new(frame)))
}

impl BuiltinNode for Draft {
    fn node_types(&self) -> &'static [&'static str] {
        &["draft"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Draft has no shape input".into());
        };
        let solids = source.realized_bodies()?;
        let references = match solids.first() {
            Some(first) => super::merge_face_references(node.values, ctx, first.brep())?,
            None => parse_face_references(node.values)?,
        };
        if references.is_empty() {
            return Ok((*source).clone());
        }

        let angle = crate::contract_number("draft", node.values, "angle");
        let pull_axis = crate::contract_text("draft", node.values, "pullAxis").to_ascii_lowercase();
        let neutral_offset = crate::contract_number("draft", node.values, "neutralOffset");

        let input_plane = ctx.input_part(&["plane"])?.as_deref().and_then(Part::datum_plane);
        let input_axis = ctx.input_part(&["axis"])?.as_deref().and_then(Part::datum_axis);

        let (pull, neutral) = if let Some(p) = input_plane {
            let frame = Frame::new(
                Point3::new(p.origin[0], p.origin[1], p.origin[2]),
                Vec3::new(p.normal[0], p.normal[1], p.normal[2]),
                Vec3::new(p.x[0], p.x[1], p.x[2]),
            )
            .ok_or_else(|| "Draft: degenerate datum plane input".to_owned())?;
            let pull_vec = match input_axis {
                Some(ax) => UnitVec3::checked(Vec3::new(ax.dir[0], ax.dir[1], ax.dir[2]))
                    .ok_or_else(|| "Draft: degenerate datum axis input".to_owned())?,
                None => frame.z(),
            };
            (pull_vec, Plane::new(frame))
        } else if let Some(ax) = input_axis {
            let p = nodecraft_exact::DatumPlane::from_normal_and_x(ax.origin, ax.dir, None)
                .ok_or_else(|| "Draft: degenerate datum axis input".to_owned())?;
            let frame = Frame::new(
                Point3::new(p.origin[0], p.origin[1], p.origin[2]),
                Vec3::new(p.normal[0], p.normal[1], p.normal[2]),
                Vec3::new(p.x[0], p.x[1], p.x[2]),
            )
            .ok_or_else(|| "Draft: degenerate neutral plane from axis".to_owned())?;
            (frame.z(), Plane::new(frame))
        } else {
            pull_and_neutral_plane(&pull_axis, neutral_offset)?
        };

        let body_faces: Vec<usize> =
            solids.iter().map(|solid| solid.brep().faces().count()).collect();
        let selections = resolve_face_references(&references, &body_faces)?;

        if angle.abs() < 1.0e-9 {
            return Ok((*source).clone());
        }

        let angle_rad = angle.to_radians();
        let mut bodies = Vec::with_capacity(solids.len());
        for (index, (body, faces)) in solids.into_iter().zip(selections).enumerate() {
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
            let modified_faces = faces.clone();
            let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
                body.prove().map_err(|error| format!("Draft: {error}"))?;
                let brep = body.brep();
                let all_faces: Vec<_> = brep.faces().map(|face| face.id()).collect();
                let mut ids = Vec::with_capacity(faces.len());
                for index in faces {
                    let face = *all_faces
                        .get(index)
                        .ok_or_else(|| format!("Draft: face {index} does not exist"))?;
                    ids.push(face);
                }
                let done = kernel
                    .with_cx(|cx| {
                        scx_offset::draft_faces(brep.inner(), &ids, &neutral, pull, angle_rad, cx)
                    })
                    .map_err(|error| format!("Draft: {error}"))?;
                let drafted = brep.carry_changes(done.body, &done.changes, &[]);
                Ok(TaskResult::from(NodeOutput::Shape(SolidBody::new(drafted))))
            }))?;
            ctx.warn(result.warnings);
            let drafted = result
                .output
                .into_shape()
                .ok_or_else(|| "Draft task returned no shape".to_owned())?;
            let new_face_count = drafted.brep().faces().count();
            let mut face_origins = source_inst
                .map(|u| crate::inherited_face_origins(&u.face_origins, new_face_count, node.id))
                .unwrap_or_default();
            for face_idx in modified_faces {
                if let Some(slot) = face_origins.get_mut(face_idx) {
                    *slot = Some(node.id.to_owned());
                }
            }
            bodies.push(crate::BodyInstance {
                body: drafted,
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

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("brep record");
        nodecraft_step::record_volume(&record).expect("brep volume")
    }

    fn single_box_request(
        faces: serde_json::Value,
        angle: f64,
        pull_axis: &str,
        neutral_offset: f64,
        suppressed: bool,
    ) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["box", "draft"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "box", "type": "primitive", "cache": {"key": "box"},
                 "values": {"primitiveType": "box", "length": 20, "width": 20, "height": 20}},
                {"id": "draft", "type": "draft", "cache": {"key": "draft"},
                 "suppressed": suppressed,
                 "values": {
                     "angle": angle,
                     "pullAxis": pull_axis,
                     "neutralOffset": neutral_offset,
                     "faces": faces
                 }}
            ],
            "connections": [
                {"from": "box", "to": "draft", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("draft request")
    }

    #[test]
    fn registry_routes_draft_and_body_layout() {
        let builtin = crate::nodes::find("draft").expect("draft registered");
        assert_eq!(builtin.node_types(), &["draft"]);
        let values = serde_json::Value::Null;
        let view = crate::nodes::NodeView::new("d", "draft", &values, false);
        assert_eq!(builtin.exact_weight(view), 3);
        assert_eq!(
            builtin.body_layout(view, &[("shape", vec!["a".to_owned(), "b".to_owned()])]),
            Some(vec!["a".to_owned(), "b".to_owned()]),
        );
    }

    #[test]
    fn no_faces_passes_the_source_part_through() {
        let output = crate::evaluate_exact(
            single_box_request(serde_json::json!([]), 5.0, "z", 0.0, false),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let box_part = output.exact_parts.get("box").expect("box part");
        let draft_part = output.exact_parts.get("draft").expect("draft part");
        assert_eq!(draft_part.bodies.len(), 1);
        let before = volume(&box_part.bodies[0].brep);
        let after = volume(&draft_part.bodies[0].brep);
        assert!((after - before).abs() < 1.0e-6, "pass-through volume {after} vs {before}");
    }

    #[test]
    fn drafting_side_faces_of_box_matches_frustum_volume() {
        // First evaluate the box to find all 4 vertical side faces (planar normal perpendicular to Z).
        let probe = crate::evaluate_exact(
            single_box_request(serde_json::json!([]), 5.0, "z", -10.0, false),
            crate::EngineCache::new(),
            None,
        );
        let box_brep = &probe.exact_parts.get("box").expect("box part").bodies[0].brep;
        let side_faces: Vec<serde_json::Value> = box_brep
            .faces()
            .enumerate()
            .filter_map(|(idx, face)| {
                if let nodecraft_solidcore::scx_surface::Surface::Plane(p) = face.surface() {
                    if p.frame().z().z.abs() < 0.1 {
                        return Some(serde_json::json!({"id": format!("face:{idx}")}));
                    }
                }
                None
            })
            .collect();
        assert_eq!(side_faces.len(), 4, "a box must have 4 vertical side faces");

        let angle_deg = 10.0_f64;
        // Neutral plane at z = -10 (bottom of the centered 20x20x20 box), height h = 20.
        let output = crate::evaluate_exact(
            single_box_request(serde_json::Value::Array(side_faces), angle_deg, "z", -10.0, false),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let draft_part = output.exact_parts.get("draft").expect("draft part");
        assert_eq!(draft_part.bodies.len(), 1);
        let drafted_vol = volume(&draft_part.bodies[0].brep);

        // Frustum with base a = 20, height h = 20, top b = 20 ± 2 * h * tan(angle).
        let h = 20.0_f64;
        let a = 20.0_f64;
        let delta = 2.0 * h * angle_deg.to_radians().tan();
        let b_inward = a - delta;
        let b_outward = a + delta;
        let vol_inward = (h / 3.0) * (a * a + a * b_inward + b_inward * b_inward);
        let vol_outward = (h / 3.0) * (a * a + a * b_outward + b_outward * b_outward);
        assert!(
            (drafted_vol - vol_inward).abs() < 1.0e-2 || (drafted_vol - vol_outward).abs() < 1.0e-2,
            "drafted volume {drafted_vol} did not match frustum volume (inward={vol_inward}, outward={vol_outward})"
        );
    }

    #[test]
    fn suppressed_draft_passes_the_source_part_through() {
        let output = crate::evaluate_exact(
            single_box_request(serde_json::json!([{"id": "face:0"}]), 10.0, "z", -10.0, true),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let box_part = output.exact_parts.get("box").expect("box part");
        let draft_part = output.exact_parts.get("draft").expect("draft part");
        assert_eq!(draft_part.bodies.len(), 1);
        let before = volume(&box_part.bodies[0].brep);
        let after = volume(&draft_part.bodies[0].brep);
        assert!((after - before).abs() < 1.0e-6, "suppressed volume {after} vs {before}");
    }

    #[test]
    fn missing_shape_and_stale_face_reference_are_errors() {
        let missing_req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 2, "targets": ["draft"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "draft", "type": "draft", "cache": {"key": "draft"},
                 "values": {"angle": 5.0, "pullAxis": "z", "neutralOffset": 0.0, "faces": [{"id": "face:0"}]}}
            ],
            "connections": []
        }))
        .expect("missing shape request");
        let missing_out = crate::evaluate_exact(missing_req, crate::EngineCache::new(), None);
        let missing_err =
            missing_out.response.node_errors.get("draft").cloned().unwrap_or_default();
        assert!(!missing_err.is_empty(), "missing shape must produce a node error");

        let stale_out = crate::evaluate_exact(
            single_box_request(serde_json::json!([{"id": "face:99"}]), 5.0, "z", 0.0, false),
            crate::EngineCache::new(),
            None,
        );
        let stale_err = stale_out.response.node_errors.get("draft").cloned().unwrap_or_default();
        assert!(!stale_err.is_empty(), "stale face reference must produce a node error");
    }
}
