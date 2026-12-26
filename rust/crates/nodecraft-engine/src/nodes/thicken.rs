//! Thicken: thicken a sheet into a solid or offset its surface.

use nodecraft_solidcore::{Brep, SolidBody};
use scx_num::Length;

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex};

/// Registered for the `thicken` contract id.
pub(crate) struct Thicken;

impl BuiltinNode for Thicken {
    fn node_types(&self) -> &'static [&'static str] {
        &["thicken"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Thicken has no shape input".into());
        };
        let solids = source.realized_bodies()?;
        if solids.is_empty() {
            return Err("Thicken source Part is empty".into());
        }

        let mode = nodecraft_node_contract::resolve_choice_value("thicken", node.values, "mode")
            .map_err(|error| format!("Thicken: {error}"))?;
        let thickness = crate::contract_number("thicken", node.values, "thickness");
        if !thickness.is_finite() {
            return Err("Thicken thickness must be finite".into());
        }
        let both_sides = crate::contract_bool("thicken", node.values, "bothSides");

        if mode == "thicken" && thickness.abs() < 1e-9 {
            return Err("Thicken thickness must be non-zero".into());
        }

        let mut bodies = Vec::with_capacity(solids.len());
        for (index, solid) in solids.into_iter().enumerate() {
            let source_inst = source.bodies.get(index);
            let result = match mode {
                "thicken" => {
                    let how = if both_sides {
                        let half = Length::from_mm(thickness.abs() / 2.0);
                        scx_offset::Thicken::Both { out: half, inside: half }
                    } else if thickness > 0.0 {
                        scx_offset::Thicken::Out(Length::from_mm(thickness))
                    } else {
                        scx_offset::Thicken::In(Length::from_mm(-thickness))
                    };
                    ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
                        let brep = solid.brep();
                        let done = kernel
                            .with_cx(|cx| {
                                scx_offset::thicken(brep.inner(), how, scx_offset::Join::Extend, cx)
                            })
                            .map_err(|error| format!("Thicken: {error}"))?;
                        let thickened = brep.carry_changes(done.body, &done.changes, &[]);
                        Ok(TaskResult::from(NodeOutput::Shape(SolidBody::new(thickened))))
                    }))?
                }
                "offset" => ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
                    let brep = solid.brep();
                    let inner = brep.inner();
                    let distance = Length::from_mm(thickness);
                    let asks: Vec<_> = inner.faces().map(|face| (face.id(), distance)).collect();
                    let aim = inner.resolution().approx().mm();
                    let out = kernel
                        .with_cx(|cx| scx_offset::offset_sheets(inner, &asks, aim, cx))
                        .map_err(|error| format!("Thicken offset: {error}"))?;
                    Ok(TaskResult::from(NodeOutput::Shape(SolidBody::new(Brep::new(
                        out.done.body,
                    )))))
                }))?,
                other => {
                    return Err(format!(
                        "Thicken mode {other:?} is not supported; expected thicken or offset."
                    ));
                }
            };

            let TaskResult { output, warnings } = result;
            ctx.warn(warnings);
            let body =
                output.into_shape().ok_or_else(|| "Thicken task returned no shape".to_owned())?;
            let new_face_count = body.brep().faces().count();
            let face_origins = source_inst
                .map(|u| crate::inherited_face_origins(&u.face_origins, new_face_count, node.id))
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

        Ok(Part { bodies, sketches: Vec::new(), datums: Vec::new(), physics: None, optics: None })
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
    use super::*;
    use nodecraft_protocol::Request;

    /// Four collinear spline control points on XY at `y` from `x = 0` to `x = 10`,
    /// so `loft` builds a flat 10x10 planar sheet.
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

    /// Build a request with a 10x10 planar sheet (on XY, z=0) wired into a `thicken` node.
    fn planar_sheet_thicken_request(values: serde_json::Value, suppressed: bool) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["thicken"],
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
                    "id": "thicken",
                    "type": "thicken",
                    "values": values,
                    "suppressed": suppressed,
                    "cache": {"key": "thicken"}
                }
            ],
            "connections": [
                {"from": "s1", "to": "sheet", "in": "bottom", "out": "sketch"},
                {"from": "s2", "to": "sheet", "in": "top", "out": "sketch"},
                {"from": "sheet", "to": "thicken", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("thicken request")
    }

    #[test]
    fn registry_routes_thicken() {
        let builtin = crate::nodes::find("thicken").expect("thicken registered");
        assert_eq!(builtin.node_types(), &["thicken"]);
        let values = serde_json::json!({});
        let view = NodeView::new("t", "thicken", &values, false);
        assert_eq!(
            builtin.body_layout(view, &[("shape", vec!["sheet".to_owned()])]),
            Some(vec!["sheet".to_owned()])
        );
    }

    #[test]
    fn thicken_planar_sheet_produces_closed_solid_with_expected_volume() {
        let request = planar_sheet_thicken_request(
            serde_json::json!({"mode": "thicken", "thickness": 3.0, "bothSides": false}),
            false,
        );
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(
            output.response.node_errors.is_empty(),
            "unexpected errors: {:?}",
            output.response.node_errors
        );
        let part = output.exact_parts.get("thicken").expect("thicken part");
        assert_eq!(part.bodies.len(), 1);
        let brep = &part.bodies[0].brep;
        assert!(brep.is_solid(), "thickened sheet must be a closed solid");
        let volume = SolidBody::new((**brep).clone()).volume().expect("volume");
        assert!((volume - 300.0).abs() < 1e-3, "expected volume 10*10*3 = 300.0, got {volume}");
    }

    #[test]
    fn thicken_both_sides_centers_thickness_around_sheet() {
        let request = planar_sheet_thicken_request(
            serde_json::json!({"mode": "thicken", "thickness": 4.0, "bothSides": true}),
            false,
        );
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(
            output.response.node_errors.is_empty(),
            "unexpected errors: {:?}",
            output.response.node_errors
        );
        let part = output.exact_parts.get("thicken").expect("thicken part");
        assert_eq!(part.bodies.len(), 1);
        let brep = &part.bodies[0].brep;
        assert!(brep.is_solid(), "both-sides thickened sheet must be a solid");
        let volume = SolidBody::new((**brep).clone()).volume().expect("volume");
        assert!((volume - 400.0).abs() < 1e-3, "expected volume 10*10*4 = 400.0, got {volume}");
        let (lo, hi) = brep.bounds().expect("bounds");
        assert!((lo[2] - (-2.0)).abs() < 1e-3, "expected min z = -2.0, got {}", lo[2]);
        assert!((hi[2] - 2.0).abs() < 1e-3, "expected max z = 2.0, got {}", hi[2]);
    }

    #[test]
    fn offset_mode_shifts_sheet_by_thickness() {
        let request = planar_sheet_thicken_request(
            serde_json::json!({"mode": "offset", "thickness": 5.0}),
            false,
        );
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(
            output.response.node_errors.is_empty(),
            "unexpected errors: {:?}",
            output.response.node_errors
        );
        let part = output.exact_parts.get("thicken").expect("thicken part");
        assert_eq!(part.bodies.len(), 1);
        let brep = &part.bodies[0].brep;
        assert!(!brep.is_solid(), "offset surface should remain a sheet");
        let (lo, hi) = brep.bounds().expect("bounds");
        assert!(
            (lo[2].abs() - 5.0).abs() < 1e-3 && (hi[2].abs() - 5.0).abs() < 1e-3,
            "expected sheet shifted by 5.0 in Z, got z in [{}, {}]",
            lo[2],
            hi[2]
        );
    }

    #[test]
    fn thicken_rejects_zero_thickness() {
        let request = planar_sheet_thicken_request(
            serde_json::json!({"mode": "thicken", "thickness": 0.0}),
            false,
        );
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        let error = output.response.node_errors.get("thicken").expect("zero thickness error");
        assert!(error.contains("non-zero"), "{error}");
    }

    #[test]
    fn thicken_errors_on_missing_shape() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["thicken"],
            "meshTargets": [],
            "nodes": [
                {"id": "thicken", "type": "thicken", "values": {}, "cache": {"key": "thicken"}}
            ],
            "connections": []
        }))
        .expect("missing shape request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        let error = output.response.node_errors.get("thicken").expect("missing shape error");
        assert!(error.contains("no shape input"), "{error}");
    }

    #[test]
    fn thicken_suppression_passes_upstream_sheet_through() {
        let request = planar_sheet_thicken_request(
            serde_json::json!({"mode": "thicken", "thickness": 3.0}),
            true,
        );
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(
            output.response.node_errors.is_empty(),
            "unexpected errors: {:?}",
            output.response.node_errors
        );
        let part = output.exact_parts.get("thicken").expect("suppressed thicken part");
        assert_eq!(part.bodies.len(), 1);
        assert!(
            !part.bodies[0].brep.is_solid(),
            "suppressed thicken must pass through original sheet"
        );
    }
}
