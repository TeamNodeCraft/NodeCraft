//! Axis: parametric construction axis covering all SolidCraft axis modes
//! (`offset` / world, `through-face` on cylinders/cones/tori, `normal-to-face`
//! on planar or curved faces, `edge`, `two-planes`, and `two-points`).

use nodecraft_exact::{Datum, DatumAxis, DatumPlane};
use nodecraft_solidcore::scx_brep::EdgeShape;
use nodecraft_solidcore::scx_curve::Curve;

use super::plane::{
    add3, face_at, first_curved_or_any_face, p3, plane_from_face, plane_plane_intersection,
    resolve_picked_faces, scale3, sub3, surface_point_and_normal, surface_revolution_axis, v3,
};
use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_bool, contract_number, contract_text};

/// Registered for the `axis` contract id.
pub(crate) struct Axis;

fn world_axis_dir(axis: &str) -> Result<[f64; 3], String> {
    match axis {
        "x" => Ok([1.0, 0.0, 0.0]),
        "y" => Ok([0.0, 1.0, 0.0]),
        "z" => Ok([0.0, 0.0, 1.0]),
        other => Err(format!("Axis: unknown world axis {other:?}")),
    }
}

impl BuiltinNode for Axis {
    fn node_types(&self) -> &'static [&'static str] {
        &["axis"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let mode = node
            .values
            .get("mode")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| contract_text("axis", node.values, "mode").to_ascii_lowercase());
        // Legacy `axis`, `angle`, and `axialOffset` values remain honoured for
        // older documents; new graphs use `Plane` + `Transform` for world/normal axes.
        let axis_name = node
            .values
            .get("axis")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("z")
            .to_ascii_lowercase();
        let origin = [
            contract_number("axis", node.values, "originX"),
            contract_number("axis", node.values, "originY"),
            contract_number("axis", node.values, "originZ"),
        ];
        let point_b = [
            contract_number("axis", node.values, "pointBX"),
            contract_number("axis", node.values, "pointBY"),
            contract_number("axis", node.values, "pointBZ"),
        ];
        let legacy_number =
            |key: &str| node.values.get(key).and_then(serde_json::Value::as_f64).unwrap_or(0.0);
        let angle = legacy_number("angle");
        let axial_offset = legacy_number("axialOffset");
        let flip = contract_bool("axis", node.values, "flip");

        let shape_part = ctx.input_part(&["shape"])?;
        let plane_a = ctx.input_part(&["planeA"])?.as_deref().and_then(Part::datum_plane);
        let plane_b = ctx.input_part(&["planeB"])?.as_deref().and_then(Part::datum_plane);

        let bodies = match shape_part {
            Some(part) => part.realized_bodies()?,
            None => Vec::new(),
        };

        let mut datum = match mode.as_str() {
            "offset" => {
                let picked = resolve_picked_faces(&bodies, node.values)?;
                if let Some(&(body_idx, face_idx, _)) = picked.first() {
                    let face = face_at(&bodies, body_idx, face_idx)?;
                    let base = surface_revolution_axis(face)?;
                    DatumAxis::new(add3(base.origin, origin), base.dir)
                        .ok_or_else(|| "Degenerate offset axis.".to_owned())?
                } else {
                    let dir = world_axis_dir(&axis_name)?;
                    DatumAxis::new(origin, dir)
                        .ok_or_else(|| "Degenerate world axis.".to_owned())?
                }
            }
            "through-face" => {
                if bodies.is_empty() {
                    return Err("Axis Through Cylinder/Face requires a shape input.".into());
                }
                let picked = resolve_picked_faces(&bodies, node.values)?;
                let (body_idx, face_idx, _) = if let Some(&first) = picked.first() {
                    first
                } else {
                    first_curved_or_any_face(&bodies)
                        .ok_or_else(|| "Axis: input shape has no faces.".to_owned())?
                };
                let face = face_at(&bodies, body_idx, face_idx)?;
                surface_revolution_axis(face)?
            }
            "normal-to-face" => {
                if bodies.is_empty() {
                    return Err("Axis Normal to Face requires a shape input.".into());
                }
                let picked = resolve_picked_faces(&bodies, node.values)?;
                let (body_idx, face_idx, hint) = if let Some(&first) = picked.first() {
                    first
                } else {
                    first_curved_or_any_face(&bodies)
                        .ok_or_else(|| "Axis: input shape has no faces.".to_owned())?
                };
                let face = face_at(&bodies, body_idx, face_idx)?;
                let (pt, normal, _) = surface_point_and_normal(face, hint, angle, axial_offset)?;
                DatumAxis::new(pt, normal)
                    .ok_or_else(|| "Degenerate normal axis on selected face.".to_owned())?
            }
            "edge" => {
                let body = bodies
                    .first()
                    .ok_or_else(|| "Axis Through Edge requires a shape input.".to_owned())?;
                let brep = body.brep();
                let edge_id = if super::has_edges(node.values) {
                    let selections =
                        crate::blend::edge::select_edges_from_values(brep, node.values)
                            .map_err(|e| format!("Axis edge selection failed: {e}"))?;
                    selections[0].edge
                } else {
                    brep.edges()
                        .next()
                        .map(|e| e.id())
                        .ok_or_else(|| "Axis: input shape has no edges.".to_owned())?
                };
                let edge = brep
                    .edge(edge_id)
                    .ok_or_else(|| "Axis: selected edge not found on body.".to_owned())?;
                match edge.shape() {
                    EdgeShape::Curve { curve: Curve::Line(_), .. } => {
                        let start = p3(edge.start().point());
                        let end = p3(edge.end().point());
                        DatumAxis::new(start, sub3(end, start))
                            .ok_or_else(|| "Degenerate line edge axis.".to_owned())?
                    }
                    EdgeShape::Curve { curve: Curve::Circle(circle), .. } => {
                        DatumAxis::new(p3(circle.frame().origin()), v3(circle.frame().z().as_vec()))
                            .ok_or_else(|| "Degenerate circular edge axis.".to_owned())?
                    }
                    _ => {
                        let start = p3(edge.start().point());
                        let end = p3(edge.end().point());
                        DatumAxis::new(start, sub3(end, start)).ok_or_else(|| {
                            "Selected edge is not straight or circular and has coinciding endpoints."
                                .to_owned()
                        })?
                    }
                }
            }
            "two-planes" => {
                let picked = resolve_picked_faces(&bodies, node.values)?;
                let (pa, pb) = if let (Some(a), Some(b)) = (plane_a, plane_b) {
                    (a, b)
                } else if picked.len() >= 2 {
                    let fa = face_at(&bodies, picked[0].0, picked[0].1)?;
                    let fb = face_at(&bodies, picked[1].0, picked[1].1)?;
                    (
                        plane_from_face(fa, picked[0].2, 0.0, 0.0)?,
                        plane_from_face(fb, picked[1].2, 0.0, 0.0)?,
                    )
                } else if let (Some(a), Some(&(bi, fi, hint))) = (plane_a, picked.first()) {
                    let f = face_at(&bodies, bi, fi)?;
                    (a, plane_from_face(f, hint, 0.0, 0.0)?)
                } else if let Some(a) = plane_a {
                    let xy = DatumPlane::world("xy", 0.0).expect("xy");
                    (a, xy)
                } else {
                    return Err(
                        "Axis Through Two Planes requires planeA & planeB inputs or two selected faces."
                            .into(),
                    );
                };
                plane_plane_intersection(pa, pb)?
            }
            "two-points" => DatumAxis::new(origin, sub3(point_b, origin)).ok_or_else(|| {
                "Axis Through Two Points: origin and point B must not coincide.".to_owned()
            })?,
            other => return Err(format!("Axis: unknown mode {other:?}")),
        };

        if flip {
            datum.dir = scale3(datum.dir, -1.0);
        }
        Ok(Part::from_datum(Datum::Axis(datum)))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "planeA"]).map(|link| link.from.clone())
    }
}

#[cfg(test)]
mod tests {
    use nodecraft_exact::Datum;
    use nodecraft_protocol::Request;

    #[test]
    fn offset_world_axis_without_shape_input() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["ax"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [{
                "id": "ax",
                "type": "axis",
                "cache": {"key": "ax"},
                "values": {"mode": "offset", "axis": "y", "originX": 5.0, "originY": 0.0, "originZ": 3.0}
            }],
            "connections": []
        }))
        .expect("request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let Some(Datum::Axis(axis)) =
            out.exact_parts.get("ax").and_then(|p| p.datums.first()).copied()
        else {
            panic!("expected datum axis");
        };
        assert_eq!(axis.origin, [5.0, 0.0, 3.0]);
        assert!((axis.dir[1] - 1.0).abs() < 1.0e-9);
    }

    #[test]
    fn through_face_extracts_cylinder_center_axis() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["ax"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "cyl",
                    "type": "primitive",
                    "cache": {"key": "cyl"},
                    "values": {"primitiveType": "cylinder", "radius": 8.0, "height": 20.0}
                },
                {
                    "id": "ax",
                    "type": "axis",
                    "cache": {"key": "ax"},
                    "values": {"mode": "through-face"}
                }
            ],
            "connections": [
                {"from": "cyl", "to": "ax", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let Some(Datum::Axis(axis)) =
            out.exact_parts.get("ax").and_then(|p| p.datums.first()).copied()
        else {
            panic!("expected datum axis");
        };
        assert!(axis.origin[0].abs() < 1.0e-9 && axis.origin[1].abs() < 1.0e-9);
        assert!((axis.dir[2].abs() - 1.0).abs() < 1.0e-9);
    }

    #[test]
    fn normal_to_curved_face_points_radially_outward() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["ax"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "cyl",
                    "type": "primitive",
                    "cache": {"key": "cyl"},
                    "values": {"primitiveType": "cylinder", "radius": 10.0, "height": 20.0}
                },
                {
                    "id": "ax",
                    "type": "axis",
                    "cache": {"key": "ax"},
                    "values": {"mode": "normal-to-face", "angle": 0.0, "axialOffset": 4.0}
                }
            ],
            "connections": [
                {"from": "cyl", "to": "ax", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let Some(Datum::Axis(axis)) =
            out.exact_parts.get("ax").and_then(|p| p.datums.first()).copied()
        else {
            panic!("expected datum axis");
        };
        let radial = (axis.origin[0].powi(2) + axis.origin[1].powi(2)).sqrt();
        assert!((radial - 10.0).abs() < 1.0e-6);
        assert!(axis.dir[2].abs() < 1.0e-6);
    }

    #[test]
    fn two_planes_intersection_produces_line_axis() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["ax"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "pa",
                    "type": "plane",
                    "cache": {"key": "pa"},
                    "values": {"mode": "offset", "plane": "xy", "offset": 5.0}
                },
                {
                    "id": "pb",
                    "type": "plane",
                    "cache": {"key": "pb"},
                    "values": {"mode": "offset", "plane": "yz", "offset": 3.0}
                },
                {
                    "id": "ax",
                    "type": "axis",
                    "cache": {"key": "ax"},
                    "values": {"mode": "two-planes"}
                }
            ],
            "connections": [
                {"from": "pa", "to": "ax", "in": "planeA", "out": "plane"},
                {"from": "pb", "to": "ax", "in": "planeB", "out": "plane"}
            ]
        }))
        .expect("request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let Some(Datum::Axis(axis)) =
            out.exact_parts.get("ax").and_then(|p| p.datums.first()).copied()
        else {
            panic!("expected datum axis");
        };
        assert!((axis.origin[0] - 3.0).abs() < 1.0e-9);
        assert!((axis.origin[2] - 5.0).abs() < 1.0e-9);
        assert!((axis.dir[1].abs() - 1.0).abs() < 1.0e-9);
    }

    #[test]
    fn two_points_axis_normalizes_direction() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["ax"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [{
                "id": "ax",
                "type": "axis",
                "cache": {"key": "ax"},
                "values": {
                    "mode": "two-points",
                    "originX": 1.0, "originY": 2.0, "originZ": 3.0,
                    "pointBX": 4.0, "pointBY": 6.0, "pointBZ": 3.0
                }
            }],
            "connections": []
        }))
        .expect("request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let Some(Datum::Axis(axis)) =
            out.exact_parts.get("ax").and_then(|p| p.datums.first()).copied()
        else {
            panic!("expected datum axis");
        };
        assert!((axis.dir[0] - 0.6).abs() < 1.0e-9);
        assert!((axis.dir[1] - 0.8).abs() < 1.0e-9);
    }
}
