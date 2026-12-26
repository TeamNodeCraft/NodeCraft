//! Point, Frame, and Align: reference points, 3D coordinate frames, and
//! frame-to-frame rigid alignment.
//!
//! Also hosts the shared frame-to-affine and rigid-transform helpers used by
//! both `frame` (`align`) and `joint` so every frame-based placement goes
//! through one exact math path.

use nodecraft_exact::{Affine3, Datum, DatumPlane};

use super::plane::add3;
use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_bool, contract_quat, contract_text, contract_vec3};

/// Registered for the `point` contract id.
pub(crate) struct PointNode;

/// Registered for the `frame` contract id.
pub(crate) struct FrameNode;

/// Registered for the `align` contract id.
pub(crate) struct AlignNode;

impl BuiltinNode for PointNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["point"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let mode = contract_text("point", node.values, "mode");
        let offset = contract_vec3("point", node.values, "pos");
        let shape = ctx.input_part(&["shape"])?;
        let base = anchor_origin(&mode, shape.as_deref())?;
        let origin = add3(base, offset);
        let plane = DatumPlane { origin, ..world_xy_plane() };
        Ok(Part::from_datum(Datum::Plane(plane)))
    }

    fn data_outputs(
        &self,
        _node: NodeView<'_>,
        part: &Part,
        _ctx: &mut dyn PartEval,
    ) -> Result<super::DataOutputs, String> {
        use crate::data_eval::DataValue::{Number, Vec3};
        let origin = part.datum_plane().ok_or("Point has no position")?.origin;
        Ok(super::DataOutputs::from([
            ("pos".into(), Vec3(origin)),
            ("x".into(), Number(origin[0])),
            ("y".into(), Number(origin[1])),
            ("z".into(), Number(origin[2])),
        ]))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape"]).map(|link| link.from.clone())
    }
}

impl BuiltinNode for FrameNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["frame"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let mode = contract_text("frame", node.values, "mode");
        let offset = contract_vec3("frame", node.values, "pos");
        let rotation =
            nodecraft_node_contract::quat_to_euler_deg(contract_quat("frame", node.values, "rot"));
        let shape = ctx.input_part(&["shape"])?;
        let mode_lower = mode.to_ascii_lowercase();
        if !matches!(mode_lower.as_str(), "world" | "center" | "top" | "bottom") {
            return Err(format!("Frame: unknown mode {mode:?}"));
        }
        let base_origin = anchor_origin(&mode_lower, shape.as_deref())?;
        let origin = add3(base_origin, offset);

        let base_plane =
            if mode_lower == "bottom" { world_xy_plane().flipped() } else { world_xy_plane() };
        let rot = Affine3::from_rotation(rotation);
        let x = rot.apply_vector(base_plane.x);
        let normal = rot.apply_vector(base_plane.normal);
        let plane = DatumPlane::from_normal_and_x(origin, normal, Some(x))
            .ok_or_else(|| "Frame: degenerate coordinate frame.".to_owned())?;
        Ok(Part::from_datum(Datum::Plane(plane)))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape"]).map(|link| link.from.clone())
    }
}

impl BuiltinNode for AlignNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["align"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(shape) = ctx.input_part(&["shape"])? else {
            return Err("Align requires a shape input.".into());
        };
        let from = ctx
            .input_part(&["from"])?
            .as_deref()
            .and_then(Part::datum_plane)
            .unwrap_or_else(world_xy_plane);
        let Some(to) = ctx.input_part(&["to"])?.as_deref().and_then(Part::datum_plane) else {
            return Err("Align requires a target frame wired to `to`.".into());
        };
        let local_offset = contract_vec3("align", node.values, "offset");
        let flip = contract_bool("align", node.values, "flip");

        let affine = align_frames_affine(from, to, local_offset, flip);
        Ok(apply_rigid_affine(shape.as_ref(), affine))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }
}

/// Default world XY frame at the origin.
pub(crate) fn world_xy_plane() -> DatumPlane {
    DatumPlane::world("xy", 0.0).expect("world xy plane")
}

/// Axis-aligned bounding box across all realized bodies in `part`.
pub(crate) fn part_bounds(part: &Part) -> Option<([f64; 3], [f64; 3])> {
    let bodies = part.realized_bodies().ok()?;
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    let mut found = false;
    for body in &bodies {
        if let Some((lo, hi)) = body.brep().bounds() {
            found = true;
            for axis in 0..3 {
                min[axis] = min[axis].min(lo[axis]);
                max[axis] = max[axis].max(hi[axis]);
            }
        }
    }
    found.then_some((min, max))
}

fn part_datum_origin(part: &Part) -> Option<[f64; 3]> {
    part.datums.first().map(|datum| match datum {
        Datum::Plane(plane) => plane.origin,
        Datum::Axis(axis) => axis.origin,
    })
}

fn anchor_origin(mode: &str, shape: Option<&Part>) -> Result<[f64; 3], String> {
    let mode_lower = mode.to_ascii_lowercase();
    if mode_lower == "world" {
        return Ok([0.0, 0.0, 0.0]);
    }
    let bounds = shape.and_then(part_bounds);
    let fallback = shape.and_then(part_datum_origin).unwrap_or([0.0, 0.0, 0.0]);
    match mode_lower.as_str() {
        "center" => Ok(bounds.map_or(fallback, |(lo, hi)| {
            [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5]
        })),
        "top" => Ok(bounds
            .map_or(fallback, |(lo, hi)| [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, hi[2]])),
        "bottom" => Ok(bounds
            .map_or(fallback, |(lo, hi)| [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, lo[2]])),
        "mincorner" => Ok(bounds.map_or(fallback, |(lo, _)| lo)),
        "maxcorner" => Ok(bounds.map_or(fallback, |(_, hi)| hi)),
        other => Err(format!("Point: unknown mode {other:?}")),
    }
}

/// Rigid [`Affine3`] mapping local frame coordinates `(u, v, w)` to world space.
pub(crate) fn frame_to_affine(plane: DatumPlane) -> Affine3 {
    Affine3::from_rows([
        [plane.x[0], plane.y[0], plane.normal[0], plane.origin[0]],
        [plane.x[1], plane.y[1], plane.normal[1], plane.origin[1]],
        [plane.x[2], plane.y[2], plane.normal[2], plane.origin[2]],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

/// Decompose a rigid [`Affine3`] (`det(R) = +1`) into `(offset, euler_xyz_deg)`
/// matching [`Affine3::from_place`].
pub(crate) fn rigid_affine_to_place(affine: Affine3) -> ([f64; 3], [f64; 3]) {
    let r = affine.linear();
    let offset = affine.translation();
    let sy = (-r[2][0]).clamp(-1.0, 1.0);
    let ry = sy.asin();
    let cy = ry.cos();
    let (rx, rz) = if cy.abs() > 1.0e-9 {
        (r[2][1].atan2(r[2][2]), r[1][0].atan2(r[0][0]))
    } else {
        ((-r[1][2]).atan2(r[1][1]), 0.0)
    };
    (offset, [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()])
}

/// Apply a rigid [`Affine3`] to every body, sketch, and datum in `part` through
/// the single `Part::translated` placement path.
pub(crate) fn apply_rigid_affine(part: &Part, affine: Affine3) -> Part {
    let (offset, rotation) = rigid_affine_to_place(affine);
    part.translated(offset, rotation)
}

/// Exact rigid [`Affine3`] mapping `from` onto `to`, with a local offset in
/// `to`'s coordinates and optional 180-degree flip around local X.
pub(crate) fn align_frames_affine(
    from: DatumPlane,
    to: DatumPlane,
    local_offset: [f64; 3],
    flip: bool,
) -> Affine3 {
    let m_from = frame_to_affine(from);
    let m_to = frame_to_affine(to);
    let m_local = Affine3::from_place(local_offset, [if flip { 180.0 } else { 0.0 }, 0.0, 0.0]);
    m_to.compose(m_local).compose(m_from.inverse())
}

#[cfg(test)]
mod tests {
    use nodecraft_exact::{Affine3, Datum, DatumPlane};
    use nodecraft_protocol::Request;

    use super::{align_frames_affine, frame_to_affine, rigid_affine_to_place};

    fn bounds(part: &nodecraft_exact::ExactPart) -> ([f64; 3], [f64; 3]) {
        let brep = part.realized_breps().expect("realized body").pop().expect("one body");
        brep.bounds().expect("body bounds")
    }

    fn approx3(actual: [f64; 3], expected: [f64; 3], tol: f64, label: &str) {
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() <= tol,
                "{label}: axis {axis}: got {actual:?}, expected {expected:?}",
            );
        }
    }

    #[test]
    fn rigid_affine_round_trips_general_and_gimbal_lock_rotations() {
        let cases = [
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            ([10.0, -5.0, 3.0], [30.0, 45.0, 60.0]),
            ([-2.0, 8.0, 1.5], [180.0, 0.0, 0.0]),
            ([4.0, 5.0, 6.0], [25.0, 90.0, -40.0]),
            ([4.0, 5.0, 6.0], [-15.0, -90.0, 70.0]),
        ];
        for (offset, rot) in cases {
            let expected = Affine3::from_place(offset, rot);
            let (dec_off, dec_rot) = rigid_affine_to_place(expected);
            let reconstructed = Affine3::from_place(dec_off, dec_rot);
            for r in 0..4 {
                for c in 0..4 {
                    assert!(
                        (expected.rows()[r][c] - reconstructed.rows()[r][c]).abs() < 1.0e-9,
                        "mismatch at ({r},{c}) for rot {rot:?}: {:?} vs {:?}",
                        expected.rows(),
                        reconstructed.rows(),
                    );
                }
            }
        }
    }

    #[test]
    fn point_node_world_and_shape_anchor_modes() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["pt_world", "pt_top", "pt_min", "pt_max"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "box",
                    "type": "primitive",
                    "cache": {"key": "box"},
                    "values": {"primitiveType": "box", "length": 10.0, "width": 20.0, "height": 30.0}
                },
                {
                    "id": "pt_world",
                    "type": "point",
                    "cache": {"key": "pt_world"},
                    "values": {"mode": "world", "x": 1.0, "y": 2.0, "z": 3.0}
                },
                {
                    "id": "pt_top",
                    "type": "point",
                    "cache": {"key": "pt_top"},
                    "values": {"mode": "top", "z": 5.0}
                },
                {
                    "id": "pt_min",
                    "type": "point",
                    "cache": {"key": "pt_min"},
                    "values": {"mode": "minCorner"}
                },
                {
                    "id": "pt_max",
                    "type": "point",
                    "cache": {"key": "pt_max"},
                    "values": {"mode": "maxCorner"}
                }
            ],
            "connections": [
                {"from": "box", "out": "shape", "to": "pt_top", "in": "shape"},
                {"from": "box", "out": "shape", "to": "pt_min", "in": "shape"},
                {"from": "box", "out": "shape", "to": "pt_max", "in": "shape"}
            ]
        }))
        .expect("point request");

        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);

        let origin_of = |id: &str| match out.exact_parts.get(id).and_then(|p| p.datums.first()) {
            Some(Datum::Plane(plane)) => plane.origin,
            other => panic!("expected plane datum for {id}, got {other:?}"),
        };

        approx3(origin_of("pt_world"), [1.0, 2.0, 3.0], 1.0e-6, "world point");
        approx3(origin_of("pt_top"), [0.0, 0.0, 20.0], 1.0e-4, "top point + z offset");
        approx3(origin_of("pt_min"), [-5.0, -10.0, -15.0], 1.0e-4, "minCorner");
        approx3(origin_of("pt_max"), [5.0, 10.0, 15.0], 1.0e-4, "maxCorner");
    }

    #[test]
    fn frame_node_computes_origin_and_euler_axes() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["f_world", "f_bottom"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "box",
                    "type": "primitive",
                    "cache": {"key": "box"},
                    "values": {"primitiveType": "box", "length": 10.0, "width": 10.0, "height": 20.0}
                },
                {
                    "id": "f_world",
                    "type": "frame",
                    "cache": {"key": "f_world"},
                    "values": {"mode": "world", "x": 10.0, "y": 20.0, "z": 30.0, "rz": 90.0}
                },
                {
                    "id": "f_bottom",
                    "type": "frame",
                    "cache": {"key": "f_bottom"},
                    "values": {"mode": "bottom"}
                }
            ],
            "connections": [
                {"from": "box", "out": "shape", "to": "f_bottom", "in": "shape"}
            ]
        }))
        .expect("frame request");

        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);

        let Some(Datum::Plane(fw)) =
            out.exact_parts.get("f_world").and_then(|p| p.datums.first()).copied()
        else {
            panic!("expected f_world datum plane");
        };
        approx3(fw.origin, [10.0, 20.0, 30.0], 1.0e-6, "f_world origin");
        approx3(fw.x, [0.0, 1.0, 0.0], 1.0e-6, "f_world x");
        approx3(fw.y, [-1.0, 0.0, 0.0], 1.0e-6, "f_world y");
        approx3(fw.normal, [0.0, 0.0, 1.0], 1.0e-6, "f_world normal");

        let Some(Datum::Plane(fb)) =
            out.exact_parts.get("f_bottom").and_then(|p| p.datums.first()).copied()
        else {
            panic!("expected f_bottom datum plane");
        };
        approx3(fb.origin, [0.0, 0.0, -10.0], 1.0e-4, "f_bottom origin");
        approx3(fb.normal, [0.0, 0.0, -1.0], 1.0e-6, "f_bottom normal");
    }

    #[test]
    fn align_node_identity_translated_rotated_and_flipped() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["id_align", "tr_align", "flip_align"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "box",
                    "type": "primitive",
                    "cache": {"key": "box"},
                    "values": {"primitiveType": "box", "length": 10.0, "width": 4.0, "height": 2.0}
                },
                {
                    "id": "f_origin",
                    "type": "frame",
                    "cache": {"key": "f_origin"},
                    "values": {"mode": "world"}
                },
                {
                    "id": "f_target",
                    "type": "frame",
                    "cache": {"key": "f_target"},
                    "values": {"mode": "world", "x": 100.0, "y": 50.0, "z": 0.0, "rz": 90.0}
                },
                {
                    "id": "id_align",
                    "type": "align",
                    "cache": {"key": "id_align"},
                    "values": {}
                },
                {
                    "id": "tr_align",
                    "type": "align",
                    "cache": {"key": "tr_align"},
                    "values": {"offsetZ": 5.0}
                },
                {
                    "id": "flip_align",
                    "type": "align",
                    "cache": {"key": "flip_align"},
                    "values": {"offsetZ": 10.0, "flip": true}
                }
            ],
            "connections": [
                {"from": "box", "out": "shape", "to": "id_align", "in": "shape"},
                {"from": "f_origin", "out": "plane", "to": "id_align", "in": "from"},
                {"from": "f_origin", "out": "plane", "to": "id_align", "in": "to"},

                {"from": "box", "out": "shape", "to": "tr_align", "in": "shape"},
                {"from": "f_origin", "out": "plane", "to": "tr_align", "in": "from"},
                {"from": "f_target", "out": "plane", "to": "tr_align", "in": "to"},

                {"from": "box", "out": "shape", "to": "flip_align", "in": "shape"},
                {"from": "f_origin", "out": "plane", "to": "flip_align", "in": "to"}
            ]
        }))
        .expect("align request");

        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);

        // 1. Identity align keeps box bounds unchanged: [-5..5, -2..2, -1..1].
        let (lo, hi) = bounds(out.exact_parts.get("id_align").expect("id_align"));
        approx3(lo, [-5.0, -2.0, -1.0], 1.0e-4, "identity min");
        approx3(hi, [5.0, 2.0, 1.0], 1.0e-4, "identity max");

        // 2. Translated + 90 deg Z rotated + offsetZ=5:
        //    length (10) now runs along Y, width (4) along X, centered at (100, 50, 5).
        let (lo, hi) = bounds(out.exact_parts.get("tr_align").expect("tr_align"));
        approx3(lo, [98.0, 45.0, 4.0], 1.0e-4, "translated+rotated min");
        approx3(hi, [102.0, 55.0, 6.0], 1.0e-4, "translated+rotated max");

        // 3. Flipped align: check matrix maps +Z to -Z and origin to (0, 0, 10).
        let from = DatumPlane::world("xy", 0.0).unwrap();
        let to = DatumPlane::world("xy", 0.0).unwrap();
        let flipped = align_frames_affine(from, to, [0.0, 0.0, 10.0], true);
        approx3(flipped.apply_point([0.0, 0.0, 1.0]), [0.0, 0.0, 9.0], 1.0e-9, "flipped +Z");
        approx3(flipped.apply_vector([0.0, 0.0, 1.0]), [0.0, 0.0, -1.0], 1.0e-9, "flipped normal");
        assert!((frame_to_affine(from).determinant() - 1.0).abs() < 1.0e-9);

        let (lo, hi) = bounds(out.exact_parts.get("flip_align").expect("flip_align"));
        approx3(lo, [-5.0, -2.0, 9.0], 1.0e-4, "flipped min");
        approx3(hi, [5.0, 2.0, 11.0], 1.0e-4, "flipped max");
    }
}
