//! Plane: parametric construction plane (offset, tangent on curved faces,
//! angled about an axis, or midplane).
//!
//! Also hosts the shared surface-to-datum helpers used by both `plane` and
//! `axis` so planar and curved face attachment follows one exact math path.

use nodecraft_exact::{Datum, DatumAxis, DatumPlane};
use nodecraft_solidcore::SolidBody;
use nodecraft_solidcore::scx_brep::{Face, FaceSide};
use nodecraft_solidcore::scx_nurbs::Approach;
use nodecraft_solidcore::scx_surface::Surface;
use serde_json::Value;

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_bool, contract_number, contract_text};

/// Registered for the `plane` contract id.
pub(crate) struct Plane;

impl BuiltinNode for Plane {
    fn node_types(&self) -> &'static [&'static str] {
        &["plane"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let mode = node
            .values
            .get("mode")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| contract_text("plane", node.values, "mode").to_ascii_lowercase());
        let plane_name = if mode == "along-path" {
            String::from("xy")
        } else {
            contract_text("plane", node.values, "plane").to_ascii_lowercase()
        };
        // Legacy offset/angle/axialOffset values are still honoured for older
        // documents; new graphs move and rotate planes with Transform.
        let legacy_number = |key: &str| node.values.get(key).and_then(Value::as_f64).unwrap_or(0.0);
        let offset = legacy_number("offset");
        let angle = legacy_number("angle");
        let axial_offset = legacy_number("axialOffset");
        let flip = contract_bool("plane", node.values, "flip");

        let shape_part = ctx.input_part(&["path", "shape"])?;
        let base_part = ctx.input_part(&["base"])?;
        let axis_part = ctx.input_part(&["axis"])?;

        let bodies = match shape_part.as_ref() {
            Some(part) => part.realized_bodies()?,
            None => Vec::new(),
        };
        let base_plane = base_part.as_deref().and_then(Part::datum_plane);
        let input_axis = axis_part.as_deref().and_then(Part::datum_axis);

        let mut datum = match mode.as_str() {
            "face" | "offset" => {
                let picked = resolve_picked_faces(&bodies, node.values)?;
                let mut base = if let Some(&(body_idx, face_idx, hint)) = picked.first() {
                    let face = face_at(&bodies, body_idx, face_idx)?;
                    plane_from_face(face, hint, 0.0, 0.0)?
                } else if let Some(plane) = base_plane {
                    plane
                } else {
                    DatumPlane::world(&plane_name, 0.0)
                        .ok_or_else(|| format!("Plane: unknown world plane {plane_name:?}"))?
                };
                base.origin = add3(base.origin, scale3(base.normal, offset));
                base
            }
            "tangent" => {
                if bodies.is_empty() {
                    return Err(
                        "Tangent Plane requires a shape input with a face to attach to.".into()
                    );
                }
                let picked = resolve_picked_faces(&bodies, node.values)?;
                let (body_idx, face_idx, hint) = if let Some(&first) = picked.first() {
                    first
                } else {
                    first_curved_or_any_face(&bodies)
                        .ok_or_else(|| "Tangent Plane: input shape has no faces.".to_owned())?
                };
                let face = face_at(&bodies, body_idx, face_idx)?;
                let mut plane = plane_from_face(face, hint, angle, axial_offset)?;
                plane.origin = add3(plane.origin, scale3(plane.normal, offset));
                plane
            }
            "angle" => {
                let picked = resolve_picked_faces(&bodies, node.values)?;
                let base = if let Some(&(body_idx, face_idx, hint)) = picked.first() {
                    let face = face_at(&bodies, body_idx, face_idx)?;
                    plane_from_face(face, hint, 0.0, 0.0)?
                } else if let Some(plane) = base_plane {
                    plane
                } else {
                    DatumPlane::world(&plane_name, 0.0)
                        .ok_or_else(|| format!("Plane: unknown world plane {plane_name:?}"))?
                };
                let axis = input_axis.unwrap_or(DatumAxis { origin: base.origin, dir: base.x });
                let mut rotated = rotate_plane_about_axis(base, axis, angle.to_radians())?;
                rotated.origin = add3(rotated.origin, scale3(rotated.normal, offset));
                rotated
            }
            "midplane" => {
                let picked = resolve_picked_faces(&bodies, node.values)?;
                let (pa, pb) = if picked.len() >= 2 {
                    let fa = face_at(&bodies, picked[0].0, picked[0].1)?;
                    let fb = face_at(&bodies, picked[1].0, picked[1].1)?;
                    (
                        plane_from_face(fa, picked[0].2, 0.0, 0.0)?,
                        plane_from_face(fb, picked[1].2, 0.0, 0.0)?,
                    )
                } else if let (Some(base), Some(&(body_idx, face_idx, hint))) =
                    (base_plane, picked.first())
                {
                    let face = face_at(&bodies, body_idx, face_idx)?;
                    (base, plane_from_face(face, hint, 0.0, 0.0)?)
                } else if let Some(base) = base_plane {
                    let world = DatumPlane::world(&plane_name, 0.0)
                        .ok_or_else(|| format!("Plane: unknown world plane {plane_name:?}"))?;
                    (base, world)
                } else {
                    return Err(
                        "Midplane requires two selected faces on shape, or a base plane input."
                            .into(),
                    );
                };
                let mut mid = midplane_between(pa, pb)?;
                mid.origin = add3(mid.origin, scale3(mid.normal, offset));
                mid
            }
            "along-path" => {
                let distance = contract_number("plane", node.values, "distance").clamp(0.0, 1.0);
                let path = shape_part.as_deref();
                let Some(path) = path.and_then(|part| super::first_curve("Plane", part, ctx))
                else {
                    return Err(
                        "Plane on Path requires a sketch, spline, or helix path wired to shape."
                            .into(),
                    );
                };
                let (mut plane, _) = super::sweep::path_frame_at(&path, distance)?;
                if offset.abs() > 1.0e-12 {
                    plane.origin = add3(plane.origin, scale3(plane.normal, offset));
                }
                plane
            }
            other => return Err(format!("Plane: unknown mode {other:?}")),
        };

        if flip {
            datum = datum.flipped();
        }
        Ok(Part::from_datum(Datum::Plane(datum)))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["base", "shape"]).map(|link| link.from.clone())
    }
}

/// Resolve saved `faces` entries into `(body_index, face_index, optional_hit_point)`.
pub(crate) fn resolve_picked_faces(
    bodies: &[SolidBody],
    values: &Value,
) -> Result<Vec<(usize, usize, Option<[f64; 3]>)>, String> {
    let refs = crate::face_ref::parse_face_references(values)?;
    if refs.is_empty() {
        return Ok(Vec::new());
    }
    let body_faces: Vec<usize> = bodies.iter().map(|b| b.brep().faces().count()).collect();
    let resolved = crate::face_ref::resolve_face_references(&refs, &body_faces)?;

    let raw_centers: Vec<Option<[f64; 3]>> = values
        .get("faces")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .map(|entry| {
                    let c = entry.get("center")?.as_array()?;
                    if c.len() == 3 {
                        Some([c[0].as_f64()?, c[1].as_f64()?, c[2].as_f64()?])
                    } else {
                        None
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let mut out = Vec::new();
    for (ref_idx, face_ref) in refs.iter().enumerate() {
        let center = raw_centers.get(ref_idx).copied().flatten();
        match face_ref.body {
            Some(body_idx) => {
                if resolved.get(body_idx).is_some_and(|list| list.contains(&face_ref.face)) {
                    out.push((body_idx, face_ref.face, center));
                }
            }
            None => {
                for (body_idx, list) in resolved.iter().enumerate() {
                    if list.contains(&face_ref.face) {
                        out.push((body_idx, face_ref.face, center));
                        break;
                    }
                }
            }
        }
    }
    Ok(out)
}

pub(crate) fn face_at(
    bodies: &[SolidBody],
    body_idx: usize,
    face_idx: usize,
) -> Result<Face<'_>, String> {
    let body =
        bodies.get(body_idx).ok_or_else(|| format!("Body index {body_idx} is out of range."))?;
    body.brep()
        .faces()
        .nth(face_idx)
        .ok_or_else(|| format!("Face index {face_idx} is out of range on body {body_idx}."))
}

fn face_outward_sense(face: Face<'_>) -> f64 {
    let front_solid = face.shell(FaceSide::Front).region().is_solid();
    let back_solid = face.shell(FaceSide::Back).region().is_solid();
    if front_solid && !back_solid { -1.0 } else { 1.0 }
}

pub(super) fn face_loop_centroid(face: Face<'_>) -> Option<[f64; 3]> {
    let mut sum = [0.0; 3];
    let mut count = 0usize;
    for face_loop in face.loops() {
        for edge_use in face_loop.uses() {
            let a = p3(edge_use.edge().start().point());
            let b = p3(edge_use.edge().end().point());
            sum[0] += (a[0] + b[0]) * 0.5;
            sum[1] += (a[1] + b[1]) * 0.5;
            sum[2] += (a[2] + b[2]) * 0.5;
            count += 1;
        }
        if count > 0 {
            break;
        }
    }
    (count > 0).then(|| [sum[0] / count as f64, sum[1] / count as f64, sum[2] / count as f64])
}

pub(crate) fn first_curved_or_any_face(
    bodies: &[SolidBody],
) -> Option<(usize, usize, Option<[f64; 3]>)> {
    let mut fallback = None;
    for (bi, body) in bodies.iter().enumerate() {
        for (fi, face) in body.brep().faces().enumerate() {
            if fallback.is_none() {
                fallback = Some((bi, fi, None));
            }
            if matches!(
                face.surface(),
                Surface::Cylinder(_) | Surface::Cone(_) | Surface::Sphere(_) | Surface::Torus(_)
            ) {
                return Some((bi, fi, None));
            }
        }
    }
    fallback
}

/// Evaluate an exact surface point, outward unit normal, and optional X tangent
/// on any planar or curved B-rep face.
///
/// For curved surfaces of revolution (`Cylinder`, `Cone`, `Torus`, `Sphere`),
/// `hint` (e.g. viewport pick point) seeds the base angular/axial position and
/// `angle_deg` / `axial_offset` parametrically slide the attachment along the
/// surface.
pub(crate) fn surface_point_and_normal(
    face: Face<'_>,
    hint: Option<[f64; 3]>,
    angle_deg: f64,
    axial_offset: f64,
) -> Result<([f64; 3], [f64; 3], Option<[f64; 3]>), String> {
    let sense = face_outward_sense(face);
    let angle_rad = angle_deg.to_radians();
    match face.surface() {
        Surface::Plane(plane) => {
            let f = plane.frame();
            let o = p3(f.origin());
            let x = v3(f.x().as_vec());
            let n = scale3(v3(f.z().as_vec()), sense);
            let p = match hint {
                Some(h) => {
                    let d = dot3(sub3(h, o), n);
                    sub3(h, scale3(n, d))
                }
                None => face_loop_centroid(face).unwrap_or(o),
            };
            Ok((p, n, Some(x)))
        }
        Surface::Cylinder(cyl) => {
            let f = cyl.frame();
            let o = p3(f.origin());
            let axis = v3(f.z().as_vec());
            let rx = v3(f.x().as_vec());
            let ry = v3(f.y().as_vec());
            let r = cyl.radius().mm();

            let (base_theta, base_h) = match hint {
                Some(h) => {
                    let w = sub3(h, o);
                    let axial = dot3(w, axis);
                    let radial = sub3(w, scale3(axis, axial));
                    let theta = dot3(radial, ry).atan2(dot3(radial, rx));
                    (theta, axial)
                }
                None => {
                    let axial = face_loop_centroid(face).map_or(0.0, |c| dot3(sub3(c, o), axis));
                    (0.0, axial)
                }
            };
            let theta = base_theta + angle_rad;
            let h = base_h + axial_offset;
            let rad = add3(scale3(rx, theta.cos()), scale3(ry, theta.sin()));
            let p = add3(add3(o, scale3(axis, h)), scale3(rad, r));
            let n = scale3(rad, sense);
            Ok((p, n, Some(axis)))
        }
        Surface::Cone(cone) => {
            let f = cone.frame();
            let o = p3(f.origin());
            let axis = v3(f.z().as_vec());
            let rx = v3(f.x().as_vec());
            let ry = v3(f.y().as_vec());
            let r0 = cone.radius().mm();
            let half_angle = cone.half_angle();

            let (base_theta, base_h) = match hint {
                Some(h) => {
                    let w = sub3(h, o);
                    let axial = dot3(w, axis);
                    let radial = sub3(w, scale3(axis, axial));
                    let theta = dot3(radial, ry).atan2(dot3(radial, rx));
                    (theta, axial)
                }
                None => {
                    let axial = face_loop_centroid(face).map_or(0.0, |c| dot3(sub3(c, o), axis));
                    (0.0, axial)
                }
            };
            let theta = base_theta + angle_rad;
            let h = base_h + axial_offset;
            let r = (r0 + h * half_angle.tan()).max(0.0);
            let rad = add3(scale3(rx, theta.cos()), scale3(ry, theta.sin()));
            let p = add3(add3(o, scale3(axis, h)), scale3(rad, r));
            let raw_n = sub3(scale3(rad, half_angle.cos()), scale3(axis, half_angle.sin()));
            let n = scale3(normalize3(raw_n).ok_or("Degenerate cone normal")?, sense);
            let generator = add3(scale3(axis, half_angle.cos()), scale3(rad, half_angle.sin()));
            Ok((p, n, Some(generator)))
        }
        Surface::Sphere(sphere) => {
            let f = sphere.frame();
            let center = p3(f.origin());
            let axis = v3(f.z().as_vec());
            let rx = v3(f.x().as_vec());
            let ry = v3(f.y().as_vec());
            let r = sphere.radius().mm();

            let (base_lon, base_lat) = match hint {
                Some(h) => {
                    let w = normalize3(sub3(h, center)).unwrap_or(rx);
                    let z = dot3(w, axis).clamp(-1.0, 1.0);
                    let lon = dot3(w, ry).atan2(dot3(w, rx));
                    (lon, z.asin())
                }
                None => (0.0, 0.0),
            };
            let lon = base_lon + angle_rad;
            let lat = (base_lat + axial_offset.to_radians())
                .clamp(-std::f64::consts::FRAC_PI_2 + 1.0e-4, std::f64::consts::FRAC_PI_2 - 1.0e-4);
            let horiz = add3(scale3(rx, lon.cos()), scale3(ry, lon.sin()));
            let rad = add3(scale3(horiz, lat.cos()), scale3(axis, lat.sin()));
            let p = add3(center, scale3(rad, r));
            let n = scale3(rad, sense);
            Ok((p, n, Some(axis)))
        }
        Surface::Torus(torus) => {
            let f = torus.frame();
            let center = p3(f.origin());
            let axis = v3(f.z().as_vec());
            let rx = v3(f.x().as_vec());
            let ry = v3(f.y().as_vec());
            let major = torus.major().mm();
            let minor = torus.minor().mm();

            let (base_u, base_v) = match hint {
                Some(h) => {
                    let w = sub3(h, center);
                    let u = dot3(w, ry).atan2(dot3(w, rx));
                    let rad = add3(scale3(rx, u.cos()), scale3(ry, u.sin()));
                    let tube = add3(center, scale3(rad, major));
                    let rel = sub3(h, tube);
                    let v = dot3(rel, axis).atan2(dot3(rel, rad));
                    (u, v)
                }
                None => (0.0, 0.0),
            };
            let u = base_u + angle_rad;
            let v = base_v + axial_offset.to_radians();
            let rad = add3(scale3(rx, u.cos()), scale3(ry, u.sin()));
            let tube = add3(center, scale3(rad, major));
            let minor_n = add3(scale3(rad, v.cos()), scale3(axis, v.sin()));
            let p = add3(tube, scale3(minor_n, minor));
            let n = scale3(minor_n, sense);
            Ok((p, n, Some(axis)))
        }
        other => {
            // Freeform / NURBS face fallback: evaluate at mid-parameter.
            let uv = nodecraft_solidcore::scx_num::vector2d::Point2::new(0.5, 0.5);
            let p = p3(other.point(uv));
            let n = other
                .normal(uv, [Approach::Above; 2])
                .map(|u| scale3(v3(u.as_vec()), sense))
                .ok_or_else(|| "Could not evaluate normal on freeform face.".to_owned())?;
            Ok((p, n, None))
        }
    }
}

/// Build a [`DatumPlane`] attached to `face` (planar or curved).
pub(crate) fn plane_from_face(
    face: Face<'_>,
    hint: Option<[f64; 3]>,
    angle_deg: f64,
    axial_offset: f64,
) -> Result<DatumPlane, String> {
    let (point, normal, x_hint) = surface_point_and_normal(face, hint, angle_deg, axial_offset)?;
    DatumPlane::from_normal_and_x(point, normal, x_hint)
        .ok_or_else(|| "Degenerate plane frame on selected face.".to_owned())
}

/// Extract the exact revolution / normal axis of a face (`Cylinder`, `Cone`,
/// `Torus`, or `Plane`).
pub(crate) fn surface_revolution_axis(face: Face<'_>) -> Result<DatumAxis, String> {
    match face.surface() {
        Surface::Cylinder(c) => DatumAxis::new(p3(c.frame().origin()), v3(c.frame().z().as_vec()))
            .ok_or_else(|| "Degenerate cylinder axis.".to_owned()),
        Surface::Cone(c) => DatumAxis::new(p3(c.frame().origin()), v3(c.frame().z().as_vec()))
            .ok_or_else(|| "Degenerate cone axis.".to_owned()),
        Surface::Torus(t) => DatumAxis::new(p3(t.frame().origin()), v3(t.frame().z().as_vec()))
            .ok_or_else(|| "Degenerate torus axis.".to_owned()),
        Surface::Plane(p) => {
            let sense = face_outward_sense(face);
            DatumAxis::new(p3(p.frame().origin()), scale3(v3(p.frame().z().as_vec()), sense))
                .ok_or_else(|| "Degenerate plane normal axis.".to_owned())
        }
        _ => Err(
            "Selected face has no revolution axis; pick a cylinder, cone, torus, or planar face."
                .into(),
        ),
    }
}

/// Intersection line of two non-parallel planes.
pub(crate) fn plane_plane_intersection(a: DatumPlane, b: DatumPlane) -> Result<DatumAxis, String> {
    let d = cross3(a.normal, b.normal);
    let l2 = dot3(d, d);
    if l2 < 1.0e-14 {
        return Err("The two planes are parallel and do not intersect.".into());
    }
    let h1 = dot3(a.normal, a.origin);
    let h2 = dot3(b.normal, b.origin);
    let o =
        scale3(add3(scale3(cross3(b.normal, d), h1), scale3(cross3(d, a.normal), h2)), 1.0 / l2);
    DatumAxis::new(o, d).ok_or_else(|| "Degenerate plane intersection axis.".to_owned())
}

fn midplane_between(a: DatumPlane, b: DatumPlane) -> Result<DatumPlane, String> {
    let cross = cross3(a.normal, b.normal);
    if dot3(cross, cross).sqrt() < 1.0e-9 {
        // Parallel planes: halfway between, keeping `a`'s orientation.
        let dist = dot3(sub3(b.origin, a.origin), a.normal) * 0.5;
        return Ok(DatumPlane { origin: add3(a.origin, scale3(a.normal, dist)), ..a });
    }
    let line = plane_plane_intersection(a, b)?;
    // Bisector normal of the two plane normals.
    let bisector = normalize3(add3(a.normal, b.normal))
        .or_else(|| normalize3(sub3(a.normal, b.normal)))
        .ok_or_else(|| "Degenerate midplane normal.".to_owned())?;
    DatumPlane::from_normal_and_x(line.origin, bisector, Some(line.dir))
        .ok_or_else(|| "Degenerate midplane frame.".to_owned())
}

fn rotate_plane_about_axis(
    plane: DatumPlane,
    axis: DatumAxis,
    radians: f64,
) -> Result<DatumPlane, String> {
    let origin = rotate_point(plane.origin, axis.origin, axis.dir, radians);
    let x = rotate_vec(plane.x, axis.dir, radians);
    let normal = rotate_vec(plane.normal, axis.dir, radians);
    DatumPlane::from_normal_and_x(origin, normal, Some(x))
        .ok_or_else(|| "Degenerate rotated plane.".to_owned())
}

fn rotate_vec(v: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let k_dot_v = dot3(axis, v);
    let k_cross_v = cross3(axis, v);
    [
        v[0] * c + k_cross_v[0] * s + axis[0] * k_dot_v * (1.0 - c),
        v[1] * c + k_cross_v[1] * s + axis[1] * k_dot_v * (1.0 - c),
        v[2] * c + k_cross_v[2] * s + axis[2] * k_dot_v * (1.0 - c),
    ]
}

fn rotate_point(p: [f64; 3], origin: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    add3(origin, rotate_vec(sub3(p, origin), axis, angle))
}

#[inline]
pub(crate) fn p3(p: nodecraft_solidcore::scx_num::vector3d::Point3) -> [f64; 3] {
    [p.x, p.y, p.z]
}

#[inline]
pub(crate) fn v3(v: nodecraft_solidcore::scx_num::vector3d::Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
pub(crate) fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = dot3(v, v).sqrt();
    if !(len > 1.0e-12) || !len.is_finite() {
        return None;
    }
    Some([v[0] / len, v[1] / len, v[2] / len])
}

#[cfg(test)]
mod tests {
    use nodecraft_exact::Datum;
    use nodecraft_protocol::Request;

    #[test]
    fn offset_world_plane_and_flip() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["p"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [{
                "id": "p",
                "type": "plane",
                "cache": {"key": "p"},
                "values": {"mode": "offset", "plane": "xy", "offset": 15.0, "flip": true}
            }],
            "connections": []
        }))
        .expect("request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let part = out.exact_parts.get("p").expect("plane exact part");
        let Some(Datum::Plane(plane)) = part.datums.first().copied() else {
            panic!("expected datum plane");
        };
        assert!((plane.origin[2] - 15.0).abs() < 1.0e-9);
        assert!((plane.normal[2] - (-1.0)).abs() < 1.0e-9);
    }

    #[test]
    fn tangent_plane_sticks_to_curved_cylinder_face_at_angle() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["p"],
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
                    "id": "p",
                    "type": "plane",
                    "cache": {"key": "p"},
                    "values": {"mode": "tangent", "angle": 90.0, "axialOffset": 5.0}
                }
            ],
            "connections": [
                {"from": "cyl", "to": "p", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let part = out.exact_parts.get("p").expect("tangent plane");
        let Some(Datum::Plane(plane)) = part.datums.first().copied() else {
            panic!("expected datum plane");
        };
        let radial_dist = (plane.origin[0].powi(2) + plane.origin[1].powi(2)).sqrt();
        assert!(
            (radial_dist - 10.0).abs() < 1.0e-6,
            "tangent origin on radius 10: {:?}",
            plane.origin
        );
        assert!(
            plane.normal[2].abs() < 1.0e-6,
            "cylinder normal is horizontal: {:?}",
            plane.normal
        );
    }

    #[test]
    fn midplane_between_base_and_world_plane() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["mid"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "top",
                    "type": "plane",
                    "cache": {"key": "top"},
                    "values": {"mode": "offset", "plane": "xy", "offset": 20.0}
                },
                {
                    "id": "mid",
                    "type": "plane",
                    "cache": {"key": "mid"},
                    "values": {"mode": "midplane", "plane": "xy"}
                }
            ],
            "connections": [
                {"from": "top", "to": "mid", "in": "base", "out": "plane"}
            ]
        }))
        .expect("request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let Some(Datum::Plane(plane)) =
            out.exact_parts.get("mid").and_then(|p| p.datums.first()).copied()
        else {
            panic!("expected midplane");
        };
        assert!((plane.origin[2] - 10.0).abs() < 1.0e-9, "midplane z=10, got {:?}", plane.origin);
    }

    #[test]
    fn plane_sketch_translate_extrude_chain_places_solid() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["ext"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "p",
                    "type": "plane",
                    "cache": {"key": "p"},
                    "values": {"mode": "offset", "plane": "yz", "offset": 10.0}
                },
                {
                    "id": "s",
                    "type": "sketch",
                    "cache": {"key": "s"},
                    "values": {
                        "sketch": {
                            "constraints": [],
                            "curves": [
                                {"centerline": false, "construction": false, "id": "c1", "infinite": false, "kind": {"c": 0, "r": 5.0, "type": "circle"}}
                            ],
                            "points": [
                                {"fixed": true, "id": "origin", "pos": {"x": 0.0, "y": 0.0}}
                            ],
                            "view": {"hide_constraints": false, "hide_construction": false, "hide_dimensions": false, "hide_points": false, "hide_projected": false, "no_snap": false, "slice": false, "three_d": false}
                        }
                    }
                },
                {
                    "id": "t",
                    "type": "translate",
                    "cache": {"key": "t"},
                    "values": {"x": 7.0, "y": 0.0, "z": 3.0}
                },
                {
                    "id": "ext",
                    "type": "extrude",
                    "cache": {"key": "ext"},
                    "values": {"amount": 12.0, "operation": "new"}
                }
            ],
            "connections": [
                {"from": "p", "to": "s", "in": "plane", "out": "plane"},
                {"from": "s", "to": "t", "in": "shape", "out": "sketch"},
                {"from": "t", "to": "ext", "in": "profile", "out": "shape"}
            ]
        }))
        .expect("request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let ext = out.exact_parts.get("ext").expect("extrude exact part");
        assert_eq!(ext.bodies.len(), 1);
        let (lo, hi) = ext.bodies[0].brep.bounds().expect("bounds");
        assert!((lo[0] - 17.0).abs() < 1.0e-4, "expected min x=17, got {lo:?}");
        assert!((hi[0] - 29.0).abs() < 1.0e-4, "expected max x=29, got {hi:?}");
        assert!((lo[2] - (-2.0)).abs() < 1.0e-4, "expected min z=-2, got {lo:?}");
        assert!((hi[2] - 8.0).abs() < 1.0e-4, "expected max z=8, got {hi:?}");
    }

    #[test]
    fn plane_along_path_evaluates_frame_at_arc_fraction() {
        for (distance, expected_x) in [(0.0, 0.0), (0.5, 20.0), (1.0, 40.0)] {
            let req: nodecraft_protocol::Request = serde_json::from_value(serde_json::json!({
                "requestId": 1,
                "targets": ["p"],
                "meshTargets": [],
                "binaryMesh": false,
                "nodes": [
                    {
                        "id": "path",
                        "type": "spline",
                        "cache": {"key": "path"},
                        "values": {"points": [[0.0, 0.0], [40.0, 0.0]]}
                    },
                    {
                        "id": "p",
                        "type": "plane",
                        "cache": {"key": "p"},
                        "values": {"mode": "along-path", "distance": distance}
                    }
                ],
                "connections": [
                    {"from": "path", "to": "p", "in": "shape", "out": "sketch"}
                ]
            }))
            .expect("request");
            let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
            assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
            let plane = out
                .exact_parts
                .get("p")
                .and_then(|part| part.datums.first())
                .and_then(|d| match d {
                    Datum::Plane(p) => Some(*p),
                    _ => None,
                })
                .expect("plane datum");
            assert!(
                (plane.origin[0] - expected_x).abs() < 1.0e-3,
                "at distance={distance}, expected x={expected_x}, got {:?}",
                plane.origin
            );
            assert!(
                (plane.normal[0] - 1.0).abs() < 1.0e-3,
                "expected tangent normal along +X, got {:?}",
                plane.normal
            );
        }
    }

    #[test]
    fn spline_to_plane_along_path_to_empty_sketch_evaluates_cleanly() {
        let req: nodecraft_protocol::Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["plane", "sketch"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "spline",
                    "type": "spline",
                    "cache": {"key": "spline"},
                    "values": {
                        "control": false,
                        "degree": 3,
                        "periodic": false,
                        "points": [
                            {"x": -80.0, "y": 0.0},
                            {"x": -25.0, "y": 45.0},
                            {"x": 25.0, "y": -45.0},
                            {"x": 80.0, "y": 0.0}
                        ]
                    }
                },
                {
                    "id": "plane",
                    "type": "plane",
                    "cache": {"key": "plane"},
                    "values": {
                        "distance": 0.3083576533197672,
                        "mode": "along-path"
                    }
                },
                {
                    "id": "sketch",
                    "type": "sketch",
                    "cache": {"key": "sketch"},
                    "values": {}
                }
            ],
            "connections": [
                {"from": "spline", "to": "plane", "in": "shape", "out": "sketch"},
                {"from": "plane", "to": "sketch", "in": "plane", "out": "shape"}
            ]
        }))
        .expect("request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let plane = out
            .exact_parts
            .get("plane")
            .and_then(|part| part.datums.first())
            .and_then(|d| match d {
                Datum::Plane(p) => Some(*p),
                _ => None,
            })
            .expect("plane datum");
        assert!(plane.origin[0].is_finite() && plane.normal[0].is_finite());
        assert!(out.exact_parts.contains_key("sketch"));
    }
}
