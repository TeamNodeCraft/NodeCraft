//! Pure B-rep topological queries (face normal, edge orientation, edge concavity)
//! shared by PartDown 2 selectors and `scx_host`.

use nodecraft_solidcore::Brep;
use scx_brep::{Edge, EdgeId, EdgeShape, Face, FaceId, FaceSide};
use scx_curve::Curve;
use scx_num::frame::Sense;
use scx_surface::Surface;

const ORIENTATION_TOL_DEG: f64 = 5.0;
const CONVEXITY_EPS: f64 = 1.0e-3;

/// Select edge IDs by 0-based ordinal in `brep.edges()` order.
pub fn select_edges_by_ordinals(brep: &Brep, ordinals: &[usize]) -> Result<Vec<EdgeId>, String> {
    let all: Vec<EdgeId> = brep.edges().map(|e| e.id()).collect();
    let mut out = Vec::with_capacity(ordinals.len());
    for &ordinal in ordinals {
        let edge = *all.get(ordinal).ok_or_else(|| {
            format!("edge ordinal {ordinal} is out of range; the B-rep has {} edges", all.len())
        })?;
        if !out.contains(&edge) {
            out.push(edge);
        }
    }
    if out.is_empty() {
        return Err("no edge ordinals were given".into());
    }
    Ok(out)
}

/// Query face ordinals whose outward normal aligns with `target` within `tol_deg`.
#[must_use]
pub fn query_faces_by_normal(brep: &Brep, target: [f64; 3], tol_deg: f64) -> Vec<usize> {
    let cos_limit = tol_deg.clamp(0.0, 180.0).to_radians().cos() - 1.0e-9;
    brep.faces()
        .enumerate()
        .filter_map(|(idx, face)| {
            let normal = face_outward_normal(&face, None)?;
            (dot3(normal, target) >= cos_limit).then_some(idx)
        })
        .collect()
}

/// Query edge ordinals matching a topological filter (`concave`, `convex`,
/// `vertical`, `horizontal`, `circular`, `all`).
#[must_use]
pub fn query_edges_by_mode(brep: &Brep, mode: &str) -> Vec<usize> {
    let cos_limit = ORIENTATION_TOL_DEG.to_radians().cos();
    let sin_limit = ORIENTATION_TOL_DEG.to_radians().sin();
    match mode {
        "all" => (0..brep.edges().len()).collect(),
        "circular" => brep
            .edges()
            .enumerate()
            .filter(|(_, edge)| {
                matches!(edge.shape(), EdgeShape::Curve { curve: Curve::Circle(_), .. })
            })
            .map(|(idx, _)| idx)
            .collect(),
        "vertical" => brep
            .edges()
            .enumerate()
            .filter(|(_, edge)| is_vertical_edge(edge, cos_limit))
            .map(|(idx, _)| idx)
            .collect(),
        "horizontal" => brep
            .edges()
            .enumerate()
            .filter(|(_, edge)| is_horizontal_edge(edge, sin_limit, cos_limit))
            .map(|(idx, _)| idx)
            .collect(),
        "concave" | "convex" => {
            let want_concave = mode == "concave";
            brep.edges()
                .enumerate()
                .filter(|(_, edge)| {
                    edge_concavity_sign(brep, edge).is_some_and(|s| {
                        if want_concave { s > CONVEXITY_EPS } else { s < -CONVEXITY_EPS }
                    })
                })
                .map(|(idx, _)| idx)
                .collect()
        }
        _ => Vec::new(),
    }
}

fn face_outward_sense(face: &Face<'_>) -> f64 {
    let front_solid = face.shell(FaceSide::Front).region().is_solid();
    let back_solid = face.shell(FaceSide::Back).region().is_solid();
    if front_solid && !back_solid { -1.0 } else { 1.0 }
}

fn face_outward_normal(face: &Face<'_>, point: Option<[f64; 3]>) -> Option<[f64; 3]> {
    let sign = face_outward_sense(face);
    match face.surface() {
        Surface::Plane(plane) => {
            let n = plane.frame().z().as_vec();
            normalize3([n.x * sign, n.y * sign, n.z * sign])
        }
        Surface::Cylinder(cyl) => {
            let p = point?;
            let f = cyl.frame();
            let o = f.origin();
            let z = f.z().as_vec();
            let v = [p[0] - o.x, p[1] - o.y, p[2] - o.z];
            let proj = dot3(v, [z.x, z.y, z.z]);
            let radial = [v[0] - proj * z.x, v[1] - proj * z.y, v[2] - proj * z.z];
            normalize3([radial[0] * sign, radial[1] * sign, radial[2] * sign])
        }
        _ => None,
    }
}

fn is_vertical_edge(edge: &Edge<'_>, cos_limit: f64) -> bool {
    match edge.shape() {
        EdgeShape::Curve { curve: Curve::Line(_), interval } => {
            let p0 = curve_point(edge, interval.min());
            let p1 = curve_point(edge, interval.max());
            normalize3(sub3(p1, p0)).is_some_and(|dir| dir[2].abs() >= cos_limit)
        }
        _ => false,
    }
}

fn is_horizontal_edge(edge: &Edge<'_>, sin_limit: f64, cos_limit: f64) -> bool {
    match edge.shape() {
        EdgeShape::Curve { curve: Curve::Line(_), interval } => {
            let p0 = curve_point(edge, interval.min());
            let p1 = curve_point(edge, interval.max());
            normalize3(sub3(p1, p0)).is_some_and(|dir| dir[2].abs() <= sin_limit)
        }
        EdgeShape::Curve { curve: Curve::Circle(circle), .. } => {
            circle.frame().z().as_vec().z.abs() >= cos_limit
        }
        EdgeShape::Curve { curve, interval } => {
            let t0 = interval.min();
            let t1 = interval.max();
            let mut min_z = f64::INFINITY;
            let mut max_z = f64::NEG_INFINITY;
            let mut prev = curve.point(t0);
            let mut length = 0.0_f64;
            min_z = min_z.min(prev.z);
            max_z = max_z.max(prev.z);
            for i in 1..=8 {
                let t = t0 + (t1 - t0) * (i as f64 / 8.0);
                let p = curve.point(t);
                min_z = min_z.min(p.z);
                max_z = max_z.max(p.z);
                length += length3([p.x - prev.x, p.y - prev.y, p.z - prev.z]);
                prev = p;
            }
            length > 1.0e-9 && (max_z - min_z) <= sin_limit * length
        }
        EdgeShape::Collapsed => false,
    }
}

fn edge_concavity_sign(brep: &Brep, edge: &Edge<'_>) -> Option<f64> {
    let mut distinct_faces: Vec<FaceId> = Vec::with_capacity(2);
    for fin in edge.fins() {
        if !distinct_faces.contains(&fin.face) {
            distinct_faces.push(fin.face);
        }
    }
    if distinct_faces.len() != 2 {
        return None;
    }

    let face_a = brep.face(distinct_faces[0])?;
    let face_b = brep.face(distinct_faces[1])?;

    let EdgeShape::Curve { curve, interval } = edge.shape() else {
        return None;
    };
    let t0 = interval.min();
    let t1 = interval.max();
    let t_mid = 0.5 * (t0 + t1);
    let dt = (t1 - t0) * 1.0e-4;
    if !(dt > 0.0) {
        return None;
    }
    let pm = curve.point(t_mid);
    let mid = [pm.x, pm.y, pm.z];
    let pa = curve.point((t_mid - dt).max(t0));
    let pb = curve.point((t_mid + dt).min(t1));
    let forward_tangent = normalize3([pb.x - pa.x, pb.y - pa.y, pb.z - pa.z])?;

    let sense_in_a = edge_sense_in_face(face_a, edge.id())?;
    let loop_tangent = match sense_in_a {
        Sense::Forward => forward_tangent,
        Sense::Reversed => [-forward_tangent[0], -forward_tangent[1], -forward_tangent[2]],
    };

    let outward_a = face_outward_normal(&face_a, Some(mid))?;
    let outward_b = face_outward_normal(&face_b, Some(mid))?;

    let sense_a = face_outward_sense(&face_a);
    let raw_n_a = [outward_a[0] * sense_a, outward_a[1] * sense_a, outward_a[2] * sense_a];
    let into_a = normalize3(cross3(raw_n_a, loop_tangent))?;

    Some(dot3(into_a, outward_b))
}

fn edge_sense_in_face(face: Face<'_>, target: EdgeId) -> Option<Sense> {
    for face_loop in face.loops() {
        for edge_use in face_loop.uses() {
            if edge_use.edge().id() == target {
                return Some(edge_use.sense());
            }
        }
    }
    None
}

fn curve_point(edge: &Edge<'_>, t: f64) -> [f64; 3] {
    match edge.shape() {
        EdgeShape::Curve { curve, .. } => {
            let p = curve.point(t);
            [p.x, p.y, p.z]
        }
        EdgeShape::Collapsed => {
            let p = edge.start().point();
            [p.x, p.y, p.z]
        }
    }
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn length3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let l = length3(v);
    (l > 1.0e-12).then(|| [v[0] / l, v[1] / l, v[2] / l])
}
