//! Select Faces and Select Edges: parametric topological queries on a B-rep
//! (by normal, surface kind, area, elevation, concavity, orientation, or
//! circular radius) that pass the input Part through unchanged.

use std::collections::BTreeMap;

use nodecraft_solidcore::Brep;
use nodecraft_solidcore::scx_brep::{Edge, EdgeId, EdgeShape, Face, FaceId, FaceSide};
use nodecraft_solidcore::scx_curve::Curve;
use nodecraft_solidcore::scx_num::frame::Sense;
use nodecraft_solidcore::scx_surface::Surface;

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex};

/// Tolerance (mm) for grouping co-elevational faces/edges in `topmost` and
/// `bottommost` queries.
const ELEVATION_TIE_TOL_MM: f64 = 1.0e-4;

/// Angle threshold (degrees) for `vertical` / `horizontal` edge classification.
const ORIENTATION_TOL_DEG: f64 = 5.0;

/// Dihedral convexity dot-product deadband to skip smooth/tangent edges.
const CONVEXITY_EPS: f64 = 1.0e-3;

/// Registered for the `selectfaces` contract id.
pub(crate) struct SelectFaces;

/// Registered for the `selectedges` contract id.
pub(crate) struct SelectEdges;

/// Query face ordinals on `brep` according to `selectfaces` contract fields:
/// `mode` (`normal`, `surface`, `topmost`, `bottommost`, `largest`, `smallest`),
/// `axis` (`+z`, `-z`, `+x`, `-x`, `+y`, `-y`), `surface` (`planar`,
/// `cylindrical`, `conical`, `toroidal`, `spherical`), and `tolerance` (deg).
pub(crate) fn query_faces(brep: &Brep, values: &serde_json::Value) -> Vec<usize> {
    let mode = nodecraft_node_contract::resolve_choice_value("selectfaces", values, "mode")
        .unwrap_or("normal");

    match mode {
        "normal" => {
            let axis = nodecraft_node_contract::resolve_choice_value("selectfaces", values, "axis")
                .unwrap_or("+z");
            let target = match axis {
                "+z" => [0.0, 0.0, 1.0],
                "-z" => [0.0, 0.0, -1.0],
                "+x" => [1.0, 0.0, 0.0],
                "-x" => [-1.0, 0.0, 0.0],
                "+y" => [0.0, 1.0, 0.0],
                "-y" => [0.0, -1.0, 0.0],
                _ => [0.0, 0.0, 1.0],
            };
            let tol_deg =
                crate::contract_number("selectfaces", values, "tolerance").clamp(0.0, 180.0);
            let cos_limit = tol_deg.to_radians().cos() - 1.0e-9;
            brep.faces()
                .enumerate()
                .filter_map(|(idx, face)| {
                    let (_, normal, _) =
                        super::plane::surface_point_and_normal(face, None, 0.0, 0.0).ok()?;
                    (dot3(normal, target) >= cos_limit).then_some(idx)
                })
                .collect()
        }
        "surface" => {
            let surface =
                nodecraft_node_contract::resolve_choice_value("selectfaces", values, "surface")
                    .unwrap_or("planar");
            brep.faces()
                .enumerate()
                .filter_map(|(idx, face)| {
                    let matches = match surface {
                        "planar" => matches!(face.surface(), Surface::Plane(_)),
                        "cylindrical" => matches!(face.surface(), Surface::Cylinder(_)),
                        "conical" => matches!(face.surface(), Surface::Cone(_)),
                        "toroidal" => matches!(face.surface(), Surface::Torus(_)),
                        "spherical" => matches!(face.surface(), Surface::Sphere(_)),
                        _ => false,
                    };
                    matches.then_some(idx)
                })
                .collect()
        }
        "topmost" | "bottommost" => {
            let want_top = mode == "topmost";
            let zs: Vec<(usize, f64)> = brep
                .faces()
                .enumerate()
                .filter_map(|(idx, face)| face_centroid_z(face).map(|z| (idx, z)))
                .collect();
            let Some(ext) =
                zs.iter().map(|&(_, z)| z).reduce(if want_top { f64::max } else { f64::min })
            else {
                return Vec::new();
            };
            zs.into_iter()
                .filter(|&(_, z)| (z - ext).abs() <= ELEVATION_TIE_TOL_MM)
                .map(|(idx, _)| idx)
                .collect()
        }
        "largest" | "smallest" => {
            let want_largest = mode == "largest";
            let areas = face_areas(brep);
            let Some(ext) =
                areas.values().copied().reduce(if want_largest { f64::max } else { f64::min })
            else {
                return Vec::new();
            };
            let tie_tol = 1.0e-4 * ext.abs().max(1.0);
            areas
                .into_iter()
                .filter(|&(_, area)| (area - ext).abs() <= tie_tol)
                .map(|(idx, _)| idx)
                .collect()
        }
        _ => Vec::new(),
    }
}

/// Query edge ordinals on `brep` according to `selectedges` contract fields:
/// `mode` (`all`, `concave`, `convex`, `vertical`, `horizontal`, `circular`,
/// `topmost`, `bottommost`), `minRadius`, and `maxRadius`.
pub(crate) fn query_edges(brep: &Brep, values: &serde_json::Value) -> Vec<usize> {
    let mode = nodecraft_node_contract::resolve_choice_value("selectedges", values, "mode")
        .unwrap_or("concave");
    let min_r = crate::contract_number("selectedges", values, "minRadius");
    let max_r = crate::contract_number("selectedges", values, "maxRadius");

    match mode {
        "all" => brep
            .edges()
            .enumerate()
            .filter(|(_, edge)| passes_radius_filter(edge, min_r, max_r))
            .map(|(idx, _)| idx)
            .collect(),
        "circular" => brep
            .edges()
            .enumerate()
            .filter(|(_, edge)| {
                matches!(edge.shape(), EdgeShape::Curve { curve: Curve::Circle(_), .. })
                    && passes_radius_filter(edge, min_r, max_r)
            })
            .map(|(idx, _)| idx)
            .collect(),
        "vertical" => {
            let cos_limit = ORIENTATION_TOL_DEG.to_radians().cos();
            brep.edges()
                .enumerate()
                .filter(|(_, edge)| {
                    passes_radius_filter(edge, min_r, max_r) && is_vertical_edge(edge, cos_limit)
                })
                .map(|(idx, _)| idx)
                .collect()
        }
        "horizontal" => {
            let sin_limit = ORIENTATION_TOL_DEG.to_radians().sin();
            let cos_limit = ORIENTATION_TOL_DEG.to_radians().cos();
            brep.edges()
                .enumerate()
                .filter(|(_, edge)| {
                    passes_radius_filter(edge, min_r, max_r)
                        && is_horizontal_edge(edge, sin_limit, cos_limit)
                })
                .map(|(idx, _)| idx)
                .collect()
        }
        "concave" | "convex" => {
            let want_concave = mode == "concave";
            brep.edges()
                .enumerate()
                .filter(|(_, edge)| {
                    passes_radius_filter(edge, min_r, max_r)
                        && edge_concavity_sign(brep, edge).is_some_and(|s| {
                            if want_concave { s > CONVEXITY_EPS } else { s < -CONVEXITY_EPS }
                        })
                })
                .map(|(idx, _)| idx)
                .collect()
        }
        "topmost" | "bottommost" => {
            let want_top = mode == "topmost";
            let zs: Vec<(usize, f64)> = brep
                .edges()
                .enumerate()
                .filter(|(_, edge)| passes_radius_filter(edge, min_r, max_r))
                .filter_map(|(idx, edge)| edge_midpoint_z(&edge).map(|z| (idx, z)))
                .collect();
            let Some(ext) =
                zs.iter().map(|&(_, z)| z).reduce(if want_top { f64::max } else { f64::min })
            else {
                return Vec::new();
            };
            zs.into_iter()
                .filter(|&(_, z)| (z - ext).abs() <= ELEVATION_TIE_TOL_MM)
                .map(|(idx, _)| idx)
                .collect()
        }
        _ => Vec::new(),
    }
}

fn passes_radius_filter(edge: &Edge<'_>, min_r: f64, max_r: f64) -> bool {
    match edge.shape() {
        EdgeShape::Curve { curve: Curve::Circle(circle), .. } => {
            let r = circle.radius().mm();
            r >= min_r - 1.0e-6 && r <= max_r + 1.0e-6
        }
        _ => min_r <= 1.0e-9,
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
        _ => false,
    }
}

fn edge_midpoint_z(edge: &Edge<'_>) -> Option<f64> {
    match edge.shape() {
        EdgeShape::Curve { curve, interval } => {
            let t0 = interval.min();
            let t1 = interval.max();
            let p0 = curve.point(t0);
            let pm = curve.point(0.5 * (t0 + t1));
            let p1 = curve.point(t1);
            Some((p0.z + pm.z + p1.z) / 3.0)
        }
        _ => Some(edge.start().point().z),
    }
}

fn curve_point(edge: &Edge<'_>, t: f64) -> [f64; 3] {
    match edge.shape() {
        EdgeShape::Curve { curve, .. } => {
            let p = curve.point(t);
            [p.x, p.y, p.z]
        }
        _ => {
            let p = edge.start().point();
            [p.x, p.y, p.z]
        }
    }
}

/// Signed dihedral convexity indicator at the edge midpoint:
/// positive => concave (internal corner), negative => convex (external corner),
/// near zero => smooth/tangent join, `None` => seam or non-manifold edge.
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

    let (_, outward_a, _) =
        super::plane::surface_point_and_normal(face_a, Some(mid), 0.0, 0.0).ok()?;
    let (_, outward_b, _) =
        super::plane::surface_point_and_normal(face_b, Some(mid), 0.0, 0.0).ok()?;

    // Face loops wind CCW around the intrinsic surface normal `raw_n_a = outward_a * sense_a`,
    // so `raw_n_a × loop_tangent` points strictly into the interior of `face_a`.
    let sense_a = face_outward_sense(face_a);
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

fn face_outward_sense(face: Face<'_>) -> f64 {
    let front_solid = face.shell(FaceSide::Front).region().is_solid();
    let back_solid = face.shell(FaceSide::Back).region().is_solid();
    if front_solid && !back_solid { -1.0 } else { 1.0 }
}

/// Average Z coordinate across all boundary loops of `face` (sampling edge
/// start, midpoint, and end so closed circular and multi-loop curved faces
/// compute their true elevation).
fn face_centroid_z(face: Face<'_>) -> Option<f64> {
    let mut sum_z = 0.0_f64;
    let mut count = 0usize;
    for face_loop in face.loops() {
        for edge_use in face_loop.uses() {
            let edge = edge_use.edge();
            if let Some(z) = edge_midpoint_z(&edge) {
                sum_z += z;
                count += 1;
            }
        }
    }
    if count > 0 {
        return Some(sum_z / count as f64);
    }
    super::plane::surface_point_and_normal(face, None, 0.0, 0.0).ok().map(|(pt, _, _)| pt[2])
}

/// Per-face surface areas indexed by B-rep face ordinal, computed from
/// full-proof tessellation triangles.
fn face_areas(brep: &Brep) -> BTreeMap<usize, f64> {
    let mut areas = BTreeMap::new();
    let Ok(tess) = nodecraft_layers::tessellate_for_export(brep, 0.05) else {
        return areas;
    };
    for face_plan in &tess.plan.faces {
        let pts = &face_plan.positions;
        let mut area = 0.0_f64;
        for &[i0, i1, i2] in &face_plan.triangles {
            let (Some(p0), Some(p1), Some(p2)) =
                (pts.get(i0 as usize), pts.get(i1 as usize), pts.get(i2 as usize))
            else {
                continue;
            };
            let e1 = [p1.x - p0.x, p1.y - p0.y, p1.z - p0.z];
            let e2 = [p2.x - p0.x, p2.y - p0.y, p2.z - p0.z];
            area += 0.5 * length3(cross3(e1, e2));
        }
        *areas.entry(face_plan.face as usize).or_insert(0.0) += area;
    }
    areas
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

fn length3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn normalize3(a: [f64; 3]) -> Option<[f64; 3]> {
    let l = length3(a);
    if l > 1.0e-12 && l.is_finite() { Some([a[0] / l, a[1] / l, a[2] / l]) } else { None }
}

/// The `count` output of a selection node: everything it matched, on all placed bodies.
fn selection_count(
    part: &Part,
    query: impl Fn(&Brep) -> Vec<usize>,
) -> Result<super::DataOutputs, String> {
    let per_body = super::query_bodies(part, |brep| Some(query(brep)))?
        .ok_or("there is no body to select on")?;
    let count: usize = per_body.iter().map(Vec::len).sum();
    Ok(super::DataOutputs::from([(
        "count".into(),
        crate::data_eval::DataValue::Number(count as f64),
    )]))
}

/// What a selection node matched, over the same placed bodies its consumers treat
/// (`super::query_bodies`), so the count shown is the count used.
///
/// The ordinals of a Part with several bodies are listed once per distinct answer, so a
/// pattern of a thousand copies reports one line.
fn selection_report(
    count_key: &str,
    part: &Part,
    query: impl Fn(&Brep) -> Vec<usize>,
) -> Option<BTreeMap<String, serde_json::Value>> {
    let per_body = super::query_bodies(part, |brep| Some(query(brep))).ok()??;
    let indices = if let [ordinals] = per_body.as_slice() {
        format!("{ordinals:?}")
    } else {
        let mut answers: Vec<(&[usize], usize)> = Vec::new();
        for ordinals in &per_body {
            match answers.iter_mut().find(|(answer, _)| answer == ordinals) {
                Some((_, bodies)) => *bodies += 1,
                None => answers.push((ordinals, 1)),
            }
        }
        let lines: Vec<String> = answers
            .iter()
            .map(|(ordinals, bodies)| format!("{ordinals:?} on {bodies} of {}", per_body.len()))
            .collect();
        format!("{} bodies", lines.join(", "))
    };
    let matched: usize = per_body.iter().map(Vec::len).sum();
    Some(BTreeMap::from([
        (count_key.to_owned(), serde_json::json!(matched)),
        ("indices".to_owned(), serde_json::json!(indices)),
    ]))
}

impl BuiltinNode for SelectFaces {
    fn node_types(&self) -> &'static [&'static str] {
        &["selectfaces"]
    }

    fn evaluate(&self, _node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape", "a"])? else {
            return Err("Select Faces has no shape input".into());
        };
        Ok((*source).clone())
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "a"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }

    fn selected_face_ordinals(&self, node: NodeView<'_>, brep: &Brep) -> Option<Vec<usize>> {
        Some(query_faces(brep, node.values))
    }

    fn data_outputs(
        &self,
        node: NodeView<'_>,
        part: &Part,
        _ctx: &mut dyn PartEval,
    ) -> Result<super::DataOutputs, String> {
        selection_count(part, |brep| query_faces(brep, node.values))
    }

    fn node_report(
        &self,
        node: NodeView<'_>,
        part: &Part,
    ) -> Option<std::collections::BTreeMap<String, serde_json::Value>> {
        selection_report("matched_faces", part, |brep| query_faces(brep, node.values))
    }
}

impl BuiltinNode for SelectEdges {
    fn node_types(&self) -> &'static [&'static str] {
        &["selectedges"]
    }

    fn evaluate(&self, _node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape", "a"])? else {
            return Err("Select Edges has no shape input".into());
        };
        Ok((*source).clone())
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "a"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }

    fn selected_edge_ordinals(&self, node: NodeView<'_>, brep: &Brep) -> Option<Vec<usize>> {
        Some(query_edges(brep, node.values))
    }

    fn data_outputs(
        &self,
        node: NodeView<'_>,
        part: &Part,
        _ctx: &mut dyn PartEval,
    ) -> Result<super::DataOutputs, String> {
        selection_count(part, |brep| query_edges(brep, node.values))
    }

    fn node_report(
        &self,
        node: NodeView<'_>,
        part: &Part,
    ) -> Option<std::collections::BTreeMap<String, serde_json::Value>> {
        selection_report("matched_edges", part, |brep| query_edges(brep, node.values))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_solidcore::scx_make;
    use nodecraft_solidcore::scx_num::frame::Frame;
    use nodecraft_solidcore::scx_num::units::Length;
    use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};

    fn test_cylinder(radius: f64, height: f64) -> Brep {
        let frame = Frame::new(Point3::new(0.0, 0.0, 0.0), Vec3::Z, Vec3::X).expect("cyl frame");
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::cylinder(&frame, Length::from_mm(radius), Length::from_mm(height), cx)
        })
        .expect("cylinder");
        Brep::new(made.body)
    }

    #[test]
    fn query_faces_topmost_and_plus_z_normal_on_box() {
        let brep = crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 20.0, 30.0]);

        let topmost = query_faces(&brep, &serde_json::json!({ "mode": "topmost" }));
        assert_eq!(topmost.len(), 1, "box must have 1 topmost face: {topmost:?}");

        let plus_z = query_faces(
            &brep,
            &serde_json::json!({ "mode": "normal", "axis": "+z", "tolerance": 15.0 }),
        );
        assert_eq!(plus_z, topmost, "+z normal face must match topmost face on axis-aligned box");

        let planar =
            query_faces(&brep, &serde_json::json!({ "mode": "surface", "surface": "planar" }));
        assert_eq!(planar.len(), 6, "box has 6 planar faces");

        let largest = query_faces(&brep, &serde_json::json!({ "mode": "largest" }));
        assert_eq!(largest.len(), 2, "10x20x30 box has 2 largest faces (20x30)");

        let smallest = query_faces(&brep, &serde_json::json!({ "mode": "smallest" }));
        assert_eq!(smallest.len(), 2, "10x20x30 box has 2 smallest faces (10x20)");
    }

    #[test]
    fn query_faces_on_cylinder_finds_cylindrical_and_topmost() {
        let brep = test_cylinder(5.0, 20.0);

        let cyl_faces =
            query_faces(&brep, &serde_json::json!({ "mode": "surface", "surface": "cylindrical" }));
        assert_eq!(cyl_faces.len(), 1, "cylinder has 1 cylindrical face");

        let topmost = query_faces(&brep, &serde_json::json!({ "mode": "topmost" }));
        assert_eq!(topmost.len(), 1, "cylinder has 1 topmost cap face");

        let plus_z = query_faces(
            &brep,
            &serde_json::json!({ "mode": "normal", "axis": "+z", "tolerance": 15.0 }),
        );
        assert_eq!(plus_z, topmost);
    }

    #[test]
    fn query_edges_vertical_horizontal_topmost_and_convex_on_box() {
        let brep = crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);

        let all = query_edges(&brep, &serde_json::json!({ "mode": "all" }));
        assert_eq!(all.len(), 12, "box has 12 edges");

        let vertical = query_edges(&brep, &serde_json::json!({ "mode": "vertical" }));
        assert_eq!(vertical.len(), 4, "box has 4 vertical edges: {vertical:?}");

        let horizontal = query_edges(&brep, &serde_json::json!({ "mode": "horizontal" }));
        assert_eq!(horizontal.len(), 8, "box has 8 horizontal edges: {horizontal:?}");

        let topmost = query_edges(&brep, &serde_json::json!({ "mode": "topmost" }));
        assert_eq!(topmost.len(), 4, "box has 4 topmost edges: {topmost:?}");

        let convex = query_edges(&brep, &serde_json::json!({ "mode": "convex" }));
        assert_eq!(convex.len(), 12, "all 12 box edges are convex: {convex:?}");

        let concave = query_edges(&brep, &serde_json::json!({ "mode": "concave" }));
        assert!(concave.is_empty(), "box has no concave edges: {concave:?}");
    }

    #[test]
    fn query_edges_circular_and_radius_filter_on_cylinder() {
        let brep = test_cylinder(5.0, 20.0);

        let circular = query_edges(&brep, &serde_json::json!({ "mode": "circular" }));
        assert_eq!(circular.len(), 2, "cylinder has 2 circular cap edges: {circular:?}");

        let in_range = query_edges(
            &brep,
            &serde_json::json!({ "mode": "circular", "minRadius": 4.0, "maxRadius": 6.0 }),
        );
        assert_eq!(in_range.len(), 2, "radius 5 is inside [4, 6]");

        let out_of_range = query_edges(
            &brep,
            &serde_json::json!({ "mode": "circular", "minRadius": 6.0, "maxRadius": 10.0 }),
        );
        assert!(out_of_range.is_empty(), "radius 5 is outside [6, 10]");
    }

    /// A 40 x 30 x 20 box standing and the same box on its side, through one selection node into
    /// one consumer.
    fn two_boxes(
        select: (&str, serde_json::Value),
        consumer: (&str, serde_json::Value),
    ) -> crate::EngineOutput {
        let node = |id: &str, kind: &str, values: serde_json::Value| serde_json::json!({"id": id, "type": kind, "cache": {"key": id}, "values": values});
        let link = |from: &str, to: &str| serde_json::json!({"from": from, "to": to, "in": "shape", "out": "shape"});
        let request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["part", "sel", "use"], "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                node("box", "primitive", serde_json::json!(
                    {"primitiveType": "box", "length": 40, "width": 30, "height": 20})),
                node("turned", "translate", serde_json::json!(
                    {"pos": [100, 0, 0], "rot": [0, 90, 0]})),
                node("part", "combine", serde_json::json!({})),
                node("sel", select.0, select.1),
                node("use", consumer.0, consumer.1)
            ],
            "connections": [
                link("box", "turned"), link("box", "part"), link("turned", "part"),
                link("part", "sel"), link("sel", "use")
            ]
        }))
        .expect("selection request");
        crate::evaluate_exact(request, crate::EngineCache::new(), None)
    }

    fn volumes(output: &crate::EngineOutput, id: &str) -> Vec<f64> {
        let volume = |brep: &Brep| {
            let record = nodecraft_step::record_of_brep(brep).expect("brep record");
            nodecraft_step::record_volume(&record).expect("brep volume")
        };
        output.exact_parts[id].bodies.iter().map(|body| volume(&body.brep)).collect()
    }

    /// The top face is a different face number on each box, and the consumer must open or move
    /// the one that is on top of that box now.
    #[test]
    fn a_wired_face_query_is_resolved_on_each_placed_body() {
        let topmost = || ("selectfaces", serde_json::json!({"mode": "topmost"}));
        for (consumer, expected) in [
            // Open-topped 2 mm walls: the block less its cavity.
            (
                ("shell", serde_json::json!({"thickness": 2, "direction": "inward"})),
                [24_000.0 - 36.0 * 26.0 * 18.0, 24_000.0 - 16.0 * 26.0 * 38.0],
            ),
            // The top moved up by 5 mm.
            (
                ("offsetfaces", serde_json::json!({"distance": 5})),
                [40.0 * 30.0 * 25.0, 20.0 * 30.0 * 45.0],
            ),
        ] {
            let kind = consumer.0;
            let output = two_boxes(topmost(), consumer);
            assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
            for (actual, expected) in volumes(&output, "use").iter().zip(expected) {
                assert!((actual - expected).abs() < 1.0e-3, "{kind}: {actual}, not {expected}");
            }
            let report = &output.response.node_reports["sel"];
            assert_eq!(report["matched_faces"], 2, "{kind}: one top per box");
            let part = &output.exact_parts["sel"];
            let top = |body: usize| {
                let placed = &part.bodies[body];
                let brep = nodecraft_exact::realize_brep(&placed.brep, &placed.placement)
                    .expect("placed body");
                query_faces(&brep, &serde_json::json!({"mode": "topmost"}))
            };
            assert_ne!(top(0), top(1), "the test needs different face numbers");
            assert_eq!(
                report["indices"],
                format!("{:?} on 1 of 2, {:?} on 1 of 2 bodies", top(0), top(1))
            );
        }
    }

    /// A wired face query with no match is a selection of nothing: the node says so, and does
    /// not fall back to every face (Surface Untrim) or stay silent.
    #[test]
    fn a_face_query_that_matches_nothing_warns_on_the_consumer() {
        for (kind, values) in [
            ("shell", serde_json::json!({"thickness": 2, "direction": "inward"})),
            ("offsetfaces", serde_json::json!({"distance": 5})),
            ("draft", serde_json::json!({"angle": 3})),
            ("delete_face", serde_json::json!({})),
            ("surface_untrim", serde_json::json!({})),
        ] {
            let query = serde_json::json!({"mode": "surface", "surface": "cylindrical"});
            let output = two_boxes(("selectfaces", query), (kind, values));
            assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
            assert_eq!(output.response.node_reports["sel"]["matched_faces"], 0, "{kind}");
            let warnings = output.response.node_warnings.get("use").cloned().unwrap_or_default();
            assert!(
                warnings.iter().any(|text| text.contains("matches no face")),
                "{kind}: {warnings:?}"
            );
            if kind != "shell" {
                assert_eq!(volumes(&output, "use"), volumes(&output, "part"), "{kind}");
            }
        }
    }
}
