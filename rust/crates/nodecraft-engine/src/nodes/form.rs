//! Form (SubD / T-Spline-style organic modeling): builds or loads an editable
//! Catmull-Clark subdivision control cage (`FormCageData`, backed by `scx-forms`
//! and `scx-forms-model`), supports interactive vertex/edge/face sculpting
//! (soft selection, symmetry, face extrusion, edge creasing, subdivision, edge
//! loops, and ray picking), evaluates exact Catmull-Clark limit stencils, fits
//! exact bicubic NURBS patches per quad face (`fit_cubic_tensor`), and stitches
//! them into a watertight exact B-rep solid (or sheet for `Plane`).

use std::collections::{BTreeMap, BTreeSet};

use nodecraft_solidcore::scx_make;
use nodecraft_solidcore::scx_num::vector3d::{Axis, Point3, Vec3};
use nodecraft_solidcore::scx_stitch::{self, Want};
use nodecraft_solidcore::{Brep, SolidBody};
use scx_forms::cage::{self, Primitive, extrusion, fit_cubic_tensor};
use scx_forms::transform::{self, Falloff};
use scx_forms::view_queries::RayFrame;
use scx_forms_model::{Cage, Corner, Crease, Symmetry};
use serde::{Deserialize, Serialize};

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex, SketchOutput};

const BODY_NAME: &str = "Form";
const PATCH_PARAMS: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
const SYM_MATCH_TOL: f64 = 1.0e-3;

/// Serializable edge crease stored in a Form node's `"cage"` JSON value.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FormCrease {
    pub edge: [usize; 2],
    pub sharpness: f64,
}

/// Serializable sharp corner stored in a Form node's `"cage"` JSON value.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FormCorner {
    pub vertex: usize,
    pub sharpness: f64,
}

/// Soft-selection falloff curve mirroring `scx_forms::transform::Falloff`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoftFalloff {
    Smooth,
    Linear,
    Sharp,
}

impl SoftFalloff {
    pub const ALL: [Self; 3] = [Self::Smooth, Self::Linear, Self::Sharp];

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Smooth => "Smooth",
            Self::Linear => "Linear",
            Self::Sharp => "Sharp",
        }
    }

    fn to_scx(self) -> Falloff {
        match self {
            Self::Smooth => Falloff::Smooth,
            Self::Linear => Falloff::Linear,
            Self::Sharp => Falloff::Sharp,
        }
    }
}

/// Persistent JSON representation of an authored SubD control cage shared by
/// both `FormNode::evaluate` and the interactive `FormGui` viewport editor.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FormCageData {
    pub points: Vec<[f64; 3]>,
    pub faces: Vec<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub creases: Vec<FormCrease>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub corners: Vec<FormCorner>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<String>,
}

impl FormCageData {
    #[must_use]
    pub fn from_cage(cage: &Cage) -> Self {
        Self {
            points: cage.points.iter().map(|p| [p.x, p.y, p.z]).collect(),
            faces: cage.faces.clone(),
            creases: cage
                .creases
                .iter()
                .map(|c| FormCrease {
                    edge: canonical_edge(c.edge[0], c.edge[1]),
                    sharpness: c.sharpness,
                })
                .collect(),
            corners: cage
                .corners
                .iter()
                .map(|c| FormCorner { vertex: c.vertex, sharpness: c.sharpness })
                .collect(),
            symmetry: symmetry_to_name(cage.symmetry),
        }
    }

    #[must_use]
    pub fn to_cage(&self) -> Cage {
        let mut cage = Cage::new(
            self.points.iter().map(|&[x, y, z]| Point3::new(x, y, z)).collect(),
            self.faces.clone(),
        );
        cage.creases = self
            .creases
            .iter()
            .filter(|c| c.sharpness > 1.0e-6)
            .map(|c| Crease {
                edge: canonical_edge(c.edge[0], c.edge[1]),
                sharpness: c.sharpness.clamp(0.0, 10.0),
            })
            .collect();
        cage.corners = self
            .corners
            .iter()
            .filter(|c| c.sharpness > 1.0e-6)
            .map(|c| Corner { vertex: c.vertex, sharpness: c.sharpness.clamp(0.0, 10.0) })
            .collect();
        cage.symmetry = self.symmetry.as_deref().and_then(parse_symmetry);
        cage
    }

    /// Whether this cage has any open (boundary) edges (e.g. a `Plane` sheet).
    #[must_use]
    pub fn is_open(&self) -> bool {
        let mut counts: BTreeMap<[usize; 2], usize> = BTreeMap::new();
        for face in &self.faces {
            for i in 0..face.len() {
                let e = canonical_edge(face[i], face[(i + 1) % face.len()]);
                *counts.entry(e).or_insert(0) += 1;
            }
        }
        counts.values().any(|&c| c == 1)
    }

    /// All unique undirected edges `[a, b]` (`a < b`) in deterministic order.
    #[must_use]
    pub fn edges(&self) -> Vec<[usize; 2]> {
        let mut set = BTreeSet::new();
        for face in &self.faces {
            for i in 0..face.len() {
                set.insert(canonical_edge(face[i], face[(i + 1) % face.len()]));
            }
        }
        set.into_iter().collect()
    }

    /// Sharpness (`0.0..=10.0`) of an edge, or `0.0` if smooth.
    #[must_use]
    pub fn edge_sharpness(&self, edge: [usize; 2]) -> f64 {
        let key = canonical_edge(edge[0], edge[1]);
        self.creases
            .iter()
            .find(|c| canonical_edge(c.edge[0], c.edge[1]) == key)
            .map_or(0.0, |c| c.sharpness)
    }

    /// Set crease sharpness (`0.0` removes the crease) for `edges` and their
    /// symmetric counterparts (when symmetry is active).
    pub fn set_edge_creases(&mut self, edges: &[[usize; 2]], sharpness: f64) {
        let clamped = sharpness.clamp(0.0, 10.0);
        let mut targets = BTreeSet::new();
        let sym = self.symmetry.as_deref().and_then(parse_symmetry);
        for &e in edges {
            let key = canonical_edge(e[0], e[1]);
            targets.insert(key);
            if let Some(s) = sym {
                for (ma, mb) in self.symmetric_edge_pairs(key, s) {
                    targets.insert(canonical_edge(ma, mb));
                }
            }
        }
        self.creases.retain(|c| !targets.contains(&canonical_edge(c.edge[0], c.edge[1])));
        if clamped > 1.0e-6 {
            for edge in targets {
                self.creases.push(FormCrease { edge, sharpness: clamped });
            }
        }
    }

    /// Average position of a face's vertices.
    #[must_use]
    pub fn face_center(&self, face_idx: usize) -> Option<[f64; 3]> {
        let face = self.faces.get(face_idx)?;
        if face.is_empty() {
            return None;
        }
        let mut sum = [0.0; 3];
        let mut count = 0.0;
        for &vid in face {
            let p = *self.points.get(vid)?;
            sum[0] += p[0];
            sum[1] += p[1];
            sum[2] += p[2];
            count += 1.0;
        }
        Some([sum[0] / count, sum[1] / count, sum[2] / count])
    }

    /// Outward unit normal of a face via Newell's method.
    #[must_use]
    pub fn face_normal(&self, face_idx: usize) -> Option<[f64; 3]> {
        let face = self.faces.get(face_idx)?;
        if face.len() < 3 {
            return None;
        }
        let mut n = Vec3::ZERO;
        for i in 0..face.len() {
            let a = self.points.get(face[i])?;
            let b = self.points.get(face[(i + 1) % face.len()])?;
            n.x += (a[1] - b[1]) * (a[2] + b[2]);
            n.y += (a[2] - b[2]) * (a[0] + b[0]);
            n.z += (a[0] - b[0]) * (a[1] + b[1]);
        }
        let len = n.length();
        (len > 1.0e-9).then_some([n.x / len, n.y / len, n.z / len])
    }

    /// Centroid of a set of vertex indices.
    #[must_use]
    pub fn selection_centroid(&self, verts: &[usize]) -> Option<[f64; 3]> {
        if verts.is_empty() {
            return None;
        }
        let mut sum = [0.0; 3];
        let mut count = 0.0;
        for &vid in verts {
            if let Some(p) = self.points.get(vid) {
                sum[0] += p[0];
                sum[1] += p[1];
                sum[2] += p[2];
                count += 1.0;
            }
        }
        (count > 0.0).then_some([sum[0] / count, sum[1] / count, sum[2] / count])
    }

    /// Compute per-vertex soft-selection weights in `(0, 1]` using
    /// `scx_forms::transform::weights`. When `soft_radius <= 0.0`, only `seeds`
    /// receive weight `1.0`.
    #[must_use]
    pub fn soft_selection_weights(
        &self,
        seeds: &[usize],
        soft_radius: f64,
        falloff: SoftFalloff,
    ) -> BTreeMap<usize, f64> {
        let seed_set: BTreeSet<usize> =
            seeds.iter().copied().filter(|&i| i < self.points.len()).collect();
        if seed_set.is_empty() {
            return BTreeMap::new();
        }
        if !(soft_radius.is_finite() && soft_radius > 1.0e-5) {
            return seed_set.into_iter().map(|i| (i, 1.0)).collect();
        }
        let pts: Vec<Point3> = self.points.iter().map(|&[x, y, z]| Point3::new(x, y, z)).collect();
        let editable: BTreeSet<usize> = (0..pts.len()).collect();
        let locked = BTreeSet::new();
        transform::weights(
            &pts,
            &self.faces,
            &seed_set,
            &editable,
            &locked,
            soft_radius,
            falloff.to_scx(),
        )
        .unwrap_or_else(|_| seed_set.into_iter().map(|i| (i, 1.0)).collect())
    }

    /// Translate weighted vertices from `base_points` by `delta`, propagating
    /// symmetrically across active mirror/radial symmetry.
    pub fn apply_translation(
        &mut self,
        base_points: &[[f64; 3]],
        weights: &BTreeMap<usize, f64>,
        delta: [f64; 3],
    ) {
        if base_points.len() != self.points.len() {
            return;
        }
        self.points.copy_from_slice(base_points);
        let d = Vec3::new(delta[0], delta[1], delta[2]);
        let sym = self.symmetry.as_deref().and_then(parse_symmetry);
        let mut applied = BTreeSet::new();
        for (&vid, &w) in weights {
            let Some(&[x, y, z]) = base_points.get(vid) else { continue };
            let moved = transform::translate(Point3::new(x, y, z), d, w);
            self.points[vid] = [moved.x, moved.y, moved.z];
            applied.insert(vid);
        }
        if let Some(s) = sym {
            self.propagate_symmetry_from(base_points, weights, &applied, s);
        }
    }

    /// Uniformly scale weighted vertices from `base_points` about `pivot`,
    /// propagating symmetrically across active mirror/radial symmetry.
    pub fn apply_scale(
        &mut self,
        base_points: &[[f64; 3]],
        weights: &BTreeMap<usize, f64>,
        pivot: [f64; 3],
        factor: f64,
    ) {
        if base_points.len() != self.points.len() || !factor.is_finite() {
            return;
        }
        self.points.copy_from_slice(base_points);
        let piv = Point3::new(pivot[0], pivot[1], pivot[2]);
        let factors = [factor.clamp(0.05, 20.0); 3];
        let basis = [Vec3::X, Vec3::Y, Vec3::Z];
        let sym = self.symmetry.as_deref().and_then(parse_symmetry);
        let mut applied = BTreeSet::new();
        for (&vid, &w) in weights {
            let Some(&[x, y, z]) = base_points.get(vid) else { continue };
            let moved = transform::scale(Point3::new(x, y, z), piv, basis, factors, w);
            self.points[vid] = [moved.x, moved.y, moved.z];
            applied.insert(vid);
        }
        if let Some(s) = sym {
            self.propagate_symmetry_from(base_points, weights, &applied, s);
        }
    }

    /// Rotate weighted vertices from `base_points` about `(pivot, axis)` by
    /// `angle_rad`, propagating symmetrically across active symmetry.
    pub fn apply_rotation(
        &mut self,
        base_points: &[[f64; 3]],
        weights: &BTreeMap<usize, f64>,
        pivot: [f64; 3],
        axis: [f64; 3],
        angle_rad: f64,
    ) {
        if base_points.len() != self.points.len() || !angle_rad.is_finite() {
            return;
        }
        self.points.copy_from_slice(base_points);
        let piv = Point3::new(pivot[0], pivot[1], pivot[2]);
        let ax = Vec3::new(axis[0], axis[1], axis[2]);
        let sym = self.symmetry.as_deref().and_then(parse_symmetry);
        let mut applied = BTreeSet::new();
        for (&vid, &w) in weights {
            let Some(&[x, y, z]) = base_points.get(vid) else { continue };
            if let Some(moved) = transform::rotate(Point3::new(x, y, z), piv, ax, angle_rad, w) {
                self.points[vid] = [moved.x, moved.y, moved.z];
                applied.insert(vid);
            }
        }
        if let Some(s) = sym {
            self.propagate_symmetry_from(base_points, weights, &applied, s);
        }
    }

    /// Extrude `face_ids` via `scx_forms::cage::extrusion::extrude` along their
    /// average outward normal (or `custom_dir`) by `distance` mm. Returns the
    /// face indices of the extruded cap faces (unchanged slots in `scx-forms`).
    pub fn extrude_faces(
        &mut self,
        face_ids: &[usize],
        distance: f64,
        custom_dir: Option<[f64; 3]>,
    ) -> Result<Vec<usize>, String> {
        let mut unique: Vec<usize> =
            face_ids.iter().copied().filter(|&f| f < self.faces.len()).collect();
        unique.sort_unstable();
        unique.dedup();
        if unique.is_empty() {
            return Err("Select at least one face to extrude".into());
        }
        if !distance.is_finite() || distance.abs() < 1.0e-5 {
            return Err("Extrude distance must be non-zero".into());
        }

        let dir = if let Some(d) = custom_dir {
            let v = Vec3::new(d[0], d[1], d[2]);
            let len = v.length();
            if len <= 1.0e-9 {
                return Err("Extrude direction is degenerate".into());
            }
            v / len
        } else {
            let mut sum = Vec3::ZERO;
            for &f in &unique {
                if let Some(n) = self.face_normal(f) {
                    sum += Vec3::new(n[0], n[1], n[2]);
                }
            }
            let len = sum.length();
            if len <= 1.0e-9 { Vec3::Z } else { sum / len }
        };

        let pts: Vec<Point3> = self.points.iter().map(|&[x, y, z]| Point3::new(x, y, z)).collect();
        let ext = extrusion::extrude(
            &pts,
            &self.faces,
            extrusion::Selection::Faces(&unique),
            dir * distance,
            false,
        )
        .map_err(|e| format!("Form extrude: {e:?}"))?;

        self.points = ext.cage.points.iter().map(|p| [p.x, p.y, p.z]).collect();
        self.faces = ext.cage.faces;
        // Remap any creases whose vertices moved onto the cap.
        for crease in &mut self.creases {
            let a = ext.cap.get(&crease.edge[0]).copied().unwrap_or(crease.edge[0]);
            let b = ext.cap.get(&crease.edge[1]).copied().unwrap_or(crease.edge[1]);
            crease.edge = canonical_edge(a, b);
        }
        Ok(unique)
    }

    /// Apply one Catmull-Clark subdivision step to the editable control cage,
    /// preserving creases, corners, and symmetry.
    pub fn subdivide(&mut self) -> Result<(), String> {
        let refined = self.to_cage().refine().map_err(|e| format!("Form subdivide: {e:?}"))?;
        *self = Self::from_cage(&refined);
        Ok(())
    }

    /// Walk a topological quad edge loop starting from `seed_edge`.
    #[must_use]
    pub fn select_edge_loop(&self, seed_edge: [usize; 2]) -> Vec<[usize; 2]> {
        let seed = canonical_edge(seed_edge[0], seed_edge[1]);
        let mut vert_faces: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (fi, face) in self.faces.iter().enumerate() {
            for &v in face {
                vert_faces.entry(v).or_default().push(fi);
            }
        }
        let mut loop_edges = BTreeSet::new();
        loop_edges.insert(seed);

        let walk_dir = |start_prev: usize, start_curr: usize, out: &mut BTreeSet<[usize; 2]>| {
            let mut prev = start_prev;
            let mut curr = start_curr;
            for _ in 0..self.faces.len().max(8) * 2 {
                // Collect incident edges at `curr` from quad faces.
                let Some(faces_at_curr) = vert_faces.get(&curr) else { break };
                // Find the unique opposite edge across `curr` in a valence-4 vertex:
                // the neighbor of `curr` sharing NO face with `(prev, curr)`.
                let shared_faces: BTreeSet<usize> = faces_at_curr
                    .iter()
                    .copied()
                    .filter(|&fi| self.faces[fi].contains(&prev))
                    .collect();
                let mut candidates = BTreeSet::new();
                for &fi in faces_at_curr {
                    if shared_faces.contains(&fi) {
                        continue;
                    }
                    let face = &self.faces[fi];
                    if let Some(pos) = face.iter().position(|&v| v == curr) {
                        let n1 = face[(pos + 1) % face.len()];
                        let n2 = face[(pos + face.len() - 1) % face.len()];
                        for nb in [n1, n2] {
                            let shares_with_prev =
                                shared_faces.iter().any(|&sf| self.faces[sf].contains(&nb));
                            if nb != prev && !shares_with_prev {
                                candidates.insert(nb);
                            }
                        }
                    }
                }
                if candidates.len() != 1 {
                    break;
                }
                let next = *candidates.iter().next().unwrap();
                let edge = canonical_edge(curr, next);
                if !out.insert(edge) {
                    break;
                }
                prev = curr;
                curr = next;
            }
        };

        walk_dir(seed[0], seed[1], &mut loop_edges);
        walk_dir(seed[1], seed[0], &mut loop_edges);
        loop_edges.into_iter().collect()
    }

    /// Pick the nearest cage face intersected by ray `(origin, dir)` using
    /// `scx_forms::view_queries::RayFrame::hit`.
    #[must_use]
    pub fn ray_hit_face(&self, origin: [f64; 3], dir: [f64; 3]) -> Option<(usize, f64)> {
        let ray = RayFrame::new(
            Point3::new(origin[0], origin[1], origin[2]),
            Vec3::new(dir[0], dir[1], dir[2]),
        )?;
        let mut best: Option<(usize, f64)> = None;
        for (fi, face) in self.faces.iter().enumerate() {
            if face.len() < 3 {
                continue;
            }
            let p0 = self.point3(face[0])?;
            for k in 1..(face.len() - 1) {
                let p1 = self.point3(face[k])?;
                let p2 = self.point3(face[k + 1])?;
                if let Some(t) = ray.hit([p0, p1, p2])
                    && t > 0.0
                    && best.is_none_or(|(_, bt)| t < bt)
                {
                    best = Some((fi, t));
                }
            }
        }
        best
    }

    fn point3(&self, vid: usize) -> Option<Point3> {
        let [x, y, z] = *self.points.get(vid)?;
        Some(Point3::new(x, y, z))
    }

    fn propagate_symmetry_from(
        &mut self,
        base_points: &[[f64; 3]],
        weights: &BTreeMap<usize, f64>,
        applied: &BTreeSet<usize>,
        sym: Symmetry,
    ) {
        let mut mirror_updates: Vec<(usize, [f64; 3])> = Vec::new();
        for &vid in weights.keys() {
            let Some(&base) = base_points.get(vid) else { continue };
            let moved = self.points[vid];
            let base_images = symmetry_images(base, sym);
            let moved_images = symmetry_images(moved, sym);
            for (b_img, m_img) in base_images.into_iter().zip(moved_images) {
                if let Some(partner) = find_nearest_vertex(base_points, b_img, SYM_MATCH_TOL)
                    && !applied.contains(&partner)
                {
                    mirror_updates.push((partner, m_img));
                }
            }
        }
        for (partner, pos) in mirror_updates {
            self.points[partner] = pos;
        }
    }

    fn symmetric_edge_pairs(&self, edge: [usize; 2], sym: Symmetry) -> Vec<(usize, usize)> {
        let (Some(&pa), Some(&pb)) = (self.points.get(edge[0]), self.points.get(edge[1])) else {
            return Vec::new();
        };
        let imgs_a = symmetry_images(pa, sym);
        let imgs_b = symmetry_images(pb, sym);
        let mut out = Vec::new();
        for (ia, ib) in imgs_a.into_iter().zip(imgs_b) {
            if let (Some(va), Some(vb)) = (
                find_nearest_vertex(&self.points, ia, SYM_MATCH_TOL),
                find_nearest_vertex(&self.points, ib, SYM_MATCH_TOL),
            ) && va != vb
            {
                out.push((va, vb));
            }
        }
        out
    }
}

fn canonical_edge(a: usize, b: usize) -> [usize; 2] {
    if a <= b { [a, b] } else { [b, a] }
}

fn parse_symmetry(name: &str) -> Option<Symmetry> {
    match name.trim().to_ascii_lowercase().as_str() {
        "mirror_x" => Some(Symmetry::Plane { normal: Axis::X }),
        "mirror_y" => Some(Symmetry::Plane { normal: Axis::Y }),
        "mirror_z" => Some(Symmetry::Plane { normal: Axis::Z }),
        "radial_4" => Some(Symmetry::Axis { axis: Axis::Z, count: 4 }),
        _ => None,
    }
}

fn symmetry_to_name(sym: Option<Symmetry>) -> Option<String> {
    match sym {
        Some(Symmetry::Plane { normal: Axis::X }) => Some("mirror_x".to_owned()),
        Some(Symmetry::Plane { normal: Axis::Y }) => Some("mirror_y".to_owned()),
        Some(Symmetry::Plane { normal: Axis::Z }) => Some("mirror_z".to_owned()),
        Some(Symmetry::Axis { axis: Axis::Z, count: 4 }) => Some("radial_4".to_owned()),
        _ => None,
    }
}

fn symmetry_images(p: [f64; 3], sym: Symmetry) -> Vec<[f64; 3]> {
    match sym {
        Symmetry::Plane { normal: Axis::X } => vec![[-p[0], p[1], p[2]]],
        Symmetry::Plane { normal: Axis::Y } => vec![[p[0], -p[1], p[2]]],
        Symmetry::Plane { normal: Axis::Z } => vec![[p[0], p[1], -p[2]]],
        Symmetry::Axis { axis: Axis::Z, count } => {
            let mut out = Vec::new();
            for k in 1..count {
                let ang = std::f64::consts::TAU * f64::from(k) / f64::from(count);
                let (s, c) = ang.sin_cos();
                out.push([p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2]]);
            }
            out
        }
        _ => Vec::new(),
    }
}

fn find_nearest_vertex(points: &[[f64; 3]], target: [f64; 3], tol: f64) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    let tol2 = tol * tol;
    for (i, p) in points.iter().enumerate() {
        let dx = p[0] - target[0];
        let dy = p[1] - target[1];
        let dz = p[2] - target[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 <= tol2 && best.is_none_or(|(_, bd2)| d2 < bd2) {
            best = Some((i, d2));
        }
    }
    best.map(|(i, _)| i)
}

/// Build the editable [`FormCageData`] for a `form` node from its `values`.
///
/// If `values["cage"]` holds a non-null authored [`FormCageData`], returns it
/// directly (single source of truth shared between `FormNode::evaluate` and
/// `FormGui`). Otherwise generates the procedural primitive cage from `values`.
pub fn build_base_cage_from_values(
    values: &serde_json::Value,
    path_points: &[[f64; 3]],
) -> Result<(FormCageData, bool), String> {
    if let Some(cage_val) = values.get("cage")
        && !cage_val.is_null()
    {
        let mut data: FormCageData = serde_json::from_value(cage_val.clone())
            .map_err(|e| format!("Form authored cage JSON: {e}"))?;
        if !data.points.is_empty() && !data.faces.is_empty() {
            // Keep symmetry synced with the node's symmetry field when authored.
            let sym_name = read_text("form", values, "symmetry", "none");
            data.symmetry = parse_symmetry(&sym_name).and_then(|s| symmetry_to_name(Some(s)));
            let is_open = data.is_open();
            return Ok((data, is_open));
        }
    }
    build_primitive_cage_from_values(values, path_points)
}

/// Generate the procedural primitive [`FormCageData`] ignoring any authored
/// `"cage"` override (used both for default evaluation and "Reset to Primitive").
pub fn build_primitive_cage_from_values(
    values: &serde_json::Value,
    path_points: &[[f64; 3]],
) -> Result<(FormCageData, bool), String> {
    let prim_name = read_text("form", values, "primitive", "quadball").trim().to_ascii_lowercase();
    let (primitive, is_open) = match prim_name.as_str() {
        "quadball" => (Primitive::Quadball, false),
        "box" => (Primitive::Box, false),
        "cylinder" => (Primitive::Cylinder, false),
        "sphere" => (Primitive::Sphere, false),
        "torus" => (Primitive::Torus, false),
        "tube" => (Primitive::Tube, false),
        "plane" => (Primitive::Plane, true),
        "pipe" => (Primitive::Pipe, false),
        other => {
            return Err(format!(
                "Form: unsupported primitive {other:?}; expected quadball, box, cylinder, sphere, torus, tube, plane, or pipe."
            ));
        }
    };

    let width = read_number("form", values, "width", 40.0).clamp(0.5, 10_000.0);
    let depth = read_number("form", values, "depth", 40.0).clamp(0.5, 10_000.0);
    let height = read_number("form", values, "height", 40.0).clamp(0.5, 10_000.0);
    let outer_r = read_number("form", values, "outerRadius", 25.0).clamp(0.5, 10_000.0);
    let inner_r = read_number("form", values, "innerRadius", 10.0).clamp(0.1, 10_000.0);
    let spans_u = read_number("form", values, "spansU", 2.0).round().clamp(1.0, 8.0) as usize;
    let spans_v = read_number("form", values, "spansV", 2.0).round().clamp(1.0, 8.0) as usize;
    let spans_w = read_number("form", values, "spansW", 2.0).round().clamp(1.0, 8.0) as usize;
    let crease = read_number("form", values, "creaseSharpness", 0.0).clamp(0.0, 10.0);
    let bulge = read_number("form", values, "bulge", 0.0).clamp(-0.75, 1.5);
    let sym_name = read_text("form", values, "symmetry", "none").trim().to_ascii_lowercase();

    let path_p3: Vec<Point3> = if primitive == Primitive::Pipe {
        if path_points.len() >= 2 {
            path_points.iter().map(|&[x, y, z]| Point3::new(x, y, z)).collect()
        } else {
            vec![
                Point3::new(-width, 0.0, 0.0),
                Point3::new(-width * 0.35, depth * 0.35, 0.0),
                Point3::new(width * 0.35, -depth * 0.35, height * 0.35),
                Point3::new(width, 0.0, height * 0.5),
            ]
        }
    } else {
        Vec::new()
    };

    let segs = match primitive {
        Primitive::Cylinder
        | Primitive::Sphere
        | Primitive::Torus
        | Primitive::Tube
        | Primitive::Pipe => [spans_u.max(4), spans_v.max(2), spans_w],
        _ => [spans_u, spans_v, spans_w],
    };
    let radii = match primitive {
        Primitive::Torus | Primitive::Tube => [outer_r.max(inner_r + 0.5), inner_r],
        _ => [outer_r, inner_r],
    };

    let geom = cage::build(primitive, [width, depth, height], segs, radii, &path_p3)
        .map_err(|e| format!("Form cage build: {e:?}"))?;

    let mut form_cage = Cage::new(geom.points, geom.faces);

    if crease > 1.0e-6 {
        let mut edges = BTreeSet::new();
        for face in &form_cage.faces {
            for i in 0..face.len() {
                let a = face[i];
                let b = face[(i + 1) % face.len()];
                edges.insert(canonical_edge(a, b));
            }
        }
        form_cage.creases =
            edges.into_iter().map(|edge| Crease { edge, sharpness: crease }).collect();
    }

    form_cage.symmetry = parse_symmetry(&sym_name);

    if bulge.abs() > 1.0e-6 && !form_cage.points.is_empty() {
        let n = form_cage.points.len() as f64;
        let centroid =
            form_cage.points.iter().fold(Vec3::ZERO, |acc, p| acc + p.to_vec()) * (1.0 / n);
        let max_r = form_cage
            .points
            .iter()
            .map(|p| (p.to_vec() - centroid).length())
            .fold(1.0_f64, f64::max);
        for p in &mut form_cage.points {
            let d = p.to_vec() - centroid;
            let r = d.length();
            if r > 1.0e-6 {
                let z_norm = (d.z / max_r).clamp(-1.0, 1.0);
                let falloff = (1.0_f64 - z_norm * z_norm).max(0.0);
                let scale = 1.0 + bulge * falloff;
                *p = (centroid + d * scale).to_point();
            }
        }
    }

    Ok((FormCageData::from_cage(&form_cage), is_open))
}

/// Registered for the `form` contract id.
pub(crate) struct FormNode;

impl BuiltinNode for FormNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["form"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let subdivisions =
            read_number("form", node.values, "subdivisions", 0.0).round().clamp(0.0, 2.0) as u32;

        let path_points = if let Some(path_sketch) = ctx.input_sketch("path")? {
            extract_pipe_path(&path_sketch)?
        } else {
            Vec::new()
        };

        let (cage_data, is_open) = build_base_cage_from_values(node.values, &path_points)?;
        let form_cage = cage_data.to_cage();

        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let brep = cage_to_nurbs_brep(kernel, &form_cage, subdivisions, is_open)?;
            Ok(TaskResult::from(NodeOutput::Shape(SolidBody::new(brep))))
        }))?;
        if !result.warnings.is_empty() {
            ctx.warn(result.warnings);
        }
        let body =
            result.output.into_shape().ok_or_else(|| "Form task returned no shape.".to_owned())?;
        let mut part = Part::from_bodies([body]);
        if let Some(inst) = part.bodies.first_mut() {
            inst.name = Some(BODY_NAME.to_owned());
        }
        Ok(part)
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        10
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
        None
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(vec![node.id.to_owned()])
    }
}

/// Convert a Catmull-Clark [`Cage`] into an exact stitched bicubic NURBS B-rep.
fn cage_to_nurbs_brep(
    kernel: &mut crate::kernel_pool::Kernel,
    cage: &Cage,
    subdivisions: u32,
    is_open: bool,
) -> Result<Brep, String> {
    let base = if subdivisions == 0 && cage.is_quad() {
        cage.clone()
    } else {
        let levels = subdivisions.max(u32::from(!cage.is_quad()));
        cage.refine_levels(levels).map_err(|e| format!("Form refine: {e:?}"))?
    };

    let c1 = base.refine().map_err(|e| format!("Form patch refine 1: {e:?}"))?;
    let c2 = c1.refine().map_err(|e| format!("Form patch refine 2: {e:?}"))?;
    let limits = c2.limit().map_err(|e| format!("Form limit stencils: {e:?}"))?;

    let mut sheets = Vec::with_capacity(base.faces.len());
    for f in 0..base.faces.len() {
        let grid_idx = face_5x5_indices(&c2, f)?;
        let mut samples = Vec::with_capacity(25);
        for u in 0..5 {
            for v in 0..5 {
                let vid = grid_idx[v][u];
                let pos = limits
                    .get(vid)
                    .ok_or_else(|| format!("Form limit vertex {vid} out of range"))?
                    .position;
                samples.push(pos);
            }
        }
        let surface = fit_cubic_tensor(&samples, &PATCH_PARAMS)
            .map_err(|e| format!("Form bicubic NURBS fit on face {f}: {e:?}"))?;
        let made = kernel
            .with_cx(|cx| scx_make::nurbs_sheet(surface, None, cx))
            .map_err(|e| format!("Form NURBS sheet {f}: {e}"))?;
        sheets.push(made.body);
    }

    if sheets.len() == 1 {
        return Ok(Brep::new(sheets.into_iter().next().expect("single sheet")));
    }

    let want = if is_open { Want::Sheets } else { Want::Solid };
    let refs: Vec<&nodecraft_solidcore::scx_brep::Brep> = sheets.iter().collect();
    let stitched = kernel
        .with_cx(|cx| scx_stitch::stitch(&refs, want, cx))
        .map_err(|e| format!("Form stitch ({want:?}): {e}"))?;
    Ok(Brep::new(stitched.done.body))
}

fn face_5x5_indices(c2: &Cage, f: usize) -> Result<[[usize; 5]; 5], String> {
    let mut grid = [[0usize; 5]; 5];
    let quad_3x3 = |q: usize| -> Result<[[usize; 3]; 3], String> {
        let base_s = q * 4;
        let s0 = c2.faces.get(base_s).ok_or_else(|| "Form sub-face 0 missing".to_owned())?;
        let s1 = c2.faces.get(base_s + 1).ok_or_else(|| "Form sub-face 1 missing".to_owned())?;
        let s2 = c2.faces.get(base_s + 2).ok_or_else(|| "Form sub-face 2 missing".to_owned())?;
        let s3 = c2.faces.get(base_s + 3).ok_or_else(|| "Form sub-face 3 missing".to_owned())?;
        if s0.len() != 4 || s1.len() != 4 || s2.len() != 4 || s3.len() != 4 {
            return Err("Form refined sub-face is not a quad".to_owned());
        }
        Ok([[s0[0], s0[1], s1[0]], [s0[3], s0[2], s1[1]], [s3[0], s3[3], s2[0]]])
    };

    let q0 = quad_3x3(f * 4)?;
    let q1 = quad_3x3(f * 4 + 1)?;
    let q2 = quad_3x3(f * 4 + 2)?;
    let q3 = quad_3x3(f * 4 + 3)?;

    for r in 0..3 {
        for c in 0..3 {
            grid[r][c] = q0[r][c];
            grid[c][4 - r] = q1[r][c];
            grid[4 - r][4 - c] = q2[r][c];
            grid[4 - c][r] = q3[r][c];
        }
    }
    Ok(grid)
}

fn extract_pipe_path(sketch: &SketchOutput) -> Result<Vec<[f64; 3]>, String> {
    if let Some(pts) = sketch.path_3d_world()
        && pts.len() >= 2
    {
        return Ok(pts);
    }
    let mut world_pts: Vec<[f64; 3]> = Vec::new();
    for ci in 0..sketch.sketch.curves.len() {
        let poly = sketch.sketch.polyline(ci);
        for v in poly {
            let w = sketch.point_3d([v.x, v.y, 0.0]);
            if world_pts.last().is_none_or(|prev| {
                let dx = prev[0] - w[0];
                let dy = prev[1] - w[1];
                let dz = prev[2] - w[2];
                (dx * dx + dy * dy + dz * dz) > 1.0e-8
            }) {
                world_pts.push(w);
            }
        }
    }
    if world_pts.len() < 2 {
        return Err("Form pipe path needs at least 2 points".into());
    }
    if world_pts.len() > 64 {
        let step = (world_pts.len() - 1) as f64 / 63.0;
        let mut sampled = Vec::with_capacity(64);
        for i in 0..64 {
            let idx = ((i as f64) * step).round() as usize;
            sampled.push(world_pts[idx.min(world_pts.len() - 1)]);
        }
        return Ok(sampled);
    }
    Ok(world_pts)
}

fn read_text(node_type: &str, values: &serde_json::Value, key: &str, default: &str) -> String {
    values
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(ToOwned::to_owned)
        .or_else(|| {
            nodecraft_node_contract::resolve_choice_value(node_type, values, key)
                .ok()
                .map(ToOwned::to_owned)
        })
        .unwrap_or_else(|| default.to_owned())
}

fn read_number(node_type: &str, values: &serde_json::Value, key: &str, default: f64) -> f64 {
    values
        .get(key)
        .and_then(serde_json::Value::as_f64)
        .or_else(|| nodecraft_node_contract::resolve_number(node_type, values, key))
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use nodecraft_protocol::Request;
    use nodecraft_solidcore::{Brep, scx_stitch};

    fn volume(brep: &Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("brep record");
        nodecraft_step::record_volume(&record).expect("brep volume")
    }

    fn eval_form(values: serde_json::Value) -> Arc<Brep> {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["f"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "f", "type": "form", "cache": {"key": "f"}, "values": values}
            ],
            "connections": []
        }))
        .expect("form request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let part = out.exact_parts.get("f").expect("form part");
        assert_eq!(part.bodies.len(), 1);
        part.bodies[0].brep.clone()
    }

    #[test]
    fn form_quadball_produces_watertight_nurbs_solid() {
        let brep = eval_form(serde_json::json!({
            "primitive": "quadball", "width": 40.0, "spansU": 2, "subdivisions": 0
        }));
        assert!(scx_stitch::open_edges(brep.inner()).is_empty(), "quadball must be watertight");
        let vol = volume(&brep);
        assert!(vol > 15_000.0 && vol < 35_000.0, "unexpected quadball volume {vol}");
    }

    #[test]
    fn form_box_creased_is_larger_than_smooth_and_both_watertight() {
        let smooth = eval_form(serde_json::json!({
            "primitive": "box", "width": 30.0, "depth": 30.0, "height": 30.0,
            "spansU": 1, "spansV": 1, "spansW": 1, "creaseSharpness": 0.0
        }));
        let sharp = eval_form(serde_json::json!({
            "primitive": "box", "width": 30.0, "depth": 30.0, "height": 30.0,
            "spansU": 1, "spansV": 1, "spansW": 1, "creaseSharpness": 10.0
        }));
        assert!(scx_stitch::open_edges(smooth.inner()).is_empty());
        assert!(scx_stitch::open_edges(sharp.inner()).is_empty());
        let v_smooth = volume(&smooth);
        let v_sharp = volume(&sharp);
        assert!(
            v_sharp > v_smooth,
            "creased box ({v_sharp}) must be larger than smooth ({v_smooth})"
        );
    }

    #[test]
    fn form_cylinder_torus_and_plane_build_cleanly() {
        let cyl = eval_form(serde_json::json!({
            "primitive": "cylinder", "width": 30.0, "height": 40.0, "spansU": 4, "spansV": 2
        }));
        assert!(scx_stitch::open_edges(cyl.inner()).is_empty());

        let torus = eval_form(serde_json::json!({
            "primitive": "torus", "outerRadius": 25.0, "innerRadius": 8.0, "spansU": 4, "spansV": 4
        }));
        assert!(scx_stitch::open_edges(torus.inner()).is_empty());

        let plane = eval_form(serde_json::json!({
            "primitive": "plane", "width": 40.0, "depth": 40.0, "spansU": 2, "spansV": 2, "bulge": 0.4
        }));
        assert!(!scx_stitch::open_edges(plane.inner()).is_empty());
    }

    #[test]
    fn authored_cage_extrude_soft_select_symmetry_and_json_roundtrip_evaluate_watertight() {
        let vals = serde_json::json!({
            "primitive": "box", "width": 30.0, "depth": 30.0, "height": 30.0,
            "spansU": 2, "spansV": 2, "spansW": 2, "symmetry": "mirror_x"
        });
        let (mut cage, is_open) = build_base_cage_from_values(&vals, &[]).unwrap();
        assert!(!is_open);

        // Ray pick top face (+Z) and extrude it outward by 12 mm.
        let (hit_face, _) =
            cage.ray_hit_face([5.0, 5.0, 100.0], [0.0, 0.0, -1.0]).expect("ray hits top face");
        let before_faces = cage.faces.len();
        let cap_faces = cage.extrude_faces(&[hit_face], 12.0, None).expect("extrude face");
        assert_eq!(cap_faces, vec![hit_face]);
        assert_eq!(cage.faces.len(), before_faces + 4, "1 quad face extrude adds 4 side walls");

        // Soft-select a +X vertex and translate with Mirror X symmetry.
        let pos_x_vid = cage
            .points
            .iter()
            .position(|p| p[0] > 10.0 && p[1].abs() < 1.0 && p[2].abs() < 1.0)
            .expect("positive X vertex");
        let neg_x_vid = cage
            .points
            .iter()
            .position(|p| {
                (p[0] + cage.points[pos_x_vid][0]).abs() < 1e-3
                    && p[1].abs() < 1.0
                    && p[2].abs() < 1.0
            })
            .expect("mirror negative X vertex");
        let base_pts = cage.points.clone();
        let w = cage.soft_selection_weights(&[pos_x_vid], 20.0, SoftFalloff::Smooth);
        assert!(w.len() > 1, "soft selection must affect neighbors");
        cage.apply_translation(&base_pts, &w, [6.0, 0.0, 0.0]);
        assert!((cage.points[pos_x_vid][0] - (base_pts[pos_x_vid][0] + 6.0)).abs() < 1e-6);
        assert!(
            (cage.points[neg_x_vid][0] - (base_pts[neg_x_vid][0] - 6.0)).abs() < 1e-6,
            "mirror X symmetry must move opposite vertex by -6"
        );

        // Edge loop selection & creasing starting from a valence-4 equatorial edge.
        let valence4_edge = cage
            .edges()
            .into_iter()
            .find(|&[a, b]| a == pos_x_vid || b == pos_x_vid)
            .expect("edge at valence-4 vertex");
        let loop_edges = cage.select_edge_loop(valence4_edge);
        assert!(
            loop_edges.len() >= 4,
            "edge loop should traverse multiple quads, got {}",
            loop_edges.len()
        );
        cage.set_edge_creases(&loop_edges, 5.0);
        assert!((cage.edge_sharpness(valence4_edge) - 5.0).abs() < 1e-6);

        // Serialize to node JSON and evaluate through FormNode -> watertight NURBS B-rep!
        let sculpted_brep = eval_form(serde_json::json!({
            "primitive": "box",
            "symmetry": "mirror_x",
            "cage": serde_json::to_value(&cage).unwrap()
        }));
        assert!(
            scx_stitch::open_edges(sculpted_brep.inner()).is_empty(),
            "sculpted extruded cage must produce a watertight exact NURBS solid"
        );
    }
}
