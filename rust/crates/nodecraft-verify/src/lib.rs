//! Rule-driven CAD verification above `scx` and `nodecraft-physics`.
//!
//! Evaluates geometric, manufacturing, mass, and kinematic motion rules and
//! returns structured [`RuleOutcome::Certified`] certificates or
//! [`RuleOutcome::Violated`] witnesses carrying 3D coordinates, B-rep face IDs,
//! and originating CAD feature node IDs for automated repair loops and 3D
//! viewport overlays.

use nodecraft_physics::{M_TO_MM, MM_TO_M, PhysicsScene, sweep_no_collisions};
use nodecraft_solidcore::Brep;
use rapier3d_f64::parry::query::{self, PointQuery, Ray, RayCast};
use rapier3d_f64::parry::shape::TriMesh;
use rapier3d_f64::prelude::{Pose, Vector};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

/// One evaluated solid body with its exact B-rep, display triangle mesh, and
/// feature provenance so witnesses can attribute failures to exact CAD nodes.
#[derive(Clone, Debug)]
pub struct VerifiedBody {
    pub id: String,
    pub brep: Arc<Brep>,
    pub mesh: nodecraft_protocol::Mesh,
    /// Ordered node IDs that created/transformed this body.
    pub provenance: Vec<String>,
    /// Optional per-B-rep-face originating node ID.
    pub face_origins: Vec<Option<String>>,
}

impl VerifiedBody {
    /// Resolve the best feature node ID responsible for `face_idx`, falling
    /// back to the body's provenance chain.
    #[must_use]
    pub fn feature_for_face(&self, face_idx: Option<usize>) -> Vec<String> {
        let mut nodes = BTreeSet::new();
        if let Some(idx) = face_idx
            && let Some(Some(origin)) = self.face_origins.get(idx)
        {
            nodes.insert(origin.clone());
        }
        if nodes.is_empty() {
            for p in &self.provenance {
                nodes.insert(p.clone());
            }
        }
        nodes.into_iter().collect()
    }

    fn trimesh_m(&self) -> Result<(TriMesh, Vec<Option<usize>>), String> {
        if self.mesh.vertices.is_empty() || self.mesh.faces.is_empty() {
            return Err(format!("body {:?} has an empty triangle mesh", self.id));
        }
        let pts: Vec<Vector> = self
            .mesh
            .vertices
            .iter()
            .map(|&[x, y, z]| {
                Vector::new(f64::from(x) * MM_TO_M, f64::from(y) * MM_TO_M, f64::from(z) * MM_TO_M)
            })
            .collect();
        let tri_faces = tri_to_brep_face(&self.mesh);
        let trimesh = TriMesh::new(pts, self.mesh.faces.clone())
            .map_err(|err| format!("invalid mesh on body {:?}: {err:?}", self.id))?;
        Ok((trimesh, tri_faces))
    }
}

fn tri_to_brep_face(mesh: &nodecraft_protocol::Mesh) -> Vec<Option<usize>> {
    let mut out = vec![None; mesh.faces.len()];
    for (tri_idx, group) in mesh.face_groups.iter().enumerate() {
        if tri_idx >= out.len() {
            break;
        }
        if let Some(tail) = group.rsplit_once("face:").map(|(_, t)| t)
            && let Ok(face_id) = tail.parse::<usize>()
        {
            out[tri_idx] = Some(face_id);
        }
    }
    out
}

/// Declarative CAD verification rule.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum Rule {
    /// Prove outward watertight solid validity via `scx_check::contract`.
    ValidSolid { body: String },
    /// Exact B-rep volume bounds (mm^3) via `scx_mass::volume`.
    VolumeRange { body: String, min_mm3: Option<f64>, max_mm3: Option<f64> },
    /// Exact B-rep mass bounds (kg) via `scx_mass::volume * density_kg_m3`.
    MassRange { body: String, density_kg_m3: f64, min_kg: Option<f64>, max_kg: Option<f64> },
    /// Require zero volumetric overlap between two bodies.
    NoInterference { body_a: String, body_b: String },
    /// Require at least `min_mm` separation between two bodies.
    Clearance { body_a: String, body_b: String, min_mm: f64 },
    /// Require side faces (non-parallel to `pull_dir`) to have at least
    /// `min_deg` draft angle relative to `pull_dir`.
    DraftAngle { body: String, pull_dir: [f64; 3], min_deg: f64 },
    /// Require opposing wall thickness across `body` to be at least `min_mm`.
    MinWall { body: String, min_mm: f64 },
    /// Require zero collisions (and `min_clearance_mm`) over kinematic joint
    /// motion using `nodecraft-physics`.
    NoMotionCollisions { scene: PhysicsScene, samples_per_joint: usize, min_clearance_mm: f64 },
}

impl Rule {
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::ValidSolid { body } => format!("valid_solid({body})"),
            Self::VolumeRange { body, .. } => format!("volume_range({body})"),
            Self::MassRange { body, .. } => format!("mass_range({body})"),
            Self::NoInterference { body_a, body_b } => {
                format!("no_interference({body_a}, {body_b})")
            }
            Self::Clearance { body_a, body_b, min_mm } => {
                format!("clearance({body_a}, {body_b} >= {min_mm:.2}mm)")
            }
            Self::DraftAngle { body, min_deg, .. } => {
                format!("draft_angle({body} >= {min_deg:.1}deg)")
            }
            Self::MinWall { body, min_mm } => format!("min_wall({body} >= {min_mm:.2}mm)"),
            Self::NoMotionCollisions { .. } => "no_motion_collisions()".to_owned(),
        }
    }
}

/// Concrete geometric and feature-level evidence of a rule violation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Witness {
    pub summary: String,
    /// Key 3D coordinates in millimetres (e.g. closest point pair or worst point).
    pub points_mm: Vec<[f64; 3]>,
    pub bodies: Vec<String>,
    /// Offending `(body_id, brep_face_index)` pairs when known.
    pub faces: Vec<(String, usize)>,
    /// Originating CAD feature node IDs to target in a repair loop.
    pub feature_nodes: Vec<String>,
    /// Failing `(joint_id, joint_value)` for motion collision witnesses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_state: Option<(String, f64)>,
}

/// Result of evaluating a single [`Rule`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "camelCase")]
pub enum RuleOutcome {
    Certified { measured: f64, margin: f64, unit: String },
    Violated { measured: f64, limit: f64, unit: String, witness: Witness },
}

/// Named evaluation report for one [`Rule`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RuleReport {
    pub rule: String,
    pub outcome: RuleOutcome,
}

impl RuleReport {
    #[must_use]
    pub fn is_certified(&self) -> bool {
        matches!(self.outcome, RuleOutcome::Certified { .. })
    }
}

/// Aggregate verification report across a rule set.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerificationReport {
    pub passed: bool,
    pub results: Vec<RuleReport>,
}

/// Evaluate all `rules` against `bodies` and return a structured report of
/// certificates and violating witnesses.
pub fn verify_all(bodies: &[VerifiedBody], rules: &[Rule]) -> Result<VerificationReport, String> {
    let by_id: HashMap<&str, &VerifiedBody> = bodies.iter().map(|b| (b.id.as_str(), b)).collect();
    let mut results = Vec::with_capacity(rules.len());
    for rule in rules {
        let outcome = evaluate_rule(&by_id, rule)?;
        results.push(RuleReport { rule: rule.label(), outcome });
    }
    let passed = results.iter().all(RuleReport::is_certified);
    Ok(VerificationReport { passed, results })
}

fn evaluate_rule(
    bodies: &HashMap<&str, &VerifiedBody>,
    rule: &Rule,
) -> Result<RuleOutcome, String> {
    match rule {
        Rule::ValidSolid { body } => {
            let b = bodies.get(body.as_str()).ok_or_else(|| format!("unknown body {body:?}"))?;
            let solid = nodecraft_solidcore::SolidBody::new((*b.brep).clone());
            match solid.prove() {
                Ok(()) => Ok(RuleOutcome::Certified {
                    measured: 1.0,
                    margin: 1.0,
                    unit: "valid".to_owned(),
                }),
                Err(err) => Ok(RuleOutcome::Violated {
                    measured: 0.0,
                    limit: 1.0,
                    unit: "valid".to_owned(),
                    witness: Witness {
                        summary: format!("B-rep contract check failed on {body}: {err}"),
                        points_mm: Vec::new(),
                        bodies: vec![body.clone()],
                        faces: Vec::new(),
                        feature_nodes: b.feature_for_face(None),
                        joint_state: None,
                    },
                }),
            }
        }
        Rule::VolumeRange { body, min_mm3, max_mm3 } => {
            let b = bodies.get(body.as_str()).ok_or_else(|| format!("unknown body {body:?}"))?;
            let vol = exact_volume_mm3(&b.brep)?;
            check_bounds(vol, *min_mm3, *max_mm3, "mm^3", b)
        }
        Rule::MassRange { body, density_kg_m3, min_kg, max_kg } => {
            let b = bodies.get(body.as_str()).ok_or_else(|| format!("unknown body {body:?}"))?;
            let vol_mm3 = exact_volume_mm3(&b.brep)?;
            let mass_kg = vol_mm3 * 1.0e-9 * density_kg_m3.max(0.0);
            check_bounds(mass_kg, *min_kg, *max_kg, "kg", b)
        }
        Rule::NoInterference { body_a, body_b } => {
            check_clearance_pair(bodies, body_a, body_b, 0.0)
        }
        Rule::Clearance { body_a, body_b, min_mm } => {
            check_clearance_pair(bodies, body_a, body_b, *min_mm)
        }
        Rule::DraftAngle { body, pull_dir, min_deg } => {
            let b = bodies.get(body.as_str()).ok_or_else(|| format!("unknown body {body:?}"))?;
            check_draft_angle(b, *pull_dir, *min_deg)
        }
        Rule::MinWall { body, min_mm } => {
            let b = bodies.get(body.as_str()).ok_or_else(|| format!("unknown body {body:?}"))?;
            check_min_wall(b, *min_mm)
        }
        Rule::NoMotionCollisions { scene, samples_per_joint, min_clearance_mm } => {
            match sweep_no_collisions(scene, *samples_per_joint, *min_clearance_mm)? {
                Ok(cert) => Ok(RuleOutcome::Certified {
                    measured: cert.min_clearance_mm,
                    margin: cert.min_clearance_mm - *min_clearance_mm,
                    unit: "mm".to_owned(),
                }),
                Err(w) => {
                    let mut feature_nodes = BTreeSet::new();
                    if let Some(f) = w.feature_a {
                        feature_nodes.insert(f);
                    }
                    if let Some(f) = w.feature_b {
                        feature_nodes.insert(f);
                    }
                    Ok(RuleOutcome::Violated {
                        measured: w.clearance_mm,
                        limit: *min_clearance_mm,
                        unit: "mm".to_owned(),
                        witness: Witness {
                            summary: format!(
                                "bodies {} and {} collide/violate clearance ({:.3} mm) at joint {} = {:.3}",
                                w.body_a, w.body_b, w.clearance_mm, w.joint_id, w.joint_value
                            ),
                            points_mm: vec![w.point_a_mm, w.point_b_mm],
                            bodies: vec![w.body_a, w.body_b],
                            faces: Vec::new(),
                            feature_nodes: feature_nodes.into_iter().collect(),
                            joint_state: Some((w.joint_id, w.joint_value)),
                        },
                    })
                }
            }
        }
    }
}

fn exact_volume_mm3(brep: &Brep) -> Result<f64, String> {
    nodecraft_solidcore::SolidBody::new(brep.clone())
        .volume()
        .map_err(|e| format!("exact volume failed: {e}"))
}

fn check_bounds(
    measured: f64,
    min: Option<f64>,
    max: Option<f64>,
    unit: &str,
    body: &VerifiedBody,
) -> Result<RuleOutcome, String> {
    if let Some(lo) = min
        && measured < lo
    {
        return Ok(RuleOutcome::Violated {
            measured,
            limit: lo,
            unit: unit.to_owned(),
            witness: Witness {
                summary: format!(
                    "{} is {:.4} {unit}, below minimum {:.4} {unit}",
                    body.id, measured, lo
                ),
                points_mm: Vec::new(),
                bodies: vec![body.id.clone()],
                faces: Vec::new(),
                feature_nodes: body.feature_for_face(None),
                joint_state: None,
            },
        });
    }
    if let Some(hi) = max
        && measured > hi
    {
        return Ok(RuleOutcome::Violated {
            measured,
            limit: hi,
            unit: unit.to_owned(),
            witness: Witness {
                summary: format!(
                    "{} is {:.4} {unit}, above maximum {:.4} {unit}",
                    body.id, measured, hi
                ),
                points_mm: Vec::new(),
                bodies: vec![body.id.clone()],
                faces: Vec::new(),
                feature_nodes: body.feature_for_face(None),
                joint_state: None,
            },
        });
    }
    let margin = match (min, max) {
        (Some(lo), Some(hi)) => (measured - lo).min(hi - measured),
        (Some(lo), None) => measured - lo,
        (None, Some(hi)) => hi - measured,
        (None, None) => 0.0,
    };
    Ok(RuleOutcome::Certified { measured, margin, unit: unit.to_owned() })
}

fn check_clearance_pair(
    bodies: &HashMap<&str, &VerifiedBody>,
    body_a: &str,
    body_b: &str,
    min_mm: f64,
) -> Result<RuleOutcome, String> {
    let a = bodies.get(body_a).ok_or_else(|| format!("unknown body {body_a:?}"))?;
    let b = bodies.get(body_b).ok_or_else(|| format!("unknown body {body_b:?}"))?;
    let (mesh_a, faces_a) = a.trimesh_m()?;
    let (mesh_b, faces_b) = b.trimesh_m()?;
    let id = Pose::IDENTITY;
    let max_dist_m = (min_mm.max(0.0) + 1000.0) * MM_TO_M;

    // Check closest points & intersection between the two triangle meshes.
    let cp = query::closest_points(&id, &mesh_a, &id, &mesh_b, max_dist_m)
        .map_err(|e| format!("closest_points failed: {e:?}"))?;

    match cp {
        query::ClosestPoints::Intersecting => {
            // Find an overlapping point witness via contact query.
            let (pa_mm, pb_mm, face_a, face_b) =
                if let Ok(Some(contact)) = query::contact(&id, &mesh_a, &id, &mesh_b, 1.0e-3) {
                    let pa = [
                        contact.point1.x * M_TO_MM,
                        contact.point1.y * M_TO_MM,
                        contact.point1.z * M_TO_MM,
                    ];
                    let pb = [
                        contact.point2.x * M_TO_MM,
                        contact.point2.y * M_TO_MM,
                        contact.point2.z * M_TO_MM,
                    ];
                    let fa = nearest_face_for_point(&mesh_a, &faces_a, contact.point1);
                    let fb = nearest_face_for_point(&mesh_b, &faces_b, contact.point2);
                    (pa, pb, fa, fb)
                } else {
                    ([0.0; 3], [0.0; 3], None, None)
                };
            let mut features = BTreeSet::new();
            features.extend(a.feature_for_face(face_a));
            features.extend(b.feature_for_face(face_b));
            let mut faces = Vec::new();
            if let Some(f) = face_a {
                faces.push((a.id.clone(), f));
            }
            if let Some(f) = face_b {
                faces.push((b.id.clone(), f));
            }
            Ok(RuleOutcome::Violated {
                measured: 0.0,
                limit: min_mm,
                unit: "mm".to_owned(),
                witness: Witness {
                    summary: format!("bodies {body_a} and {body_b} interfere"),
                    points_mm: vec![pa_mm, pb_mm],
                    bodies: vec![a.id.clone(), b.id.clone()],
                    faces,
                    feature_nodes: features.into_iter().collect(),
                    joint_state: None,
                },
            })
        }
        query::ClosestPoints::WithinMargin(pa, pb) => {
            let dist_mm = (pb - pa).length() * M_TO_MM;
            if dist_mm < min_mm - 1.0e-6 {
                let fa = nearest_face_for_point(&mesh_a, &faces_a, pa);
                let fb = nearest_face_for_point(&mesh_b, &faces_b, pb);
                let mut features = BTreeSet::new();
                features.extend(a.feature_for_face(fa));
                features.extend(b.feature_for_face(fb));
                let mut faces = Vec::new();
                if let Some(f) = fa {
                    faces.push((a.id.clone(), f));
                }
                if let Some(f) = fb {
                    faces.push((b.id.clone(), f));
                }
                Ok(RuleOutcome::Violated {
                    measured: dist_mm,
                    limit: min_mm,
                    unit: "mm".to_owned(),
                    witness: Witness {
                        summary: format!(
                            "clearance between {body_a} and {body_b} is {dist_mm:.3} mm (min {min_mm:.3} mm)"
                        ),
                        points_mm: vec![
                            [pa.x * M_TO_MM, pa.y * M_TO_MM, pa.z * M_TO_MM],
                            [pb.x * M_TO_MM, pb.y * M_TO_MM, pb.z * M_TO_MM],
                        ],
                        bodies: vec![a.id.clone(), b.id.clone()],
                        faces,
                        feature_nodes: features.into_iter().collect(),
                        joint_state: None,
                    },
                })
            } else {
                Ok(RuleOutcome::Certified {
                    measured: dist_mm,
                    margin: dist_mm - min_mm,
                    unit: "mm".to_owned(),
                })
            }
        }
        query::ClosestPoints::Disjoint => {
            let dist_mm = query::distance(&id, &mesh_a, &id, &mesh_b)
                .map(|d| d.distance * M_TO_MM)
                .unwrap_or(max_dist_m * M_TO_MM);
            Ok(RuleOutcome::Certified {
                measured: dist_mm,
                margin: dist_mm - min_mm,
                unit: "mm".to_owned(),
            })
        }
    }
}

fn nearest_face_for_point(
    mesh: &TriMesh,
    tri_faces: &[Option<usize>],
    point: Vector,
) -> Option<usize> {
    let (_, feature) = mesh.project_local_point_and_get_feature(point);
    match feature {
        rapier3d_f64::parry::shape::FeatureId::Face(tri) => {
            let idx = (tri as usize) % mesh.num_triangles().max(1);
            tri_faces.get(idx).copied().flatten()
        }
        _ => None,
    }
}

fn check_draft_angle(
    body: &VerifiedBody,
    pull_dir: [f64; 3],
    min_deg: f64,
) -> Result<RuleOutcome, String> {
    let pull = Vector::new(pull_dir[0], pull_dir[1], pull_dir[2]);
    let norm = pull.length();
    if !(norm > 1.0e-12) {
        return Err("draft pull_dir must be non-zero".to_owned());
    }
    let pull = pull / norm;
    let tri_faces = tri_to_brep_face(&body.mesh);

    let mut worst_deg = 90.0_f64;
    let mut worst_point = [0.0; 3];
    let mut worst_face: Option<usize> = None;

    for (tri_idx, &[i0, i1, i2]) in body.mesh.faces.iter().enumerate() {
        let (Some(&a), Some(&b), Some(&c)) = (
            body.mesh.vertices.get(i0 as usize),
            body.mesh.vertices.get(i1 as usize),
            body.mesh.vertices.get(i2 as usize),
        ) else {
            continue;
        };
        let va = Vector::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
        let vb = Vector::new(f64::from(b[0]), f64::from(b[1]), f64::from(b[2]));
        let vc = Vector::new(f64::from(c[0]), f64::from(c[1]), f64::from(c[2]));
        let n = (vb - va).cross(vc - va);
        let area2 = n.length();
        if area2 < 1.0e-9 {
            continue;
        }
        let unit_n = n / area2;
        let dot = unit_n.dot(pull).abs().clamp(0.0, 1.0);
        // Skip top/bottom faces nearly parallel to the parting plane (dot > 0.99).
        if dot > 0.99 {
            continue;
        }
        // Draft angle = angle between face tangent and pull_dir = asin(|n · pull|).
        let draft_deg = dot.asin().to_degrees();
        if draft_deg < worst_deg {
            worst_deg = draft_deg;
            let center = (va + vb + vc) / 3.0;
            worst_point = [center.x, center.y, center.z];
            worst_face = tri_faces.get(tri_idx).copied().flatten();
        }
    }

    if worst_deg < min_deg - 1.0e-6 {
        let faces = worst_face.map(|f| vec![(body.id.clone(), f)]).unwrap_or_default();
        Ok(RuleOutcome::Violated {
            measured: worst_deg,
            limit: min_deg,
            unit: "deg".to_owned(),
            witness: Witness {
                summary: format!(
                    "draft angle on {} is {:.2}° (min {:.2}°)",
                    body.id, worst_deg, min_deg
                ),
                points_mm: vec![worst_point],
                bodies: vec![body.id.clone()],
                faces,
                feature_nodes: body.feature_for_face(worst_face),
                joint_state: None,
            },
        })
    } else {
        Ok(RuleOutcome::Certified {
            measured: worst_deg,
            margin: worst_deg - min_deg,
            unit: "deg".to_owned(),
        })
    }
}

fn check_min_wall(body: &VerifiedBody, min_mm: f64) -> Result<RuleOutcome, String> {
    let (trimesh, tri_faces) = body.trimesh_m()?;
    let id = Pose::IDENTITY;
    let eps_m = 1.0e-5; // 0.01 mm inward bias so ray doesn't self-hit origin triangle.

    let mut thinnest_mm = f64::INFINITY;
    let mut best_pair: Option<([f64; 3], [f64; 3], Option<usize>, Option<usize>)> = None;

    for (tri_idx, &[i0, i1, i2]) in body.mesh.faces.iter().enumerate() {
        let (Some(&a), Some(&b), Some(&c)) = (
            body.mesh.vertices.get(i0 as usize),
            body.mesh.vertices.get(i1 as usize),
            body.mesh.vertices.get(i2 as usize),
        ) else {
            continue;
        };
        let va = Vector::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
        let vb = Vector::new(f64::from(b[0]), f64::from(b[1]), f64::from(b[2]));
        let vc = Vector::new(f64::from(c[0]), f64::from(c[1]), f64::from(c[2]));
        let n = (vb - va).cross(vc - va);
        let area2 = n.length();
        if area2 < 1.0e-7 {
            continue;
        }
        let unit_n = n / area2;
        let center_mm = (va + vb + vc) / 3.0;
        let origin_m = center_mm * MM_TO_M - unit_n * eps_m;
        let ray = Ray::new(origin_m, -unit_n);
        if let Some(hit) = trimesh.cast_ray_and_get_normal(&id, &ray, 10.0, false) {
            let thickness_mm = (hit.time_of_impact + eps_m) * M_TO_MM;
            if thickness_mm > 0.05 && thickness_mm < thinnest_mm {
                thinnest_mm = thickness_mm;
                let hit_pt = ray.point_at(hit.time_of_impact);
                let face_a = tri_faces.get(tri_idx).copied().flatten();
                let face_b = nearest_face_for_point(&trimesh, &tri_faces, hit_pt);
                best_pair = Some((
                    [center_mm.x, center_mm.y, center_mm.z],
                    [hit_pt.x * M_TO_MM, hit_pt.y * M_TO_MM, hit_pt.z * M_TO_MM],
                    face_a,
                    face_b,
                ));
            }
        }
    }

    if !thinnest_mm.is_finite() {
        return Err(format!("could not measure wall thickness on body {:?}", body.id));
    }

    if thinnest_mm < min_mm - 1.0e-6 {
        let (pa, pb, fa, fb) = best_pair.unwrap_or(([0.0; 3], [0.0; 3], None, None));
        let mut features = BTreeSet::new();
        features.extend(body.feature_for_face(fa));
        features.extend(body.feature_for_face(fb));
        let mut faces = Vec::new();
        if let Some(f) = fa {
            faces.push((body.id.clone(), f));
        }
        if let Some(f) = fb {
            faces.push((body.id.clone(), f));
        }
        Ok(RuleOutcome::Violated {
            measured: thinnest_mm,
            limit: min_mm,
            unit: "mm".to_owned(),
            witness: Witness {
                summary: format!(
                    "minimum wall thickness on {} is {:.3} mm (min {:.3} mm)",
                    body.id, thinnest_mm, min_mm
                ),
                points_mm: vec![pa, pb],
                bodies: vec![body.id.clone()],
                faces,
                feature_nodes: features.into_iter().collect(),
                joint_state: None,
            },
        })
    } else {
        Ok(RuleOutcome::Certified {
            measured: thinnest_mm,
            margin: thinnest_mm - min_mm,
            unit: "mm".to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_physics::{BodyMotion, CollisionShape, JointKind, JointSpec, RigidBodySpec};

    fn make_box_body(
        id: &str,
        origin: [f64; 3],
        size: [f64; 3],
        feature_node: &str,
    ) -> VerifiedBody {
        use nodecraft_solidcore::scx_make;
        use nodecraft_solidcore::scx_num::frame::Frame;
        use nodecraft_solidcore::scx_num::units::Length;
        use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
        let frame = Frame::new(Point3::new(origin[0], origin[1], origin[2]), Vec3::Z, Vec3::X)
            .expect("box frame");
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::block(&frame, size.map(Length::from_mm), cx)
        })
        .expect("scx box");
        let brep = Arc::new(Brep::new(made.body));
        let display = nodecraft_layers::tessellate_kernel(&brep, 0.25).expect("tessellate box");
        VerifiedBody {
            id: id.into(),
            brep,
            mesh: display.mesh,
            provenance: vec![feature_node.into()],
            face_origins: vec![Some(feature_node.into()); 6],
        }
    }

    #[test]
    fn valid_solid_mass_and_wall_rules_certify_and_witness_violations() {
        // 20 x 20 x 2 mm thin plate -> volume = 800 mm^3, min wall = 2.0 mm.
        let plate = make_box_body("plate", [0.0, 0.0, 0.0], [20.0, 20.0, 2.0], "plate_extrude");
        let report = verify_all(
            &[plate],
            &[
                Rule::ValidSolid { body: "plate".into() },
                Rule::VolumeRange {
                    body: "plate".into(),
                    min_mm3: Some(790.0),
                    max_mm3: Some(810.0),
                },
                Rule::MassRange {
                    body: "plate".into(),
                    density_kg_m3: 2700.0,
                    min_kg: Some(0.002),
                    max_kg: Some(0.003),
                },
                Rule::MinWall { body: "plate".into(), min_mm: 3.0 },
                Rule::DraftAngle { body: "plate".into(), pull_dir: [0.0, 0.0, 1.0], min_deg: 2.0 },
            ],
        )
        .expect("verify_all");

        assert!(!report.passed);
        assert!(report.results[0].is_certified(), "box must be valid solid");
        assert!(report.results[1].is_certified(), "volume 800mm^3 in [790, 810]");
        assert!(report.results[2].is_certified(), "mass ~2.16g in [2g, 3g]");

        // Min wall 2mm < 3mm -> violated with exact 3D witness + feature provenance.
        match &report.results[3].outcome {
            RuleOutcome::Violated { measured, witness, .. } => {
                assert!((*measured - 2.0).abs() < 0.1, "expected ~2mm wall, got {measured}");
                assert_eq!(witness.points_mm.len(), 2);
                assert_eq!(witness.feature_nodes, vec!["plate_extrude".to_owned()]);
            }
            other => panic!("expected min_wall violation, got {other:?}"),
        }

        // Vertical box walls have 0 deg draft < 2 deg -> violated with feature attribution.
        match &report.results[4].outcome {
            RuleOutcome::Violated { measured, witness, .. } => {
                assert!(*measured < 0.1, "expected ~0 deg draft, got {measured}");
                assert_eq!(witness.feature_nodes, vec!["plate_extrude".to_owned()]);
            }
            other => panic!("expected draft violation, got {other:?}"),
        }
    }

    #[test]
    fn clearance_and_interference_return_closest_point_witness_and_feature_nodes() {
        let a = make_box_body("hub", [0.0, 0.0, 0.0], [10.0, 10.0, 10.0], "hub_node");
        let b = make_box_body("shroud", [11.5, 0.0, 0.0], [10.0, 10.0, 10.0], "shroud_node");
        // Gap is 1.5 mm: passes NoInterference, fails Clearance >= 2.0 mm.
        let report = verify_all(
            &[a, b],
            &[
                Rule::NoInterference { body_a: "hub".into(), body_b: "shroud".into() },
                Rule::Clearance { body_a: "hub".into(), body_b: "shroud".into(), min_mm: 2.0 },
            ],
        )
        .expect("verify pair");

        assert!(report.results[0].is_certified());
        match &report.results[1].outcome {
            RuleOutcome::Violated { measured, witness, .. } => {
                assert!((*measured - 1.5).abs() < 0.05, "expected 1.5mm gap, got {measured}");
                assert_eq!(witness.points_mm.len(), 2);
                assert!(witness.feature_nodes.contains(&"hub_node".to_owned()));
                assert!(witness.feature_nodes.contains(&"shroud_node".to_owned()));
            }
            other => panic!("expected clearance violation, got {other:?}"),
        }
    }

    #[test]
    fn motion_collision_rule_surfaces_joint_angle_and_feature_witness() {
        let scene = PhysicsScene {
            gravity_m_s2: [0.0, 0.0, 0.0],
            ground_plane_z_mm: None,
            bodies: vec![
                RigidBodySpec {
                    id: "base".into(),
                    motion: BodyMotion::Fixed,
                    shape: CollisionShape::Box { half_extents_mm: [5.0, 5.0, 5.0] },
                    initial_pos_mm: [0.0, 0.0, 0.0],
                    initial_rot_quat: [0.0, 0.0, 0.0, 1.0],
                    density_kg_m3: 2700.0,
                    mass_override_kg: None,
                    friction: 0.5,
                    restitution: 0.0,
                    linear_damping: 0.0,
                    angular_damping: 0.0,
                    feature_node: Some("base_box".into()),
                },
                RigidBodySpec {
                    id: "arm".into(),
                    motion: BodyMotion::Dynamic,
                    shape: CollisionShape::Box { half_extents_mm: [40.0, 4.0, 4.0] },
                    initial_pos_mm: [45.0, 0.0, 0.0],
                    initial_rot_quat: [0.0, 0.0, 0.0, 1.0],
                    density_kg_m3: 2700.0,
                    mass_override_kg: None,
                    friction: 0.5,
                    restitution: 0.0,
                    linear_damping: 0.0,
                    angular_damping: 0.0,
                    feature_node: Some("arm_extrude".into()),
                },
                RigidBodySpec {
                    id: "stop".into(),
                    motion: BodyMotion::Fixed,
                    shape: CollisionShape::Box { half_extents_mm: [6.0, 6.0, 15.0] },
                    initial_pos_mm: [0.0, 50.0, 0.0],
                    initial_rot_quat: [0.0, 0.0, 0.0, 1.0],
                    density_kg_m3: 2700.0,
                    mass_override_kg: None,
                    friction: 0.5,
                    restitution: 0.0,
                    linear_damping: 0.0,
                    angular_damping: 0.0,
                    feature_node: Some("stop_post".into()),
                },
            ],
            joints: vec![JointSpec {
                id: "shoulder".into(),
                parent: "base".into(),
                child: "arm".into(),
                anchor_parent_mm: [0.0, 0.0, 0.0],
                anchor_child_mm: [-45.0, 0.0, 0.0],
                kind: JointKind::Revolute {
                    axis: [0.0, 0.0, 1.0],
                    limits_rad: Some([0.0, std::f64::consts::FRAC_PI_2]),
                },
                motor: None,
                use_multibody: true,
                feature_node: None,
            }],
            allow_adjacent_collision: false,
        };
        let report = verify_all(
            &[],
            &[Rule::NoMotionCollisions { scene, samples_per_joint: 19, min_clearance_mm: 0.5 }],
        )
        .expect("verify motion");
        assert!(!report.passed);
        match &report.results[0].outcome {
            RuleOutcome::Violated { witness, .. } => {
                assert_eq!(witness.joint_state.as_ref().map(|(j, _)| j.as_str()), Some("shoulder"));
                assert!(witness.feature_nodes.contains(&"arm_extrude".to_owned()));
                assert!(witness.feature_nodes.contains(&"stop_post".to_owned()));
            }
            other => panic!("expected motion collision witness, got {other:?}"),
        }
    }
}
