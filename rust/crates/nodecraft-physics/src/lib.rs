//! Pure-Rust rigid-body dynamics, articulated joints, kinematic motion
//! collision sweeps, and robotics export (MJCF / URDF) built on `rapier3d-f64`.
//!
//! # Units
//! NodeCraft geometry is authored in **millimetres (`mm`)**, while Rapier and
//! robotics standards (MuJoCo MJCF, ROS 2 URDF) operate in **SI metres (`m`)**.
//! All public inputs and outputs of this crate use millimetres (`*_mm`) and
//! convert at the Rapier boundary via [`MM_TO_M`] / [`M_TO_MM`].

pub mod export;
pub mod motion_plan;
pub use motion_plan::*;

use rapier3d_f64::parry::query;
use rapier3d_f64::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub const MM_TO_M: f64 = 1.0e-3;
pub const M_TO_MM: f64 = 1.0e3;

/// Motion class of a rigid body in a [`PhysicsScene`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BodyMotion {
    #[default]
    Dynamic,
    Fixed,
    Kinematic,
}

/// How a triangle mesh from NodeCraft should be represented as a collider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum MeshColliderMode {
    /// Single convex hull (fastest for convex dynamic parts).
    ConvexHull,
    /// VHACD convex decomposition (accurate for concave dynamic parts such as
    /// hollow housings, shrouds, or gears).
    #[default]
    ConvexDecomposition,
    /// Exact triangle mesh (best for static / fixed housings and beds).
    Trimesh,
}

/// Collision shape of a rigid body in millimetres.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum CollisionShape {
    Box { half_extents_mm: [f64; 3] },
    Cylinder { half_height_mm: f64, radius_mm: f64 },
    Sphere { radius_mm: f64 },
    ConvexHull { vertices_mm: Vec<[f64; 3]> },
    ConvexDecomposition { vertices_mm: Vec<[f64; 3]>, triangles: Vec<[u32; 3]> },
    Trimesh { vertices_mm: Vec<[f64; 3]>, triangles: Vec<[u32; 3]> },
}

impl CollisionShape {
    /// Build a collision shape directly from a `nodecraft_protocol::Mesh`.
    #[must_use]
    pub fn from_protocol_mesh(mesh: &nodecraft_protocol::Mesh, mode: MeshColliderMode) -> Self {
        let vertices_mm: Vec<[f64; 3]> = mesh
            .vertices
            .iter()
            .map(|&[x, y, z]| [f64::from(x), f64::from(y), f64::from(z)])
            .collect();
        match mode {
            MeshColliderMode::ConvexHull => Self::ConvexHull { vertices_mm },
            MeshColliderMode::ConvexDecomposition => {
                Self::ConvexDecomposition { vertices_mm, triangles: mesh.faces.clone() }
            }
            MeshColliderMode::Trimesh => {
                Self::Trimesh { vertices_mm, triangles: mesh.faces.clone() }
            }
        }
    }

    /// Apply central inversion (`(x, y, z) -> (-x, -y, -z)`) with flipped
    /// triangle winding so a CAD body with an improper reflection placement
    /// (`det < 0`, e.g. from `mirror`) can be simulated by a proper rigid
    /// `SE(3)` Rapier body whose rotation is `-R` (`det(-R) == +1`).
    #[must_use]
    pub fn inverted(self) -> Self {
        match self {
            Self::Box { .. } | Self::Cylinder { .. } | Self::Sphere { .. } => self,
            Self::ConvexHull { vertices_mm } => Self::ConvexHull {
                vertices_mm: vertices_mm.into_iter().map(|[x, y, z]| [-x, -y, -z]).collect(),
            },
            Self::ConvexDecomposition { vertices_mm, triangles } => Self::ConvexDecomposition {
                vertices_mm: vertices_mm.into_iter().map(|[x, y, z]| [-x, -y, -z]).collect(),
                triangles: triangles.into_iter().map(|[a, b, c]| [a, c, b]).collect(),
            },
            Self::Trimesh { vertices_mm, triangles } => Self::Trimesh {
                vertices_mm: vertices_mm.into_iter().map(|[x, y, z]| [-x, -y, -z]).collect(),
                triangles: triangles.into_iter().map(|[a, b, c]| [a, c, b]).collect(),
            },
        }
    }

    fn to_shared_shape(&self) -> Result<SharedShape, String> {
        match self {
            Self::Box { half_extents_mm } => Ok(SharedShape::cuboid(
                (half_extents_mm[0] * MM_TO_M).max(1.0e-5),
                (half_extents_mm[1] * MM_TO_M).max(1.0e-5),
                (half_extents_mm[2] * MM_TO_M).max(1.0e-5),
            )),
            Self::Cylinder { half_height_mm, radius_mm } => Ok(SharedShape::cylinder(
                (half_height_mm * MM_TO_M).max(1.0e-5),
                (radius_mm * MM_TO_M).max(1.0e-5),
            )),
            Self::Sphere { radius_mm } => Ok(SharedShape::ball((radius_mm * MM_TO_M).max(1.0e-5))),
            Self::ConvexHull { vertices_mm } => {
                let pts: Vec<Vector> = vertices_mm
                    .iter()
                    .map(|&[x, y, z]| Vector::new(x * MM_TO_M, y * MM_TO_M, z * MM_TO_M))
                    .collect();
                SharedShape::convex_hull(&pts).ok_or_else(|| {
                    "convex hull collider requires at least 4 non-coplanar vertices".to_owned()
                })
            }
            Self::ConvexDecomposition { vertices_mm, triangles } => {
                if vertices_mm.is_empty() || triangles.is_empty() {
                    return Err(
                        "convex decomposition requires non-empty vertices and triangles".to_owned()
                    );
                }
                let pts: Vec<Vector> = vertices_mm
                    .iter()
                    .map(|&[x, y, z]| Vector::new(x * MM_TO_M, y * MM_TO_M, z * MM_TO_M))
                    .collect();
                Ok(SharedShape::convex_decomposition(&pts, triangles))
            }
            Self::Trimesh { vertices_mm, triangles } => {
                if vertices_mm.is_empty() || triangles.is_empty() {
                    return Err(
                        "trimesh collider requires non-empty vertices and triangles".to_owned()
                    );
                }
                let pts: Vec<Vector> = vertices_mm
                    .iter()
                    .map(|&[x, y, z]| Vector::new(x * MM_TO_M, y * MM_TO_M, z * MM_TO_M))
                    .collect();
                SharedShape::trimesh(pts, triangles.clone())
                    .map_err(|err| format!("invalid trimesh collider: {err:?}"))
            }
        }
    }
}

/// One rigid body in a [`PhysicsScene`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RigidBodySpec {
    pub id: String,
    pub motion: BodyMotion,
    pub shape: CollisionShape,
    /// Initial world position in millimetres.
    #[serde(default)]
    pub initial_pos_mm: [f64; 3],
    /// Initial world rotation quaternion `[x, y, z, w]`.
    #[serde(default = "identity_quat")]
    pub initial_rot_quat: [f64; 4],
    /// Material density in `kg/m^3` (default: 2700.0 for aluminum).
    #[serde(default = "default_density")]
    pub density_kg_m3: f64,
    /// Optional explicit mass override in `kg`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mass_override_kg: Option<f64>,
    #[serde(default = "default_friction")]
    pub friction: f64,
    #[serde(default)]
    pub restitution: f64,
    #[serde(default)]
    pub linear_damping: f64,
    #[serde(default)]
    pub angular_damping: f64,
    /// Optional originating CAD node id for feature-level witness attribution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feature_node: Option<String>,
}

fn identity_quat() -> [f64; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

fn default_density() -> f64 {
    2700.0
}

fn default_friction() -> f64 {
    0.5
}

/// Kinematic joint type connecting two bodies.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum JointKind {
    Fixed,
    /// Hinge joint about `axis` (unit vector in parent frame), with optional `[min, max]` radians.
    Revolute {
        axis: [f64; 3],
        limits_rad: Option<[f64; 2]>,
    },
    /// Linear slider along `axis` (unit vector in parent frame), with optional `[min, max]` mm.
    Prismatic {
        axis: [f64; 3],
        limits_mm: Option<[f64; 2]>,
    },
    /// Ball-and-socket joint.
    Spherical,
}

/// Optional PD position or velocity motor on a 1-DOF joint.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JointMotor {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_pos: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_vel: Option<f64>,
    #[serde(default = "default_stiffness")]
    pub stiffness: f64,
    #[serde(default = "default_damping")]
    pub damping: f64,
    #[serde(default = "default_max_force")]
    pub max_force: f64,
}

fn default_stiffness() -> f64 {
    200.0
}

fn default_damping() -> f64 {
    20.0
}

fn default_max_force() -> f64 {
    500.0
}

/// A joint connecting `parent` and `child` bodies.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JointSpec {
    pub id: String,
    pub parent: String,
    pub child: String,
    /// Joint anchor in `parent` local coordinates (mm).
    #[serde(default)]
    pub anchor_parent_mm: [f64; 3],
    /// Joint anchor in `child` local coordinates (mm).
    #[serde(default)]
    pub anchor_child_mm: [f64; 3],
    pub kind: JointKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motor: Option<JointMotor>,
    /// Use Featherstone reduced-coordinate multibody joints (ideal for serial
    /// robot arms and linkages) instead of impulse joints.
    #[serde(default = "default_true")]
    pub use_multibody: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feature_node: Option<String>,
}

fn default_true() -> bool {
    true
}

/// Complete declarative physics & kinematic assembly scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PhysicsScene {
    #[serde(default = "default_gravity")]
    pub gravity_m_s2: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ground_plane_z_mm: Option<f64>,
    #[serde(default)]
    pub bodies: Vec<RigidBodySpec>,
    #[serde(default)]
    pub joints: Vec<JointSpec>,
    #[serde(default)]
    pub allow_adjacent_collision: bool,
}

fn default_gravity() -> [f64; 3] {
    [0.0, 0.0, -9.81]
}

impl Default for PhysicsScene {
    fn default() -> Self {
        Self {
            gravity_m_s2: default_gravity(),
            ground_plane_z_mm: None,
            bodies: Vec::new(),
            joints: Vec::new(),
            allow_adjacent_collision: false,
        }
    }
}

/// Live world-space pose of one rigid body in millimetres.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BodyPose {
    pub id: String,
    pub pos_mm: [f64; 3],
    /// Rotation quaternion `[x, y, z, w]`.
    pub rot_quat: [f64; 4],
    /// Row-major 4x4 affine transform in millimetres (matches `nodecraft_exact::Affine3`).
    pub matrix_mm: [[f64; 4]; 4],
}

fn quat_to_rotation(q: [f64; 4]) -> Rotation {
    Rotation::from_xyzw(q[0], q[1], q[2], q[3]).normalize()
}

fn pose_to_matrix_mm(pose: &Pose) -> [[f64; 4]; 4] {
    let cols = rapier3d_f64::glamx::DMat3::from_quat(pose.rotation);
    let t = pose.translation;
    [
        [cols.x_axis.x, cols.y_axis.x, cols.z_axis.x, t.x * M_TO_MM],
        [cols.x_axis.y, cols.y_axis.y, cols.z_axis.y, t.y * M_TO_MM],
        [cols.x_axis.z, cols.y_axis.z, cols.z_axis.z, t.z * M_TO_MM],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn unit_axis(axis: [f64; 3]) -> Result<Vector, String> {
    let v = Vector::new(axis[0], axis[1], axis[2]);
    let norm = v.length();
    if !(norm > 1.0e-12) || !norm.is_finite() {
        return Err(format!("degenerate joint axis {axis:?}"));
    }
    Ok(v / norm)
}

fn build_generic_joint(spec: &JointSpec) -> Result<GenericJoint, String> {
    let a_parent = Vector::new(
        spec.anchor_parent_mm[0] * MM_TO_M,
        spec.anchor_parent_mm[1] * MM_TO_M,
        spec.anchor_parent_mm[2] * MM_TO_M,
    );
    let a_child = Vector::new(
        spec.anchor_child_mm[0] * MM_TO_M,
        spec.anchor_child_mm[1] * MM_TO_M,
        spec.anchor_child_mm[2] * MM_TO_M,
    );
    match spec.kind {
        JointKind::Fixed => Ok(FixedJointBuilder::new()
            .local_anchor1(a_parent)
            .local_anchor2(a_child)
            .build()
            .into()),
        JointKind::Revolute { axis, limits_rad } => {
            let axis = unit_axis(axis)?;
            let mut builder =
                RevoluteJointBuilder::new(axis).local_anchor1(a_parent).local_anchor2(a_child);
            if let Some([lo, hi]) = limits_rad {
                builder = builder.limits([lo, hi]);
            }
            if let Some(motor) = spec.motor {
                if let Some(pos) = motor.target_pos {
                    builder = builder.motor_position(pos, motor.stiffness, motor.damping);
                } else if let Some(vel) = motor.target_vel {
                    builder = builder.motor_velocity(vel, motor.damping);
                }
                builder = builder.motor_max_force(motor.max_force.abs());
            }
            Ok(builder.build().into())
        }
        JointKind::Prismatic { axis, limits_mm } => {
            let axis = unit_axis(axis)?;
            let mut builder =
                PrismaticJointBuilder::new(axis).local_anchor1(a_parent).local_anchor2(a_child);
            if let Some([lo, hi]) = limits_mm {
                builder = builder.limits([lo * MM_TO_M, hi * MM_TO_M]);
            }
            if let Some(motor) = spec.motor {
                if let Some(pos_mm) = motor.target_pos {
                    builder =
                        builder.motor_position(pos_mm * MM_TO_M, motor.stiffness, motor.damping);
                } else if let Some(vel_mm_s) = motor.target_vel {
                    builder = builder.motor_velocity(vel_mm_s * MM_TO_M, motor.damping);
                }
                builder = builder.motor_max_force(motor.max_force.abs());
            }
            Ok(builder.build().into())
        }
        JointKind::Spherical => Ok(SphericalJointBuilder::new()
            .local_anchor1(a_parent)
            .local_anchor2(a_child)
            .build()
            .into()),
    }
}

/// Live deterministic `rapier3d-f64` physics world built from a [`PhysicsScene`].
pub struct RapierWorld {
    scene: PhysicsScene,
    gravity: Vector,
    integration_parameters: IntegrationParameters,
    physics_pipeline: PhysicsPipeline,
    island_manager: IslandManager,
    broad_phase: DefaultBroadPhase,
    narrow_phase: NarrowPhase,
    rigid_body_set: RigidBodySet,
    collider_set: ColliderSet,
    impulse_joint_set: ImpulseJointSet,
    multibody_joint_set: MultibodyJointSet,
    soft_body_set: SoftBodySet,
    ccd_solver: CCDSolver,
    body_handles: HashMap<String, RigidBodyHandle>,
    body_order: Vec<String>,
    time: f64,
}

impl RapierWorld {
    /// Build a live simulation world from `scene`.
    pub fn build(scene: &PhysicsScene) -> Result<Self, String> {
        let mut rigid_body_set = RigidBodySet::new();
        let mut collider_set = ColliderSet::new();
        let mut impulse_joint_set = ImpulseJointSet::new();
        let mut multibody_joint_set = MultibodyJointSet::new();
        let mut body_handles = HashMap::new();
        let mut body_order = Vec::with_capacity(scene.bodies.len());

        if let Some(z_mm) = scene.ground_plane_z_mm {
            let ground =
                ColliderBuilder::halfspace(rapier3d_f64::na::Unit::new_unchecked(Vector::Z))
                    .translation(Vector::new(0.0, 0.0, z_mm * MM_TO_M))
                    .friction(0.7)
                    .build();
            collider_set.insert(ground);
        }

        for spec in &scene.bodies {
            if body_handles.contains_key(&spec.id) {
                return Err(format!("duplicate rigid body id {:?}", spec.id));
            }
            let pos = Vector::new(
                spec.initial_pos_mm[0] * MM_TO_M,
                spec.initial_pos_mm[1] * MM_TO_M,
                spec.initial_pos_mm[2] * MM_TO_M,
            );
            let rot = quat_to_rotation(spec.initial_rot_quat);
            let rb_builder = match spec.motion {
                BodyMotion::Dynamic => {
                    RigidBodyBuilder::dynamic().can_sleep(false).ccd_enabled(true)
                }
                BodyMotion::Fixed => RigidBodyBuilder::fixed(),
                BodyMotion::Kinematic => RigidBodyBuilder::kinematic_position_based(),
            };
            let rb = rb_builder
                .pose(Pose::from_parts(pos, rot))
                .linear_damping(spec.linear_damping.max(0.0))
                .angular_damping(spec.angular_damping.max(0.0))
                .build();
            let handle = rigid_body_set.insert(rb);

            let shared = spec.shape.to_shared_shape()?;
            let mut col = ColliderBuilder::new(shared)
                .friction(spec.friction.max(0.0))
                .restitution(spec.restitution.clamp(0.0, 1.0));
            if let Some(mass) = spec.mass_override_kg {
                col = col.mass(mass.max(1.0e-6));
            } else {
                col = col.density(spec.density_kg_m3.max(1.0));
            }
            collider_set.insert_with_parent(col.build(), handle, &mut rigid_body_set);

            body_handles.insert(spec.id.clone(), handle);
            body_order.push(spec.id.clone());
        }

        for joint in &scene.joints {
            let parent = *body_handles.get(&joint.parent).ok_or_else(|| {
                format!("joint {:?} references unknown parent {:?}", joint.id, joint.parent)
            })?;
            let child = *body_handles.get(&joint.child).ok_or_else(|| {
                format!("joint {:?} references unknown child {:?}", joint.id, joint.child)
            })?;
            let mut data = build_generic_joint(joint)?;
            data.set_contacts_enabled(scene.allow_adjacent_collision);
            if joint.use_multibody {
                if multibody_joint_set.insert(parent, child, data, true).is_none() {
                    // Closed kinematic loop or duplicate parent: fall back to impulse joint.
                    impulse_joint_set.insert(parent, child, data, true);
                }
            } else {
                impulse_joint_set.insert(parent, child, data, true);
            }
        }

        Ok(Self {
            scene: scene.clone(),
            gravity: Vector::new(
                scene.gravity_m_s2[0],
                scene.gravity_m_s2[1],
                scene.gravity_m_s2[2],
            ),
            integration_parameters: IntegrationParameters::default(),
            physics_pipeline: PhysicsPipeline::new(),
            island_manager: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            rigid_body_set,
            collider_set,
            impulse_joint_set,
            multibody_joint_set,
            soft_body_set: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            body_handles,
            body_order,
            time: 0.0,
        })
    }

    /// Advance the simulation by `dt_secs` seconds.
    pub fn step(&mut self, dt_secs: f64) {
        if !(dt_secs > 0.0) || !dt_secs.is_finite() {
            return;
        }
        self.integration_parameters.dt = dt_secs;
        self.physics_pipeline.step(
            self.gravity,
            &self.integration_parameters,
            &mut self.island_manager,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.rigid_body_set,
            &mut self.collider_set,
            &mut self.impulse_joint_set,
            &mut self.multibody_joint_set,
            &mut self.soft_body_set,
            &mut self.ccd_solver,
            &(),
            &(),
        );
        self.time += dt_secs;
    }

    /// Reset the world back to its initial [`PhysicsScene`] state.
    pub fn reset(&mut self) -> Result<(), String> {
        *self = Self::build(&self.scene)?;
        Ok(())
    }

    /// Elapsed simulated time in seconds.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Drive a kinematic rigid body to a target world pose (row-major 4x4 in mm)
    /// for the upcoming `step()` call. Rapier derives contact velocity from the
    /// pose delta so kinematic grippers push, lift, and carry dynamic bodies.
    pub fn set_kinematic_pose_mm(&mut self, id: &str, matrix_mm: [[f64; 4]; 4], immediate: bool) {
        let Some(&handle) = self.body_handles.get(id) else {
            return;
        };
        let Some(rb) = self.rigid_body_set.get_mut(handle) else {
            return;
        };
        if !rb.is_kinematic() {
            return;
        }
        let mut pose = matrix_mm_to_pose(matrix_mm);
        if !immediate && pose.rotation.dot(rb.position().rotation) < 0.0 {
            pose.rotation = -pose.rotation;
        }
        if immediate {
            rb.set_position(pose, true);
        } else {
            rb.set_next_kinematic_position(pose);
        }
    }

    /// Current pose of one body in millimetres.
    #[must_use]
    pub fn pose(&self, id: &str) -> Option<BodyPose> {
        let handle = *self.body_handles.get(id)?;
        let rb = self.rigid_body_set.get(handle)?;
        let iso = rb.position();
        let t = iso.translation;
        let q = iso.rotation;
        Some(BodyPose {
            id: id.to_owned(),
            pos_mm: [t.x * M_TO_MM, t.y * M_TO_MM, t.z * M_TO_MM],
            rot_quat: [q.x, q.y, q.z, q.w],
            matrix_mm: pose_to_matrix_mm(iso),
        })
    }

    /// Current poses of all bodies in scene order.
    #[must_use]
    pub fn poses(&self) -> Vec<BodyPose> {
        self.body_order.iter().filter_map(|id| self.pose(id)).collect()
    }
}

/// Certificate returned when a kinematic motion sweep finds zero collisions
/// (and satisfies `min_clearance_mm` across all tested joint poses).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MotionSweepCertificate {
    pub samples_tested: usize,
    pub min_clearance_mm: f64,
    pub closest_pair: Option<(String, String)>,
}

/// Violating witness returned when a kinematic motion sweep detects a collision
/// or clearance violation between two non-adjacent bodies.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MotionCollisionWitness {
    pub joint_id: String,
    /// Joint coordinate value at failure (radians for revolute, mm for prismatic).
    pub joint_value: f64,
    pub body_a: String,
    pub body_b: String,
    pub point_a_mm: [f64; 3],
    pub point_b_mm: [f64; 3],
    /// Positive for penetration depth, negative for clearance gap below threshold.
    pub penetration_mm: f64,
    pub clearance_mm: f64,
    pub feature_a: Option<String>,
    pub feature_b: Option<String>,
}

/// Evaluate `no_collisions()` (with optional minimum clearance) across each
/// 1-DOF joint's motion range using exact `parry3d-f64` shape distance/contact
/// queries.
///
/// Adjacent bodies directly linked by a joint are skipped unless
/// `scene.allow_adjacent_collision` is true.
pub fn sweep_no_collisions(
    scene: &PhysicsScene,
    samples_per_joint: usize,
    min_clearance_mm: f64,
) -> Result<Result<MotionSweepCertificate, MotionCollisionWitness>, String> {
    let samples = samples_per_joint.max(2);
    let mut shapes: HashMap<&str, SharedShape> = HashMap::new();
    let mut base_poses: HashMap<&str, Pose> = HashMap::new();
    let mut features: HashMap<&str, Option<String>> = HashMap::new();
    for body in &scene.bodies {
        shapes.insert(body.id.as_str(), body.shape.to_shared_shape()?);
        let pos = Vector::new(
            body.initial_pos_mm[0] * MM_TO_M,
            body.initial_pos_mm[1] * MM_TO_M,
            body.initial_pos_mm[2] * MM_TO_M,
        );
        let rot = quat_to_rotation(body.initial_rot_quat);
        base_poses.insert(body.id.as_str(), Pose::from_parts(pos, rot));
        features.insert(body.id.as_str(), body.feature_node.clone());
    }

    let mut adjacent: HashSet<(&str, &str)> = HashSet::new();
    let mut children_by_parent: HashMap<&str, Vec<&JointSpec>> = HashMap::new();
    for joint in &scene.joints {
        adjacent.insert((joint.parent.as_str(), joint.child.as_str()));
        adjacent.insert((joint.child.as_str(), joint.parent.as_str()));
        children_by_parent.entry(joint.parent.as_str()).or_default().push(joint);
    }

    let mut min_clearance_seen = f64::INFINITY;
    let mut closest_pair: Option<(String, String)> = None;
    let mut total_samples = 0usize;

    let check_poses = |poses: &HashMap<&str, Pose>,
                       joint_id: &str,
                       joint_value: f64,
                       min_seen: &mut f64,
                       closest: &mut Option<(String, String)>|
     -> Result<Option<MotionCollisionWitness>, String> {
        let min_clearance_m = min_clearance_mm.max(0.0) * MM_TO_M;
        for i in 0..scene.bodies.len() {
            for j in (i + 1)..scene.bodies.len() {
                let a = scene.bodies[i].id.as_str();
                let b = scene.bodies[j].id.as_str();
                if !scene.allow_adjacent_collision && adjacent.contains(&(a, b)) {
                    continue;
                }
                let iso_a = poses[a];
                let iso_b = poses[b];
                let shape_a = shapes[a].as_ref();
                let shape_b = shapes[b].as_ref();
                let prediction = min_clearance_m.max(1.0e-3);
                if let Ok(Some(contact)) =
                    query::contact(&iso_a, shape_a, &iso_b, shape_b, prediction)
                {
                    let clearance_mm = contact.dist * M_TO_MM;
                    if clearance_mm < *min_seen {
                        *min_seen = clearance_mm;
                        *closest = Some((a.to_owned(), b.to_owned()));
                    }
                    if clearance_mm < min_clearance_mm - 1.0e-6 {
                        let pa = iso_a * contact.point1;
                        let pb = iso_b * contact.point2;
                        return Ok(Some(MotionCollisionWitness {
                            joint_id: joint_id.to_owned(),
                            joint_value,
                            body_a: a.to_owned(),
                            body_b: b.to_owned(),
                            point_a_mm: [pa.x * M_TO_MM, pa.y * M_TO_MM, pa.z * M_TO_MM],
                            point_b_mm: [pb.x * M_TO_MM, pb.y * M_TO_MM, pb.z * M_TO_MM],
                            penetration_mm: (-clearance_mm).max(0.0),
                            clearance_mm,
                            feature_a: features.get(a).cloned().flatten(),
                            feature_b: features.get(b).cloned().flatten(),
                        }));
                    }
                } else if let Ok(dist) = query::distance(&iso_a, shape_a, &iso_b, shape_b) {
                    let clearance_mm = dist.distance * M_TO_MM;
                    if clearance_mm < *min_seen {
                        *min_seen = clearance_mm;
                        *closest = Some((a.to_owned(), b.to_owned()));
                    }
                }
            }
        }
        Ok(None)
    };

    // Always test the rest pose (handles scenes with 0 joints as well).
    total_samples += 1;
    if let Some(witness) =
        check_poses(&base_poses, "rest", 0.0, &mut min_clearance_seen, &mut closest_pair)?
    {
        return Ok(Err(witness));
    }

    // Sweep each movable 1-DOF joint across its limits, propagating rigid
    // motion to the child's entire downstream kinematic subtree.
    for joint in &scene.joints {
        let range = match joint.kind {
            JointKind::Revolute { limits_rad, .. } => {
                limits_rad.unwrap_or([0.0, std::f64::consts::TAU])
            }
            JointKind::Prismatic { limits_mm, .. } => limits_mm.unwrap_or([0.0, 100.0]),
            JointKind::Fixed | JointKind::Spherical => continue,
        };
        let Some(&parent_iso) = base_poses.get(joint.parent.as_str()) else {
            continue;
        };
        let anchor_world = parent_iso
            * Vector::new(
                joint.anchor_parent_mm[0] * MM_TO_M,
                joint.anchor_parent_mm[1] * MM_TO_M,
                joint.anchor_parent_mm[2] * MM_TO_M,
            );
        // Collect child + all downstream descendants of this joint.
        let mut subtree = Vec::new();
        let mut stack = vec![joint.child.as_str()];
        let mut seen = HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            subtree.push(id);
            if let Some(kids) = children_by_parent.get(id) {
                for k in kids {
                    stack.push(k.child.as_str());
                }
            }
        }

        for s in 0..samples {
            let u = s as f64 / (samples - 1) as f64;
            let q = range[0] + (range[1] - range[0]) * u;
            let delta = match joint.kind {
                JointKind::Revolute { axis, .. } => {
                    let axis_local = unit_axis(axis)?;
                    let axis_world = (parent_iso.rotation * axis_local).normalize();
                    let rot = Rotation::from_axis_angle(axis_world, q);
                    Pose::from_parts(anchor_world, Rotation::IDENTITY)
                        * Pose::from_parts(Vector::ZERO, rot)
                        * Pose::from_parts(-anchor_world, Rotation::IDENTITY)
                }
                JointKind::Prismatic { axis, .. } => {
                    let axis_local = unit_axis(axis)?;
                    let dir_world = parent_iso.rotation * axis_local;
                    Pose::from_translation(dir_world * (q * MM_TO_M))
                }
                JointKind::Fixed | JointKind::Spherical => unreachable!(),
            };

            let mut poses = base_poses.clone();
            for &desc in &subtree {
                if let Some(pose) = poses.get_mut(desc) {
                    *pose = delta * *pose;
                }
            }
            total_samples += 1;
            if let Some(witness) =
                check_poses(&poses, &joint.id, q, &mut min_clearance_seen, &mut closest_pair)?
            {
                return Ok(Err(witness));
            }
        }
    }

    Ok(Ok(MotionSweepCertificate {
        samples_tested: total_samples,
        min_clearance_mm: if min_clearance_seen.is_finite() { min_clearance_seen } else { 0.0 },
        closest_pair,
    }))
}

pub(crate) fn matrix_mm_to_pose(m: [[f64; 4]; 4]) -> Pose {
    let pos = Vector::new(m[0][3] * MM_TO_M, m[1][3] * MM_TO_M, m[2][3] * MM_TO_M);
    let r = [[m[0][0], m[0][1], m[0][2]], [m[1][0], m[1][1], m[1][2]], [m[2][0], m[2][1], m[2][2]]];
    let trace = r[0][0] + r[1][1] + r[2][2];
    let (x, y, z, w) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        ((r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s, 0.25 * s)
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        (0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s, (r[2][1] - r[1][2]) / s)
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        ((r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s, (r[0][2] - r[2][0]) / s)
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        ((r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s, (r[1][0] - r[0][1]) / s)
    };
    Pose::from_parts(pos, quat_to_rotation([x, y, z, w]))
}

/// Check a recorded trajectory of `(time_sec, Vec<[[f64; 4]; 4]>)` poses (one
/// row-major 4x4 mm matrix per `scene.bodies` entry) for tolerance violations
/// (`clearance_mm < min_clearance_mm`; pass a small negative value like `-0.35`
/// to allow gentle contact while catching rigid-body crush penetrations).
pub fn check_trajectory_tolerances(
    scene: &PhysicsScene,
    frames: &[(f64, Vec<[[f64; 4]; 4]>)],
    min_clearance_mm: f64,
    only_dynamic_pairs: bool,
) -> Result<Result<MotionSweepCertificate, MotionCollisionWitness>, String> {
    let mut shapes: Vec<SharedShape> = Vec::with_capacity(scene.bodies.len());
    for body in &scene.bodies {
        shapes.push(body.shape.to_shared_shape()?);
    }

    let mut min_clearance_seen = f64::INFINITY;
    let mut closest_pair: Option<(String, String)> = None;
    let mut worst_violation: Option<MotionCollisionWitness> = None;
    let prediction = min_clearance_mm.abs().max(2.0) * MM_TO_M;

    for (t_sec, mats) in frames {
        if mats.len() != scene.bodies.len() {
            continue;
        }
        let poses: Vec<Pose> = mats.iter().copied().map(matrix_mm_to_pose).collect();
        for i in 0..scene.bodies.len() {
            for j in (i + 1)..scene.bodies.len() {
                if only_dynamic_pairs
                    && scene.bodies[i].motion != BodyMotion::Dynamic
                    && scene.bodies[j].motion != BodyMotion::Dynamic
                {
                    continue;
                }
                if let Ok(Some(contact)) = query::contact(
                    &poses[i],
                    shapes[i].as_ref(),
                    &poses[j],
                    shapes[j].as_ref(),
                    prediction,
                ) {
                    let clearance_mm = contact.dist * M_TO_MM;
                    if clearance_mm < min_clearance_seen {
                        min_clearance_seen = clearance_mm;
                        closest_pair =
                            Some((scene.bodies[i].id.clone(), scene.bodies[j].id.clone()));
                    }
                    if clearance_mm < min_clearance_mm {
                        let worse = worst_violation
                            .as_ref()
                            .is_none_or(|prev| clearance_mm < prev.clearance_mm);
                        if worse {
                            let pa = poses[i] * contact.point1;
                            let pb = poses[j] * contact.point2;
                            worst_violation = Some(MotionCollisionWitness {
                                joint_id: "t".to_owned(),
                                joint_value: *t_sec,
                                body_a: scene.bodies[i].id.clone(),
                                body_b: scene.bodies[j].id.clone(),
                                point_a_mm: [pa.x * M_TO_MM, pa.y * M_TO_MM, pa.z * M_TO_MM],
                                point_b_mm: [pb.x * M_TO_MM, pb.y * M_TO_MM, pb.z * M_TO_MM],
                                penetration_mm: -clearance_mm,
                                clearance_mm,
                                feature_a: scene.bodies[i].feature_node.clone(),
                                feature_b: scene.bodies[j].feature_node.clone(),
                            });
                        }
                    }
                }
            }
        }
    }

    if let Some(witness) = worst_violation {
        return Ok(Err(witness));
    }

    Ok(Ok(MotionSweepCertificate {
        samples_tested: frames.len(),
        min_clearance_mm: if min_clearance_seen.is_finite() { min_clearance_seen } else { 0.0 },
        closest_pair,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_body(
        id: &str,
        motion: BodyMotion,
        half_mm: [f64; 3],
        pos_mm: [f64; 3],
    ) -> RigidBodySpec {
        RigidBodySpec {
            id: id.into(),
            motion,
            shape: CollisionShape::Box { half_extents_mm: half_mm },
            initial_pos_mm: pos_mm,
            initial_rot_quat: identity_quat(),
            density_kg_m3: 2700.0,
            mass_override_kg: None,
            friction: 0.5,
            restitution: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            feature_node: Some(format!("{id}_node")),
        }
    }

    #[test]
    fn gravity_drop_settles_on_ground_plane_in_mm() {
        let scene = PhysicsScene {
            gravity_m_s2: [0.0, 0.0, -9.81],
            ground_plane_z_mm: Some(0.0),
            bodies: vec![box_body(
                "cube",
                BodyMotion::Dynamic,
                [10.0, 10.0, 10.0],
                [0.0, 0.0, 100.0],
            )],
            joints: Vec::new(),
            allow_adjacent_collision: false,
        };
        let mut world = RapierWorld::build(&scene).expect("build world");
        for _ in 0..120 {
            world.step(1.0 / 60.0);
        }
        let pose = world.pose("cube").expect("cube pose");
        assert!(
            (pose.pos_mm[2] - 10.0).abs() < 1.0,
            "20mm cube should settle with center near z=10mm, got {:?}",
            pose.pos_mm
        );
    }

    #[test]
    fn motorized_revolute_joint_rotates_arm_deterministically() {
        let scene = PhysicsScene {
            gravity_m_s2: [0.0, 0.0, 0.0],
            ground_plane_z_mm: None,
            bodies: vec![
                box_body("base", BodyMotion::Fixed, [10.0, 10.0, 10.0], [0.0, 0.0, 0.0]),
                box_body("arm", BodyMotion::Dynamic, [50.0, 5.0, 5.0], [50.0, 0.0, 0.0]),
            ],
            joints: vec![JointSpec {
                id: "shoulder".into(),
                parent: "base".into(),
                child: "arm".into(),
                anchor_parent_mm: [0.0, 0.0, 0.0],
                anchor_child_mm: [-50.0, 0.0, 0.0],
                kind: JointKind::Revolute {
                    axis: [0.0, 0.0, 1.0],
                    limits_rad: Some([-std::f64::consts::PI, std::f64::consts::PI]),
                },
                motor: Some(JointMotor {
                    target_pos: Some(std::f64::consts::FRAC_PI_2),
                    target_vel: None,
                    stiffness: 500.0,
                    damping: 40.0,
                    max_force: 1000.0,
                }),
                use_multibody: true,
                feature_node: Some("shoulder_joint".into()),
            }],
            allow_adjacent_collision: false,
        };

        let mut world_a = RapierWorld::build(&scene).expect("world a");
        let mut world_b = RapierWorld::build(&scene).expect("world b");
        for _ in 0..90 {
            world_a.step(1.0 / 60.0);
            world_b.step(1.0 / 60.0);
        }
        let pose_a = world_a.pose("arm").expect("arm a");
        let pose_b = world_b.pose("arm").expect("arm b");
        // Cross-run determinism check.
        assert_eq!(pose_a.pos_mm, pose_b.pos_mm);
        // After rotating +90 deg around Z, arm center moves from (50, 0, 0) near (0, 50, 0).
        assert!(pose_a.pos_mm[1] > 40.0, "arm should swing toward +Y, got {:?}", pose_a.pos_mm);
        assert!(pose_a.pos_mm[0].abs() < 10.0, "arm X should approach 0, got {:?}", pose_a.pos_mm);
    }

    #[test]
    fn kinematic_sweep_certifies_clear_motion_and_witnesses_collision() {
        // Arm swings 0..90 deg around Z; post sits at (0, 60, 0) in its path.
        let colliding_scene = PhysicsScene {
            gravity_m_s2: [0.0, 0.0, 0.0],
            ground_plane_z_mm: None,
            bodies: vec![
                box_body("base", BodyMotion::Fixed, [8.0, 8.0, 8.0], [0.0, 0.0, 0.0]),
                box_body("arm", BodyMotion::Dynamic, [40.0, 5.0, 5.0], [50.0, 0.0, 0.0]),
                box_body("post", BodyMotion::Fixed, [8.0, 8.0, 20.0], [0.0, 55.0, 0.0]),
            ],
            joints: vec![JointSpec {
                id: "hinge".into(),
                parent: "base".into(),
                child: "arm".into(),
                anchor_parent_mm: [0.0, 0.0, 0.0],
                anchor_child_mm: [-50.0, 0.0, 0.0],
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
        let res = sweep_no_collisions(&colliding_scene, 19, 1.0).expect("sweep runs");
        let witness = res.expect_err("arm must collide with post during 0..90 deg sweep");
        assert_eq!(witness.joint_id, "hinge");
        assert_eq!(witness.body_a, "arm");
        assert_eq!(witness.body_b, "post");
        assert_eq!(witness.feature_a.as_deref(), Some("arm_node"));
        assert_eq!(witness.feature_b.as_deref(), Some("post_node"));
        assert!(witness.joint_value > 0.5 && witness.joint_value <= std::f64::consts::FRAC_PI_2);

        // Move post out of reach -> sweep certifies with positive clearance.
        let mut clear_scene = colliding_scene;
        clear_scene.bodies[2].initial_pos_mm = [0.0, 140.0, 0.0];
        let cert = sweep_no_collisions(&clear_scene, 19, 1.0)
            .expect("sweep runs")
            .expect("clear scene must certify");
        assert!(
            cert.min_clearance_mm > 30.0,
            "expected >30mm clearance, got {}",
            cert.min_clearance_mm
        );
    }

    #[test]
    fn mjcf_and_urdf_exports_emit_valid_si_structure() {
        let scene = PhysicsScene {
            gravity_m_s2: [0.0, 0.0, -9.81],
            ground_plane_z_mm: Some(0.0),
            bodies: vec![
                box_body("base", BodyMotion::Fixed, [20.0, 20.0, 10.0], [0.0, 0.0, 10.0]),
                box_body("link1", BodyMotion::Dynamic, [50.0, 10.0, 10.0], [50.0, 0.0, 25.0]),
            ],
            joints: vec![JointSpec {
                id: "j1".into(),
                parent: "base".into(),
                child: "link1".into(),
                anchor_parent_mm: [0.0, 0.0, 10.0],
                anchor_child_mm: [-50.0, 0.0, 0.0],
                kind: JointKind::Revolute { axis: [0.0, 0.0, 1.0], limits_rad: Some([-1.5, 1.5]) },
                motor: Some(JointMotor {
                    target_pos: Some(0.5),
                    target_vel: None,
                    stiffness: 100.0,
                    damping: 10.0,
                    max_force: 50.0,
                }),
                use_multibody: true,
                feature_node: None,
            }],
            allow_adjacent_collision: false,
        };
        let mjcf = export::export_mjcf(&scene, "arm_demo");
        assert!(mjcf.contains("<mujoco model=\"arm_demo\">"));
        assert!(mjcf.contains("type=\"hinge\""));
        assert!(mjcf.contains("<position name=\"j1_motor\""));
        let urdf = export::export_urdf(&scene, "arm_demo");
        assert!(urdf.contains("<robot name=\"arm_demo\">"));
        assert!(urdf.contains("<joint name=\"j1\" type=\"revolute\">"));
    }
}
