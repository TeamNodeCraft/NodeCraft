//! Pure-Rust robotics exporters (MuJoCo MJCF XML, ROS 2 URDF XML, and binary STL).
//!
//! NodeCraft models are authored in millimetres (`mm`); MJCF and URDF are
//! emitted in SI metres (`m`, scale `0.001`) so exported assemblies load
//! directly into MuJoCo, ROS 2, Gazebo, or Isaac Lab without manual rescaling.

use crate::{CollisionShape, JointKind, MM_TO_M, PhysicsScene, RigidBodySpec};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

/// Encode a triangle mesh into a little-endian binary STL buffer, scaling
/// vertex coordinates by `scale` (e.g. `MM_TO_M` for SI metres).
#[must_use]
pub fn write_binary_stl(vertices: &[[f64; 3]], triangles: &[[u32; 3]], scale: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(84 + triangles.len() * 50);
    let mut header = [0u8; 80];
    let tag = b"NodeCraft binary STL (SI metres)";
    header[..tag.len()].copy_from_slice(tag);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(triangles.len() as u32).to_le_bytes());

    for &[i0, i1, i2] in triangles {
        let p0 = vertices.get(i0 as usize).copied().unwrap_or([0.0; 3]);
        let p1 = vertices.get(i1 as usize).copied().unwrap_or([0.0; 3]);
        let p2 = vertices.get(i2 as usize).copied().unwrap_or([0.0; 3]);
        let a = [p0[0] * scale, p0[1] * scale, p0[2] * scale];
        let b = [p1[0] * scale, p1[1] * scale, p1[2] * scale];
        let c = [p2[0] * scale, p2[1] * scale, p2[2] * scale];
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let nx = u[1] * v[2] - u[2] * v[1];
        let ny = u[2] * v[0] - u[0] * v[2];
        let nz = u[0] * v[1] - u[1] * v[0];
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        let n = if len > 1.0e-15 { [nx / len, ny / len, nz / len] } else { [0.0, 0.0, 1.0] };
        for vec in [n, a, b, c] {
            for coord in vec {
                out.extend_from_slice(&(coord as f32).to_le_bytes());
            }
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}

fn xml_escape(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn mjcf_geom_xml(body: &RigidBodySpec, mesh_file: Option<&str>) -> String {
    let name = xml_escape(&body.id);
    let density = body.density_kg_m3.max(1.0);
    match &body.shape {
        CollisionShape::Box { half_extents_mm } => format!(
            "<geom name=\"{name}_geom\" type=\"box\" size=\"{:.6} {:.6} {:.6}\" density=\"{density:.3}\"/>",
            half_extents_mm[0] * MM_TO_M,
            half_extents_mm[1] * MM_TO_M,
            half_extents_mm[2] * MM_TO_M,
        ),
        CollisionShape::Cylinder { half_height_mm, radius_mm } => format!(
            "<geom name=\"{name}_geom\" type=\"cylinder\" size=\"{:.6} {:.6}\" density=\"{density:.3}\"/>",
            radius_mm * MM_TO_M,
            half_height_mm * MM_TO_M,
        ),
        CollisionShape::Sphere { radius_mm } => format!(
            "<geom name=\"{name}_geom\" type=\"sphere\" size=\"{:.6}\" density=\"{density:.3}\"/>",
            radius_mm * MM_TO_M,
        ),
        CollisionShape::ConvexHull { .. }
        | CollisionShape::ConvexDecomposition { .. }
        | CollisionShape::Trimesh { .. } => {
            let mesh_name = mesh_file.unwrap_or(&body.id);
            format!(
                "<geom name=\"{name}_geom\" type=\"mesh\" mesh=\"{}\" density=\"{density:.3}\"/>",
                xml_escape(mesh_name),
            )
        }
    }
}

/// Emit a MuJoCo MJCF XML document for `scene` (in SI metres).
///
/// Mesh-backed bodies reference `<mesh name="{id}" file="{id}.stl"/>` assets
/// that can be written alongside the XML using [`write_binary_stl`].
#[must_use]
pub fn export_mjcf(scene: &PhysicsScene, model_name: &str) -> String {
    let mut xml = String::new();
    let _ = writeln!(xml, "<mujoco model=\"{}\">", xml_escape(model_name));
    let _ = writeln!(
        xml,
        "  <option gravity=\"{:.6} {:.6} {:.6}\" timestep=\"0.002\"/>",
        scene.gravity_m_s2[0], scene.gravity_m_s2[1], scene.gravity_m_s2[2]
    );

    // Asset section for any mesh-based bodies.
    let mesh_bodies: Vec<&RigidBodySpec> = scene
        .bodies
        .iter()
        .filter(|b| {
            matches!(
                b.shape,
                CollisionShape::ConvexHull { .. }
                    | CollisionShape::ConvexDecomposition { .. }
                    | CollisionShape::Trimesh { .. }
            )
        })
        .collect();
    if !mesh_bodies.is_empty() {
        let _ = writeln!(xml, "  <asset>");
        for body in &mesh_bodies {
            let id = xml_escape(&body.id);
            let _ = writeln!(xml, "    <mesh name=\"{id}\" file=\"{id}.stl\"/>");
        }
        let _ = writeln!(xml, "  </asset>");
    }

    let body_by_id: HashMap<&str, &RigidBodySpec> =
        scene.bodies.iter().map(|b| (b.id.as_str(), b)).collect();
    let mut children_of: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut has_parent: HashSet<&str> = HashSet::new();
    for (idx, joint) in scene.joints.iter().enumerate() {
        if body_by_id.contains_key(joint.parent.as_str())
            && body_by_id.contains_key(joint.child.as_str())
        {
            children_of.entry(joint.parent.as_str()).or_default().push(idx);
            has_parent.insert(joint.child.as_str());
        }
    }

    let _ = writeln!(xml, "  <worldbody>");
    if let Some(z_mm) = scene.ground_plane_z_mm {
        let _ = writeln!(
            xml,
            "    <geom name=\"ground\" type=\"plane\" pos=\"0 0 {:.6}\" size=\"0 0 0.05\"/>",
            z_mm * MM_TO_M
        );
    }

    let mut visited = HashSet::new();
    for body in &scene.bodies {
        if !has_parent.contains(body.id.as_str()) {
            write_mjcf_body(
                &mut xml,
                scene,
                body,
                None,
                &body_by_id,
                &children_of,
                &mut visited,
                2,
            );
        }
    }
    let _ = writeln!(xml, "  </worldbody>");

    // Actuators for any motorized joints.
    let motorized: Vec<_> = scene.joints.iter().filter(|j| j.motor.is_some()).collect();
    if !motorized.is_empty() {
        let _ = writeln!(xml, "  <actuator>");
        for joint in motorized {
            let Some(motor) = &joint.motor else { continue };
            let jid = xml_escape(&joint.id);
            if motor.target_vel.is_some() && motor.target_pos.is_none() {
                let _ = writeln!(
                    xml,
                    "    <velocity name=\"{jid}_motor\" joint=\"{jid}\" kv=\"{:.4}\" forcerange=\"{:.4} {:.4}\"/>",
                    motor.damping.max(0.1),
                    -motor.max_force.abs(),
                    motor.max_force.abs()
                );
            } else {
                let _ = writeln!(
                    xml,
                    "    <position name=\"{jid}_motor\" joint=\"{jid}\" kp=\"{:.4}\" forcerange=\"{:.4} {:.4}\"/>",
                    motor.stiffness.max(1.0),
                    -motor.max_force.abs(),
                    motor.max_force.abs()
                );
            }
        }
        let _ = writeln!(xml, "  </actuator>");
    }

    let _ = writeln!(xml, "</mujoco>");
    xml
}

#[allow(clippy::too_many_arguments)]
fn write_mjcf_body<'a>(
    xml: &mut String,
    scene: &'a PhysicsScene,
    body: &'a RigidBodySpec,
    incoming_joint: Option<usize>,
    body_by_id: &HashMap<&'a str, &'a RigidBodySpec>,
    children_of: &HashMap<&'a str, Vec<usize>>,
    visited: &mut HashSet<&'a str>,
    indent: usize,
) {
    if !visited.insert(body.id.as_str()) {
        return;
    }
    let pad = "  ".repeat(indent);
    let q = body.initial_rot_quat; // [x, y, z, w] -> MuJoCo expects [w, x, y, z]
    let pos = [
        body.initial_pos_mm[0] * MM_TO_M,
        body.initial_pos_mm[1] * MM_TO_M,
        body.initial_pos_mm[2] * MM_TO_M,
    ];
    let _ = writeln!(
        xml,
        "{pad}<body name=\"{}\" pos=\"{:.6} {:.6} {:.6}\" quat=\"{:.6} {:.6} {:.6} {:.6}\">",
        xml_escape(&body.id),
        pos[0],
        pos[1],
        pos[2],
        q[3],
        q[0],
        q[1],
        q[2]
    );
    if let Some(jidx) = incoming_joint {
        let joint = &scene.joints[jidx];
        let jname = xml_escape(&joint.id);
        let anchor = [
            joint.anchor_child_mm[0] * MM_TO_M,
            joint.anchor_child_mm[1] * MM_TO_M,
            joint.anchor_child_mm[2] * MM_TO_M,
        ];
        match joint.kind {
            JointKind::Fixed => {}
            JointKind::Revolute { axis, limits_rad } => {
                let lim = limits_rad
                    .map(|[lo, hi]| format!(" limited=\"true\" range=\"{lo:.6} {hi:.6}\""))
                    .unwrap_or_default();
                let _ = writeln!(
                    xml,
                    "{pad}  <joint name=\"{jname}\" type=\"hinge\" pos=\"{:.6} {:.6} {:.6}\" axis=\"{:.6} {:.6} {:.6}\"{lim}/>",
                    anchor[0], anchor[1], anchor[2], axis[0], axis[1], axis[2]
                );
            }
            JointKind::Prismatic { axis, limits_mm } => {
                let lim = limits_mm
                    .map(|[lo, hi]| {
                        format!(
                            " limited=\"true\" range=\"{:.6} {:.6}\"",
                            lo * MM_TO_M,
                            hi * MM_TO_M
                        )
                    })
                    .unwrap_or_default();
                let _ = writeln!(
                    xml,
                    "{pad}  <joint name=\"{jname}\" type=\"slide\" pos=\"{:.6} {:.6} {:.6}\" axis=\"{:.6} {:.6} {:.6}\"{lim}/>",
                    anchor[0], anchor[1], anchor[2], axis[0], axis[1], axis[2]
                );
            }
            JointKind::Spherical => {
                let _ = writeln!(
                    xml,
                    "{pad}  <joint name=\"{jname}\" type=\"ball\" pos=\"{:.6} {:.6} {:.6}\"/>",
                    anchor[0], anchor[1], anchor[2]
                );
            }
        }
    } else if body.motion == crate::BodyMotion::Dynamic {
        let _ = writeln!(xml, "{pad}  <freejoint/>");
    }
    let _ = writeln!(xml, "{pad}  {}", mjcf_geom_xml(body, Some(&body.id)));

    if let Some(child_joints) = children_of.get(body.id.as_str()) {
        for &jidx in child_joints {
            let child_id = scene.joints[jidx].child.as_str();
            if let Some(child) = body_by_id.get(child_id) {
                write_mjcf_body(
                    xml,
                    scene,
                    child,
                    Some(jidx),
                    body_by_id,
                    children_of,
                    visited,
                    indent + 1,
                );
            }
        }
    }
    let _ = writeln!(xml, "{pad}</body>");
}

/// Emit a ROS 2 / Gazebo compatible URDF XML document for `scene` (in SI metres).
#[must_use]
pub fn export_urdf(scene: &PhysicsScene, robot_name: &str) -> String {
    let mut xml = String::new();
    let _ = writeln!(xml, "<?xml version=\"1.0\"?>");
    let _ = writeln!(xml, "<robot name=\"{}\">", xml_escape(robot_name));
    for body in &scene.bodies {
        let id = xml_escape(&body.id);
        let _ = writeln!(xml, "  <link name=\"{id}\">");
        let geom = match &body.shape {
            CollisionShape::Box { half_extents_mm } => format!(
                "<box size=\"{:.6} {:.6} {:.6}\"/>",
                half_extents_mm[0] * 2.0 * MM_TO_M,
                half_extents_mm[1] * 2.0 * MM_TO_M,
                half_extents_mm[2] * 2.0 * MM_TO_M,
            ),
            CollisionShape::Cylinder { half_height_mm, radius_mm } => format!(
                "<cylinder radius=\"{:.6}\" length=\"{:.6}\"/>",
                radius_mm * MM_TO_M,
                half_height_mm * 2.0 * MM_TO_M,
            ),
            CollisionShape::Sphere { radius_mm } => {
                format!("<sphere radius=\"{:.6}\"/>", radius_mm * MM_TO_M)
            }
            CollisionShape::ConvexHull { .. }
            | CollisionShape::ConvexDecomposition { .. }
            | CollisionShape::Trimesh { .. } => {
                format!("<mesh filename=\"meshes/{id}.stl\"/>")
            }
        };
        let _ = writeln!(xml, "    <visual><geometry>{geom}</geometry></visual>");
        let _ = writeln!(xml, "    <collision><geometry>{geom}</geometry></collision>");
        let _ = writeln!(xml, "  </link>");
    }
    for joint in &scene.joints {
        let jname = xml_escape(&joint.id);
        let parent = xml_escape(&joint.parent);
        let child = xml_escape(&joint.child);
        let (jtype, axis, limits) = match joint.kind {
            JointKind::Fixed => ("fixed", None, None),
            JointKind::Revolute { axis, limits_rad } => (
                if limits_rad.is_some() { "revolute" } else { "continuous" },
                Some(axis),
                limits_rad,
            ),
            JointKind::Prismatic { axis, limits_mm } => {
                ("prismatic", Some(axis), limits_mm.map(|[lo, hi]| [lo * MM_TO_M, hi * MM_TO_M]))
            }
            JointKind::Spherical => ("floating", None, None),
        };
        let _ = writeln!(xml, "  <joint name=\"{jname}\" type=\"{jtype}\">");
        let _ = writeln!(xml, "    <parent link=\"{parent}\"/>");
        let _ = writeln!(xml, "    <child link=\"{child}\"/>");
        let _ = writeln!(
            xml,
            "    <origin xyz=\"{:.6} {:.6} {:.6}\" rpy=\"0 0 0\"/>",
            joint.anchor_parent_mm[0] * MM_TO_M,
            joint.anchor_parent_mm[1] * MM_TO_M,
            joint.anchor_parent_mm[2] * MM_TO_M
        );
        if let Some(a) = axis {
            let _ = writeln!(xml, "    <axis xyz=\"{:.6} {:.6} {:.6}\"/>", a[0], a[1], a[2]);
        }
        if let Some([lo, hi]) = limits {
            let effort = joint.motor.as_ref().map_or(100.0, |m| m.max_force.abs().max(1.0));
            let _ = writeln!(
                xml,
                "    <limit lower=\"{lo:.6}\" upper=\"{hi:.6}\" effort=\"{effort:.3}\" velocity=\"10.0\"/>"
            );
        }
        let _ = writeln!(xml, "  </joint>");
    }
    let _ = writeln!(xml, "</robot>");
    xml
}
