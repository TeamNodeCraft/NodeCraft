//! Motion dock nodes: realtime drivers, kinematics/animation joints, and physics simulation/planning.

use crate::metadata::{DockSection, NodeMetadata, docked, plain, with_ports};

pub(crate) const NODES: &[NodeMetadata] = &[
    // --- Drivers ---
    docked(
        with_ports(
            plain(
                "time",
                "time",
                "Animate",
                "Time",
                "Realtime playback clock driven on the animation thread. Outputs seconds, normalized phase (0..1), and frame number without re-evaluating CAD geometry.",
            ),
            &[],
            &["time", "phase", "frame"],
        ),
        DockSection::Drivers,
        "",
        0,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "wave",
                "wave",
                "Animate",
                "Wave",
                "Realtime periodic oscillator (sine, cosine, triangle, sawtooth, square, smoothstep) evaluated on the animation thread.",
            ),
            &["time"],
            &["value"],
        ),
        DockSection::Drivers,
        "",
        1,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "keyframe",
                "keyframe",
                "Animate",
                "Keyframe",
                "Realtime keyframe interpolation track (t:value pairs) with smoothstep, linear, ease-in, ease-out, or step easing.",
            ),
            &["time"],
            &["value"],
        ),
        DockSection::Drivers,
        "",
        2,
        false,
        None,
    ),
    // --- Animate / Joints ---
    docked(
        with_ports(
            plain(
                "joint",
                "joint",
                "Assembly",
                "Joint",
                "Articulates a child part relative to a parent via a Revolute, Prismatic, Cylindrical, Ball, or Rigid mate.",
            ),
            &["parent", "child", "parentFrame", "childFrame", "angle", "travel"],
            &["shape"],
        ),
        DockSection::Animate,
        "Joints",
        0,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "ik",
                "ik",
                "Kinematics",
                "IK Solver",
                "Sub-microsecond closed-form inverse kinematics solver (6-DOF arm, 3-DOF arm, 2-link planar) outputting joint angles j1–j6.",
            ),
            &[
                "targetX", "targetY", "targetZ", "targetRx", "targetRy", "targetRz", "baseZ",
                "link1", "link2", "wristLen",
            ],
            &["j1", "j2", "j3", "j4", "j5", "j6", "reachable", "error"],
        ),
        DockSection::Animate,
        "Joints",
        1,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "sceneTransform",
                "scenetransform",
                "Animate",
                "Animate Transform",
                "Strictly realtime scene-graph transform driven on the animation thread. Moves or rotates GPU mesh instances with zero B-rep rebuilds or re-tessellation.",
            ),
            &["shape", "driver", "tx", "ty", "tz", "rx", "ry", "rz"],
            &["shape"],
        ),
        DockSection::Animate,
        "Animate",
        10,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "animjoint",
                "animjoint",
                "Animate",
                "Animate Joint",
                "Strictly realtime revolute or prismatic kinematic joint driven on the animation thread. Articulates child GPU mesh instances around parentFrame without touching B-rep.",
            ),
            &["parent", "child", "parentFrame", "childFrame", "driver"],
            &["shape"],
        ),
        DockSection::Animate,
        "Animate",
        11,
        false,
        None,
    ),
    // --- Physics ---
    docked(
        plain(
            "rigidbody",
            "box",
            "Physics",
            "Rigid Body",
            "Marks the incoming Part as a rigid body (dynamic, fixed, or kinematic) with density, friction, and collider shape.",
        ),
        DockSection::Physics,
        "Physics",
        10,
        false,
        None,
    ),
    docked(
        plain(
            "physics",
            "physics",
            "Physics",
            "Physics",
            "Configures gravity, ground plane, and solver substeps for live Rapier simulation and kinematic collision sweeps.",
        ),
        DockSection::Physics,
        "Physics",
        20,
        false,
        None,
    ),
    docked(
        plain(
            "simcheck",
            "clearance",
            "Physics",
            "Track / Sim Check",
            "Tracks a dynamic body across a physics run, draws its 3D motion trail, and checks whether it lands within tolerance of a target.",
        ),
        DockSection::Physics,
        "Physics",
        30,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "motionplan",
                "keyframe",
                "Physics",
                "Motion Plan",
                "Collision-free RRT-Connect and physics-optimized (CEM) motion planner that outputs dynamic joint trajectory channels.",
            ),
            &["time", "scene"],
            &["j1", "j2", "j3", "j4", "j5", "j6"],
        ),
        DockSection::Physics,
        "Physics",
        40,
        false,
        None,
    ),
];
