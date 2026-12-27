//! Node-descriptor contract.
//!
//! One static description per node type: its ports, value kinds, output and
//! evaluation capabilities. Evaluation can migrate to descriptor-driven
//! dispatch without changing the graph or serialized documents.

use nodecraft_protocol::{Connection, Node};
use std::borrow::Cow;
use std::fmt;

mod metadata;
mod nodes;
pub use metadata::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueKind {
    Shape,
    Part,
    /// A solid/Part value, but not a sketch.
    Geometry,
    Sketch,
    /// A construction axis (origin + unit direction).
    Axis,
    /// A construction plane (origin + orthonormal frame).
    Plane,
    /// Accepts any geometry kind; used by ports that support both sketch and
    /// solid inputs (Extrude is the current example).
    Any,
    Empty,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortSpec {
    pub name: &'static str,
    pub kind: ValueKind,
    /// Whether the evaluator expects this port to be connected for a meaningful
    /// result. Documents may still contain an unconnected port temporarily.
    pub required: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeDescriptor {
    pub node_type: &'static str,
    pub inputs: &'static [PortSpec],
    pub output: ValueKind,
    pub exact: bool,
    pub mesh: bool,
    /// Input port whose result is shown as a ghost under this node's result
    /// while the node is selected. This is a display capability, independent of
    /// topology selection.
    pub preview_input: Option<&'static str>,
    /// Value field that must be non-empty for the preview to apply. Fillet and
    /// Chamfer use `edges`: an empty edge selection has no feature to ghost.
    pub preview_requires_value: Option<&'static str>,
}

const GEOMETRY: &[PortSpec] =
    &[PortSpec { name: "shape", kind: ValueKind::Geometry, required: true }];
const NO_PORTS: &[PortSpec] = &[];

macro_rules! descriptor {
    ($name:literal, $inputs:expr, $output:expr, $exact:literal, $mesh:literal) => {
        NodeDescriptor {
            node_type: $name,
            inputs: $inputs,
            output: $output,
            exact: $exact,
            mesh: $mesh,
            preview_input: None,
            preview_requires_value: None,
        }
    };
}

macro_rules! descriptor_with_preview {
    (
        $name:literal,
        $inputs:expr,
        $output:expr,
        $exact:literal,
        $mesh:literal,
        $preview:literal,
        $requires:literal
    ) => {
        NodeDescriptor {
            node_type: $name,
            inputs: $inputs,
            output: $output,
            exact: $exact,
            mesh: $mesh,
            preview_input: Some($preview),
            preview_requires_value: Some($requires),
        }
    };
}

static DESCRIPTORS: &[NodeDescriptor] = &[
    descriptor!(
        "primitive",
        &[PortSpec { name: "frame", kind: ValueKind::Plane, required: false }],
        ValueKind::Shape,
        true,
        true
    ),
    descriptor!(
        "solid",
        &[PortSpec { name: "frame", kind: ValueKind::Plane, required: false }],
        ValueKind::Shape,
        true,
        true
    ),
    descriptor!("stepimporter", NO_PORTS, ValueKind::Shape, true, true),
    descriptor!(
        "translate",
        &[
            PortSpec { name: "shape", kind: ValueKind::Any, required: true },
            PortSpec { name: "axis", kind: ValueKind::Axis, required: false },
        ],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "mirror",
        &[
            PortSpec { name: "shape", kind: ValueKind::Any, required: true },
            PortSpec { name: "plane", kind: ValueKind::Plane, required: false },
        ],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "combine",
        &[PortSpec { name: "shape", kind: ValueKind::Any, required: true }],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "boolean",
        &[
            PortSpec { name: "a", kind: ValueKind::Any, required: true },
            PortSpec { name: "b", kind: ValueKind::Any, required: false },
        ],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "fuse",
        &[
            PortSpec { name: "a", kind: ValueKind::Any, required: true },
            PortSpec { name: "b", kind: ValueKind::Any, required: false },
        ],
        ValueKind::Any,
        true,
        true
    ),
    descriptor_with_preview!(
        "chamfer",
        GEOMETRY,
        ValueKind::Geometry,
        true,
        true,
        "shape",
        "edges"
    ),
    descriptor_with_preview!("fillet", GEOMETRY, ValueKind::Geometry, true, true, "shape", "edges"),
    descriptor!("look", GEOMETRY, ValueKind::Geometry, true, true),
    descriptor!("shell", GEOMETRY, ValueKind::Geometry, true, true),
    descriptor!("offsetfaces", GEOMETRY, ValueKind::Geometry, true, true),
    descriptor!(
        "draft",
        &[
            PortSpec { name: "shape", kind: ValueKind::Geometry, required: true },
            PortSpec { name: "plane", kind: ValueKind::Plane, required: false },
            PortSpec { name: "axis", kind: ValueKind::Axis, required: false },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "hole",
        &[
            PortSpec { name: "shape", kind: ValueKind::Geometry, required: true },
            PortSpec { name: "plane", kind: ValueKind::Plane, required: false },
            PortSpec { name: "axis", kind: ValueKind::Axis, required: false },
            PortSpec { name: "points", kind: ValueKind::Sketch, required: false },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "scale",
        &[PortSpec { name: "shape", kind: ValueKind::Any, required: true }],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "thicken",
        &[PortSpec { name: "shape", kind: ValueKind::Any, required: true }],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!("sheettosolid", GEOMETRY, ValueKind::Geometry, true, true),
    descriptor!(
        "split",
        &[
            PortSpec { name: "shape", kind: ValueKind::Geometry, required: true },
            PortSpec { name: "tool", kind: ValueKind::Geometry, required: false },
            PortSpec { name: "plane", kind: ValueKind::Plane, required: false },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "extrude",
        &[
            PortSpec { name: "profile", kind: ValueKind::Any, required: true },
            // The part to join, cut or intersect. Older documents connected the profile here.
            PortSpec { name: "shape", kind: ValueKind::Any, required: false },
            PortSpec { name: "frame", kind: ValueKind::Plane, required: false },
        ],
        ValueKind::Shape,
        true,
        true
    ),
    descriptor!(
        "revolve",
        &[
            PortSpec { name: "profile", kind: ValueKind::Any, required: true },
            PortSpec { name: "shape", kind: ValueKind::Any, required: false },
            PortSpec { name: "axis", kind: ValueKind::Axis, required: false },
        ],
        ValueKind::Shape,
        true,
        true
    ),
    descriptor!(
        "sweep",
        &[
            PortSpec { name: "profile", kind: ValueKind::Sketch, required: true },
            PortSpec { name: "path", kind: ValueKind::Sketch, required: true },
        ],
        ValueKind::Shape,
        true,
        true
    ),
    descriptor!(
        "pipe",
        &[PortSpec { name: "path", kind: ValueKind::Sketch, required: true }],
        ValueKind::Shape,
        true,
        true
    ),
    descriptor!(
        "loft",
        &[
            PortSpec { name: "bottom", kind: ValueKind::Any, required: true },
            PortSpec { name: "top", kind: ValueKind::Any, required: false },
            PortSpec { name: "sections", kind: ValueKind::Sketch, required: false },
            PortSpec { name: "rails", kind: ValueKind::Sketch, required: false },
        ],
        ValueKind::Shape,
        true,
        true
    ),
    descriptor!(
        "scatter",
        &[
            PortSpec { name: "shape", kind: ValueKind::Any, required: true },
            PortSpec { name: "points", kind: ValueKind::Sketch, required: false },
        ],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "circularpattern",
        &[
            PortSpec { name: "shape", kind: ValueKind::Any, required: true },
            PortSpec { name: "axis", kind: ValueKind::Axis, required: false },
        ],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "linearpattern",
        &[
            PortSpec { name: "shape", kind: ValueKind::Any, required: true },
            PortSpec { name: "axis", kind: ValueKind::Axis, required: false },
        ],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "sketch",
        &[PortSpec { name: "plane", kind: ValueKind::Plane, required: false }],
        ValueKind::Sketch,
        true,
        true
    ),
    descriptor!(
        "profile2d",
        &[PortSpec { name: "plane", kind: ValueKind::Plane, required: false }],
        ValueKind::Sketch,
        true,
        true
    ),
    descriptor!(
        "pattern2d",
        &[
            PortSpec { name: "boundary", kind: ValueKind::Sketch, required: false },
            PortSpec { name: "plane", kind: ValueKind::Plane, required: false },
        ],
        ValueKind::Sketch,
        true,
        true
    ),
    descriptor!(
        "voronoi",
        &[
            PortSpec { name: "boundary", kind: ValueKind::Sketch, required: false },
            PortSpec { name: "plane", kind: ValueKind::Plane, required: false },
        ],
        ValueKind::Sketch,
        true,
        true
    ),
    descriptor!(
        "offsetcurve",
        &[PortSpec { name: "profile", kind: ValueKind::Sketch, required: true }],
        ValueKind::Sketch,
        true,
        true
    ),
    descriptor!(
        "measure",
        &[PortSpec { name: "shape", kind: ValueKind::Any, required: true }],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "selectbody",
        &[PortSpec { name: "shape", kind: ValueKind::Any, required: true }],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "selectfaces",
        &[PortSpec { name: "shape", kind: ValueKind::Geometry, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "selectedges",
        &[PortSpec { name: "shape", kind: ValueKind::Geometry, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "point",
        &[PortSpec { name: "shape", kind: ValueKind::Any, required: false }],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "frame",
        &[PortSpec { name: "shape", kind: ValueKind::Any, required: false }],
        ValueKind::Plane,
        true,
        true
    ),
    descriptor!(
        "align",
        &[
            PortSpec { name: "shape", kind: ValueKind::Any, required: true },
            PortSpec { name: "from", kind: ValueKind::Plane, required: false },
            PortSpec { name: "to", kind: ValueKind::Plane, required: true },
        ],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "part",
        &[PortSpec { name: "shape", kind: ValueKind::Any, required: true }],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "clearance",
        &[
            PortSpec { name: "a", kind: ValueKind::Geometry, required: true },
            PortSpec { name: "b", kind: ValueKind::Geometry, required: false },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "joint",
        &[
            PortSpec { name: "parent", kind: ValueKind::Any, required: false },
            PortSpec { name: "child", kind: ValueKind::Any, required: true },
            PortSpec { name: "parentFrame", kind: ValueKind::Plane, required: false },
            PortSpec { name: "childFrame", kind: ValueKind::Plane, required: false },
        ],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "curvepattern",
        &[
            PortSpec { name: "shape", kind: ValueKind::Any, required: true },
            PortSpec { name: "path", kind: ValueKind::Sketch, required: true },
        ],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "pointpattern",
        &[PortSpec { name: "shape", kind: ValueKind::Any, required: true }],
        ValueKind::Any,
        true,
        true
    ),
    descriptor!(
        "offsetsolid",
        &[PortSpec { name: "shape", kind: ValueKind::Geometry, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "hardware",
        &[PortSpec { name: "frame", kind: ValueKind::Plane, required: false }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "rib",
        &[
            PortSpec { name: "shape", kind: ValueKind::Geometry, required: false },
            PortSpec { name: "profile", kind: ValueKind::Sketch, required: true },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "boss",
        &[
            PortSpec { name: "shape", kind: ValueKind::Geometry, required: false },
            PortSpec { name: "frame", kind: ValueKind::Plane, required: false },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "gear",
        &[PortSpec { name: "frame", kind: ValueKind::Plane, required: false }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "deform",
        &[PortSpec { name: "shape", kind: ValueKind::Geometry, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "fabrication",
        &[
            PortSpec { name: "shape", kind: ValueKind::Geometry, required: true },
            PortSpec { name: "mate", kind: ValueKind::Geometry, required: false },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor_with_preview!("weld", GEOMETRY, ValueKind::Geometry, true, true, "shape", "edges"),
    descriptor!(
        "dfmcnc",
        &[PortSpec { name: "shape", kind: ValueKind::Geometry, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "sheetmetal",
        &[
            PortSpec { name: "shape", kind: ValueKind::Geometry, required: false },
            PortSpec { name: "profile", kind: ValueKind::Sketch, required: false },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "tubebend",
        &[PortSpec { name: "path", kind: ValueKind::Sketch, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "cableroute",
        &[PortSpec { name: "path", kind: ValueKind::Sketch, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "projectcurve",
        &[
            PortSpec { name: "curve", kind: ValueKind::Sketch, required: true },
            PortSpec { name: "shape", kind: ValueKind::Geometry, required: true },
        ],
        ValueKind::Sketch,
        true,
        true
    ),
    descriptor!(
        "patch",
        &[PortSpec { name: "profile", kind: ValueKind::Any, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!("parametric_surface", NO_PORTS, ValueKind::Geometry, true, true),
    descriptor!(
        "form",
        &[PortSpec { name: "path", kind: ValueKind::Sketch, required: false }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "network_surface",
        &[
            PortSpec { name: "u_curves", kind: ValueKind::Sketch, required: true },
            PortSpec { name: "v_curves", kind: ValueKind::Sketch, required: false },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "surface_extrude",
        &[PortSpec { name: "profile", kind: ValueKind::Sketch, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "surface_revolve",
        &[
            PortSpec { name: "profile", kind: ValueKind::Sketch, required: true },
            PortSpec { name: "axis", kind: ValueKind::Axis, required: false },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "surface_sweep",
        &[
            PortSpec { name: "profile", kind: ValueKind::Sketch, required: true },
            PortSpec { name: "path", kind: ValueKind::Sketch, required: true },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "surface_trim",
        &[
            PortSpec { name: "shape", kind: ValueKind::Geometry, required: true },
            PortSpec { name: "tool", kind: ValueKind::Any, required: true },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "surface_untrim",
        &[PortSpec { name: "shape", kind: ValueKind::Geometry, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "surface_extend",
        &[PortSpec { name: "shape", kind: ValueKind::Geometry, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "delete_face",
        &[PortSpec { name: "shape", kind: ValueKind::Geometry, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "replace_face",
        &[
            PortSpec { name: "shape", kind: ValueKind::Geometry, required: true },
            PortSpec { name: "surface", kind: ValueKind::Any, required: true },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "variable_fillet",
        &[PortSpec { name: "shape", kind: ValueKind::Geometry, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "intersection_curve",
        &[
            PortSpec { name: "a", kind: ValueKind::Geometry, required: true },
            PortSpec { name: "b", kind: ValueKind::Any, required: true },
        ],
        ValueKind::Sketch,
        true,
        true
    ),
    descriptor!(
        "extract_curve",
        &[PortSpec { name: "shape", kind: ValueKind::Geometry, required: true }],
        ValueKind::Sketch,
        true,
        true
    ),
    descriptor!(
        "blend_curve",
        &[
            PortSpec { name: "a", kind: ValueKind::Sketch, required: true },
            PortSpec { name: "b", kind: ValueKind::Sketch, required: true },
        ],
        ValueKind::Sketch,
        true,
        true
    ),
    descriptor!(
        "join_curves",
        &[PortSpec { name: "curves", kind: ValueKind::Sketch, required: true }],
        ValueKind::Sketch,
        true,
        true
    ),
    descriptor!(
        "blend_surface",
        &[
            PortSpec { name: "a", kind: ValueKind::Geometry, required: true },
            PortSpec { name: "b", kind: ValueKind::Geometry, required: true },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "text_3d",
        &[PortSpec { name: "plane", kind: ValueKind::Plane, required: false }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "wrap_surface",
        &[
            PortSpec { name: "shape", kind: ValueKind::Geometry, required: true },
            PortSpec { name: "profile", kind: ValueKind::Sketch, required: true },
        ],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "thread",
        &[PortSpec { name: "shape", kind: ValueKind::Geometry, required: false }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "bom",
        &[PortSpec { name: "shape", kind: ValueKind::Geometry, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "drawing",
        &[PortSpec { name: "shape", kind: ValueKind::Geometry, required: true }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "spline",
        &[PortSpec { name: "points", kind: ValueKind::Sketch, required: false }],
        ValueKind::Sketch,
        true,
        true
    ),
    descriptor!(
        "helix",
        &[PortSpec { name: "axis", kind: ValueKind::Axis, required: false }],
        ValueKind::Sketch,
        true,
        true
    ),
    NodeDescriptor {
        node_type: "axis",
        inputs: &[
            PortSpec { name: "shape", kind: ValueKind::Geometry, required: false },
            PortSpec { name: "planeA", kind: ValueKind::Plane, required: false },
            PortSpec { name: "planeB", kind: ValueKind::Plane, required: false },
        ],
        output: ValueKind::Axis,
        exact: true,
        mesh: true,
        preview_input: Some("shape"),
        preview_requires_value: None,
    },
    NodeDescriptor {
        node_type: "plane",
        inputs: &[
            PortSpec { name: "shape", kind: ValueKind::Any, required: false },
            PortSpec { name: "base", kind: ValueKind::Plane, required: false },
        ],
        output: ValueKind::Plane,
        exact: true,
        mesh: true,
        preview_input: Some("shape"),
        preview_requires_value: None,
    },
    descriptor!("exporter", GEOMETRY, ValueKind::Empty, true, false),
    descriptor!("linkedpart", NO_PORTS, ValueKind::Empty, false, false),
    descriptor!("graph", GEOMETRY, ValueKind::Geometry, true, true),
    descriptor!("group", GEOMETRY, ValueKind::Geometry, true, true),
    descriptor!("groupinput", NO_PORTS, ValueKind::Geometry, true, true),
    descriptor!("groupoutput", GEOMETRY, ValueKind::Geometry, true, true),
    descriptor!("time", NO_PORTS, ValueKind::Empty, true, true),
    descriptor!("wave", NO_PORTS, ValueKind::Empty, true, true),
    descriptor!("keyframe", NO_PORTS, ValueKind::Empty, true, true),
    descriptor!("sceneTransform", GEOMETRY, ValueKind::Geometry, true, true),
    NodeDescriptor {
        node_type: "animjoint",
        inputs: &[
            PortSpec { name: "parent", kind: ValueKind::Geometry, required: false },
            PortSpec { name: "child", kind: ValueKind::Geometry, required: true },
            PortSpec { name: "parentFrame", kind: ValueKind::Plane, required: false },
            PortSpec { name: "childFrame", kind: ValueKind::Plane, required: false },
        ],
        output: ValueKind::Geometry,
        exact: true,
        mesh: true,
        preview_input: Some("child"),
        preview_requires_value: None,
    },
    descriptor!(
        "script",
        &[PortSpec { name: "shape", kind: ValueKind::Any, required: false }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!("vector", NO_PORTS, ValueKind::Empty, true, true),
    descriptor!("convert", NO_PORTS, ValueKind::Empty, true, true),
    descriptor!("rigidbody", GEOMETRY, ValueKind::Geometry, true, true),
    descriptor!("physics", GEOMETRY, ValueKind::Geometry, true, true),
    descriptor!("simcheck", GEOMETRY, ValueKind::Geometry, true, true),
    descriptor!(
        "motionplan",
        &[PortSpec { name: "scene", kind: ValueKind::Geometry, required: false }],
        ValueKind::Empty,
        true,
        true
    ),
    descriptor!("optical_material", GEOMETRY, ValueKind::Geometry, true, true),
    descriptor!(
        "light_source",
        &[PortSpec { name: "frame", kind: ValueKind::Plane, required: false }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!(
        "optical_screen",
        &[PortSpec { name: "frame", kind: ValueKind::Plane, required: false }],
        ValueKind::Geometry,
        true,
        true
    ),
    descriptor!("optical_sim", GEOMETRY, ValueKind::Geometry, true, true),
];

// ---------------------------------------------------------------------------
// Neutral inspector field metadata
// ---------------------------------------------------------------------------

/// How a node value should be edited. UI crates map these to widgets; the
/// contract never depends on egui.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumberKind {
    Length,
    Angle,
    Unitless,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FieldKind {
    Text,
    Switch,
    Number { min: Option<f64>, max: Option<f64>, step: f64, kind: NumberKind },
    Vec2 { step: f64, kind: NumberKind },
    Vec3 { step: f64, kind: NumberKind },
    Quat { step: f64 },
    Choice(&'static [(&'static str, &'static str)]),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FieldDefault {
    Text(&'static str),
    Bool(bool),
    Number(f64),
    Vec2([f64; 2]),
    Vec3([f64; 3]),
    Quat([f64; 4]),
    Choice(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodeFieldSpec {
    pub key: &'static str,
    pub label: &'static str,
    pub default: FieldDefault,
    pub kind: FieldKind,
}

const fn field_switch(key: &'static str, label: &'static str, default: bool) -> NodeFieldSpec {
    NodeFieldSpec { key, label, default: FieldDefault::Bool(default), kind: FieldKind::Switch }
}

const fn field_number(
    key: &'static str,
    label: &'static str,
    default: f64,
    min: Option<f64>,
    max: Option<f64>,
    step: f64,
) -> NodeFieldSpec {
    NodeFieldSpec {
        key,
        label,
        default: FieldDefault::Number(default),
        kind: FieldKind::Number { min, max, step, kind: NumberKind::Length },
    }
}

const fn field_angle(
    key: &'static str,
    label: &'static str,
    default: f64,
    min: Option<f64>,
    max: Option<f64>,
    step: f64,
) -> NodeFieldSpec {
    NodeFieldSpec {
        key,
        label,
        default: FieldDefault::Number(default),
        kind: FieldKind::Number { min, max, step, kind: NumberKind::Angle },
    }
}

const fn field_unitless(
    key: &'static str,
    label: &'static str,
    default: f64,
    min: Option<f64>,
    max: Option<f64>,
    step: f64,
) -> NodeFieldSpec {
    NodeFieldSpec {
        key,
        label,
        default: FieldDefault::Number(default),
        kind: FieldKind::Number { min, max, step, kind: NumberKind::Unitless },
    }
}

const fn field_vec2(
    key: &'static str,
    label: &'static str,
    default: [f64; 2],
    step: f64,
    kind: NumberKind,
) -> NodeFieldSpec {
    NodeFieldSpec {
        key,
        label,
        default: FieldDefault::Vec2(default),
        kind: FieldKind::Vec2 { step, kind },
    }
}

const fn field_vec3(
    key: &'static str,
    label: &'static str,
    default: [f64; 3],
    step: f64,
    kind: NumberKind,
) -> NodeFieldSpec {
    NodeFieldSpec {
        key,
        label,
        default: FieldDefault::Vec3(default),
        kind: FieldKind::Vec3 { step, kind },
    }
}

const fn field_quat(
    key: &'static str,
    label: &'static str,
    default: [f64; 4],
    step: f64,
) -> NodeFieldSpec {
    NodeFieldSpec {
        key,
        label,
        default: FieldDefault::Quat(default),
        kind: FieldKind::Quat { step },
    }
}

const fn field_choice(
    key: &'static str,
    label: &'static str,
    default: &'static str,
    choices: &'static [(&'static str, &'static str)],
) -> NodeFieldSpec {
    NodeFieldSpec {
        key,
        label,
        default: FieldDefault::Choice(default),
        kind: FieldKind::Choice(choices),
    }
}

const TRANSLATE_FIELDS: &[NodeFieldSpec] = &[
    field_choice("space", "Space", "world", &[("world", "World"), ("local", "Local")]),
    field_choice(
        "pivot",
        "Pivot",
        "origin",
        &[("origin", "Origin"), ("center", "Body Center"), ("axis", "Axis")],
    ),
    field_vec3("pos", "Position", [0.0, 0.0, 0.0], 0.1, NumberKind::Length),
    field_quat("rot", "Rotation", [0.0, 0.0, 0.0, 1.0], 0.5),
];

const BOOLEAN_FIELDS: &[NodeFieldSpec] = &[field_choice(
    "mode",
    "Operation",
    "union",
    &[
        ("union", "Union"),
        ("subtract", "Subtract A − B"),
        ("subtract-reverse", "Subtract B − A"),
        ("intersect", "Intersect"),
    ],
)];

const EXTRUDE_AMOUNT_FIELD: NodeFieldSpec =
    field_number("amount", "Amount", 10.0, Some(0.0), None, 0.1);
const EXTRUDE_START_OFFSET_FIELD: NodeFieldSpec =
    field_number("startOffset", "Start offset", 0.0, None, None, 0.1);
const EXTRUDE_OPERATION_FIELD: NodeFieldSpec = field_choice(
    "operation",
    "Operation",
    "new",
    &[("new", "New"), ("join", "Join"), ("cut", "Cut"), ("intersect", "Intersect")],
);
/// Stored as `side` because some older documents hold a `direction` that Extrude has never
/// read. Under that name they would come out a different shape than they always have.
const EXTRUDE_SIDE_FIELD: NodeFieldSpec = field_choice(
    "side",
    "Direction",
    "forward",
    &[("forward", "Forward"), ("reverse", "Reverse"), ("both", "Both sides")],
);

const EXTRUDE_FIELDS: &[NodeFieldSpec] = &[
    EXTRUDE_AMOUNT_FIELD,
    EXTRUDE_START_OFFSET_FIELD,
    EXTRUDE_OPERATION_FIELD,
    EXTRUDE_SIDE_FIELD,
];

/// An extrusion that joins, cuts or intersects a part can also take its ends from that part.
const EXTRUDE_ON_PART_FIELDS: &[NodeFieldSpec] = &[
    EXTRUDE_AMOUNT_FIELD,
    EXTRUDE_START_OFFSET_FIELD,
    EXTRUDE_OPERATION_FIELD,
    EXTRUDE_SIDE_FIELD,
    field_switch("throughAll", "Through all", false),
    field_switch("fromSurface", "Start at surface", false),
];

fn extrude_fields(operation: &str) -> &'static [NodeFieldSpec] {
    if matches!(operation, "" | "new") { EXTRUDE_FIELDS } else { EXTRUDE_ON_PART_FIELDS }
}

/// The ports that hold a Loft's sections, in the order the loft runs through them. The wires
/// of one port follow each other as they were connected.
pub const LOFT_SECTION_PORTS: [&str; 3] = ["bottom", "sections", "top"];

const LOFT_END_CHOICES: &[(&str, &str)] =
    &[("free", "Free"), ("tangent", "Straight out"), ("curvature", "Straight out, smoother")];

const LOFT_FIELDS: &[NodeFieldSpec] = &[
    field_unitless("ruled", "Ruled", 0.0, Some(0.0), Some(1.0), 1.0),
    field_choice("startContinuity", "Bottom end", "free", LOFT_END_CHOICES),
    field_choice("endContinuity", "Top end", "free", LOFT_END_CHOICES),
    field_choice("result", "Result", "solid", &[("solid", "Solid"), ("surface", "Surface")]),
];

const CHAMFER_FIELDS: &[NodeFieldSpec] = &[
    field_number("length", "Distance", 2.0, Some(0.0), None, 0.1),
    field_choice(
        "chamferType",
        "Type",
        "equal",
        &[
            ("equal", "Equal distance"),
            ("two-distance", "Two distances"),
            ("distance-angle", "Distance + angle"),
        ],
    ),
    field_number("distance2", "Distance 2", 2.0, Some(0.0), None, 0.1),
    field_angle("angle", "Angle°", 45.0, Some(0.1), Some(179.9), 0.1),
    field_switch("tangentChain", "Tangent chain", true),
    field_choice("chamferCorner", "Corner", "mitre", &[("mitre", "Mitre"), ("facet", "Facet")]),
    field_switch("flip", "Flip distances", false),
];

const FILLET_FIELDS: &[NodeFieldSpec] = &[
    field_number("length", "Radius", 2.0, Some(0.0), None, 0.1),
    field_choice(
        "continuity",
        "Continuity",
        "",
        &[("", "Circular (G1)"), ("G2", "Curvature (G2)"), ("G3", "Curvature (G3)")],
    ),
    field_choice("cornerTurn", "Corner turn", "mitre", &[("mitre", "Mitre"), ("swept", "Swept")]),
    field_switch("tangentChain", "Tangent chain", true),
];

const OFFSET_FACES_MODE_FIELD: NodeFieldSpec = field_choice(
    "mode",
    "Move",
    "normal",
    &[("normal", "Along normals"), ("direction", "In a direction")],
);

const OFFSET_FIELDS: &[NodeFieldSpec] =
    &[OFFSET_FACES_MODE_FIELD, field_number("distance", "Distance", 1.0, Some(0.0), None, 0.1)];

/// Offset Faces moving its faces by a vector.
const OFFSET_FACES_DIRECTION_FIELDS: &[NodeFieldSpec] =
    &[OFFSET_FACES_MODE_FIELD, field_vec3("move", "By", [0.0, 0.0, 1.0], 0.1, NumberKind::Length)];

fn offset_faces_fields(mode: &str) -> &'static [NodeFieldSpec] {
    if mode == "direction" { OFFSET_FACES_DIRECTION_FIELDS } else { OFFSET_FIELDS }
}

const SHELL_FIELDS: &[NodeFieldSpec] = &[
    field_number("thickness", "Thickness", 2.0, Some(0.0), None, 0.1),
    field_choice(
        "direction",
        "Direction",
        "inward",
        &[("inward", "Inward"), ("outward", "Outward")],
    ),
];

const MIRROR_FIELDS: &[NodeFieldSpec] = &[
    field_choice("plane", "Plane", "xz", &[("xy", "XY"), ("xz", "XZ"), ("yz", "YZ")]),
    field_number("offset", "Offset", 0.0, None, None, 0.01),
    field_switch("combine", "Combine", true),
];

const SCATTER_FIELDS: &[NodeFieldSpec] = &[
    field_switch("combine", "Combine", true),
    field_unitless("count", "Count", 1000.0, None, None, 0.1),
    field_number("spanX", "Span X", 240.0, None, None, 0.1),
    field_number("spanY", "Span Y", 160.0, None, None, 0.1),
    field_unitless("seed", "Seed", 1.0, None, None, 0.1),
    field_choice(
        "distribution",
        "Distribution",
        "random",
        &[("random", "Random"), ("stratified", "Stratified"), ("grid", "Grid")],
    ),
    field_unitless("minScale", "Min scale", 0.75, None, None, 0.1),
    field_unitless("maxScale", "Max scale", 1.25, None, None, 0.1),
];

const CIRCULAR_PATTERN_FIELDS: &[NodeFieldSpec] = &[
    field_unitless("count", "Count", 6.0, None, None, 1.0),
    field_angle("angle", "Angle°", 360.0, None, None, 1.0),
    field_choice("axis", "Axis", "z", &[("x", "X"), ("y", "Y"), ("z", "Z")]),
    field_vec3("center", "Center", [0.0, 0.0, 0.0], 0.1, NumberKind::Length),
];

const SPLINE_FIELDS: &[NodeFieldSpec] = &[
    field_unitless("degree", "Degree", 3.0, Some(1.0), Some(9.0), 1.0),
    field_switch("control", "Control points", false),
    field_switch("periodic", "Closed", false),
];

const HELIX_FIELDS: &[NodeFieldSpec] = &[
    field_number("radius", "Radius", 20.0, Some(0.1), None, 0.5),
    field_number("topRadius", "Top radius", 20.0, Some(0.1), None, 0.5),
    field_number("height", "Height", 20.0, Some(0.1), None, 0.5),
    field_unitless("turns", "Turns", 1.0, Some(0.05), Some(50.0), 0.1),
    field_switch("clockwise", "Clockwise", false),
];

/// CAD import source policy. `path` itself is a selector key, not a field: it
/// is an asset reference, not a setting with a default.
const STEP_IMPORTER_FIELDS: &[NodeFieldSpec] = &[
    field_choice(
        "pathMode",
        "Path",
        "relative",
        &[("relative", "Relative"), ("absolute", "Full path")],
    ),
    field_switch("ingest", "Embed file", false),
    field_switch("watch", "Auto-reload", false),
];

/// Inspector action labels for a CAD source that needs re-linking. Kept beside
/// the field labels so the import UI has one copy of its user-facing strings.
pub const STEP_IMPORT_LOCATE_LABEL: &str = "Locate…";
pub const STEP_IMPORT_SAVE_COPY_LABEL: &str = "Save copy as…";

pub const PRIMITIVE_TYPES: &[(&str, &str)] = &[
    ("box", "Box"),
    ("cylinder", "Cylinder"),
    ("cone", "Cone"),
    ("sphere", "Sphere"),
    ("torus", "Torus"),
    ("wedge", "Wedge"),
    ("pyramid", "Pyramid"),
    ("partialSphere", "Partial sphere"),
    ("partialTorus", "Partial torus"),
];

const ANCHOR_FIELD: NodeFieldSpec =
    field_choice("anchor", "Anchor", "center", &[("center", "Center"), ("base", "Base (Z = 0)")]);
const PRIM_POS_FIELD: NodeFieldSpec =
    field_vec3("pos", "Position", [0.0, 0.0, 0.0], 0.1, NumberKind::Length);

const BOX_FIELDS: &[NodeFieldSpec] = &[
    field_number("length", "Length", 40.0, Some(0.0), None, 0.1),
    field_number("width", "Width", 40.0, Some(0.0), None, 0.1),
    field_number("height", "Height", 40.0, Some(0.0), None, 0.1),
    ANCHOR_FIELD,
    PRIM_POS_FIELD,
];

const CYLINDER_FIELDS: &[NodeFieldSpec] = &[
    field_number("radius", "Radius", 20.0, Some(0.0), None, 0.1),
    field_number("height", "Height", 40.0, Some(0.0), None, 0.1),
    ANCHOR_FIELD,
    PRIM_POS_FIELD,
];

const CONE_FIELDS: &[NodeFieldSpec] = &[
    field_number("bottomRadius", "Bottom radius", 20.0, Some(0.0), None, 0.1),
    field_number("topRadius", "Top radius", 0.0, Some(0.0), None, 0.1),
    field_number("height", "Height", 40.0, Some(0.0), None, 0.1),
    ANCHOR_FIELD,
    PRIM_POS_FIELD,
];

const SPHERE_FIELDS: &[NodeFieldSpec] =
    &[field_number("radius", "Radius", 20.0, Some(0.0), None, 0.1), ANCHOR_FIELD, PRIM_POS_FIELD];

const TORUS_FIELDS: &[NodeFieldSpec] = &[
    field_number("majorRadius", "Major radius", 15.0, Some(0.0), None, 0.1),
    field_number("minorRadius", "Minor radius", 5.0, Some(0.0), None, 0.1),
    ANCHOR_FIELD,
    PRIM_POS_FIELD,
];

const WEDGE_FIELDS: &[NodeFieldSpec] = &[
    field_number("length", "Length", 40.0, Some(0.0), None, 0.1),
    field_number("width", "Width", 30.0, Some(0.0), None, 0.1),
    field_number("height", "Height", 25.0, Some(0.0), None, 0.1),
    field_number("topLength", "Top length", 0.0, Some(0.0), None, 0.1),
    ANCHOR_FIELD,
    PRIM_POS_FIELD,
];

const PYRAMID_FIELDS: &[NodeFieldSpec] = &[
    field_number("length", "Base length", 40.0, Some(0.0), None, 0.1),
    field_number("height", "Height", 40.0, Some(0.0), None, 0.1),
    ANCHOR_FIELD,
    PRIM_POS_FIELD,
];

const PARTIAL_SPHERE_FIELDS: &[NodeFieldSpec] = &[
    field_number("radius", "Radius", 20.0, Some(0.0), None, 0.1),
    field_angle("startAngle", "Start angle°", 0.0, Some(-180.0), Some(180.0), 1.0),
    field_angle("endAngle", "End angle°", 90.0, Some(-180.0), Some(180.0), 1.0),
    ANCHOR_FIELD,
    PRIM_POS_FIELD,
];

const PARTIAL_TORUS_FIELDS: &[NodeFieldSpec] = &[
    field_number("majorRadius", "Major radius", 15.0, Some(0.0), None, 0.1),
    field_number("minorRadius", "Minor radius", 5.0, Some(0.0), None, 0.1),
    field_angle("startAngle", "Start angle°", 0.0, Some(-180.0), Some(180.0), 1.0),
    field_angle("endAngle", "End angle°", 90.0, Some(-180.0), Some(180.0), 1.0),
    ANCHOR_FIELD,
    PRIM_POS_FIELD,
];

/// Fields for a primitive kind. Unknown kinds fall back to the box so editing a
/// partially written document never loses its numeric controls.
#[must_use]
pub fn primitive_fields(kind: &str) -> &'static [NodeFieldSpec] {
    match kind {
        "cylinder" => CYLINDER_FIELDS,
        "cone" => CONE_FIELDS,
        "sphere" => SPHERE_FIELDS,
        "torus" => TORUS_FIELDS,
        "wedge" => WEDGE_FIELDS,
        "pyramid" => PYRAMID_FIELDS,
        "partialSphere" => PARTIAL_SPHERE_FIELDS,
        "partialTorus" => PARTIAL_TORUS_FIELDS,
        _ => BOX_FIELDS,
    }
}

/// Node types with a static contract field table. The table is the one list
/// [`fields`], the inspector, and the contract-defaults lint read; adding a
/// field table here makes it visible to all three.
const PROFILE2D_FIELDS: &[NodeFieldSpec] = &[
    field_choice(
        "shape",
        "Shape",
        "rectangle",
        &[
            ("rectangle", "Rectangle"),
            ("circle", "Circle / Ring"),
            ("slot", "Slot / Stadium"),
            ("tapered_slot", "Tapered Link"),
            ("polygon", "Polygon"),
        ],
    ),
    field_number("width", "Width / Length", 40.0, Some(0.1), None, 0.5),
    field_number("height", "Height", 20.0, Some(0.1), None, 0.5),
    field_number("radius", "Radius", 15.0, Some(0.1), None, 0.5),
    field_number("radiusB", "End radius", 8.0, Some(0.1), None, 0.5),
    field_number("innerRadius", "Hole radius", 0.0, Some(0.0), None, 0.5),
    field_number("cornerRadius", "Corner radius", 0.0, Some(0.0), None, 0.5),
    field_unitless("sides", "Sides", 6.0, Some(3.0), Some(64.0), 1.0),
    field_vec2("offset", "Center", [0.0, 0.0], 0.5, NumberKind::Length),
];

const REVOLVE_FIELDS: &[NodeFieldSpec] = &[
    field_angle("angle", "Angle°", 360.0, Some(-360.0), Some(360.0), 1.0),
    field_choice("axis", "Axis", "y", &[("x", "X"), ("y", "Y"), ("z", "Z")]),
    field_number("originX", "Origin X", 0.0, None, None, 0.1),
    field_number("originY", "Origin Y", 0.0, None, None, 0.1),
    field_number("originZ", "Origin Z", 0.0, None, None, 0.1),
];

const SWEEP_FIELDS: &[NodeFieldSpec] = &[
    field_choice(
        "orientation",
        "Orientation",
        "perpendicular",
        &[("perpendicular", "Perpendicular"), ("parallel", "Parallel")],
    ),
    field_switch("alignProfile", "Auto-align profile", false),
    field_angle("twist", "Twist°", 0.0, Some(-3600.0), Some(3600.0), 1.0),
    field_unitless("endScale", "End scale", 1.0, Some(0.01), Some(100.0), 0.05),
];

const PIPE_FIELDS: &[NodeFieldSpec] = &[
    field_number("diameter", "Diameter", 10.0, Some(0.01), None, 0.5),
    field_number("wallThickness", "Wall thickness", 0.0, Some(0.0), None, 0.25),
    field_unitless("endScale", "End scale", 1.0, Some(0.01), Some(100.0), 0.05),
];

const LINEAR_PATTERN_FIELDS: &[NodeFieldSpec] = &[
    field_vec3("count", "Count", [3.0, 1.0, 1.0], 1.0, NumberKind::Unitless),
    field_vec3("spacing", "Spacing", [20.0, 20.0, 20.0], 0.5, NumberKind::Length),
];

const SCALE_FIELDS: &[NodeFieldSpec] = &[
    field_switch("uniform", "Uniform", true),
    field_unitless("factor", "Factor", 1.0, Some(0.001), None, 0.05),
    field_unitless("scaleX", "Scale X", 1.0, Some(0.001), None, 0.05),
    field_unitless("scaleY", "Scale Y", 1.0, Some(0.001), None, 0.05),
    field_unitless("scaleZ", "Scale Z", 1.0, Some(0.001), None, 0.05),
    field_number("centerX", "Center X", 0.0, None, None, 0.1),
    field_number("centerY", "Center Y", 0.0, None, None, 0.1),
    field_number("centerZ", "Center Z", 0.0, None, None, 0.1),
];

const SPLIT_FIELDS: &[NodeFieldSpec] = &[
    field_choice(
        "mode",
        "Mode",
        "both",
        &[
            ("both", "Keep Both"),
            ("positive", "Keep Positive"),
            ("negative", "Keep Negative"),
            ("imprint", "Imprint Only"),
        ],
    ),
    field_choice("plane", "Plane", "xy", &[("xy", "XY"), ("yz", "YZ"), ("xz", "XZ")]),
    field_number("offset", "Offset", 0.0, None, None, 0.1),
];

const THICKEN_END_CAPS: &[(&str, &str)] =
    &[("round", "Round"), ("butt", "Butt"), ("square", "Square"), ("point", "Point")];

const THICKEN_CORNER_JOINS: &[(&str, &str)] =
    &[("round", "Round"), ("miter", "Miter"), ("bevel", "Bevel")];

const THICKEN_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "thicken", &[("thicken", "Thicken"), ("offset", "Offset")]),
    field_number("thickness", "Thickness", 2.0, None, None, 0.1),
    field_switch("bothSides", "Both sides", true),
    field_choice("endCap", "End Cap", "round", THICKEN_END_CAPS),
    field_choice("cornerJoin", "Corner Join", "round", THICKEN_CORNER_JOINS),
];

const SHEET_TO_SOLID_FIELDS: &[NodeFieldSpec] = &[
    field_choice("method", "Method", "sew", &[("sew", "Sew / Stitch"), ("thicken", "Thicken")]),
    field_number("tolerance", "Tolerance", 0.01, Some(0.0001), None, 0.005),
    field_number("thickness", "Thickness", 2.0, Some(0.001), None, 0.1),
];

const DRAFT_FIELDS: &[NodeFieldSpec] = &[
    field_angle("angle", "Angle°", 5.0, Some(-85.0), Some(85.0), 0.5),
    field_choice("pullAxis", "Pull axis", "z", &[("x", "X"), ("y", "Y"), ("z", "Z")]),
    field_number("neutralOffset", "Neutral offset", 0.0, None, None, 0.1),
];

const AXIS_FIELDS: &[NodeFieldSpec] = &[
    field_choice(
        "mode",
        "Mode",
        "through-face",
        &[
            ("through-face", "Through Cylinder / Face"),
            ("edge", "Through Edge"),
            ("two-planes", "Two Planes"),
            ("two-points", "Two Points"),
        ],
    ),
    field_number("originX", "Origin X", 0.0, None, None, 0.5),
    field_number("originY", "Origin Y", 0.0, None, None, 0.5),
    field_number("originZ", "Origin Z", 0.0, None, None, 0.5),
    field_number("pointBX", "Point B X", 0.0, None, None, 0.5),
    field_number("pointBY", "Point B Y", 0.0, None, None, 0.5),
    field_number("pointBZ", "Point B Z", 10.0, None, None, 0.5),
    field_switch("flip", "Flip", false),
];

const PLANE_FIELDS: &[NodeFieldSpec] = &[
    field_choice(
        "mode",
        "Mode",
        "face",
        &[
            ("face", "Plane / Face"),
            ("tangent", "Tangent to Face"),
            ("midplane", "Midplane"),
            ("along-path", "Plane on Path"),
        ],
    ),
    field_choice("plane", "Plane", "xy", &[("xy", "XY"), ("xz", "XZ"), ("yz", "YZ")]),
    field_switch("flip", "Flip", false),
];

const PLANE_ALONG_PATH_FIELDS: &[NodeFieldSpec] = &[
    field_choice(
        "mode",
        "Mode",
        "face",
        &[
            ("face", "Plane / Face"),
            ("tangent", "Tangent to Face"),
            ("midplane", "Midplane"),
            ("along-path", "Plane on Path"),
        ],
    ),
    field_number("distance", "Position (0–1)", 0.5, Some(0.0), Some(1.0), 0.05),
    field_switch("flip", "Flip", false),
];

fn plane_fields(mode: &str) -> &'static [NodeFieldSpec] {
    if mode.eq_ignore_ascii_case("along-path") { PLANE_ALONG_PATH_FIELDS } else { PLANE_FIELDS }
}

const HOLE_PATTERN_FIELD: NodeFieldSpec = field_choice(
    "pattern",
    "Pattern",
    "single",
    &[("single", "Single"), ("bolt_circle", "Bolt circle")],
);
const HOLE_BOLT_COUNT_FIELD: NodeFieldSpec =
    field_unitless("boltCount", "Bolt count", 6.0, Some(1.0), Some(128.0), 1.0);
const HOLE_BOLT_RADIUS_FIELD: NodeFieldSpec =
    field_number("boltRadius", "Bolt circle radius", 15.0, Some(0.0), None, 0.5);
const HOLE_START_ANGLE_FIELD: NodeFieldSpec =
    field_angle("startAngle", "Start angle°", 0.0, Some(-360.0), Some(360.0), 1.0);
const HOLE_OFFSET_FIELD: NodeFieldSpec =
    field_vec2("offset", "Offset", [0.0, 0.0], 0.5, NumberKind::Length);

const HOLE_SIMPLE_FIELDS: &[NodeFieldSpec] = &[
    field_choice(
        "holeType",
        "Type",
        "simple",
        &[("simple", "Simple"), ("counterbore", "Counterbore"), ("countersink", "Countersink")],
    ),
    field_number("diameter", "Diameter", 4.0, Some(0.2), None, 0.5),
    field_switch("throughAll", "Through all", true),
    field_number("depth", "Depth", 10.0, Some(0.2), None, 0.5),
    field_switch("flip", "Flip", false),
    HOLE_PATTERN_FIELD,
    HOLE_BOLT_COUNT_FIELD,
    HOLE_BOLT_RADIUS_FIELD,
    HOLE_START_ANGLE_FIELD,
    HOLE_OFFSET_FIELD,
];

const HOLE_COUNTERBORE_FIELDS: &[NodeFieldSpec] = &[
    field_choice(
        "holeType",
        "Type",
        "simple",
        &[("simple", "Simple"), ("counterbore", "Counterbore"), ("countersink", "Countersink")],
    ),
    field_number("diameter", "Diameter", 4.0, Some(0.2), None, 0.5),
    field_number("cbDiameter", "Head diameter", 7.5, Some(0.4), None, 0.5),
    field_number("cbDepth", "Head depth", 3.0, Some(0.1), None, 0.5),
    field_switch("throughAll", "Through all", true),
    field_number("depth", "Depth", 10.0, Some(0.2), None, 0.5),
    field_switch("flip", "Flip", false),
    HOLE_PATTERN_FIELD,
    HOLE_BOLT_COUNT_FIELD,
    HOLE_BOLT_RADIUS_FIELD,
    HOLE_START_ANGLE_FIELD,
    HOLE_OFFSET_FIELD,
];

const HOLE_COUNTERSINK_FIELDS: &[NodeFieldSpec] = &[
    field_choice(
        "holeType",
        "Type",
        "simple",
        &[("simple", "Simple"), ("counterbore", "Counterbore"), ("countersink", "Countersink")],
    ),
    field_number("diameter", "Diameter", 4.0, Some(0.2), None, 0.5),
    field_number("cbDiameter", "Head diameter", 7.5, Some(0.4), None, 0.5),
    field_angle("csAngle", "Countersink°", 90.0, Some(30.0), Some(160.0), 5.0),
    field_switch("throughAll", "Through all", true),
    field_number("depth", "Depth", 10.0, Some(0.2), None, 0.5),
    field_switch("flip", "Flip", false),
    HOLE_PATTERN_FIELD,
    HOLE_BOLT_COUNT_FIELD,
    HOLE_BOLT_RADIUS_FIELD,
    HOLE_START_ANGLE_FIELD,
    HOLE_OFFSET_FIELD,
];

fn hole_fields(hole_type: &str) -> &'static [NodeFieldSpec] {
    match hole_type.to_ascii_lowercase().as_str() {
        "counterbore" => HOLE_COUNTERBORE_FIELDS,
        "countersink" => HOLE_COUNTERSINK_FIELDS,
        _ => HOLE_SIMPLE_FIELDS,
    }
}

const LOOK_FIELDS: &[NodeFieldSpec] = &[
    field_choice(
        "material",
        "Material",
        "custom",
        &[
            ("custom", "Custom"),
            ("plastic", "Plastic"),
            ("matte", "Matte"),
            ("painted", "Painted"),
            ("anodized", "Anodized"),
            ("brushed_metal", "Brushed Metal"),
            ("chrome", "Chrome"),
            ("rubber", "Rubber"),
        ],
    ),
    field_unitless("roughness", "Roughness", 0.42, Some(0.045), Some(1.0), 0.01),
    field_unitless("metallic", "Metallic", 0.0, Some(0.0), Some(1.0), 0.01),
];

/// Shared `[roughness, metallic]` values for named `look` material presets.
/// Both the engine (`parse_look_material`) and the inspector read from this one
/// table so preset defaults and slider values never drift.
pub fn look_material_preset(name: &str) -> Option<[f64; 2]> {
    match name {
        "plastic" => Some([0.32, 0.0]),
        "matte" => Some([0.78, 0.0]),
        "painted" => Some([0.22, 0.08]),
        "anodized" => Some([0.28, 0.82]),
        "brushed_metal" => Some([0.30, 0.92]),
        "chrome" => Some([0.07, 0.98]),
        "rubber" => Some([0.88, 0.0]),
        _ => None,
    }
}

const VALUE_LIST_FIELDS: &[NodeFieldSpec] = &[NodeFieldSpec {
    key: "items",
    label: "Items (JSON or CSV)",
    kind: FieldKind::Text,
    default: FieldDefault::Text("[1, 2, 3]"),
}];

const RANGE_MODE_CHOICES: &[(&str, &str)] =
    &[("linspace", "Count (Linspace)"), ("step", "Step"), ("random", "Random")];

const RANGE_FIELDS: &[NodeFieldSpec] = &[
    NodeFieldSpec {
        key: "mode",
        label: "Mode",
        kind: FieldKind::Choice(RANGE_MODE_CHOICES),
        default: FieldDefault::Text("linspace"),
    },
    NodeFieldSpec {
        key: "start",
        label: "Start",
        kind: FieldKind::Number { min: None, max: None, step: 1.0, kind: NumberKind::Unitless },
        default: FieldDefault::Number(0.0),
    },
    NodeFieldSpec {
        key: "end",
        label: "End",
        kind: FieldKind::Number { min: None, max: None, step: 1.0, kind: NumberKind::Unitless },
        default: FieldDefault::Number(100.0),
    },
    NodeFieldSpec {
        key: "n",
        label: "Count / Step",
        kind: FieldKind::Number { min: None, max: None, step: 1.0, kind: NumberKind::Unitless },
        default: FieldDefault::Number(5.0),
    },
    NodeFieldSpec {
        key: "seed",
        label: "Seed",
        kind: FieldKind::Number {
            min: Some(0.0),
            max: Some(1_000_000.0),
            step: 1.0,
            kind: NumberKind::Unitless,
        },
        default: FieldDefault::Number(1.0),
    },
];

const MATH_FIELDS: &[NodeFieldSpec] = &[
    NodeFieldSpec {
        key: "expression",
        label: "Formula",
        kind: FieldKind::Text,
        default: FieldDefault::Text("a + b"),
    },
    NodeFieldSpec {
        key: "a",
        label: "a",
        kind: FieldKind::Number { min: None, max: None, step: 1.0, kind: NumberKind::Unitless },
        default: FieldDefault::Number(0.0),
    },
    NodeFieldSpec {
        key: "b",
        label: "b",
        kind: FieldKind::Number { min: None, max: None, step: 1.0, kind: NumberKind::Unitless },
        default: FieldDefault::Number(0.0),
    },
];

const LIST_OP_MODE_CHOICES: &[(&str, &str)] = &[
    ("reverse", "Reverse"),
    ("flatten", "Flatten"),
    ("graft", "Graft (Wrap)"),
    ("transpose", "Transpose"),
    ("sort", "Sort Ascending"),
    ("sort_desc", "Sort Descending"),
    ("unique", "Unique"),
    ("length", "Length"),
    ("sum", "Sum"),
    ("min", "Min"),
    ("max", "Max"),
    ("average", "Average"),
];

const LIST_OP_FIELDS: &[NodeFieldSpec] = &[NodeFieldSpec {
    key: "mode",
    label: "Operation",
    kind: FieldKind::Choice(LIST_OP_MODE_CHOICES),
    default: FieldDefault::Text("reverse"),
}];

const LIST_STEP_MODE_CHOICES: &[(&str, &str)] = &[
    ("get", "Get Item"),
    ("shift", "Shift"),
    ("chunk", "Chunk"),
    ("repeat", "Repeat"),
    ("cull_nth", "Cull Nth"),
    ("take", "Take"),
    ("drop", "Drop"),
];

const LIST_STEP_FIELDS: &[NodeFieldSpec] = &[
    NodeFieldSpec {
        key: "mode",
        label: "Operation",
        kind: FieldKind::Choice(LIST_STEP_MODE_CHOICES),
        default: FieldDefault::Text("get"),
    },
    NodeFieldSpec {
        key: "n",
        label: "N / Index",
        kind: FieldKind::Number { min: None, max: None, step: 1.0, kind: NumberKind::Unitless },
        default: FieldDefault::Number(1.0),
    },
];

const LIST_SLICE_MODE_CHOICES: &[(&str, &str)] =
    &[("count", "Start + Count"), ("end", "Start + End")];

const LIST_SLICE_FIELDS: &[NodeFieldSpec] = &[
    NodeFieldSpec {
        key: "mode",
        label: "Mode",
        kind: FieldKind::Choice(LIST_SLICE_MODE_CHOICES),
        default: FieldDefault::Text("count"),
    },
    NodeFieldSpec {
        key: "start",
        label: "Start",
        kind: FieldKind::Number { min: None, max: None, step: 1.0, kind: NumberKind::Unitless },
        default: FieldDefault::Number(0.0),
    },
    NodeFieldSpec {
        key: "end",
        label: "Count / End",
        kind: FieldKind::Number { min: None, max: None, step: 1.0, kind: NumberKind::Unitless },
        default: FieldDefault::Number(2.0),
    },
];

const LIST_COMBINE_MODE_CHOICES: &[(&str, &str)] =
    &[("join", "Join"), ("zip", "Zip"), ("weave", "Weave"), ("filter", "Filter (Mask)")];

const LIST_COMBINE_FIELDS: &[NodeFieldSpec] = &[NodeFieldSpec {
    key: "mode",
    label: "Operation",
    kind: FieldKind::Choice(LIST_COMBINE_MODE_CHOICES),
    default: FieldDefault::Text("join"),
}];

const LIST_DISPATCH_MODE_CHOICES: &[(&str, &str)] =
    &[("mask", "By Mask"), ("split_at", "Split At Index")];

const LIST_DISPATCH_FIELDS: &[NodeFieldSpec] = &[
    NodeFieldSpec {
        key: "mode",
        label: "Mode",
        kind: FieldKind::Choice(LIST_DISPATCH_MODE_CHOICES),
        default: FieldDefault::Text("mask"),
    },
    NodeFieldSpec {
        key: "index",
        label: "Split Index",
        kind: FieldKind::Number { min: None, max: None, step: 1.0, kind: NumberKind::Unitless },
        default: FieldDefault::Number(1.0),
    },
];

const POPULATE_MODE_CHOICES: &[(&str, &str)] = &[
    ("poisson", "Organic (Poisson)"),
    ("fibonacci", "Fibonacci Spiral"),
    ("polar", "Polar Grid"),
    ("grid", "Rect Grid"),
];

const POPULATE_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "poisson", POPULATE_MODE_CHOICES),
    field_unitless("count", "Count", 24.0, Some(1.0), Some(500.0), 1.0),
    field_number("radius", "Fallback radius", 80.0, Some(1.0), Some(5000.0), 1.0),
    field_unitless("seed", "Seed", 1.0, Some(0.0), Some(1_000_000.0), 1.0),
];

const PATTERN_2D_MODE_CHOICES: &[(&str, &str)] = &[
    ("voronoi", "Voronoi"),
    ("hex", "Hex Grid"),
    ("tri", "Tri Grid"),
    ("square", "Square Grid"),
    ("radial", "Radial Grid"),
];

const PATTERN_2D_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "voronoi", PATTERN_2D_MODE_CHOICES),
    field_unitless("count", "Count", 24.0, Some(3.0), Some(300.0), 1.0),
    field_number("radius", "Fallback radius", 85.0, Some(5.0), Some(5000.0), 1.0),
    field_number("inset", "Inset", 2.5, Some(0.0), Some(50.0), 0.25),
    field_number("cornerRadius", "Corner radius", 1.5, Some(0.0), Some(25.0), 0.25),
    field_unitless("seed", "Seed", 1.0, Some(0.0), Some(1_000_000.0), 1.0),
];

const OFFSET_CURVE_FIELDS: &[NodeFieldSpec] = &[
    field_number("distance", "Distance", -2.0, Some(-200.0), Some(200.0), 0.25),
    field_number("cornerRadius", "Corner radius", 0.0, Some(0.0), Some(50.0), 0.25),
];

const SKETCH_FIELDS: &[NodeFieldSpec] = &[
    field_unitless("scaleX", "Scale X", 1.0, Some(0.001), None, 0.05),
    field_unitless("scaleY", "Scale Y", 1.0, Some(0.001), None, 0.05),
    field_number("offsetX", "Offset X", 0.0, None, None, 0.5),
    field_number("offsetY", "Offset Y", 0.0, None, None, 0.5),
];

const MEASURE_FIELDS: &[NodeFieldSpec] =
    &[field_unitless("density", "Density (g/cm³)", 7.93, Some(0.01), Some(30.0), 0.05)];

const SELECT_BODY_MODE_CHOICES: &[(&str, &str)] = &[
    ("index", "By Index"),
    ("largest", "Largest"),
    ("smallest", "Smallest"),
    ("topmost", "Topmost (+Z)"),
    ("bottommost", "Bottommost (-Z)"),
    ("name", "By Part Name"),
];

const SELECT_BODY_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "index", SELECT_BODY_MODE_CHOICES),
    field_unitless("index", "Index", 0.0, Some(0.0), Some(10000.0), 1.0),
    NodeFieldSpec {
        key: "matchName",
        label: "Name",
        kind: FieldKind::Text,
        default: FieldDefault::Text(""),
    },
];

const SELECT_FACES_MODE_CHOICES: &[(&str, &str)] = &[
    ("normal", "By Normal"),
    ("surface", "By Surface Kind"),
    ("topmost", "Topmost (+Z)"),
    ("bottommost", "Bottommost (-Z)"),
    ("largest", "Largest Area"),
    ("smallest", "Smallest Area"),
];

const SELECT_AXIS_CHOICES: &[(&str, &str)] = &[
    ("+z", "+Z (Top)"),
    ("-z", "-Z (Bottom)"),
    ("+x", "+X (Right)"),
    ("-x", "-X (Left)"),
    ("+y", "+Y (Back)"),
    ("-y", "-Y (Front)"),
];

const SELECT_SURFACE_CHOICES: &[(&str, &str)] = &[
    ("planar", "Planar"),
    ("cylindrical", "Cylindrical"),
    ("conical", "Conical"),
    ("toroidal", "Toroidal"),
    ("spherical", "Spherical"),
];

const SELECT_FACES_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "normal", SELECT_FACES_MODE_CHOICES),
    field_choice("axis", "Axis", "+z", SELECT_AXIS_CHOICES),
    field_choice("surface", "Surface", "planar", SELECT_SURFACE_CHOICES),
    field_angle("tolerance", "Tolerance", 15.0, Some(0.1), Some(90.0), 1.0),
];

const SELECT_EDGES_MODE_CHOICES: &[(&str, &str)] = &[
    ("all", "All Edges"),
    ("concave", "Concave (Internal)"),
    ("convex", "Convex (External)"),
    ("vertical", "Vertical (Z)"),
    ("horizontal", "Horizontal (XY)"),
    ("circular", "Circular"),
    ("topmost", "Topmost (+Z)"),
    ("bottommost", "Bottommost (-Z)"),
];

const SELECT_EDGES_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "concave", SELECT_EDGES_MODE_CHOICES),
    field_number("minRadius", "Min radius", 0.0, Some(0.0), Some(10000.0), 0.5),
    field_number("maxRadius", "Max radius", 1000.0, Some(0.0), Some(10000.0), 1.0),
];

const POINT_MODE_CHOICES: &[(&str, &str)] = &[
    ("world", "World XYZ"),
    ("center", "Body Center"),
    ("top", "Top Center (+Z)"),
    ("bottom", "Bottom Center (-Z)"),
    ("minCorner", "Min Corner"),
    ("maxCorner", "Max Corner"),
];

const POINT_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "world", POINT_MODE_CHOICES),
    field_vec3("pos", "Position", [0.0, 0.0, 0.0], 1.0, NumberKind::Length),
];

const FRAME_MODE_CHOICES: &[(&str, &str)] = &[
    ("world", "World Frame"),
    ("center", "Body Center"),
    ("top", "Top Face (+Z)"),
    ("bottom", "Bottom Face (-Z)"),
];

const FRAME_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "world", FRAME_MODE_CHOICES),
    field_vec3("pos", "Position", [0.0, 0.0, 0.0], 1.0, NumberKind::Length),
    field_quat("rot", "Rotation", [0.0, 0.0, 0.0, 1.0], 1.0),
];

const ALIGN_FIELDS: &[NodeFieldSpec] = &[
    field_vec3("offset", "Offset", [0.0, 0.0, 0.0], 0.5, NumberKind::Length),
    field_switch("flip", "Flip Z", false),
];

const PART_MATERIAL_CHOICES: &[(&str, &str)] = &[
    ("ss304", "304 Stainless (7.93)"),
    ("ss316", "316L Stainless (8.00)"),
    ("al6061", "6061-T6 Aluminum (2.70)"),
    ("al7075", "7075-T6 Aluminum (2.81)"),
    ("ti6al4v", "Ti-6Al-4V Titanium (4.43)"),
    ("delrin", "Delrin POM (1.41)"),
    ("cfrp", "Carbon Fiber (1.60)"),
    ("custom", "Custom"),
];

const PART_PROCESS_CHOICES: &[(&str, &str)] = &[
    ("cnc", "CNC Machined"),
    ("sheet_metal", "Sheet Metal"),
    ("tube_bend", "Tube Bent"),
    ("3d_print", "3D Printed"),
    ("cots", "COTS Hardware"),
];

const PART_FIELDS: &[NodeFieldSpec] = &[
    NodeFieldSpec {
        key: "partNumber",
        label: "Part #",
        kind: FieldKind::Text,
        default: FieldDefault::Text("PRT-001"),
    },
    NodeFieldSpec {
        key: "partName",
        label: "Part Name",
        kind: FieldKind::Text,
        default: FieldDefault::Text("Part"),
    },
    field_choice("material", "Material", "ss304", PART_MATERIAL_CHOICES),
    field_choice("process", "Process", "cnc", PART_PROCESS_CHOICES),
    field_unitless("quantity", "Quantity", 1.0, Some(1.0), Some(10000.0), 1.0),
];

const CLEARANCE_FIELDS: &[NodeFieldSpec] =
    &[field_number("minClearance", "Min clearance", 0.2, Some(0.0), Some(100.0), 0.05)];

const JOINT_KIND_CHOICES: &[(&str, &str)] = &[
    ("revolute", "Revolute"),
    ("prismatic", "Prismatic"),
    ("rigid", "Rigid"),
    ("cylindrical", "Cylindrical"),
    ("ball", "Ball"),
];

const JOINT_FIELDS: &[NodeFieldSpec] = &[
    field_choice("kind", "Kind", "revolute", JOINT_KIND_CHOICES),
    field_angle("angle", "Angle", 0.0, Some(-360.0), Some(360.0), 1.0),
    field_number("travel", "Travel", 0.0, Some(-1000.0), Some(1000.0), 1.0),
    field_unitless("minLimit", "Min limit", -180.0, None, None, 1.0),
    field_unitless("maxLimit", "Max limit", 180.0, None, None, 1.0),
];

const CURVE_PATTERN_FIELDS: &[NodeFieldSpec] = &[
    field_unitless("count", "Count", 6.0, Some(2.0), Some(200.0), 1.0),
    field_switch("alignTangent", "Align tangent", true),
    field_unitless("start", "Start (0–1)", 0.0, Some(0.0), Some(1.0), 0.05),
    field_unitless("end", "End (0–1)", 1.0, Some(0.0), Some(1.0), 0.05),
];

const POINT_PATTERN_FIELDS: &[NodeFieldSpec] =
    &[field_number("z", "Z offset", 0.0, None, None, 1.0)];

const OFFSET_SOLID_FIELDS: &[NodeFieldSpec] =
    &[field_number("distance", "Distance", 0.5, Some(-50.0), Some(50.0), 0.1)];

const HARDWARE_KIND_CHOICES: &[(&str, &str)] = &[
    ("bolt", "SHCS Bolt (ISO 4762)"),
    ("nut", "Hex Nut (ISO 4032)"),
    ("washer", "Flat Washer (ISO 7089)"),
    ("pin", "Dowel Pin (DIN 6325)"),
    ("bearing", "Ball Bearing"),
];

const HARDWARE_SIZE_CHOICES: &[(&str, &str)] = &[
    ("M2", "M2"),
    ("M2.5", "M2.5"),
    ("M3", "M3"),
    ("M4", "M4"),
    ("M5", "M5"),
    ("M6", "M6"),
    ("M8", "M8"),
    ("M10", "M10"),
    ("M12", "M12"),
    ("608", "Bearing 608 (8×22×7)"),
    ("6804", "Bearing 6804 (20×32×7)"),
    ("6002", "Bearing 6002 (15×32×9)"),
];

const HARDWARE_FIELDS: &[NodeFieldSpec] = &[
    field_choice("kind", "Kind", "bolt", HARDWARE_KIND_CHOICES),
    field_choice("size", "Size", "M4", HARDWARE_SIZE_CHOICES),
    field_number("length", "Length", 12.0, Some(1.0), Some(200.0), 1.0),
    field_switch("asCutter", "As clearance cutter", false),
];

const RIB_FIELDS: &[NodeFieldSpec] = &[
    field_number("thickness", "Thickness", 2.5, Some(0.2), Some(100.0), 0.25),
    field_number("height", "Height", 12.0, Some(0.5), Some(500.0), 0.5),
];

const BOSS_FIELDS: &[NodeFieldSpec] = &[
    field_number("diameter", "Outer diameter", 10.0, Some(1.0), Some(500.0), 0.5),
    field_number("innerDiameter", "Bore diameter", 4.2, Some(0.0), Some(490.0), 0.2),
    field_number("height", "Height", 10.0, Some(0.5), Some(500.0), 0.5),
    field_number("x", "X", 0.0, None, None, 1.0),
    field_number("y", "Y", 0.0, None, None, 1.0),
    field_number("z", "Z", 0.0, None, None, 1.0),
    field_unitless("gussets", "Gusset ribs", 0.0, Some(0.0), Some(8.0), 1.0),
];

const DFM_CNC_FIELDS: &[NodeFieldSpec] = &[
    field_number("minToolRadius", "Min tool radius", 1.5, Some(0.1), Some(25.0), 0.25),
    field_number("minWall", "Min wall", 1.2, Some(0.1), Some(25.0), 0.1),
    field_unitless("maxDepthRatio", "Max depth:width", 4.0, Some(1.0), Some(20.0), 0.5),
];

const SHEET_METAL_MODE_CHOICES: &[(&str, &str)] =
    &[("base", "Base Plate"), ("flange", "Edge Flange"), ("flat", "Flat Pattern (Unfold)")];

const SHEET_METAL_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "base", SHEET_METAL_MODE_CHOICES),
    field_number("thickness", "Thickness", 2.0, Some(0.2), Some(20.0), 0.25),
    field_number("bendRadius", "Bend radius", 2.0, Some(0.2), Some(50.0), 0.25),
    field_unitless("kFactor", "K-factor", 0.40, Some(0.05), Some(0.95), 0.05),
    field_number("flangeLength", "Flange length", 25.0, Some(1.0), Some(500.0), 1.0),
    field_angle("bendAngle", "Bend angle", 90.0, Some(-175.0), Some(175.0), 5.0),
    field_unitless("edgeIndex", "Edge index", 0.0, Some(0.0), Some(64.0), 1.0),
];

const TUBE_BEND_FIELDS: &[NodeFieldSpec] = &[
    field_number("outerDiameter", "Outer diameter", 20.0, Some(2.0), Some(500.0), 1.0),
    field_number("wallThickness", "Wall thickness", 2.0, Some(0.2), Some(50.0), 0.25),
    field_number("minBendRadius", "Min bend radius", 30.0, Some(2.0), Some(1000.0), 1.0),
];

const CABLE_ROUTE_FIELDS: &[NodeFieldSpec] = &[
    field_number("diameter", "Outer diameter", 6.0, Some(0.5), Some(100.0), 0.5),
    field_number("minBendRadius", "Min bend radius", 24.0, Some(1.0), Some(500.0), 1.0),
    field_unitless("slackPercent", "Slack %", 5.0, Some(0.0), Some(50.0), 1.0),
];

const PROJECT_CURVE_DIR_CHOICES: &[(&str, &str)] =
    &[("z", "Along Z"), ("x", "Along X"), ("y", "Along Y")];

const PROJECT_CURVE_FIELDS: &[NodeFieldSpec] = &[
    field_choice("direction", "Direction", "z", PROJECT_CURVE_DIR_CHOICES),
    field_unitless("samples", "Samples", 32.0, Some(4.0), Some(256.0), 4.0),
];

const PATCH_FIELDS: &[NodeFieldSpec] = &[
    field_choice("continuity", "Meets faces", "g0", SURFACE_CONTINUITY_CHOICES),
    field_number("bulge", "Bulge height", 0.0, Some(-200.0), Some(200.0), 1.0),
    field_number("thickness", "Thickness", 0.0, Some(0.0), Some(100.0), 0.5),
];

const BOM_FORMAT_CHOICES: &[(&str, &str)] = &[("csv", "CSV"), ("json", "JSON")];

const BOM_FIELDS: &[NodeFieldSpec] = &[
    field_choice("format", "Format", "csv", BOM_FORMAT_CHOICES),
    NodeFieldSpec {
        key: "outputFile",
        label: "File name",
        kind: FieldKind::Text,
        default: FieldDefault::Text("bom.csv"),
    },
    NodeFieldSpec {
        key: "outputFolder",
        label: "Output folder",
        kind: FieldKind::Text,
        default: FieldDefault::Text(""),
    },
    field_unitless("density", "Default density (kg/m³)", 7850.0, Some(100.0), Some(25000.0), 50.0),
];

const DRAWING_VIEWS_CHOICES: &[(&str, &str)] = &[
    ("ortho4", "4-View (Front/Top/Right/Iso)"),
    ("ortho3", "3-View (Front/Top/Right)"),
    ("top", "Top View"),
    ("front", "Front View"),
];

const DRAWING_FIELDS: &[NodeFieldSpec] = &[
    field_choice("views", "Views", "ortho4", DRAWING_VIEWS_CHOICES),
    field_unitless("scale", "Scale", 1.0, Some(0.01), Some(100.0), 0.1),
    NodeFieldSpec {
        key: "title",
        label: "Title",
        kind: FieldKind::Text,
        default: FieldDefault::Text("Drawing"),
    },
    NodeFieldSpec {
        key: "outputFile",
        label: "File name",
        kind: FieldKind::Text,
        default: FieldDefault::Text("drawing.svg"),
    },
    NodeFieldSpec {
        key: "outputFolder",
        label: "Output folder",
        kind: FieldKind::Text,
        default: FieldDefault::Text(""),
    },
];

const GEAR_FIELDS: &[NodeFieldSpec] = &[
    field_unitless("teeth", "Teeth", 20.0, Some(6.0), Some(200.0), 1.0),
    field_number("module", "Module", 2.0, Some(0.2), Some(50.0), 0.25),
    field_angle("pressureAngle", "Pressure angle°", 20.0, Some(10.0), Some(35.0), 0.5),
    field_number("thickness", "Face width", 10.0, Some(0.5), Some(500.0), 0.5),
    field_number("boreDiameter", "Bore diameter", 8.0, Some(0.0), Some(500.0), 0.5),
    field_unitless("profileShift", "Profile shift", 0.0, Some(-1.0), Some(1.0), 0.05),
];

const DEFORM_MODE_CHOICES: &[(&str, &str)] = &[("bend", "Bend"), ("twist", "Twist")];

const DEFORM_AXIS_CHOICES: &[(&str, &str)] = &[("x", "X"), ("y", "Y"), ("z", "Z")];

const DEFORM_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "bend", DEFORM_MODE_CHOICES),
    field_angle("angle", "Angle°", 90.0, Some(-720.0), Some(720.0), 5.0),
    field_number("radius", "Bend radius", 50.0, Some(1.0), Some(10000.0), 1.0),
    field_choice("axis", "Axis", "z", DEFORM_AXIS_CHOICES),
];

const FABRICATION_MODE_CHOICES: &[(&str, &str)] =
    &[("dogbone", "Dogbone"), ("fingerJoint", "Finger Joint")];

const FABRICATION_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "dogbone", FABRICATION_MODE_CHOICES),
    field_number("toolRadius", "Tool radius", 3.0, Some(0.1), Some(100.0), 0.25),
    field_number("depth", "Clearance / Gap", 0.0, Some(0.0), Some(500.0), 0.1),
    field_unitless("fingerCount", "Finger count", 3.0, Some(1.0), Some(64.0), 1.0),
    field_number("tabWidth", "Edge offset", 0.0, Some(0.0), Some(500.0), 0.5),
];

const WELD_FIELDS: &[NodeFieldSpec] = &[
    field_number("leg1", "Leg 1", 5.0, Some(0.1), Some(100.0), 0.5),
    field_number("leg2", "Leg 2", 5.0, Some(0.1), Some(100.0), 0.5),
    field_number("crown", "Crown", 0.0, Some(-20.0), Some(20.0), 0.25),
];

const IK_SOLVER_CHOICES: &[(&str, &str)] = &[
    ("arm6", "6-DOF Articulated Arm"),
    ("arm3", "3-DOF Waist + Arm"),
    ("planar2", "2-Link Planar"),
];

const IK_FIELDS: &[NodeFieldSpec] = &[
    field_choice("solver", "Solver", "arm6", IK_SOLVER_CHOICES),
    field_number("targetX", "Target X", 220.0, None, None, 1.0),
    field_number("targetY", "Target Y", 40.0, None, None, 1.0),
    field_number("targetZ", "Target Z", 260.0, None, None, 1.0),
    field_angle("targetRx", "Target RX", 0.0, Some(-180.0), Some(180.0), 1.0),
    field_angle("targetRy", "Target RY", 0.0, Some(-180.0), Some(180.0), 1.0),
    field_angle("targetRz", "Target RZ", 0.0, Some(-180.0), Some(180.0), 1.0),
    field_number("baseZ", "Base Z", 128.0, Some(0.0), Some(5000.0), 1.0),
    field_number("link1", "Upper link (L1)", 180.0, Some(1.0), Some(5000.0), 1.0),
    field_number("link2", "Forearm link (L2)", 150.0, Some(1.0), Some(5000.0), 1.0),
    field_number("wristLen", "Wrist offset", 72.0, Some(0.0), Some(2000.0), 1.0),
    field_switch("elbowUp", "Elbow up", true),
];

const VECTOR_MODE_CHOICES: &[(&str, &str)] = &[
    ("xyz", "XYZ (Vec3)"),
    ("xy", "XY (Vec2)"),
    ("xyzw", "XYZW (Quat)"),
    ("euler", "Euler° → Quat"),
    ("axis_angle", "Axis + Angle° → Quat"),
    ("decompose", "Decompose → X, Y, Z, W"),
    ("normalize", "Normalize"),
    ("add", "Add (A + B)"),
    ("sub", "Subtract (A − B)"),
    ("scale", "Scale (A × s)"),
    ("dot", "Dot (A · B)"),
    ("cross", "Cross (A × B)"),
    ("length", "Length (|A|)"),
    ("mul_quat", "Multiply Quat (A ⊗ B)"),
    ("slerp", "Slerp Quat (A → B, t)"),
];

const VECTOR_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "xyz", VECTOR_MODE_CHOICES),
    field_unitless("x", "X", 0.0, None, None, 0.5),
    field_unitless("y", "Y", 0.0, None, None, 0.5),
    field_unitless("z", "Z", 0.0, None, None, 0.5),
    field_unitless("w", "W", 1.0, None, None, 0.1),
    field_angle("angle", "Angle°", 0.0, Some(-360.0), Some(360.0), 1.0),
    field_unitless("t", "Factor / t", 0.5, None, None, 0.05),
];

const CONVERT_TARGET_CHOICES: &[(&str, &str)] =
    &[("float", "Float"), ("int", "Int"), ("xy", "XY"), ("xyz", "XYZ"), ("xyzw", "XYZW")];

const CONVERT_FIELDS: &[NodeFieldSpec] = &[
    field_choice("targetType", "Target Type", "float", CONVERT_TARGET_CHOICES),
    NodeFieldSpec {
        key: "swizzle",
        label: "Swizzle",
        kind: FieldKind::Text,
        default: FieldDefault::Text("x"),
    },
];

const ANIM_LOOP_CHOICES: &[(&str, &str)] =
    &[("loop", "Loop"), ("pingpong", "Ping-Pong"), ("once", "Once")];

const TIME_FIELDS: &[NodeFieldSpec] = &[
    field_unitless("duration", "Duration (s)", 5.0, Some(0.1), Some(3600.0), 0.5),
    field_unitless("fps", "FPS", 60.0, Some(1.0), Some(240.0), 1.0),
    field_unitless("speed", "Speed", 1.0, Some(-10.0), Some(10.0), 0.1),
    field_choice("loopMode", "Loop Mode", "loop", ANIM_LOOP_CHOICES),
    field_unitless("offset", "Offset (s)", 0.0, None, None, 0.1),
];

const WAVEFORM_CHOICES: &[(&str, &str)] = &[
    ("sine", "Sine"),
    ("cosine", "Cosine"),
    ("triangle", "Triangle"),
    ("sawtooth", "Sawtooth"),
    ("square", "Square"),
    ("smoothstep", "Smoothstep"),
];

const WAVE_FIELDS: &[NodeFieldSpec] = &[
    field_unitless("time", "Time (s)", 0.0, None, None, 0.1),
    field_choice("waveform", "Waveform", "sine", WAVEFORM_CHOICES),
    field_unitless("frequency", "Frequency (Hz)", 0.5, Some(0.0), Some(60.0), 0.05),
    field_unitless("amplitude", "Amplitude", 30.0, None, None, 1.0),
    field_angle("phase", "Phase°", 0.0, Some(-360.0), Some(360.0), 5.0),
    field_unitless("offset", "Offset", 0.0, None, None, 1.0),
];

const KEYFRAME_EASING_CHOICES: &[(&str, &str)] = &[
    ("smoothstep", "Smoothstep"),
    ("linear", "Linear"),
    ("ease_in", "Ease In"),
    ("ease_out", "Ease Out"),
    ("step", "Step"),
];

const KEYFRAME_FIELDS: &[NodeFieldSpec] = &[
    field_unitless("time", "Time (s)", 0.0, None, None, 0.1),
    NodeFieldSpec {
        key: "keyframes",
        label: "Keys (t:val)",
        default: FieldDefault::Text("0:0, 1.5:45, 3.0:-45, 5.0:0"),
        kind: FieldKind::Text,
    },
    field_choice("easing", "Easing", "smoothstep", KEYFRAME_EASING_CHOICES),
    field_choice("loopMode", "Loop Mode", "loop", ANIM_LOOP_CHOICES),
];

const DRIVE_CHANNEL_CHOICES: &[(&str, &str)] = &[
    ("rz", "Rotate Z"),
    ("rx", "Rotate X"),
    ("ry", "Rotate Y"),
    ("tx", "Move X"),
    ("ty", "Move Y"),
    ("tz", "Move Z"),
    ("none", "None"),
];

const SCENE_TRANSFORM_FIELDS: &[NodeFieldSpec] = &[
    field_choice("driveChannel", "Drive Channel", "rz", DRIVE_CHANNEL_CHOICES),
    field_number("tx", "Move X", 0.0, None, None, 1.0),
    field_number("ty", "Move Y", 0.0, None, None, 1.0),
    field_number("tz", "Move Z", 0.0, None, None, 1.0),
    field_angle("rx", "Rotate X", 0.0, Some(-3600.0), Some(3600.0), 1.0),
    field_angle("ry", "Rotate Y", 0.0, Some(-3600.0), Some(3600.0), 1.0),
    field_angle("rz", "Rotate Z", 0.0, Some(-3600.0), Some(3600.0), 1.0),
    field_number("pivotX", "Pivot X", 0.0, None, None, 1.0),
    field_number("pivotY", "Pivot Y", 0.0, None, None, 1.0),
    field_number("pivotZ", "Pivot Z", 0.0, None, None, 1.0),
];

const ANIM_JOINT_KIND_CHOICES: &[(&str, &str)] =
    &[("revolute", "Revolute"), ("prismatic", "Prismatic")];

const ANIM_JOINT_FIELDS: &[NodeFieldSpec] = &[
    field_choice("kind", "Joint Type", "revolute", ANIM_JOINT_KIND_CHOICES),
    field_angle("angle", "Base Angle°", 0.0, Some(-3600.0), Some(3600.0), 1.0),
    field_number("travel", "Base Travel", 0.0, Some(-10000.0), Some(10000.0), 1.0),
    field_unitless("minLimit", "Min Limit", -180.0, None, None, 5.0),
    field_unitless("maxLimit", "Max Limit", 180.0, None, None, 5.0),
];

const PARAMETRIC_SURFACE_MODES: &[(&str, &str)] =
    &[("preset", "Preset"), ("equation", "Equation"), ("grid", "Point Grid")];

const PARAMETRIC_SURFACE_PRESETS: &[(&str, &str)] = &[
    ("wave", "Wave"),
    ("saddle", "Saddle"),
    ("dome", "Dome"),
    ("torus", "Torus"),
    ("mobius", "Möbius"),
    ("hyperboloid", "Hyperboloid"),
];

const FORM_PRIMITIVES: &[(&str, &str)] = &[
    ("quadball", "Quadball"),
    ("box", "Box"),
    ("cylinder", "Cylinder"),
    ("sphere", "Sphere"),
    ("torus", "Torus"),
    ("tube", "Tube"),
    ("plane", "Plane"),
    ("pipe", "Pipe"),
];

const FORM_SYMMETRIES: &[(&str, &str)] = &[
    ("none", "None"),
    ("mirror_x", "Mirror X"),
    ("mirror_y", "Mirror Y"),
    ("mirror_z", "Mirror Z"),
    ("radial_4", "Radial 4x (Z)"),
];

const FORM_FIELDS: &[NodeFieldSpec] = &[
    field_choice("primitive", "Primitive", "quadball", FORM_PRIMITIVES),
    field_number("width", "Width / Dia", 40.0, Some(1.0), Some(10000.0), 1.0),
    field_number("depth", "Depth", 40.0, Some(1.0), Some(10000.0), 1.0),
    field_number("height", "Height", 40.0, Some(1.0), Some(10000.0), 1.0),
    field_number("outerRadius", "Outer Radius", 25.0, Some(0.5), Some(10000.0), 1.0),
    field_number("innerRadius", "Inner Radius", 10.0, Some(0.1), Some(10000.0), 1.0),
    field_unitless("spansU", "Spans U", 2.0, Some(1.0), Some(8.0), 1.0),
    field_unitless("spansV", "Spans V", 2.0, Some(1.0), Some(8.0), 1.0),
    field_unitless("spansW", "Spans W", 2.0, Some(1.0), Some(8.0), 1.0),
    field_unitless("subdivisions", "Subdivisions", 0.0, Some(0.0), Some(2.0), 1.0),
    field_unitless("creaseSharpness", "Crease", 0.0, Some(0.0), Some(10.0), 0.25),
    field_unitless("bulge", "Sculpt Bulge", 0.0, Some(-0.75), Some(1.5), 0.05),
    field_choice("symmetry", "Symmetry", "none", FORM_SYMMETRIES),
];

const PARAMETRIC_SURFACE_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "preset", PARAMETRIC_SURFACE_MODES),
    field_choice("preset", "Preset", "wave", PARAMETRIC_SURFACE_PRESETS),
    NodeFieldSpec {
        key: "xExpr",
        label: "X(u, v)",
        default: FieldDefault::Text("(u - 0.5) * 80"),
        kind: FieldKind::Text,
    },
    NodeFieldSpec {
        key: "yExpr",
        label: "Y(u, v)",
        default: FieldDefault::Text("(v - 0.5) * 80"),
        kind: FieldKind::Text,
    },
    NodeFieldSpec {
        key: "zExpr",
        label: "Z(u, v)",
        default: FieldDefault::Text("sin(u * tau) * cos(v * tau) * 15"),
        kind: FieldKind::Text,
    },
    field_unitless("uMin", "U Min", 0.0, None, None, 0.1),
    field_unitless("uMax", "U Max", 1.0, None, None, 0.1),
    field_unitless("vMin", "V Min", 0.0, None, None, 0.1),
    field_unitless("vMax", "V Max", 1.0, None, None, 0.1),
    field_unitless("uSamples", "U Samples", 12.0, Some(2.0), Some(128.0), 1.0),
    field_unitless("vSamples", "V Samples", 12.0, Some(2.0), Some(128.0), 1.0),
    field_number("amplitude", "Amplitude", 15.0, Some(-500.0), Some(500.0), 1.0),
    field_number("width", "Width", 80.0, Some(1.0), Some(5000.0), 5.0),
    field_number("depth", "Depth", 80.0, Some(1.0), Some(5000.0), 5.0),
    field_number("thickness", "Thickness", 0.0, Some(0.0), Some(500.0), 0.5),
];

const SURFACE_CONTINUITY_CHOICES: &[(&str, &str)] =
    &[("g0", "G0 Position"), ("g1", "G1 Tangent"), ("g2", "G2 Curvature")];

const NETWORK_SURFACE_FIELDS: &[NodeFieldSpec] = &[
    field_choice("continuity", "Continuity", "g1", SURFACE_CONTINUITY_CHOICES),
    field_number("thickness", "Thickness", 0.0, Some(0.0), Some(500.0), 0.5),
    field_unitless("uSamples", "U Samples", 16.0, Some(4.0), Some(128.0), 1.0),
    field_unitless("vSamples", "V Samples", 16.0, Some(4.0), Some(128.0), 1.0),
];

const SURFACE_EXTRUDE_FIELDS: &[NodeFieldSpec] = &[
    field_number("distance", "Distance", 30.0, Some(-5000.0), Some(5000.0), 1.0),
    field_unitless("dx", "Dir X", 0.0, Some(-1.0), Some(1.0), 0.1),
    field_unitless("dy", "Dir Y", 0.0, Some(-1.0), Some(1.0), 0.1),
    field_unitless("dz", "Dir Z", 1.0, Some(-1.0), Some(1.0), 0.1),
    field_switch("symmetric", "Symmetric", false),
];

const SURFACE_AXIS_CHOICES: &[(&str, &str)] = &[("x", "X Axis"), ("y", "Y Axis"), ("z", "Z Axis")];

const SURFACE_REVOLVE_FIELDS: &[NodeFieldSpec] = &[
    field_angle("angle", "Angle°", 360.0, Some(1.0), Some(360.0), 5.0),
    field_choice("axis", "Axis", "y", SURFACE_AXIS_CHOICES),
    field_number("originX", "Origin X", 0.0, None, None, 1.0),
    field_number("originY", "Origin Y", 0.0, None, None, 1.0),
    field_number("originZ", "Origin Z", 0.0, None, None, 1.0),
];

const SURFACE_SWEEP_FIELDS: &[NodeFieldSpec] = &[
    field_angle("twist", "Twist°", 0.0, Some(-1440.0), Some(1440.0), 5.0),
    field_unitless("scale", "End Scale", 1.0, Some(0.05), Some(20.0), 0.1),
];

const SURFACE_TRIM_KEEP_CHOICES: &[(&str, &str)] =
    &[("inside", "Inside"), ("outside", "Outside"), ("both", "Both")];

const SURFACE_TRIM_FIELDS: &[NodeFieldSpec] = &[
    field_choice("keep", "Keep", "inside", SURFACE_TRIM_KEEP_CHOICES),
    field_switch("flip", "Flip", false),
];

const SURFACE_UNTRIM_FIELDS: &[NodeFieldSpec] = &[field_choice(
    "boundary",
    "Keep",
    "natural",
    &[("natural", "Whole surface"), ("outline", "Outline only"), ("trimmed", "Outline and holes")],
)];

const SURFACE_EXTEND_MODES: &[(&str, &str)] = &[("linear", "Linear"), ("smooth", "Smooth")];

const SURFACE_EXTEND_FIELDS: &[NodeFieldSpec] = &[
    field_number("distance", "Distance", 10.0, Some(0.1), Some(5000.0), 1.0),
    field_choice("mode", "Mode", "linear", SURFACE_EXTEND_MODES),
];

const DELETE_FACE_FIELDS: &[NodeFieldSpec] = &[field_switch("heal", "Heal / Cap", false)];

const REPLACE_FACE_FIELDS: &[NodeFieldSpec] = &[field_switch("flip", "Flip Normal", false)];

const FILLET_CONTINUITY_CHOICES: &[(&str, &str)] = &[("g1", "G1 Circular"), ("g2", "G2 Smooth")];
const VARIABLE_FILLET_MODES: &[(&str, &str)] =
    &[("variable", "Variable Radius"), ("chordal", "Chordal Width"), ("face", "Face-to-Face")];

const VARIABLE_FILLET_FIELDS: &[NodeFieldSpec] = &[
    field_number("startRadius", "Start Radius", 2.0, Some(0.05), Some(500.0), 0.25),
    field_number("endRadius", "End Radius", 6.0, Some(0.05), Some(500.0), 0.25),
    field_number("midRadius", "Mid Radius", 0.0, Some(0.0), Some(500.0), 0.25),
    field_choice("continuity", "Continuity", "g1", FILLET_CONTINUITY_CHOICES),
    field_choice("mode", "Mode", "variable", VARIABLE_FILLET_MODES),
];

const INTERSECTION_CURVE_FIELDS: &[NodeFieldSpec] = &[];

const EXTRACT_CURVE_MODES: &[(&str, &str)] =
    &[("edges", "B-Rep Edges"), ("iso_u", "Isocurve U"), ("iso_v", "Isocurve V")];

const EXTRACT_CURVE_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "edges", EXTRACT_CURVE_MODES),
    field_unitless("param", "UV Param", 0.5, Some(0.0), Some(1.0), 0.05),
    field_unitless("faceIndex", "Face Index", 0.0, Some(0.0), Some(10000.0), 1.0),
];

const JOIN_CURVES_FIELDS: &[NodeFieldSpec] =
    &[field_number("gap", "Close gaps up to", 0.01, Some(0.0), Some(1000.0), 0.01)];

const BLEND_SURFACE_FIELDS: &[NodeFieldSpec] = &[
    field_choice("continuity", "Continuity", "g1", SURFACE_CONTINUITY_CHOICES),
    field_unitless("tension", "Tension", 1.0, Some(0.1), Some(4.0), 0.1),
    field_switch("stitch", "Join to both", false),
];

const BLEND_CURVE_FIELDS: &[NodeFieldSpec] = &[
    field_choice("continuity", "Continuity", "g1", FILLET_CONTINUITY_CHOICES),
    field_unitless("tension", "Tension", 1.0, Some(0.05), Some(10.0), 0.1),
    field_switch("flipA", "Flip A", false),
    field_switch("flipB", "Flip B", false),
    field_unitless("samples", "Samples", 24.0, Some(4.0), Some(256.0), 2.0),
];

const TEXT_ALIGN_CHOICES: &[(&str, &str)] =
    &[("left", "Left"), ("center", "Center"), ("right", "Right")];

const TEXT_3D_FIELDS: &[NodeFieldSpec] = &[
    NodeFieldSpec {
        key: "text",
        label: "Text",
        default: FieldDefault::Text("NODECRAFT"),
        kind: FieldKind::Text,
    },
    field_number("height", "Height", 12.0, Some(0.5), Some(1000.0), 1.0),
    field_unitless("spacing", "Spacing", 1.15, Some(0.5), Some(5.0), 0.05),
    field_number("strokeWidth", "Stroke Width", 1.6, Some(0.1), Some(100.0), 0.2),
    field_number("depth", "Depth", 2.0, Some(0.0), Some(500.0), 0.5),
    field_choice("align", "Align", "left", TEXT_ALIGN_CHOICES),
];

const WRAP_MODES: &[(&str, &str)] =
    &[("emboss", "Emboss"), ("deboss", "Deboss"), ("scribe", "Scribe Curve")];

const WRAP_SURFACE_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "emboss", WRAP_MODES),
    field_number("depth", "Depth", 1.5, Some(0.05), Some(200.0), 0.25),
    field_unitless("uOffset", "U Offset", 0.0, None, None, 0.5),
    field_unitless("vOffset", "V Offset", 0.0, None, None, 0.5),
    field_unitless("scale", "Scale", 1.0, Some(0.05), Some(20.0), 0.1),
];

const THREAD_STANDARD_CHOICES: &[(&str, &str)] =
    &[("iso_metric", "ISO Metric"), ("unc", "UNC"), ("custom", "Custom")];
const THREAD_MODE_CHOICES: &[(&str, &str)] = &[("modeled", "Modeled 3D"), ("cosmetic", "Cosmetic")];

const THREAD_FIELDS: &[NodeFieldSpec] = &[
    field_choice("standard", "Standard", "iso_metric", THREAD_STANDARD_CHOICES),
    field_number("diameter", "Diameter", 10.0, Some(1.0), Some(500.0), 0.5),
    field_number("pitch", "Pitch", 1.5, Some(0.2), Some(50.0), 0.1),
    field_number("length", "Length", 20.0, Some(1.0), Some(1000.0), 1.0),
    field_switch("internal", "Internal", false),
    field_choice("mode", "Mode", "modeled", THREAD_MODE_CHOICES),
    field_unitless("starts", "Starts", 1.0, Some(1.0), Some(8.0), 1.0),
    field_switch("leftHand", "Left-Hand", false),
];

const RIGIDBODY_FIELDS: &[NodeFieldSpec] = &[
    field_choice(
        "motion",
        "Motion",
        "dynamic",
        &[("dynamic", "Dynamic"), ("fixed", "Fixed"), ("kinematic", "Kinematic")],
    ),
    field_choice(
        "collider",
        "Collider",
        "convexDecomposition",
        &[
            ("convexDecomposition", "Convex Decomp"),
            ("convexHull", "Convex Hull"),
            ("trimesh", "Trimesh"),
        ],
    ),
    field_unitless("density", "Density kg/m³", 2700.0, Some(1.0), None, 50.0),
    field_unitless("friction", "Friction", 0.5, Some(0.0), Some(5.0), 0.05),
    field_unitless("restitution", "Bounce", 0.0, Some(0.0), Some(1.0), 0.05),
];

const PHYSICS_FIELDS: &[NodeFieldSpec] = &[
    field_unitless("gravity", "Gravity Z m/s²", -9.81, None, None, 0.5),
    field_switch("groundPlane", "Ground plane", true),
    field_number("groundZ", "Ground Z", 0.0, None, None, 1.0),
    field_unitless("substeps", "Substeps", 2.0, Some(1.0), Some(16.0), 1.0),
];

const SIM_CHECK_FIELDS: &[NodeFieldSpec] = &[
    NodeFieldSpec {
        key: "body",
        label: "Track body",
        kind: FieldKind::Text,
        default: FieldDefault::Text(""),
    },
    field_number("targetX", "Target X", 0.0, None, None, 1.0),
    field_number("targetY", "Target Y", 0.0, None, None, 1.0),
    field_number("targetZ", "Target Z", 0.0, None, None, 1.0),
    field_number("tolerance", "Tolerance mm", 10.0, Some(0.1), None, 0.5),
    field_switch("showTrail", "Show 3D trail", true),
];

const MOTIONPLAN_MODE_CHOICES: &[(&str, &str)] =
    &[("rrt", "RRT-Connect (Collision-Free)"), ("optimize", "Physics Optimize (CEM)")];

const MOTIONPLAN_OBJECTIVE_CHOICES: &[(&str, &str)] =
    &[("reach", "Reach Target"), ("walk", "Walk Forward"), ("upright", "Keep Upright")];

const MOTIONPLAN_FIELDS: &[NodeFieldSpec] = &[
    field_unitless("time", "Time (s)", 0.0, None, None, 0.1),
    field_choice("mode", "Solver", "rrt", MOTIONPLAN_MODE_CHOICES),
    field_choice("objective", "Objective", "reach", MOTIONPLAN_OBJECTIVE_CHOICES),
    field_unitless("duration", "Duration (s)", 4.0, Some(0.2), Some(120.0), 0.5),
    field_number("clearance", "Clearance", 2.0, Some(0.0), Some(50.0), 0.5),
    field_unitless("iterations", "Iterations", 120.0, Some(10.0), Some(5000.0), 10.0),
    field_unitless("seed", "Seed", 42.0, Some(0.0), Some(999999.0), 1.0),
    NodeFieldSpec {
        key: "body",
        label: "Target Body",
        default: FieldDefault::Text("ball_rb"),
        kind: FieldKind::Text,
    },
    field_number("targetX", "Target X", 0.0, None, None, 1.0),
    field_number("targetY", "Target Y", 0.0, None, None, 1.0),
    field_number("targetZ", "Target Z", 40.0, None, None, 1.0),
];

const OPTICAL_MATERIAL_PRESET_CHOICES: &[(&str, &str)] = &[
    ("bk7", "N-BK7 Crown Glass (1.517)"),
    ("fused_silica", "Fused Silica (1.459)"),
    ("pmma", "PMMA Acrylic (1.492)"),
    ("polycarbonate", "Polycarbonate (1.586)"),
    ("sf11", "SF11 Flint Glass (1.785)"),
    ("sapphire", "Sapphire (1.768)"),
    ("frosted", "Frosted / Lumia Glass"),
    ("mirror", "Mirror (Al/Ag)"),
    ("diffuse", "Diffuse Scatterer"),
    ("absorber", "Absorber / Baffle"),
    ("custom", "Custom IOR"),
];

const OPTICAL_MATERIAL_FIELDS: &[NodeFieldSpec] = &[
    field_choice("preset", "Preset", "bk7", OPTICAL_MATERIAL_PRESET_CHOICES),
    field_unitless("ior", "IOR (n_d)", 1.5168, Some(1.0), Some(3.0), 0.01),
    field_unitless("abbe", "Abbe (V_d)", 64.17, Some(0.0), Some(120.0), 1.0),
    field_unitless("absorption", "Absorption /mm", 0.0005, Some(0.0), Some(1.0), 0.0005),
    field_unitless("roughness", "Roughness", 0.0, Some(0.0), Some(1.0), 0.01),
    field_unitless("reflectivity", "Reflectivity", 0.04, Some(0.0), Some(1.0), 0.02),
];

const LIGHT_KIND_CHOICES: &[(&str, &str)] = &[
    ("collimated", "Collimated Beam"),
    ("point", "Point Source"),
    ("cone", "Spot / Cone"),
    ("slit", "Slit Fan"),
];

const WAVELENGTH_MODE_CHOICES: &[(&str, &str)] = &[
    ("rgb", "RGB (656/588/486 nm)"),
    ("spectrum", "Full Spectrum (400-680 nm)"),
    ("mono", "Monochromatic"),
];

const LIGHT_SOURCE_FIELDS: &[NodeFieldSpec] = &[
    field_choice("kind", "Beam Kind", "collimated", LIGHT_KIND_CHOICES),
    field_choice("wavelengthMode", "Spectrum", "rgb", WAVELENGTH_MODE_CHOICES),
    field_unitless("wavelengthNm", "Wavelength (nm)", 550.0, Some(380.0), Some(750.0), 5.0),
    field_number("beamDiameter", "Beam Ø", 24.0, Some(0.5), Some(500.0), 1.0),
    field_angle("divergenceDeg", "Divergence", 0.0, Some(0.0), Some(160.0), 1.0),
    field_unitless("rayCount", "Ray Count", 400.0, Some(12.0), Some(100000.0), 50.0),
    field_unitless("intensity", "Intensity", 1.0, Some(0.05), Some(20.0), 0.1),
    field_number("x", "X", -60.0, None, None, 1.0),
    field_number("y", "Y", 0.0, None, None, 1.0),
    field_number("z", "Z", 0.0, None, None, 1.0),
    field_unitless("dx", "Dir X", 1.0, Some(-1.0), Some(1.0), 0.1),
    field_unitless("dy", "Dir Y", 0.0, Some(-1.0), Some(1.0), 0.1),
    field_unitless("dz", "Dir Z", 0.0, Some(-1.0), Some(1.0), 0.1),
];

const OPTICAL_SCREEN_MODE_CHOICES: &[(&str, &str)] =
    &[("lumia", "Lumia / Caustics"), ("spot", "Spot Diagram"), ("irradiance", "Irradiance Map")];

const OPTICAL_SCREEN_FIELDS: &[NodeFieldSpec] = &[
    field_choice("mode", "Mode", "lumia", OPTICAL_SCREEN_MODE_CHOICES),
    field_number("width", "Width", 80.0, Some(2.0), Some(1000.0), 2.0),
    field_number("height", "Height", 80.0, Some(2.0), Some(1000.0), 2.0),
    field_unitless("resolution", "Resolution", 256.0, Some(32.0), Some(1024.0), 32.0),
    field_number("x", "X", 80.0, None, None, 1.0),
    field_number("y", "Y", 0.0, None, None, 1.0),
    field_number("z", "Z", 0.0, None, None, 1.0),
    field_unitless("nx", "Normal X", -1.0, Some(-1.0), Some(1.0), 0.1),
    field_unitless("ny", "Normal Y", 0.0, Some(-1.0), Some(1.0), 0.1),
    field_unitless("nz", "Normal Z", 0.0, Some(-1.0), Some(1.0), 0.1),
];

const OPTICAL_SIM_FIELDS: &[NodeFieldSpec] = &[
    field_unitless("maxBounces", "Max Bounces", 10.0, Some(1.0), Some(32.0), 1.0),
    field_unitless("previewRays", "3D Preview Rays", 120.0, Some(0.0), Some(2000.0), 20.0),
    field_unitless("gpuRays", "GPU Caustic Rays", 120000.0, Some(1024.0), Some(1000000.0), 10000.0),
    field_switch("useGpu", "GPU Compute (WGSL)", true),
    field_switch("showRays", "Show 3D Rays", true),
    field_unitless("exposure", "Exposure", 1.2, Some(0.1), Some(20.0), 0.1),
];

const STATIC_FIELD_TABLES: &[(&str, &[NodeFieldSpec])] = &[
    ("translate", TRANSLATE_FIELDS),
    ("scale", SCALE_FIELDS),
    ("boolean", BOOLEAN_FIELDS),
    ("fuse", BOOLEAN_FIELDS),
    ("split", SPLIT_FIELDS),
    ("extrude", EXTRUDE_FIELDS),
    ("revolve", REVOLVE_FIELDS),
    ("sweep", SWEEP_FIELDS),
    ("pipe", PIPE_FIELDS),
    ("loft", LOFT_FIELDS),
    ("chamfer", CHAMFER_FIELDS),
    ("fillet", FILLET_FIELDS),
    ("offsetfaces", OFFSET_FIELDS),
    ("draft", DRAFT_FIELDS),
    ("hole", HOLE_SIMPLE_FIELDS),
    ("shell", SHELL_FIELDS),
    ("thicken", THICKEN_FIELDS),
    ("sheettosolid", SHEET_TO_SOLID_FIELDS),
    ("mirror", MIRROR_FIELDS),
    ("scatter", SCATTER_FIELDS),
    ("circularpattern", CIRCULAR_PATTERN_FIELDS),
    ("linearpattern", LINEAR_PATTERN_FIELDS),
    ("spline", SPLINE_FIELDS),
    ("helix", HELIX_FIELDS),
    ("sketch", SKETCH_FIELDS),
    ("pattern2d", PATTERN_2D_FIELDS),
    ("voronoi", PATTERN_2D_FIELDS),
    ("offsetcurve", OFFSET_CURVE_FIELDS),
    ("profile2d", PROFILE2D_FIELDS),
    ("measure", MEASURE_FIELDS),
    ("selectbody", SELECT_BODY_FIELDS),
    ("selectfaces", SELECT_FACES_FIELDS),
    ("selectedges", SELECT_EDGES_FIELDS),
    ("point", POINT_FIELDS),
    ("frame", FRAME_FIELDS),
    ("align", ALIGN_FIELDS),
    ("part", PART_FIELDS),
    ("clearance", CLEARANCE_FIELDS),
    ("joint", JOINT_FIELDS),
    ("curvepattern", CURVE_PATTERN_FIELDS),
    ("pointpattern", POINT_PATTERN_FIELDS),
    ("offsetsolid", OFFSET_SOLID_FIELDS),
    ("hardware", HARDWARE_FIELDS),
    ("rib", RIB_FIELDS),
    ("boss", BOSS_FIELDS),
    ("gear", GEAR_FIELDS),
    ("deform", DEFORM_FIELDS),
    ("fabrication", FABRICATION_FIELDS),
    ("weld", WELD_FIELDS),
    ("dfmcnc", DFM_CNC_FIELDS),
    ("sheetmetal", SHEET_METAL_FIELDS),
    ("tubebend", TUBE_BEND_FIELDS),
    ("cableroute", CABLE_ROUTE_FIELDS),
    ("projectcurve", PROJECT_CURVE_FIELDS),
    ("patch", PATCH_FIELDS),
    ("parametric_surface", PARAMETRIC_SURFACE_FIELDS),
    ("form", FORM_FIELDS),
    ("network_surface", NETWORK_SURFACE_FIELDS),
    ("surface_extrude", SURFACE_EXTRUDE_FIELDS),
    ("surface_revolve", SURFACE_REVOLVE_FIELDS),
    ("surface_sweep", SURFACE_SWEEP_FIELDS),
    ("surface_trim", SURFACE_TRIM_FIELDS),
    ("surface_untrim", SURFACE_UNTRIM_FIELDS),
    ("surface_extend", SURFACE_EXTEND_FIELDS),
    ("delete_face", DELETE_FACE_FIELDS),
    ("replace_face", REPLACE_FACE_FIELDS),
    ("variable_fillet", VARIABLE_FILLET_FIELDS),
    ("intersection_curve", INTERSECTION_CURVE_FIELDS),
    ("extract_curve", EXTRACT_CURVE_FIELDS),
    ("blend_curve", BLEND_CURVE_FIELDS),
    ("join_curves", JOIN_CURVES_FIELDS),
    ("blend_surface", BLEND_SURFACE_FIELDS),
    ("text_3d", TEXT_3D_FIELDS),
    ("wrap_surface", WRAP_SURFACE_FIELDS),
    ("thread", THREAD_FIELDS),
    ("bom", BOM_FIELDS),
    ("drawing", DRAWING_FIELDS),
    ("ik", IK_FIELDS),
    ("stepimporter", STEP_IMPORTER_FIELDS),
    ("axis", AXIS_FIELDS),
    ("plane", PLANE_FIELDS),
    ("look", LOOK_FIELDS),
    ("valuelist", VALUE_LIST_FIELDS),
    ("range", RANGE_FIELDS),
    ("populate", POPULATE_FIELDS),
    ("math", MATH_FIELDS),
    ("listop", LIST_OP_FIELDS),
    ("liststep", LIST_STEP_FIELDS),
    ("listslice", LIST_SLICE_FIELDS),
    ("listcombine", LIST_COMBINE_FIELDS),
    ("listdispatch", LIST_DISPATCH_FIELDS),
    ("vector", VECTOR_FIELDS),
    ("convert", CONVERT_FIELDS),
    ("time", TIME_FIELDS),
    ("wave", WAVE_FIELDS),
    ("keyframe", KEYFRAME_FIELDS),
    ("sceneTransform", SCENE_TRANSFORM_FIELDS),
    ("animjoint", ANIM_JOINT_FIELDS),
    ("rigidbody", RIGIDBODY_FIELDS),
    ("physics", PHYSICS_FIELDS),
    ("simcheck", SIM_CHECK_FIELDS),
    ("motionplan", MOTIONPLAN_FIELDS),
    ("optical_material", OPTICAL_MATERIAL_FIELDS),
    ("light_source", LIGHT_SOURCE_FIELDS),
    ("optical_screen", OPTICAL_SCREEN_FIELDS),
    ("optical_sim", OPTICAL_SIM_FIELDS),
];

/// Neutral field metadata for node types with static inspector fields.
/// Dynamic field sets (primitive, stepimporter, exporter) stay with their
/// dedicated UI until a conditional-field model is needed.
#[must_use]
pub fn fields(node_type: &str) -> Option<&'static [NodeFieldSpec]> {
    STATIC_FIELD_TABLES.iter().find(|(name, _)| *name == node_type).map(|(_, fields)| *fields)
}

/// Every field spec the contract defines, both static tables and each primitive
/// kind's dynamic table. This is the authoritative field vocabulary for lint
/// rules and docs; it deliberately excludes selector keys that are not fields
/// themselves (for example `primitiveType`).
pub fn field_specs() -> impl Iterator<Item = &'static NodeFieldSpec> {
    STATIC_FIELD_TABLES
        .iter()
        .flat_map(|(_, fields)| fields.iter())
        .chain(PRIMITIVE_TYPES.iter().flat_map(|(kind, _)| primitive_fields(kind).iter()))
        .chain(HOLE_COUNTERBORE_FIELDS.iter())
        .chain(HOLE_COUNTERSINK_FIELDS.iter())
        .chain(EXTRUDE_ON_PART_FIELDS.iter())
        .chain(OFFSET_FACES_DIRECTION_FIELDS.iter())
}

/// Every distinct field key the contract defines, sorted. The
/// `contract-defaults-only` ast-grep rule's `FIELD` regex is generated from
/// this list and checked by a test in this crate.
#[must_use]
pub fn field_keys() -> Vec<&'static str> {
    let mut keys: Vec<&'static str> = field_specs().map(|spec| spec.key).collect();
    keys.sort_unstable();
    keys.dedup();
    keys
}

/// The effective value of a contract field: the stored value when the reader
/// can interpret it, otherwise the contract default.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldValue<'a> {
    Bool(bool),
    Number(f64),
    Vec2([f64; 2]),
    Vec3([f64; 3]),
    Quat([f64; 4]),
    Text(Cow<'a, str>),
}

/// Convert intrinsic XYZ Euler angles (degrees) to a unit quaternion `[x, y, z, w]`.
///
/// Matches `Affine3::from_rotation([rx, ry, rz])` (`Rz * Ry * Rx`).
#[must_use]
pub fn euler_deg_to_quat(euler_deg: [f64; 3]) -> [f64; 4] {
    let (sx, cx) = (euler_deg[0].to_radians() * 0.5).sin_cos();
    let (sy, cy) = (euler_deg[1].to_radians() * 0.5).sin_cos();
    let (sz, cz) = (euler_deg[2].to_radians() * 0.5).sin_cos();
    // q = qz * qy * qx
    let x = sx * cy * cz - cx * sy * sz;
    let y = cx * sy * cz + sx * cy * sz;
    let z = cx * cy * sz - sx * sy * cz;
    let w = cx * cy * cz + sx * sy * sz;
    normalize_quat([x, y, z, w])
}

/// Convert a unit quaternion `[x, y, z, w]` to XYZ Euler angles in degrees
/// matching `Affine3::from_rotation([rx, ry, rz])` (`Rz * Ry * Rx`).
#[must_use]
pub fn quat_to_euler_deg(q: [f64; 4]) -> [f64; 3] {
    let [x, y, z, w] = normalize_quat(q);
    let sinr_cosp = 2.0 * (w * x + y * z);
    let cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
    let rx = sinr_cosp.atan2(cosr_cosp).to_degrees();

    let sinp = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0);
    let ry = sinp.asin().to_degrees();

    let siny_cosp = 2.0 * (w * z + x * y);
    let cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
    let rz = siny_cosp.atan2(cosy_cosp).to_degrees();
    [rx, ry, rz]
}

/// Normalize a quaternion `[x, y, z, w]`, falling back to identity `[0, 0, 0, 1]`
/// if near-zero or non-finite.
#[must_use]
pub fn normalize_quat(q: [f64; 4]) -> [f64; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !len.is_finite() || len < 1.0e-12 {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    }
}

impl NodeFieldSpec {
    /// The contract default as a typed value.
    #[must_use]
    pub fn default_value(self) -> FieldValue<'static> {
        match self.default {
            FieldDefault::Text(value) | FieldDefault::Choice(value) => {
                FieldValue::Text(Cow::Borrowed(value))
            }
            FieldDefault::Bool(value) => FieldValue::Bool(value),
            FieldDefault::Number(value) => FieldValue::Number(value),
            FieldDefault::Vec2(value) => FieldValue::Vec2(value),
            FieldDefault::Vec3(value) => FieldValue::Vec3(value),
            FieldDefault::Quat(value) => FieldValue::Quat(value),
        }
    }

    /// The contract default as JSON, for filling a node's values in tests or
    /// for an explicit reset action.
    #[must_use]
    pub fn default_json(self) -> serde_json::Value {
        match self.default {
            FieldDefault::Text(value) | FieldDefault::Choice(value) => {
                serde_json::Value::String(value.to_owned())
            }
            FieldDefault::Bool(value) => serde_json::Value::Bool(value),
            FieldDefault::Number(value) => serde_json::Value::from(value),
            FieldDefault::Vec2(value) => serde_json::json!(value),
            FieldDefault::Vec3(value) => serde_json::json!(value),
            FieldDefault::Quat(value) => serde_json::json!(value),
        }
    }
}

/// Field metadata for a node. Primitive (and legacy `solid`) nodes have a
/// dynamic field set selected by `primitiveType`; every other node type uses
/// the static table in [`fields`].
#[must_use]
pub fn fields_for(node_type: &str, values: &serde_json::Value) -> &'static [NodeFieldSpec] {
    match node_type {
        "primitive" | "solid" => {
            let kind =
                values.get("primitiveType").and_then(serde_json::Value::as_str).unwrap_or("");
            primitive_fields(kind)
        }
        "hole" => {
            let kind = values.get("holeType").and_then(serde_json::Value::as_str).unwrap_or("");
            hole_fields(kind)
        }
        "plane" => {
            let mode = values.get("mode").and_then(serde_json::Value::as_str).unwrap_or("");
            plane_fields(mode)
        }
        "extrude" => {
            let operation =
                values.get("operation").and_then(serde_json::Value::as_str).unwrap_or("");
            extrude_fields(operation)
        }
        "offsetfaces" => {
            let mode = values.get("mode").and_then(serde_json::Value::as_str).unwrap_or("");
            offset_faces_fields(mode)
        }
        _ => fields(node_type).unwrap_or(&[]),
    }
}

/// The contract metadata for one field, including dynamic primitive fields.
#[must_use]
pub fn field_spec(
    node_type: &str,
    values: &serde_json::Value,
    key: &str,
) -> Option<&'static NodeFieldSpec> {
    fields_for(node_type, values).iter().find(|spec| spec.key == key)
}

/// Curated per-node subset of quick-control field keys exposed in compact
/// contextual popups (such as the 3D viewport provenance flyout), while the
/// inspector displays the full [`fields_for`] list.
#[must_use]
pub fn quick_field_keys(node_type: &str, values: &serde_json::Value) -> &'static [&'static str] {
    match node_type {
        "primitive" | "solid" => {
            let kind =
                values.get("primitiveType").and_then(serde_json::Value::as_str).unwrap_or("");
            match kind {
                "cylinder" => &["radius", "height"],
                "sphere" => &["radius"],
                "cone" => &["bottomRadius", "topRadius", "height"],
                "torus" => &["majorRadius", "minorRadius"],
                _ => &["length", "width", "height"],
            }
        }
        "extrude" => &["amount", "startOffset", "operation", "side", "throughAll"],
        "revolve" => &["angle"],
        "fillet" => &["radius"],
        "chamfer" => &["distance"],
        "shell" => &["thickness"],
        "hole" => {
            let kind = values.get("holeType").and_then(serde_json::Value::as_str).unwrap_or("");
            match kind {
                "counterbore" => &["diameter", "cbDiameter", "cbDepth", "throughAll"],
                "countersink" => &["diameter", "csDiameter", "throughAll"],
                _ => &["diameter", "depth", "throughAll"],
            }
        }
        "pipe" => &["diameter", "wallThickness", "endScale"],
        "sweep" => &["endScale", "twist"],
        "loft" => &["ruled"],
        "helix" => &["radius", "height", "turns"],
        "translate" => &["pos", "rot"],
        "scale" => &["scale"],
        "mirror" => &["plane", "combine"],
        "boolean" | "fuse" => &["mode"],
        "linearpattern" => &["count", "spacing"],
        "circularpattern" => &["count", "angle"],
        "scatter" => &["count", "spacing"],
        "look" => &["material", "roughness", "metallic"],
        "draft" => &["angle"],
        "offsetfaces" => &["mode", "distance", "move"],
        "thicken" => &["thickness"],
        "plane" => &["distance", "angle"],
        "axis" => &["offsetX", "offsetY", "offsetZ"],
        "math" => &["expression"],
        "range" => &["mode", "start", "end", "n"],
        "populate" => &["mode", "count", "radius", "seed"],
        "pattern2d" | "voronoi" => &["mode", "count", "inset", "cornerRadius"],
        "offsetcurve" => &["distance", "cornerRadius"],
        "profile2d" => &["shape", "width", "height", "radius", "innerRadius", "cornerRadius"],
        "sketch" => &["scaleX", "scaleY", "offsetX", "offsetY"],
        "measure" => &["density"],
        "selectbody" => &["mode", "index"],
        "selectfaces" => &["mode", "axis", "surface"],
        "selectedges" => &["mode", "minRadius", "maxRadius"],
        "point" => &["mode", "pos"],
        "frame" => &["mode", "pos", "rot"],
        "align" => &["offset", "flip"],
        "part" => &["partNumber", "partName", "material", "process"],
        "clearance" => &["minClearance"],
        "joint" => &["kind", "angle", "travel"],
        "curvepattern" => &["count", "alignTangent"],
        "pointpattern" => &["z"],
        "offsetsolid" => &["distance"],
        "hardware" => &["kind", "size", "length", "asCutter"],
        "rib" => &["thickness", "height"],
        "boss" => &["diameter", "innerDiameter", "height", "gussets"],
        "gear" => &["teeth", "module", "thickness", "boreDiameter"],
        "deform" => &["mode", "angle", "radius", "axis"],
        "fabrication" => &["mode", "toolRadius", "fingerCount"],
        "weld" => &["leg1", "leg2", "crown"],
        "dfmcnc" => &["minToolRadius", "minWall"],
        "time" => &["duration", "speed", "loopMode"],
        "wave" => &["waveform", "frequency", "amplitude"],
        "keyframe" => &["keyframes", "easing", "loopMode"],
        "motionplan" => &["mode", "objective", "duration"],
        "sceneTransform" => &["driveChannel", "rz", "tz"],
        "animjoint" => &["kind", "angle", "travel"],
        _ => &[],
    }
}

/// Resolve the quick-control [`NodeFieldSpec`] list for a node from its full
/// contract definition. Falls back to the first 3 contract fields when no
/// explicit subset is listed, so every node with editable fields has quick
/// controls without duplicating metadata.
#[must_use]
pub fn quick_fields_for(
    node_type: &str,
    values: &serde_json::Value,
) -> Vec<&'static NodeFieldSpec> {
    let all = fields_for(node_type, values);
    let keys = quick_field_keys(node_type, values);
    if keys.is_empty() {
        return all.iter().take(3).collect();
    }
    let resolved: Vec<&'static NodeFieldSpec> =
        keys.iter().filter_map(|key| all.iter().find(|spec| spec.key == *key)).collect();
    if resolved.is_empty() { all.iter().take(3).collect() } else { resolved }
}

/// Legacy keys whose values older documents stored in place of the contract
/// key. The contract owns this migration knowledge so every reader shares it.
fn legacy_field_keys(node_type: &str, key: &str) -> &'static [&'static str] {
    match (node_type, key) {
        ("boolean" | "fuse", "mode") => &["operation", "op"],
        _ => &[],
    }
}

/// Legacy scalar component keys that older documents stored in place of a
/// composite `Vec2`/`Vec3`/`Quat` contract field. Shared by `resolve_field`
/// and `contract_warnings` so every reader migrates identically.
fn legacy_composite_keys(node_type: &str, key: &str) -> &'static [&'static str] {
    match (node_type, key) {
        ("translate" | "frame" | "primitive" | "solid" | "point", "pos") => &["x", "y", "z"],
        ("translate" | "frame", "rot") => &["rx", "ry", "rz"],
        ("linearpattern", "count") => &["countX", "countY", "countZ"],
        ("linearpattern", "spacing") => &["spacingX", "spacingY", "spacingZ"],
        ("hole" | "profile2d", "offset") => &["x", "y"],
        ("align", "offset") => &["offsetX", "offsetY", "offsetZ"],
        ("circularpattern", "center") => &["centerX", "centerY", "centerZ"],
        _ => &[],
    }
}

fn parse_num_array(raw: &serde_json::Value, n: usize) -> Option<Vec<f64>> {
    if let Some(arr) = raw.as_array() {
        let nums: Vec<f64> = arr.iter().filter_map(serde_json::Value::as_f64).collect();
        if nums.len() == n {
            return Some(nums);
        }
    }
    if let Some(obj) = raw.as_object() {
        let keys = ["x", "y", "z", "w"];
        let nums: Vec<f64> = keys
            .iter()
            .take(n)
            .filter_map(|k| obj.get(*k).and_then(serde_json::Value::as_f64))
            .collect();
        if nums.len() == n {
            return Some(nums);
        }
    }
    None
}

fn parse_field_value<'a>(
    spec: &NodeFieldSpec,
    raw: &'a serde_json::Value,
) -> Option<FieldValue<'a>> {
    match spec.default {
        FieldDefault::Bool(_) => match raw {
            serde_json::Value::Bool(value) => Some(FieldValue::Bool(*value)),
            // Older documents encoded the mirror/scatter Combine switch as a
            // string; `join` is the historical name for "combine".
            serde_json::Value::String(value) if spec.key == "combine" => {
                Some(FieldValue::Bool(value == "true" || value == "join"))
            }
            _ => None,
        },
        FieldDefault::Number(_) => raw.as_f64().map(FieldValue::Number),
        FieldDefault::Vec2(_) => {
            if let Some(v) = parse_num_array(raw, 2) {
                Some(FieldValue::Vec2([v[0], v[1]]))
            } else if let Some(v) = parse_num_array(raw, 3) {
                Some(FieldValue::Vec2([v[0], v[1]]))
            } else {
                raw.as_f64().map(|s| FieldValue::Vec2([s, s]))
            }
        }
        FieldDefault::Vec3(_) => {
            if let Some(v) = parse_num_array(raw, 3) {
                Some(FieldValue::Vec3([v[0], v[1], v[2]]))
            } else if let Some(v) = parse_num_array(raw, 2) {
                Some(FieldValue::Vec3([v[0], v[1], 0.0]))
            } else {
                raw.as_f64().map(|s| FieldValue::Vec3([s, s, s]))
            }
        }
        FieldDefault::Quat(_) => {
            if let Some(v) = parse_num_array(raw, 4) {
                Some(FieldValue::Quat(normalize_quat([v[0], v[1], v[2], v[3]])))
            } else if let Some(v) = parse_num_array(raw, 3) {
                // Accept 3-element Euler XYZ degrees seamlessly on quaternion ports.
                Some(FieldValue::Quat(euler_deg_to_quat([v[0], v[1], v[2]])))
            } else {
                None
            }
        }
        FieldDefault::Text(_) | FieldDefault::Choice(_) => {
            raw.as_str().map(|value| FieldValue::Text(Cow::Borrowed(value)))
        }
    }
}

/// Resolve one contract field from a node's values.
///
/// This is the single read-time default path for node fields. A missing key
/// (or a value in an encoding this contract cannot interpret) resolves to the
/// contract default; a stored value always wins over it. Legacy boolean `mode:
/// "join"`, Boolean `operation`/`op` aliases, and legacy scalar triplets/pairs
/// (`x`/`y`/`z`, `rx`/`ry`/`rz`, `countX`/`Y`/`Z`, `spacingX`/`Y`/`Z`,
/// `offsetX`/`Y`/`Z`, `centerX`/`Y`/`Z`) are accepted here too.
#[must_use]
pub fn resolve_field<'a>(
    node_type: &str,
    values: &'a serde_json::Value,
    key: &str,
) -> Option<FieldValue<'a>> {
    let spec = field_spec(node_type, values, key)?;
    let stored = values
        .get(key)
        .or_else(|| legacy_field_keys(node_type, key).iter().find_map(|alias| values.get(*alias)));
    if let Some(raw) = stored
        && let Some(value) = parse_field_value(spec, raw)
    {
        return Some(value);
    }
    // Legacy scalar component fallback for composite Vec2/Vec3/Quat fields.
    let legacy_parts = legacy_composite_keys(node_type, key);
    if !legacy_parts.is_empty() && legacy_parts.iter().any(|k| values.get(*k).is_some()) {
        match spec.default {
            FieldDefault::Vec2(def) if legacy_parts.len() == 2 => {
                let x = values
                    .get(legacy_parts[0])
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(def[0]);
                let y = values
                    .get(legacy_parts[1])
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(def[1]);
                return Some(FieldValue::Vec2([x, y]));
            }
            FieldDefault::Vec3(def) if legacy_parts.len() == 3 => {
                let x = values
                    .get(legacy_parts[0])
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(def[0]);
                let y = values
                    .get(legacy_parts[1])
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(def[1]);
                let z = values
                    .get(legacy_parts[2])
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(def[2]);
                return Some(FieldValue::Vec3([x, y, z]));
            }
            FieldDefault::Quat(_) if legacy_parts.len() == 3 => {
                let rx =
                    values.get(legacy_parts[0]).and_then(serde_json::Value::as_f64).unwrap_or(0.0);
                let ry =
                    values.get(legacy_parts[1]).and_then(serde_json::Value::as_f64).unwrap_or(0.0);
                let rz =
                    values.get(legacy_parts[2]).and_then(serde_json::Value::as_f64).unwrap_or(0.0);
                return Some(FieldValue::Quat(euler_deg_to_quat([rx, ry, rz])));
            }
            _ => {}
        }
    }
    // A missing Combine field on an old document may still say "join" through
    // the former shared mode key.
    if matches!(spec.default, FieldDefault::Bool(_))
        && key == "combine"
        && values.get("mode").and_then(serde_json::Value::as_str) == Some("join")
    {
        return Some(FieldValue::Bool(true));
    }
    Some(spec.default_value())
}

/// Resolve a contract `Vec2` (`[x, y]`).
#[must_use]
pub fn resolve_vec2(node_type: &str, values: &serde_json::Value, key: &str) -> Option<[f64; 2]> {
    match resolve_field(node_type, values, key)? {
        FieldValue::Vec2(value) => Some(value),
        _ => None,
    }
}

/// Resolve a contract `Vec3` (`[x, y, z]`).
#[must_use]
pub fn resolve_vec3(node_type: &str, values: &serde_json::Value, key: &str) -> Option<[f64; 3]> {
    match resolve_field(node_type, values, key)? {
        FieldValue::Vec3(value) => Some(value),
        _ => None,
    }
}

/// Resolve a contract `Quat` (`[x, y, z, w]`).
#[must_use]
pub fn resolve_quat(node_type: &str, values: &serde_json::Value, key: &str) -> Option<[f64; 4]> {
    match resolve_field(node_type, values, key)? {
        FieldValue::Quat(value) => Some(value),
        _ => None,
    }
}

/// Resolve a contract switch.
#[must_use]
pub fn resolve_bool(node_type: &str, values: &serde_json::Value, key: &str) -> Option<bool> {
    match resolve_field(node_type, values, key)? {
        FieldValue::Bool(value) => Some(value),
        _ => None,
    }
}

/// Resolve a contract number.
#[must_use]
pub fn resolve_number(node_type: &str, values: &serde_json::Value, key: &str) -> Option<f64> {
    match resolve_field(node_type, values, key)? {
        FieldValue::Number(value) => Some(value),
        _ => None,
    }
}

/// Resolve a contract text or choice field.
#[must_use]
pub fn resolve_text<'a>(
    node_type: &str,
    values: &'a serde_json::Value,
    key: &str,
) -> Option<Cow<'a, str>> {
    match resolve_field(node_type, values, key)? {
        FieldValue::Text(value) => Some(value),
        _ => None,
    }
}

/// Resolve a contract choice. Choices are strings; this names the intent at
/// call sites that select an enum-like value.
#[must_use]
pub fn resolve_choice<'a>(
    node_type: &str,
    values: &'a serde_json::Value,
    key: &str,
) -> Option<Cow<'a, str>> {
    resolve_text(node_type, values, key)
}

/// Resolve one enum/choice field to its canonical `&'static str`.
///
/// This is the one enum parser for node choices: callers must not string-match
/// option labels or values themselves. Matching is ASCII case-insensitive
/// against the declared `(canonical, label)` options, so UI text such as
/// `"Inward"` and `"OUTWARD"` resolves to the canonical `"inward"` and
/// `"outward"`.
///
/// A missing value resolves to the contract default. A stored value that is not
/// a string, or that does not name a declared option, is an error and never
/// falls back to the default silently. That turns a stale or misspelled value
/// into a node error instead of silently changing the operation.
///
/// # Panics
///
/// Panics if `key` is not a declared `FieldKind::Choice` field of `node_type`.
/// That is a contract-programming error, not a document error, matching the
/// engine's contract readers.
pub fn resolve_choice_value(
    node_type: &str,
    values: &serde_json::Value,
    key: &str,
) -> Result<&'static str, String> {
    let spec = field_spec(node_type, values, key)
        .unwrap_or_else(|| panic!("node contract has no choice field {node_type}.{key}"));
    let FieldKind::Choice(choices) = spec.kind else {
        panic!("node contract field {node_type}.{key} is not a choice field");
    };
    let FieldDefault::Choice(default) = spec.default else {
        panic!("node contract choice field {node_type}.{key} has a non-choice default");
    };
    let accepted = || {
        choices.iter().map(|(canonical, _)| format!("{canonical:?}")).collect::<Vec<_>>().join(", ")
    };
    let Some(raw) = values.get(key) else {
        return Ok(default);
    };
    let Some(stored) = raw.as_str() else {
        return Err(format!(
            "{node_type}.{key} must be a string, got {raw}; expected one of {}. Reselect the value.",
            accepted()
        ));
    };
    choices
        .iter()
        .find(|(canonical, _)| canonical.eq_ignore_ascii_case(stored))
        .map(|(canonical, _)| *canonical)
        .ok_or_else(|| {
            format!(
                "{node_type}.{key} has unknown value {stored:?}; expected one of {}. Reselect the value.",
                accepted()
            )
        })
}

/// Every contract default for a node as JSON, keyed by field. Used by reset
/// actions and by tests that compare a missing value with its explicit default.
#[must_use]
pub fn default_values(
    node_type: &str,
    values: &serde_json::Value,
) -> serde_json::Map<String, serde_json::Value> {
    fields_for(node_type, values)
        .iter()
        .map(|spec| (spec.key.to_owned(), spec.default_json()))
        .collect()
}

#[must_use]
pub fn descriptor(node_type: &str) -> Option<&'static NodeDescriptor> {
    DESCRIPTORS.iter().find(|descriptor| descriptor.node_type == node_type)
}

/// The input port whose mesh is ghosted under a selected node's result.
#[must_use]
pub fn preview_input(node_type: &str) -> Option<&'static str> {
    descriptor(node_type)?.preview_input
}

/// The preview input port, if the node currently has the values that make its
/// preview meaningful. An empty edge selection means there is no feature to
/// ghost, regardless of the descriptor capability.
#[must_use]
pub fn preview_input_if_active(
    node_type: &str,
    values: &serde_json::Value,
) -> Option<&'static str> {
    let descriptor = descriptor(node_type)?;
    let input = descriptor.preview_input?;
    if let Some(field) = descriptor.preview_requires_value {
        let active = values
            .get(field)
            .and_then(serde_json::Value::as_array)
            .is_some_and(|items| !items.is_empty());
        if !active {
            return None;
        }
    }
    Some(input)
}

/// Node types whose exact result is a Part and whose selected result can be
/// displayed by the Part display path. This is capability metadata, independent
/// of the geometry implementation.
const PART_DISPLAY_TYPES: &[&str] = &[
    "solid",
    "primitive",
    "translate",
    "mirror",
    "combine",
    "boolean",
    "fuse",
    "stepimporter",
    "extrude",
    "sketch",
    "pattern2d",
    "voronoi",
    "offsetcurve",
    "profile2d",
    "measure",
    "selectbody",
    "selectfaces",
    "selectedges",
    "point",
    "frame",
    "align",
    "part",
    "clearance",
    "joint",
    "time",
    "wave",
    "keyframe",
    "sceneTransform",
    "animjoint",
    "rigidbody",
    "physics",
    "simcheck",
    "motionplan",
    "optical_material",
    "light_source",
    "optical_screen",
    "optical_sim",
    "curvepattern",
    "pointpattern",
    "offsetsolid",
    "hardware",
    "rib",
    "boss",
    "gear",
    "deform",
    "fabrication",
    "weld",
    "dfmcnc",
    "sheetmetal",
    "tubebend",
    "cableroute",
    "projectcurve",
    "patch",
    "parametric_surface",
    "form",
    "network_surface",
    "surface_extrude",
    "surface_revolve",
    "surface_sweep",
    "surface_trim",
    "surface_untrim",
    "surface_extend",
    "delete_face",
    "replace_face",
    "variable_fillet",
    "intersection_curve",
    "extract_curve",
    "blend_curve",
    "join_curves",
    "blend_surface",
    "text_3d",
    "wrap_surface",
    "thread",
    "bom",
    "drawing",
    "spline",
    "helix",
    "axis",
    "plane",
    "loft",
    "shell",
    "offsetfaces",
    "draft",
    "hole",
    "scale",
    "thicken",
    "sheettosolid",
    "split",
    "revolve",
    "sweep",
    "pipe",
    "scatter",
    "circularpattern",
    "linearpattern",
    "chamfer",
    "fillet",
    "look",
    "script",
];

// ---------------------------------------------------------------------------
// Dynamic script-node control schema
// ---------------------------------------------------------------------------

/// Widget kind for a user-defined control declared by a `script` node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ScriptControlKind {
    Length,
    Angle,
    Unitless,
    Switch,
    Text,
    Choice,
}

/// Dynamic inspector control definition emitted by a `script` node's `controls()`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScriptControl {
    pub key: String,
    pub label: String,
    pub kind: ScriptControlKind,
    pub default: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<(String, String)>,
}

pub const DEFAULT_SCRIPT_LANGUAGE: &str = "rhai";

pub const DEFAULT_SCRIPT_CODE: &str = r#"fn controls() {
    [
        length("width", "Width", 30.0, 2.0, 200.0, 0.5),
        length("height", "Height", 20.0, 2.0, 200.0, 0.5),
        length("hole_radius", "Hole Radius", 6.0, 0.0, 80.0, 0.5),
        length("fillet_radius", "Fillet", 2.0, 0.0, 20.0, 0.25),
    ]
}

let body = scx.box(width, width, height);
if hole_radius > 0.0 {
    let hole = scx.cylinder(hole_radius, height + 2.0);
    body = scx.subtract(body, hole);
}
if fillet_radius > 0.0 {
    body = scx.fillet_all(body, fillet_radius);
}
body"#;

pub const MAX_SCRIPT_PORTS: usize = 8;

/// Whether `key` is reserved by the `script` node itself and cannot be used as
/// a dynamic control key.
#[must_use]
pub fn is_reserved_script_field(key: &str) -> bool {
    matches!(key, "code" | "language" | "controls" | "inputs" | "outputs" | "name")
}

/// Whether `node_type` is the procedural Rhai `script` node.
#[must_use]
pub fn is_script_node(node_type: &str) -> bool {
    node_type == "script"
}

/// Whether `node_type` is the named `parameters` table node.
#[must_use]
pub fn is_parameters_node(node_type: &str) -> bool {
    node_type == "parameters"
}

/// Whether `node_type` is a lightweight `Maths & List` (`f(x)`) dataflow node.
#[must_use]
pub fn is_data_node(node_type: &str) -> bool {
    matches!(
        node_type,
        "parameters"
            | "valuelist"
            | "range"
            | "populate"
            | "math"
            | "listop"
            | "liststep"
            | "listslice"
            | "listcombine"
            | "listdispatch"
            | "vector"
            | "convert"
            | "ik"
    )
}

/// Whether the input `port` of `node_type` takes geometry: a wire into it is never a value for a
/// field, whatever its source port is called.
#[must_use]
pub fn is_geometry_input(node_type: &str, port: &str) -> bool {
    descriptor(node_type).is_some_and(|node| node.inputs.iter().any(|input| input.name == port))
}

/// A contract field that takes exactly one value from a wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarField {
    Number,
    Switch,
}

/// The scalar kind of the field a wire into `port` sets, or `None` when the field takes
/// points, lists, text or anything else.
///
/// The components older documents store for a point (`x` of a Transform's `pos`) are numbers.
/// Math is not scalar: its variables take lists and points, and the formula runs on each item.
#[must_use]
pub fn scalar_field(
    node_type: &str,
    values: &serde_json::Value,
    port: &str,
) -> Option<ScalarField> {
    if node_type == "math" {
        return None;
    }
    let fields = fields_for(node_type, values);
    if let Some(field) = fields.iter().find(|field| field.key == port) {
        return match field.kind {
            FieldKind::Number { .. } => Some(ScalarField::Number),
            FieldKind::Switch => Some(ScalarField::Switch),
            _ => None,
        };
    }
    fields
        .iter()
        .any(|field| legacy_composite_keys(node_type, field.key).contains(&port))
        .then_some(ScalarField::Number)
}

/// What the field `key` of `node_type` holds, when `raw` cannot be read as that. A reader would
/// take the field's default instead ([`resolve_field`]). `None` when `raw` is readable or `key` is
/// no field.
#[must_use]
pub fn unreadable_field(
    node_type: &str,
    values: &serde_json::Value,
    key: &str,
    raw: &serde_json::Value,
) -> Option<&'static str> {
    let spec = field_spec(node_type, values, key)?;
    if parse_field_value(spec, raw).is_some() {
        return None;
    }
    Some(match spec.default {
        FieldDefault::Bool(_) => "one on/off value",
        FieldDefault::Number(_) => "one number",
        FieldDefault::Vec2(_) | FieldDefault::Vec3(_) => "one point",
        FieldDefault::Quat(_) => "one rotation",
        FieldDefault::Text(_) | FieldDefault::Choice(_) => "text",
    })
}

/// Whether `node_type` opts into the 3D viewport breakpoint (eye) control.
#[must_use]
pub fn supports_viewer_breakpoint(node_type: &str) -> bool {
    !is_data_node(node_type) && !matches!(node_type, "bom" | "drawing")
}

/// Whether `node_type` opts into the suppress / bypass (power) control.
///
/// Dataflow transforms and `math` support bypass (passing their primary input
/// through unchanged); pure data generators (`parameters`, `valuelist`, `range`,
/// `populate`) and on-demand inspection viewers (`bom`, `drawing`) do not.
#[must_use]
pub fn supports_suppress(node_type: &str) -> bool {
    !matches!(node_type, "parameters" | "valuelist" | "range" | "populate" | "bom" | "drawing")
}

/// Parse `values[field]` (`"inputs"` or `"outputs"`) into deduplicated,
/// non-empty trimmed port names, preserving declaration order (capped at 8).
///
/// Absent or non-array values default to `["shape"]`; an explicit empty array
/// `[]` returns an empty `Vec`.
#[must_use]
pub fn parse_script_ports(values: &serde_json::Value, field: &str) -> Vec<String> {
    let Some(items) = values.get(field).and_then(serde_json::Value::as_array) else {
        return vec!["shape".to_owned()];
    };
    let mut seen = std::collections::HashSet::new();
    let mut ports = Vec::with_capacity(items.len().min(MAX_SCRIPT_PORTS));
    for item in items {
        let Some(raw) = item.as_str() else {
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if seen.insert(trimmed.to_owned()) {
            ports.push(trimmed.to_owned());
            if ports.len() >= MAX_SCRIPT_PORTS {
                break;
            }
        }
    }
    ports
}

/// Parse `values["controls"]` into validated, deduplicated [`ScriptControl`]s,
/// preserving declaration order while skipping invalid, empty, or reserved keys.
#[must_use]
pub fn parse_script_controls(values: &serde_json::Value) -> Vec<ScriptControl> {
    let Some(items) = values.get("controls").and_then(serde_json::Value::as_array) else {
        return Vec::new();
    };
    let mut seen = std::collections::HashSet::new();
    let mut controls = Vec::new();
    for item in items {
        let Ok(control) = serde_json::from_value::<ScriptControl>(item.clone()) else {
            continue;
        };
        if control.key.trim().is_empty() || is_reserved_script_field(&control.key) {
            continue;
        }
        if seen.insert(control.key.clone()) {
            controls.push(control);
        }
    }
    controls
}

/// Whether this node type owns a CAD source path that can be ingested,
/// watched or rewritten relative to the document folder. A contract capability
/// so session document policy does not add its own node-type branch.
#[must_use]
pub fn import_source_node(node_type: &str) -> bool {
    matches!(node_type, "stepimporter")
}

/// Whether this node type has a Part result that the viewport can display.
#[must_use]
pub fn part_display_supported(node_type: &str) -> bool {
    PART_DISPLAY_TYPES.contains(&node_type)
}

/// Node types that are only drawn by a 2D overlay and must not produce a 3D
/// display body even though they have a Part display capability.
#[must_use]
pub fn overlay_only(node_type: &str) -> bool {
    node_type == "sketch"
}

/// Topology field a node collects from the viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionKind {
    Edge,
    Face,
}

/// Inspector copy for a node's topology-reference picker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectionUi {
    pub title: &'static str,
    pub empty_hint: &'static str,
    pub remove_hint: &'static str,
    pub clear_label: &'static str,
    pub clear_hint: &'static str,
}

/// Default inspector copy for edge-picking nodes.
pub const EDGE_SELECTION_UI: SelectionUi = SelectionUi {
    title: "EDGES",
    empty_hint: "No edges. Click the edit icon, then click edges in the viewport to apply the treatment.",
    remove_hint: "Remove edge",
    clear_label: "Clear edges",
    clear_hint: "Remove all edge selections",
};

/// Default inspector copy for face-picking nodes.
pub const FACE_SELECTION_UI: SelectionUi = SelectionUi {
    title: "FACES",
    empty_hint: "No faces selected. Select the Face filter in the viewport, then click faces.",
    remove_hint: "Remove face",
    clear_label: "Clear faces",
    clear_hint: "Clear faces",
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectionSpec {
    pub node_type: &'static str,
    pub field: &'static str,
    pub kind: SelectionKind,
    /// Inspector picker section copy. `None` keeps viewport picking without an
    /// inspector list (for example `extrude`, which primarily takes a sketch).
    pub ui: Option<SelectionUi>,
}

const SELECTION_SPECS: &[SelectionSpec] = &[
    SelectionSpec {
        node_type: "chamfer",
        field: "edges",
        kind: SelectionKind::Edge,
        ui: Some(EDGE_SELECTION_UI),
    },
    SelectionSpec {
        node_type: "fillet",
        field: "edges",
        kind: SelectionKind::Edge,
        ui: Some(EDGE_SELECTION_UI),
    },
    SelectionSpec {
        node_type: "variable_fillet",
        field: "edges",
        kind: SelectionKind::Edge,
        ui: Some(EDGE_SELECTION_UI),
    },
    SelectionSpec {
        node_type: "surface_extend",
        field: "edges",
        kind: SelectionKind::Edge,
        ui: Some(EDGE_SELECTION_UI),
    },
    SelectionSpec {
        node_type: "surface_untrim",
        field: "faces",
        kind: SelectionKind::Face,
        ui: None,
    },
    SelectionSpec { node_type: "delete_face", field: "faces", kind: SelectionKind::Face, ui: None },
    SelectionSpec {
        node_type: "replace_face",
        field: "faces",
        kind: SelectionKind::Face,
        ui: None,
    },
    SelectionSpec {
        node_type: "weld",
        field: "edges",
        kind: SelectionKind::Edge,
        ui: Some(EDGE_SELECTION_UI),
    },
    SelectionSpec {
        node_type: "shell",
        field: "faces",
        kind: SelectionKind::Face,
        ui: Some(SelectionUi {
            title: "OPENING FACES",
            empty_hint: "No openings. Select the Face filter in the viewport, then click faces to open the shell.",
            remove_hint: "Remove opening",
            clear_label: "Clear openings",
            clear_hint: "Close the shell",
        }),
    },
    SelectionSpec { node_type: "extrude", field: "faces", kind: SelectionKind::Face, ui: None },
    SelectionSpec {
        node_type: "offsetfaces",
        field: "faces",
        kind: SelectionKind::Face,
        ui: Some(SelectionUi {
            title: "OFFSET FACES",
            empty_hint: "No faces selected. Select the Face filter in the viewport, then click faces to offset.",
            remove_hint: "Remove face",
            clear_label: "Clear faces",
            clear_hint: "Clear faces",
        }),
    },
    SelectionSpec {
        node_type: "draft",
        field: "faces",
        kind: SelectionKind::Face,
        ui: Some(SelectionUi {
            title: "DRAFT FACES",
            empty_hint: "No faces selected. Select the Face filter in the viewport, then click faces to draft.",
            remove_hint: "Remove face",
            clear_label: "Clear faces",
            clear_hint: "Clear faces",
        }),
    },
    SelectionSpec {
        node_type: "hole",
        field: "faces",
        kind: SelectionKind::Face,
        ui: Some(SelectionUi {
            title: "HOLE FACES",
            empty_hint: "Optional: click planar faces to drill at their centers, or wire a Plane / Axis.",
            remove_hint: "Remove face",
            clear_label: "Clear faces",
            clear_hint: "Clear faces",
        }),
    },
    SelectionSpec {
        node_type: "axis",
        field: "faces",
        kind: SelectionKind::Face,
        ui: Some(SelectionUi {
            title: "REFERENCE FACES",
            empty_hint: "No faces selected. Wire a shape and click a planar or curved face in the viewport.",
            remove_hint: "Remove face",
            clear_label: "Clear faces",
            clear_hint: "Clear faces",
        }),
    },
    SelectionSpec {
        node_type: "plane",
        field: "faces",
        kind: SelectionKind::Face,
        ui: Some(SelectionUi {
            title: "REFERENCE FACES",
            empty_hint: "No faces selected. Wire a shape and click a planar or curved face in the viewport.",
            remove_hint: "Remove face",
            clear_label: "Clear faces",
            clear_hint: "Clear faces",
        }),
    },
];

const AXIS_EDGE_SELECTION: SelectionSpec = SelectionSpec {
    node_type: "axis",
    field: "edges",
    kind: SelectionKind::Edge,
    ui: Some(SelectionUi {
        title: "REFERENCE EDGE",
        empty_hint: "No edge selected. Wire a shape, select the Edge filter, and click a straight or circular edge.",
        remove_hint: "Remove edge",
        clear_label: "Clear edges",
        clear_hint: "Clear edges",
    }),
};

/// The topology selection a node opts into, if any.
#[must_use]
pub fn selection_spec(node_type: &str) -> Option<SelectionSpec> {
    SELECTION_SPECS.iter().copied().find(|spec| spec.node_type == node_type)
}

/// Mode-aware topology selection for nodes whose picker switches between faces
/// and edges (currently `axis` in `edge` mode).
#[must_use]
pub fn selection_spec_for(node_type: &str, values: &serde_json::Value) -> Option<SelectionSpec> {
    if node_type == "axis" && values.get("mode").and_then(serde_json::Value::as_str) == Some("edge")
    {
        return Some(AXIS_EDGE_SELECTION);
    }
    selection_spec(node_type)
}

pub fn descriptors() -> impl Iterator<Item = &'static NodeDescriptor> {
    DESCRIPTORS.iter()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContractError {
    UnknownNodeType { node: String, node_type: String },
    UnknownInput { node: String, node_type: String, input: String },
    MissingSource { node: String, source: String },
    MissingOutput { node: String, source: String },
    WrongKind { node: String, input: String, expected: ValueKind, actual: ValueKind },
}

impl fmt::Display for ContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownNodeType { node, node_type } => {
                write!(f, "node {node:?} has unknown type {node_type:?}")
            }
            Self::UnknownInput { node, node_type, input } => {
                write!(f, "node {node:?} ({node_type}) has no input port {input:?}")
            }
            Self::MissingSource { node, source } => {
                write!(f, "connection to {node:?} references missing source {source:?}")
            }
            Self::MissingOutput { node: _, source } => {
                write!(f, "connection source {source:?} has no geometry output")
            }
            Self::WrongKind { node, input, expected, actual } => {
                write!(
                    f,
                    "connection to {node:?}.{input} expects {expected:?}, source is {actual:?}"
                )
            }
        }
    }
}

impl std::error::Error for ContractError {}

/// Validate a node's stored field keys and incoming connection port names
/// against the node contract, returning human-readable warnings for any
/// unrecognized field key or undeclared input port.
#[must_use]
pub fn is_realtime_animation_node(node_type: &str) -> bool {
    matches!(
        node_type,
        "time" | "wave" | "keyframe" | "motionplan" | "sceneTransform" | "animjoint"
    )
}

/// Returns `true` when `(node_type, input)` legitimately collects multiple
/// incoming connections (e.g. `combine.shape`, `boolean.a`/`b`,
/// `loft.sections`). Every other input port accepts at most one wire.
#[must_use]
pub fn input_port_collects_many(node_type: &str, input: &str) -> bool {
    node_type == "combine"
        || (node_type == "physics" && input == "shape")
        || (node_type == "optical_sim" && input == "shape")
        || (node_type == "loft" && matches!(input, "sections" | "rails"))
        || (node_type == "network_surface"
            && matches!(input, "u_curves" | "v_curves" | "sections" | "guides"))
        || (node_type == "join_curves" && input == "curves")
        || (matches!(node_type, "boolean" | "fuse") && matches!(input, "a" | "b" | "shape"))
}

#[must_use]
pub fn contract_warnings(
    node_type: &str,
    values: &serde_json::Value,
    incoming_ports: &[&str],
) -> Vec<String> {
    if matches!(
        node_type,
        "script"
            | "group"
            | "graph"
            | "groupinput"
            | "groupoutput"
            | "parameters"
            | "math"
            | "valuelist"
            | "exporter"
            | "linkedpart"
            | "time"
            | "sceneTransform"
            | "solid"
            | "combine"
    ) {
        return Vec::new();
    }

    let mut warnings = Vec::new();
    let specs = fields_for(node_type, values);

    // 1. Validate incoming connection port names against declared descriptor
    //    inputs, contract fields, metadata ports, and topology selection slots.
    if !incoming_ports.is_empty() {
        let mut allowed: Vec<&str> = Vec::new();
        if let Some(desc) = descriptor(node_type) {
            for port in desc.inputs {
                if !allowed.contains(&port.name) {
                    allowed.push(port.name);
                }
            }
        }
        for spec in specs {
            if !allowed.contains(&spec.key) {
                allowed.push(spec.key);
            }
            for &legacy in legacy_composite_keys(node_type, spec.key) {
                if !allowed.contains(&legacy) {
                    allowed.push(legacy);
                }
            }
        }
        if let Some(meta) = metadata::metadata(node_type)
            && let Some(ports) = meta.input_ports
        {
            for &port in ports {
                if !allowed.contains(&port) {
                    allowed.push(port);
                }
            }
        }
        if let Some(sel) = selection_spec_for(node_type, values)
            && !allowed.contains(&sel.field)
        {
            allowed.push(sel.field);
        }
        if !allowed.is_empty() {
            for &port in incoming_ports {
                if !allowed.contains(&port) {
                    warnings.push(format!(
                        "connection targets unknown input port {port:?} on {node_type} (expected one of: {})",
                        allowed.join(", ")
                    ));
                }
            }
        }
    }

    // 2. A port that takes one curve or body reads the first wire into it.
    if let Some(desc) = descriptor(node_type) {
        for port in desc.inputs {
            let wires = incoming_ports.iter().filter(|&&input| input == port.name).count();
            if wires > 1 && !input_port_collects_many(node_type, port.name) {
                let join = if port.kind == ValueKind::Sketch {
                    "; use Join Curves to make one path of several curves"
                } else {
                    ""
                };
                warnings.push(format!(
                    "{wires} connections go into {:?}, which takes one: only the first is used{join}",
                    port.name
                ));
            }
        }
    }

    // 3. Validate stored field keys against the node's contract field table
    //    (ignoring standard non-field metadata/geometry keys).
    if let Some(obj) = values.as_object()
        && (!specs.is_empty() || node_type == "primitive")
    {
        for key in obj.keys() {
            let known_spec = specs.iter().any(|spec| {
                spec.key == key
                    || legacy_composite_keys(node_type, spec.key).contains(&key.as_str())
            });
            let known_meta = matches!(
                key.as_str(),
                "name"
                    | "primitiveType"
                    | "sketch"
                    | "edges"
                    | "faces"
                    | "points"
                    | "mode"
                    | "color"
                    | "layer"
                    | "path"
                    | "fileName"
                    | "directory"
                    | "unit"
                    | "productName"
                    | "schema"
                    | "author"
                    | "organization"
                    | "heal"
                    | "overwrite"
                    | "entries"
                    | "meta"
                    | "outputs"
                    | "inputs"
                    | "controls"
                    | "code"
                    | "language"
                    | "flip"
                    | "operation"
                    | "direction"
                    | "axis"
                    | "plane"
                    | "holeType"
                    | "angles"
                    | "smooth"
                    | "preview"
            );
            if !known_spec && !known_meta {
                warnings.push(format!(
                    "unknown field {key:?} on {node_type} (ignored; using contract default)"
                ));
            }
        }
    }

    warnings
}

/// Validate port names and value kinds. Connectivity requirements are checked by
/// the evaluator, not here, because partial documents are valid while editing.
pub fn validate_connections(
    document_nodes: &[Node],
    document_connections: &[Connection],
) -> Result<(), ContractError> {
    let mut nodes = std::collections::BTreeMap::new();
    for node in document_nodes {
        if descriptor(&node.node_type).is_none() {
            return Err(ContractError::UnknownNodeType {
                node: node.id.clone(),
                node_type: node.node_type.clone(),
            });
        }
        nodes.insert(node.id.as_str(), node);
    }
    for connection in document_connections {
        validate_connection(connection, &nodes)?;
    }
    Ok(())
}

fn accepts(port: ValueKind, output: ValueKind) -> bool {
    if output == ValueKind::Any && port != ValueKind::Empty {
        return true;
    }
    match port {
        ValueKind::Any => output != ValueKind::Empty,
        ValueKind::Geometry => {
            matches!(output, ValueKind::Shape | ValueKind::Part | ValueKind::Geometry)
        }
        _ => port == output,
    }
}

type NodeMap<'a> = std::collections::BTreeMap<&'a str, &'a Node>;

fn validate_connection(connection: &Connection, nodes: &NodeMap<'_>) -> Result<(), ContractError> {
    let Some(target) = nodes.get(connection.to.as_str()) else {
        return Ok(());
    };
    let target_descriptor = descriptor(&target.node_type).expect("target validated");
    let Some(port) =
        target_descriptor.inputs.iter().find(|port| port.name == connection.input).copied()
    else {
        return Err(ContractError::UnknownInput {
            node: target.id.clone(),
            node_type: target.node_type.clone(),
            input: connection.input.clone(),
        });
    };
    let Some(source) = nodes.get(connection.from.as_str()) else {
        return Err(ContractError::MissingSource {
            node: target.id.clone(),
            source: connection.from.clone(),
        });
    };
    let source_descriptor = descriptor(&source.node_type).expect("source validated");
    if source_descriptor.output == ValueKind::Empty {
        return Err(ContractError::MissingOutput {
            node: target.id.clone(),
            source: source.id.clone(),
        });
    }
    if !accepts(port.kind, source_descriptor.output) {
        return Err(ContractError::WrongKind {
            node: target.id.clone(),
            input: connection.input.clone(),
            expected: port.kind,
            actual: source_descriptor.output,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_table_is_unique_and_covers_supported_nodes() {
        let mut seen = std::collections::BTreeSet::new();
        for descriptor in descriptors() {
            assert!(seen.insert(descriptor.node_type), "duplicate {}", descriptor.node_type);
            assert!(!descriptor.inputs.iter().any(|port| port.name.is_empty()));
        }
        for node_type in [
            "primitive",
            "solid",
            "stepimporter",
            "translate",
            "mirror",
            "combine",
            "boolean",
            "fuse",
            "chamfer",
            "fillet",
            "look",
            "shell",
            "extrude",
            "loft",
            "scatter",
            "circularpattern",
            "sketch",
            "voronoi",
            "offsetcurve",
            "profile2d",
            "spline",
            "helix",
            "exporter",
            "linkedpart",
            "time",
            "sceneTransform",
            "script",
        ] {
            assert!(descriptor(node_type).is_some(), "missing descriptor for {node_type}");
        }
    }

    fn node(id: &str, node_type: &str) -> Node {
        Node {
            id: id.into(),
            node_type: node_type.into(),
            values: serde_json::json!({}),
            expressions: Default::default(),
            suppressed: false,
            cache: None,
        }
    }

    fn link(from: &str, to: &str, input: &str) -> Connection {
        Connection { from: from.into(), to: to.into(), input: input.into(), out: "shape".into() }
    }

    #[test]
    fn preview_inputs_are_declared_by_feature_descriptors() {
        assert_eq!(preview_input("fillet"), Some("shape"));
        assert_eq!(preview_input("chamfer"), Some("shape"));
        assert_eq!(preview_input("translate"), None);
        assert_eq!(preview_input_if_active("fillet", &serde_json::json!({"edges": []})), None);
        assert_eq!(
            preview_input_if_active("fillet", &serde_json::json!({"edges": [{"id": "edge:0"}]})),
            Some("shape")
        );
        // Every declared preview port must exist on the same descriptor.
        for descriptor in descriptors() {
            let Some(port) = descriptor.preview_input else { continue };
            assert!(
                descriptor.inputs.iter().any(|input| input.name == port),
                "{} previews missing input {port}",
                descriptor.node_type
            );
        }
    }

    #[test]
    fn connection_kinds_and_ports_validate() {
        let nodes = vec![
            node("sketch", "sketch"),
            node("extrude", "extrude"),
            node("box", "primitive"),
            node("boolean", "boolean"),
        ];
        let connections = vec![
            link("sketch", "extrude", "profile"),
            link("box", "boolean", "a"),
            link("extrude", "boolean", "b"),
        ];
        assert_eq!(validate_connections(&nodes, &connections), Ok(()));
    }

    #[test]
    fn geometry_ports_accept_shape_and_part_but_not_sketch() {
        assert!(accepts(ValueKind::Geometry, ValueKind::Shape));
        assert!(accepts(ValueKind::Geometry, ValueKind::Part));
        assert!(!accepts(ValueKind::Geometry, ValueKind::Sketch));
        assert!(accepts(ValueKind::Any, ValueKind::Sketch));
        assert!(!accepts(ValueKind::Any, ValueKind::Empty));
    }

    #[test]
    fn sketch_cannot_connect_to_shape_port() {
        let nodes = vec![node("s", "sketch"), node("f", "fillet")];
        let connections = vec![link("s", "f", "shape")];
        assert!(matches!(
            validate_connections(&nodes, &connections),
            Err(ContractError::WrongKind { .. })
        ));
    }

    #[test]
    fn plane_sketch_translate_extrude_validates() {
        let nodes = vec![
            node("p", "plane"),
            node("s", "sketch"),
            node("t", "translate"),
            node("e", "extrude"),
        ];
        let connections =
            vec![link("p", "s", "plane"), link("s", "t", "shape"), link("t", "e", "profile")];
        assert_eq!(validate_connections(&nodes, &connections), Ok(()));
    }

    #[test]
    fn choice_value_resolves_canonical_shell_direction() {
        for direction in ["inward", "outward"] {
            let values = serde_json::json!({"direction": direction});
            assert_eq!(
                resolve_choice_value("shell", &values, "direction"),
                Ok(direction),
                "shell.direction {direction}"
            );
        }
    }

    #[test]
    fn choice_value_matches_direction_ascii_case_insensitively() {
        for (stored, canonical) in
            [("Inward", "inward"), ("INWARD", "inward"), ("Outward", "outward")]
        {
            let values = serde_json::json!({"direction": stored});
            assert_eq!(
                resolve_choice_value("shell", &values, "direction"),
                Ok(canonical),
                "shell.direction {stored}"
            );
        }
    }

    #[test]
    fn choice_value_rejects_unknown_direction_values() {
        for stored in ["inwrad", "outside"] {
            let values = serde_json::json!({"direction": stored});
            let error = resolve_choice_value("shell", &values, "direction")
                .expect_err("unknown direction must not fall back to the default");
            assert!(error.contains("shell.direction"), "{error}");
            assert!(error.contains(stored), "{error}");
            assert!(error.contains("\"inward\"") && error.contains("\"outward\""), "{error}");
            assert!(error.ends_with('.'), "{error}");
        }
    }

    #[test]
    fn choice_value_rejects_non_string_direction() {
        let values = serde_json::json!({"direction": 5});
        let error = resolve_choice_value("shell", &values, "direction")
            .expect_err("non-string direction must not fall back to the default");
        assert!(error.contains("shell.direction"), "{error}");
        assert!(error.contains('5'), "{error}");
        assert!(error.ends_with('.'), "{error}");
    }

    #[test]
    fn choice_value_missing_direction_uses_contract_default() {
        let values = serde_json::json!({});
        assert_eq!(resolve_choice_value("shell", &values, "direction"), Ok("inward"));
    }

    #[test]
    fn choice_value_is_shared_by_mirror_plane() {
        let values = serde_json::json!({"plane": "XY"});
        assert_eq!(resolve_choice_value("mirror", &values, "plane"), Ok("xy"));
    }
}

#[cfg(test)]
mod capability_tests {
    use super::*;

    #[test]
    fn part_display_capabilities_are_known_node_types() {
        for node_type in PART_DISPLAY_TYPES {
            assert!(
                descriptor(node_type).is_some(),
                "part display type {node_type:?} has no descriptor"
            );
        }
        assert!(overlay_only("sketch"));
        assert!(!overlay_only("spline"));
        assert_eq!(selection_spec("fillet").map(|spec| spec.field), Some("edges"));
        assert_eq!(
            selection_spec("fillet").and_then(|spec| spec.ui).map(|ui| ui.title),
            Some("EDGES")
        );
        assert_eq!(selection_spec("shell").map(|spec| spec.field), Some("faces"));
        assert_eq!(
            selection_spec("shell").and_then(|spec| spec.ui).map(|ui| ui.title),
            Some("OPENING FACES")
        );
        assert_eq!(selection_spec("extrude").map(|spec| spec.field), Some("faces"));
        assert_eq!(selection_spec("extrude").and_then(|spec| spec.ui), None);
        assert_eq!(selection_spec("offsetfaces").map(|spec| spec.field), Some("faces"));
        assert_eq!(
            selection_spec("offsetfaces").and_then(|spec| spec.ui).map(|ui| ui.title),
            Some("OFFSET FACES")
        );
        assert!(selection_spec("primitive").is_none());
        for spec in SELECTION_SPECS {
            assert!(descriptor(spec.node_type).is_some(), "selection type has no descriptor");
            if let Some(ui) = spec.ui {
                assert!(!ui.title.is_empty(), "{} selection UI has empty title", spec.node_type);
                assert!(
                    !ui.empty_hint.is_empty(),
                    "{} selection UI has empty hint",
                    spec.node_type
                );
                assert!(
                    !ui.remove_hint.is_empty(),
                    "{} selection UI has empty remove hint",
                    spec.node_type
                );
                assert!(
                    !ui.clear_label.is_empty(),
                    "{} selection UI has empty clear label",
                    spec.node_type
                );
                assert!(
                    !ui.clear_hint.is_empty(),
                    "{} selection UI has empty clear hint",
                    spec.node_type
                );
            }
        }
        for node_type in [
            "translate",
            "boolean",
            "extrude",
            "loft",
            "chamfer",
            "fillet",
            "shell",
            "mirror",
            "scatter",
            "circularpattern",
            "spline",
            "helix",
            "sketch",
            "voronoi",
            "offsetcurve",
            "profile2d",
            "populate",
            "stepimporter",
        ] {
            let fields =
                fields(node_type).unwrap_or_else(|| panic!("missing fields for {node_type}"));
            let mut keys = std::collections::BTreeSet::new();
            for field in fields {
                assert!(keys.insert(field.key), "duplicate field {} on {node_type}", field.key);
            }
        }
        assert!(fields("primitive").is_none());
        let mut primitive_keys = std::collections::BTreeSet::new();
        for (kind, _) in PRIMITIVE_TYPES {
            let fields = primitive_fields(kind);
            assert!(!fields.is_empty(), "primitive {kind} has no fields");
            for field in fields {
                assert!(
                    primitive_keys.insert((*kind, field.key)),
                    "duplicate primitive field {} on {kind}",
                    field.key
                );
            }
        }
    }

    /// Walk every contract field and check the one resolver returns the
    /// contract default both when the key is missing and when it is explicitly
    /// written as the default. A reader that keeps its own fallback now has a
    /// single expectation to meet: an empty `values` object and one filled with
    /// these defaults must resolve identically.
    #[test]
    fn every_contract_field_resolves_to_its_default() {
        fn check(node_type: &str, base: &serde_json::Value, fields: &[NodeFieldSpec]) {
            let mut defaults = base.as_object().cloned().unwrap_or_default();
            defaults.extend(default_values(node_type, base));
            let defaults = serde_json::Value::Object(defaults);
            for spec in fields {
                let missing = resolve_field(node_type, base, spec.key)
                    .unwrap_or_else(|| panic!("{node_type}.{} did not resolve", spec.key));
                let explicit = resolve_field(node_type, &defaults, spec.key)
                    .unwrap_or_else(|| panic!("{node_type}.{} default did not resolve", spec.key));
                assert_eq!(missing, spec.default_value(), "{node_type}.{} missing value", spec.key);
                assert_eq!(
                    explicit,
                    spec.default_value(),
                    "{node_type}.{} explicit default",
                    spec.key
                );
                match spec.default {
                    FieldDefault::Bool(value) => {
                        assert_eq!(resolve_bool(node_type, base, spec.key), Some(value));
                    }
                    FieldDefault::Number(value) => {
                        assert_eq!(resolve_number(node_type, base, spec.key), Some(value));
                    }
                    FieldDefault::Vec2(value) => {
                        assert_eq!(resolve_vec2(node_type, base, spec.key), Some(value));
                    }
                    FieldDefault::Vec3(value) => {
                        assert_eq!(resolve_vec3(node_type, base, spec.key), Some(value));
                    }
                    FieldDefault::Quat(value) => {
                        assert_eq!(resolve_quat(node_type, base, spec.key), Some(value));
                    }
                    FieldDefault::Text(value) | FieldDefault::Choice(value) => {
                        assert_eq!(resolve_text(node_type, base, spec.key).as_deref(), Some(value));
                        assert_eq!(
                            resolve_choice(node_type, base, spec.key).as_deref(),
                            Some(value)
                        );
                    }
                }
            }
        }

        for node_type in [
            "translate",
            "boolean",
            "fuse",
            "extrude",
            "loft",
            "chamfer",
            "fillet",
            "offsetfaces",
            "shell",
            "mirror",
            "scatter",
            "circularpattern",
            "spline",
            "helix",
            "sketch",
            "voronoi",
            "offsetcurve",
            "profile2d",
            "populate",
            "stepimporter",
        ] {
            let base = serde_json::json!({});
            check(node_type, &base, fields(node_type).expect("static fields"));
        }
        for (kind, _) in PRIMITIVE_TYPES {
            let base = serde_json::json!({"primitiveType": kind});
            let fields = fields_for("primitive", &base);
            assert!(!fields.is_empty(), "primitive {kind} has no fields");
            check("primitive", &base, fields);
        }
    }

    /// The `contract-defaults-only` ast-grep rule must name exactly the fields
    /// the contract defines. This test generates that field alternation from
    /// [`field_keys`] and compares it with the rule's `FIELD` constraint. On a
    /// drift it prints the regex to paste, so the rule never grows a private
    /// second list.
    /// A port that takes one curve says so when it gets several, and points to the node that
    /// makes one of them; a port that collects its wires does not.
    #[test]
    fn a_second_wire_into_a_port_that_takes_one_is_reported() {
        let none = serde_json::json!({});
        let found = contract_warnings("pipe", &none, &["path", "path", "path"]);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].starts_with("3 connections go into \"path\""), "{found:?}");
        assert!(found[0].contains("Join Curves"), "{found:?}");
        assert!(contract_warnings("pipe", &none, &["path"]).is_empty());
        for (node_type, port) in
            [("loft", "sections"), ("loft", "rails"), ("join_curves", "curves"), ("boolean", "b")]
        {
            let found = contract_warnings(node_type, &none, &[port, port]);
            assert!(found.is_empty(), "{node_type}.{port}: {found:?}");
        }
    }

    /// Offset Faces shows the distance or the vector it moves its faces by, not both.
    #[test]
    fn offset_faces_shows_the_field_of_its_mode() {
        let keys = |values: serde_json::Value| -> Vec<&str> {
            fields_for("offsetfaces", &values).iter().map(|field| field.key).collect()
        };
        assert_eq!(keys(serde_json::json!({})), ["mode", "distance"]);
        assert_eq!(keys(serde_json::json!({"mode": "direction"})), ["mode", "move"]);
    }

    #[test]
    fn contract_defaults_rule_tracks_every_contract_field() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let rule = root.join("ast-grep/rules/contract-defaults-only.yml");
        if !rule.is_file() {
            eprintln!(
                "skipping contract-defaults rule sync: private rule is absent from {}",
                root.display()
            );
            return;
        }
        let text = std::fs::read_to_string(&rule)
            .unwrap_or_else(|error| panic!("read {}: {error}", rule.display()));
        let expected = format!("^\"({})\"$", field_keys().join("|"));
        let field_constraint = text
            .split_once("  FIELD:")
            .map(|(_, rest)| rest)
            .unwrap_or_else(|| panic!("{} has no FIELD constraint", rule.display()));
        let actual = field_constraint
            .lines()
            .find_map(|line| line.trim().strip_prefix("regex: "))
            .map(|value| value.trim().trim_matches('\''))
            .unwrap_or_else(|| panic!("{} FIELD constraint has no regex", rule.display()));
        assert_eq!(
            actual, expected,
            "ast-grep FIELD regex drifted from nodecraft-node-contract::field_keys(); \
             replace the contract-defaults-only FIELD constraint with:\n  FIELD:\n    regex: '{expected}'"
        );
    }

    /// A Circular Pattern's fields resolve to the inspector defaults even when
    /// an older document stored none of them (or stored legacy `centerX/Y/Z`).
    #[test]
    fn circular_pattern_defaults_match_the_inspector() {
        let values = serde_json::json!({});
        assert_eq!(resolve_number("circularpattern", &values, "count"), Some(6.0));
        assert_eq!(resolve_number("circularpattern", &values, "angle"), Some(360.0));
        assert_eq!(resolve_choice("circularpattern", &values, "axis").as_deref(), Some("z"));
        assert_eq!(resolve_vec3("circularpattern", &values, "center"), Some([0.0, 0.0, 0.0]));

        let legacy = serde_json::json!({
            "count": 6.0, "angle": 360.0, "axis": "z",
            "centerX": 5.0, "centerY": -3.0, "centerZ": 2.0,
        });
        assert_eq!(resolve_vec3("circularpattern", &legacy, "center"), Some([5.0, -3.0, 2.0]));
        assert!(contract_warnings("circularpattern", &legacy, &[]).is_empty());

        let composite = serde_json::json!({
            "count": 6.0, "angle": 360.0, "axis": "z",
            "center": [5.0, -3.0, 2.0],
        });
        assert_eq!(resolve_vec3("circularpattern", &composite, "center"), Some([5.0, -3.0, 2.0]));
        assert_eq!(resolve_choice("circularpattern", &composite, "axis").as_deref(), Some("z"));
    }

    #[test]
    fn composite_vec2_vec3_quat_and_legacy_fallback_resolve_identically() {
        let legacy_t = serde_json::json!({"x": 10.0, "y": -5.0, "z": 22.0, "rz": 90.0});
        assert_eq!(resolve_vec3("translate", &legacy_t, "pos"), Some([10.0, -5.0, 22.0]));
        let q = resolve_quat("translate", &legacy_t, "rot").expect("rot");
        let euler = quat_to_euler_deg(q);
        assert!((euler[2] - 90.0).abs() < 1e-6, "euler={euler:?}");
        assert!(contract_warnings("translate", &legacy_t, &["x", "rz"]).is_empty());

        let quat_t = serde_json::json!({"pos": [10.0, -5.0, 22.0], "rot": q});
        assert_eq!(resolve_vec3("translate", &quat_t, "pos"), Some([10.0, -5.0, 22.0]));
        assert_eq!(resolve_quat("translate", &quat_t, "rot"), Some(q));

        let legacy_lp = serde_json::json!({"countX": 4.0, "countY": 2.0, "spacingX": 15.0});
        assert_eq!(resolve_vec3("linearpattern", &legacy_lp, "count"), Some([4.0, 2.0, 1.0]));
        assert_eq!(resolve_vec3("linearpattern", &legacy_lp, "spacing"), Some([15.0, 20.0, 20.0]));

        let legacy_hole = serde_json::json!({"x": 3.5, "y": -1.5});
        assert_eq!(resolve_vec2("hole", &legacy_hole, "offset"), Some([3.5, -1.5]));
    }

    #[test]
    fn resolver_accepts_the_legacy_encodings_readers_used() {
        let mirror = serde_json::json!({});
        assert_eq!(resolve_bool("mirror", &mirror, "combine"), Some(true));
        assert_eq!(resolve_choice("mirror", &mirror, "plane").as_deref(), Some("xz"));
        assert_eq!(
            resolve_bool("mirror", &serde_json::json!({"combine": "join"}), "combine"),
            Some(true)
        );
        assert_eq!(
            resolve_bool("mirror", &serde_json::json!({"combine": "true"}), "combine"),
            Some(true)
        );
        assert_eq!(
            resolve_bool("mirror", &serde_json::json!({"combine": "false"}), "combine"),
            Some(false)
        );
        assert_eq!(
            resolve_bool("mirror", &serde_json::json!({"mode": "join"}), "combine"),
            Some(true)
        );
        assert_eq!(
            resolve_choice("boolean", &serde_json::json!({"operation": "subtract"}), "mode")
                .as_deref(),
            Some("subtract")
        );
        assert_eq!(
            resolve_choice("fuse", &serde_json::json!({"op": "intersect"}), "mode").as_deref(),
            Some("intersect")
        );
    }

    #[test]
    fn script_control_round_trips_json() {
        let controls = vec![
            ScriptControl {
                key: "width".into(),
                label: "Width".into(),
                kind: ScriptControlKind::Length,
                default: serde_json::json!(30.0),
                min: Some(2.0),
                max: Some(200.0),
                step: Some(0.5),
                choices: Vec::new(),
            },
            ScriptControl {
                key: "angle".into(),
                label: "Angle".into(),
                kind: ScriptControlKind::Angle,
                default: serde_json::json!(45.0),
                min: Some(-180.0),
                max: Some(180.0),
                step: Some(1.0),
                choices: Vec::new(),
            },
            ScriptControl {
                key: "count".into(),
                label: "Count".into(),
                kind: ScriptControlKind::Unitless,
                default: serde_json::json!(4.0),
                min: Some(1.0),
                max: Some(20.0),
                step: Some(1.0),
                choices: Vec::new(),
            },
            ScriptControl {
                key: "hollow".into(),
                label: "Hollow".into(),
                kind: ScriptControlKind::Switch,
                default: serde_json::json!(true),
                min: None,
                max: None,
                step: None,
                choices: Vec::new(),
            },
            ScriptControl {
                key: "tag".into(),
                label: "Tag".into(),
                kind: ScriptControlKind::Text,
                default: serde_json::json!("part"),
                min: None,
                max: None,
                step: None,
                choices: Vec::new(),
            },
            ScriptControl {
                key: "profile".into(),
                label: "Profile".into(),
                kind: ScriptControlKind::Choice,
                default: serde_json::json!("square"),
                min: None,
                max: None,
                step: None,
                choices: vec![("square".into(), "Square".into()), ("round".into(), "Round".into())],
            },
        ];
        let json = serde_json::to_value(&controls).expect("serialize script controls");
        assert_eq!(json[0]["kind"], "length");
        assert!(json[3].get("min").is_none());
        assert!(json[3].get("choices").is_none());
        let decoded: Vec<ScriptControl> =
            serde_json::from_value(json).expect("deserialize script controls");
        assert_eq!(decoded, controls);
    }

    #[test]
    fn parse_script_controls_filters_invalid_reserved_and_duplicate_keys() {
        let values = serde_json::json!({
            "controls": [
                {
                    "key": "width",
                    "label": "Width",
                    "kind": "length",
                    "default": 30.0,
                    "min": 2.0,
                    "max": 200.0,
                    "step": 0.5
                },
                {"key": "", "label": "Empty", "kind": "length", "default": 1.0},
                {"key": "   ", "label": "Whitespace", "kind": "length", "default": 1.0},
                {"key": "code", "label": "Code", "kind": "text", "default": ""},
                {"key": "language", "label": "Language", "kind": "text", "default": "rhai"},
                {"key": "controls", "label": "Controls", "kind": "text", "default": ""},
                {"key": "name", "label": "Name", "kind": "text", "default": ""},
                {"key": "broken", "kind": "unknownKind"},
                {
                    "key": "width",
                    "label": "Duplicate Width",
                    "kind": "length",
                    "default": 99.0
                },
                {
                    "key": "enabled",
                    "label": "Enabled",
                    "kind": "switch",
                    "default": false
                }
            ]
        });

        let parsed = parse_script_controls(&values);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].key, "width");
        assert_eq!(parsed[0].label, "Width");
        assert_eq!(parsed[1].key, "enabled");
        assert_eq!(parsed[1].kind, ScriptControlKind::Switch);
        assert!(parse_script_controls(&serde_json::json!({})).is_empty());
        assert!(parse_script_controls(&serde_json::json!({"controls": "bad"})).is_empty());
    }

    #[test]
    fn script_descriptor_and_defaults_are_registered() {
        let desc = descriptor("script").expect("script descriptor");
        assert_eq!(desc.output, ValueKind::Geometry);
        assert!(desc.exact);
        assert!(desc.mesh);
        assert_eq!(
            desc.inputs,
            &[PortSpec { name: "shape", kind: ValueKind::Any, required: false }]
        );
        assert!(part_display_supported("script"));
        assert_eq!(DEFAULT_SCRIPT_LANGUAGE, "rhai");
        assert!(DEFAULT_SCRIPT_CODE.contains("fn controls()"));
        assert!(is_reserved_script_field("code"));
        assert!(is_reserved_script_field("language"));
        assert!(is_reserved_script_field("controls"));
        assert!(is_reserved_script_field("inputs"));
        assert!(is_reserved_script_field("outputs"));
        assert!(is_reserved_script_field("name"));
        assert!(!is_reserved_script_field("width"));
    }

    #[test]
    fn parse_script_ports_defaults_deduplicates_trims_and_caps_at_eight() {
        assert_eq!(parse_script_ports(&serde_json::json!({}), "inputs"), vec!["shape"]);
        assert_eq!(
            parse_script_ports(&serde_json::json!({"inputs": "bad"}), "inputs"),
            vec!["shape"]
        );
        assert!(parse_script_ports(&serde_json::json!({"inputs": []}), "inputs").is_empty());
        assert_eq!(
            parse_script_ports(
                &serde_json::json!({
                    "inputs": [" target ", "", "   ", 42, "item", "target", "extra1", "extra2", "extra3", "extra4", "extra5", "extra6", "extra7"]
                }),
                "inputs"
            ),
            vec!["target", "item", "extra1", "extra2", "extra3", "extra4", "extra5", "extra6"]
        );
        assert_eq!(
            parse_script_ports(&serde_json::json!({"outputs": ["out_a", "out_b"]}), "outputs"),
            vec!["out_a", "out_b"]
        );
    }

    /// A new solid has no part to take its ends from, so it does not offer them. An older
    /// document's `direction`, which Extrude never read, is no field of it.
    #[test]
    fn extrude_offers_the_ends_of_a_part_only_on_a_part() {
        let keys = |values: serde_json::Value| {
            fields_for("extrude", &values).iter().map(|field| field.key).collect::<Vec<_>>()
        };
        let new = ["amount", "startOffset", "operation", "side"];
        assert_eq!(keys(serde_json::json!({})), new);
        assert_eq!(keys(serde_json::json!({"operation": "new"})), new);
        for operation in ["join", "cut", "intersect"] {
            let on_part = keys(serde_json::json!({"operation": operation}));
            assert_eq!(on_part[..4], new);
            assert_eq!(on_part[4..], ["throughAll", "fromSurface"]);
        }
        let quick = |values| {
            quick_fields_for("extrude", &values).iter().map(|field| field.key).collect::<Vec<_>>()
        };
        assert_eq!(quick(serde_json::json!({})), new);
        assert_eq!(quick(serde_json::json!({"operation": "cut"}))[4..], ["throughAll"]);
    }

    #[test]
    fn populate_voronoi_offsetcurve_and_sketch_contracts_are_registered() {
        // populate is a pure data generator node (like range)
        assert!(is_data_node("populate"));
        assert!(!supports_viewer_breakpoint("populate"));
        assert!(!supports_suppress("populate"));
        assert!(!supports_viewer_breakpoint("bom"));
        assert!(!supports_suppress("bom"));
        assert!(!supports_viewer_breakpoint("drawing"));
        assert!(!supports_suppress("drawing"));
        assert!(descriptor("populate").is_none());
        assert!(!part_display_supported("populate"));
        assert_eq!(
            quick_field_keys("populate", &serde_json::json!({})),
            &["mode", "count", "radius", "seed"]
        );
        assert_eq!(resolve_choice_value("populate", &serde_json::json!({}), "mode"), Ok("poisson"));
        assert_eq!(resolve_number("populate", &serde_json::json!({}), "count"), Some(24.0));
        assert_eq!(resolve_number("populate", &serde_json::json!({}), "radius"), Some(80.0));
        assert_eq!(resolve_number("populate", &serde_json::json!({}), "seed"), Some(1.0));

        // pattern2d (and legacy voronoi alias) outputs a Sketch profile and accepts
        // optional boundary Sketch + plane
        for ty in ["pattern2d", "voronoi"] {
            assert!(!is_data_node(ty));
            assert!(supports_viewer_breakpoint(ty));
            assert!(supports_suppress(ty));
            assert!(part_display_supported(ty));
            assert!(!overlay_only(ty));
            let desc = descriptor(ty).expect("pattern2d descriptor");
            assert_eq!(desc.output, ValueKind::Sketch);
            assert_eq!(
                desc.inputs,
                &[
                    PortSpec { name: "boundary", kind: ValueKind::Sketch, required: false },
                    PortSpec { name: "plane", kind: ValueKind::Plane, required: false },
                ]
            );
            assert_eq!(
                quick_field_keys(ty, &serde_json::json!({})),
                &["mode", "count", "inset", "cornerRadius"]
            );
            assert_eq!(resolve_choice_value(ty, &serde_json::json!({}), "mode"), Ok("voronoi"));
            assert_eq!(resolve_number(ty, &serde_json::json!({}), "inset"), Some(2.5));
            assert_eq!(resolve_number(ty, &serde_json::json!({}), "cornerRadius"), Some(1.5));
        }

        // offsetcurve takes a required Sketch profile and outputs a Sketch profile
        assert!(!is_data_node("offsetcurve"));
        assert!(supports_viewer_breakpoint("offsetcurve"));
        assert!(supports_suppress("offsetcurve"));
        assert!(part_display_supported("offsetcurve"));
        assert!(!overlay_only("offsetcurve"));
        let offset_desc = descriptor("offsetcurve").expect("offsetcurve descriptor");
        assert_eq!(offset_desc.output, ValueKind::Sketch);
        assert_eq!(
            offset_desc.inputs,
            &[PortSpec { name: "profile", kind: ValueKind::Sketch, required: true }]
        );
        assert_eq!(
            quick_field_keys("offsetcurve", &serde_json::json!({})),
            &["distance", "cornerRadius"]
        );
        assert_eq!(resolve_number("offsetcurve", &serde_json::json!({}), "distance"), Some(-2.0));
        assert_eq!(
            resolve_number("offsetcurve", &serde_json::json!({}), "cornerRadius"),
            Some(0.0)
        );

        // sketch keeps plane descriptor while exposing optional scale/offset defaults
        let sketch_desc = descriptor("sketch").expect("sketch descriptor");
        assert_eq!(
            sketch_desc.inputs,
            &[PortSpec { name: "plane", kind: ValueKind::Plane, required: false }]
        );
        assert_eq!(resolve_number("sketch", &serde_json::json!({}), "scaleX"), Some(1.0));
        assert_eq!(resolve_number("sketch", &serde_json::json!({}), "scaleY"), Some(1.0));
        assert_eq!(resolve_number("sketch", &serde_json::json!({}), "offsetX"), Some(0.0));
        assert_eq!(resolve_number("sketch", &serde_json::json!({}), "offsetY"), Some(0.0));

        // plane -> voronoi -> offsetcurve -> extrude validates end-to-end
        let nodes = vec![
            Node {
                id: "p".into(),
                node_type: "plane".into(),
                values: serde_json::json!({}),
                expressions: Default::default(),
                suppressed: false,
                cache: None,
            },
            Node {
                id: "v".into(),
                node_type: "voronoi".into(),
                values: serde_json::json!({}),
                expressions: Default::default(),
                suppressed: false,
                cache: None,
            },
            Node {
                id: "o".into(),
                node_type: "offsetcurve".into(),
                values: serde_json::json!({}),
                expressions: Default::default(),
                suppressed: false,
                cache: None,
            },
            Node {
                id: "e".into(),
                node_type: "extrude".into(),
                values: serde_json::json!({}),
                expressions: Default::default(),
                suppressed: false,
                cache: None,
            },
        ];
        let connections = vec![
            Connection {
                from: "p".into(),
                to: "v".into(),
                input: "plane".into(),
                out: "shape".into(),
            },
            Connection {
                from: "v".into(),
                to: "o".into(),
                input: "profile".into(),
                out: "sketch".into(),
            },
            Connection {
                from: "o".into(),
                to: "e".into(),
                input: "profile".into(),
                out: "sketch".into(),
            },
        ];
        assert_eq!(validate_connections(&nodes, &connections), Ok(()));
    }

    #[test]
    fn contract_warnings_flag_unknown_ports_and_fields() {
        let frame_warns =
            contract_warnings("frame", &serde_json::json!({ "originX": 10.0, "x": 5.0 }), &[]);
        assert_eq!(frame_warns.len(), 1);
        assert!(frame_warns[0].contains("originX"), "{frame_warns:?}");

        let box_warns = contract_warnings(
            "primitive",
            &serde_json::json!({ "primitiveType": "box", "length": 10.0, "depth": 20.0 }),
            &[],
        );
        assert_eq!(box_warns.len(), 1);
        assert!(box_warns[0].contains("depth"), "{box_warns:?}");

        let joint_warns = contract_warnings("joint", &serde_json::json!({}), &["frame", "child"]);
        assert_eq!(joint_warns.len(), 1);
        assert!(joint_warns[0].contains("frame"), "{joint_warns:?}");

        let clean = contract_warnings(
            "joint",
            &serde_json::json!({ "kind": "revolute", "angle": 30.0 }),
            &["child", "parentFrame", "childFrame", "angle"],
        );
        assert!(clean.is_empty(), "expected no warnings, got {clean:?}");
    }
}
