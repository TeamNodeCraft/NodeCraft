//! Presentation metadata for node types, as data.
//!
//! The engine and the UI both need to answer "what is this node type called,
//! what does it look like, where does it belong?". This module is the one table
//! for those answers. It contains no egui code and no icon bytes: `icon` is a
//! key the UI maps to its own asset.
//!
//! Every contract node type has one row. The unknown fallback lives in the
//! readers, which keep their previous defaults ("Node", "VALUES", a box icon).

use serde_json::Value;

use super::{PRIMITIVE_TYPES, resolve_choice};

/// One tool-dock button. A node's placement names exactly one section; which
/// buttons the dock shows is decided by the active [`DockMode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DockSection {
    Create,
    Modify,
    BooleanPattern,
    Assemble,
    Analyse,
    Logic,
    Io,
    HolesRibs,
    Curves,
    Surfaces,
    SurfaceEdit,
    SheetWeld,
    Hardware,
    Drivers,
    Animate,
}

impl DockSection {
    /// Every section, shared ones first.
    pub const ALL: [Self; 15] = [
        Self::Create,
        Self::Modify,
        Self::BooleanPattern,
        Self::Assemble,
        Self::Analyse,
        Self::Logic,
        Self::Io,
        Self::HolesRibs,
        Self::Curves,
        Self::Surfaces,
        Self::SurfaceEdit,
        Self::SheetWeld,
        Self::Hardware,
        Self::Drivers,
        Self::Animate,
    ];

    /// Sections every mode shows, in the same leading slots, so these buttons
    /// never move when the mode changes.
    pub const SHARED: [Self; 7] = [
        Self::Create,
        Self::Modify,
        Self::BooleanPattern,
        Self::Assemble,
        Self::Analyse,
        Self::Logic,
        Self::Io,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Create => "Create",
            Self::Modify => "Modify",
            Self::BooleanPattern => "Boolean & Pattern",
            Self::Assemble => "Assemble",
            Self::Analyse => "Analyse",
            Self::Logic => "Logic",
            Self::Io => "Input / Output",
            Self::HolesRibs => "Holes & Ribs",
            Self::Curves => "Curves",
            Self::Surfaces => "Surfaces",
            Self::SurfaceEdit => "Surface Edit",
            Self::SheetWeld => "Sheet & Weld",
            Self::Hardware => "Hardware & Gears",
            Self::Drivers => "Drivers",
            Self::Animate => "Animate",
        }
    }
}

/// The tool dock's working mode. Each mode is its own dock: the shared
/// sections followed by the mode's own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DockMode {
    #[default]
    Cad,
    Surfacing,
    Fabrication,
    Motion,
}

impl DockMode {
    pub const ALL: [Self; 4] = [Self::Cad, Self::Surfacing, Self::Fabrication, Self::Motion];

    /// Stable key stored in the app settings.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Cad => "cad",
            Self::Surfacing => "surfacing",
            Self::Fabrication => "fabrication",
            Self::Motion => "motion",
        }
    }

    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.key() == key)
    }

    /// Short uppercase label on the dock's mode badge.
    #[must_use]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::Cad => "CAD",
            Self::Surfacing => "SURF",
            Self::Fabrication => "FAB",
            Self::Motion => "MOT",
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cad => "CAD",
            Self::Surfacing => "Surfacing",
            Self::Fabrication => "Fabrication",
            Self::Motion => "Motion",
        }
    }

    /// The sections this mode adds below the shared ones.
    #[must_use]
    pub const fn own_sections(self) -> &'static [DockSection] {
        match self {
            Self::Cad => &[DockSection::HolesRibs],
            Self::Surfacing => {
                &[DockSection::Curves, DockSection::Surfaces, DockSection::SurfaceEdit]
            }
            Self::Fabrication => {
                &[DockSection::HolesRibs, DockSection::SheetWeld, DockSection::Hardware]
            }
            Self::Motion => &[DockSection::Drivers, DockSection::Animate],
        }
    }

    /// Every section in dock order.
    pub fn sections(self) -> impl Iterator<Item = DockSection> {
        DockSection::SHARED.into_iter().chain(self.own_sections().iter().copied())
    }

    #[must_use]
    pub fn shows(self, section: DockSection) -> bool {
        self.sections().any(|candidate| candidate == section)
    }

    /// The first mode whose dock shows `section`.
    #[must_use]
    pub fn first_showing(section: DockSection) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.shows(section))
    }
}

/// Where a node type's icon key comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IconKind {
    /// `NodeMetadata::icon` is the key.
    Static,
    /// The key follows the primitive's `primitiveType`.
    Primitive,
    /// The key follows the Boolean mode (`union`/`subtract`/...).
    BooleanMode,
}

/// How a node type's description is produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptionKind {
    /// `NodeMetadata::description` is the text (empty means no description).
    Static,
    /// The text follows the Boolean mode.
    BooleanMode,
    /// `NodeMetadata::description` is a template with `{count}`, `{inputs}` and
    /// `{outputs}` placeholders.
    GroupSummary,
}

/// One tool-dock entry, in the table so the dock order is not a UI arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DockPlacement {
    pub section: DockSection,
    /// Group inside the section's menu. A divider separates groups; the name is
    /// not drawn.
    pub group: &'static str,
    /// Order inside the group. Lower values come first.
    pub order: u16,
    /// Name of the submenu that holds this entry. `None` lists it directly in
    /// the section's menu. Entries sharing a name share one submenu row.
    pub submenu: Option<&'static str>,
    /// The entry owns a split submenu (the default Solid item).
    pub split: bool,
    /// Primitive selector for a primitive-family entry.
    pub primitive: Option<&'static str>,
}

/// One node type's display metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeMetadata {
    pub node_type: &'static str,
    /// Icon key, resolved by the UI to its own asset.
    pub icon: &'static str,
    pub icon_kind: IconKind,
    /// Inspector badge, for example "Feature" or "Output".
    pub category: &'static str,
    /// Inspector section heading override, for example `"PARAMETERS"` or `"VALUES"`.
    /// `None` derives the heading from `label.to_ascii_uppercase()`.
    pub section: Option<&'static str>,
    /// Inspector/dock display label.
    pub label: &'static str,
    /// Node-canvas card title. Some card titles are shorter than the inspector
    /// label (the Boolean/Fuse pair is the clearest example).
    pub card_label: &'static str,
    /// Tool-dock label. It normally matches the inspector label; Linked Part is
    /// the one historical exception.
    pub dock_label: &'static str,
    /// Static description, or a template for [`DescriptionKind::GroupSummary`].
    pub description: &'static str,
    pub description_kind: DescriptionKind,
    pub dock: Option<DockPlacement>,
    /// Optional explicit input port names for nodes whose canvas port signature
    /// includes data inputs beyond [`crate::NodeDescriptor::inputs`] (or pure
    /// data nodes without a geometry descriptor).
    pub input_ports: Option<&'static [&'static str]>,
    /// Output port names, first the node's main output. `None` leaves them to the
    /// node's descriptor or its values; readers go through [`output_ports`].
    pub output_ports: Option<&'static [&'static str]>,
}

/// A primitive kind's icon key and tool-dock order. The label stays in
/// [`PRIMITIVE_TYPES`], the contract's one primitive label table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrimitiveMetadata {
    pub kind: &'static str,
    pub icon: &'static str,
    pub dock_order: u16,
    /// Tool-dock label; the Partial kinds capitalize the second word here.
    pub dock_label: &'static str,
}

impl NodeMetadata {
    /// Inspector section heading: the explicit override if set, otherwise
    /// `label` uppercased.
    #[must_use]
    pub fn section_title(&self) -> std::borrow::Cow<'static, str> {
        match self.section {
            Some(section) => std::borrow::Cow::Borrowed(section),
            None => std::borrow::Cow::Owned(self.label.to_ascii_uppercase()),
        }
    }
}

const fn plain(
    node_type: &'static str,
    icon: &'static str,
    category: &'static str,
    label: &'static str,
    description: &'static str,
) -> NodeMetadata {
    NodeMetadata {
        node_type,
        icon,
        icon_kind: IconKind::Static,
        category,
        section: None,
        label,
        card_label: label,
        dock_label: label,
        description,
        description_kind: DescriptionKind::Static,
        dock: None,
        input_ports: None,
        output_ports: None,
    }
}

const fn with_ports(
    mut metadata: NodeMetadata,
    input_ports: &'static [&'static str],
    output_ports: &'static [&'static str],
) -> NodeMetadata {
    metadata.input_ports = Some(input_ports);
    metadata.output_ports = Some(output_ports);
    metadata
}

/// Output ports only, for a node whose inputs [`crate::descriptor`] (or its values) already names.
const fn with_outputs(
    mut metadata: NodeMetadata,
    output_ports: &'static [&'static str],
) -> NodeMetadata {
    metadata.output_ports = Some(output_ports);
    metadata
}

const fn with_section(mut metadata: NodeMetadata, section: &'static str) -> NodeMetadata {
    metadata.section = Some(section);
    metadata
}

const fn with_card_label(mut metadata: NodeMetadata, card_label: &'static str) -> NodeMetadata {
    metadata.card_label = card_label;
    metadata
}

const fn with_dock_label(mut metadata: NodeMetadata, dock_label: &'static str) -> NodeMetadata {
    metadata.dock_label = dock_label;
    metadata
}

const fn with_icon(mut metadata: NodeMetadata, icon_kind: IconKind) -> NodeMetadata {
    metadata.icon_kind = icon_kind;
    metadata
}

const fn with_description(
    mut metadata: NodeMetadata,
    description_kind: DescriptionKind,
) -> NodeMetadata {
    metadata.description_kind = description_kind;
    metadata
}

const fn docked(
    mut metadata: NodeMetadata,
    section: DockSection,
    group: &'static str,
    order: u16,
    split: bool,
    primitive: Option<&'static str>,
) -> NodeMetadata {
    metadata.dock = Some(DockPlacement { section, group, order, submenu: None, split, primitive });
    metadata
}

/// Move a docked entry into the named submenu of its section's menu.
const fn in_submenu(mut metadata: NodeMetadata, submenu: &'static str) -> NodeMetadata {
    if let Some(mut dock) = metadata.dock {
        dock.submenu = Some(submenu);
        metadata.dock = Some(dock);
    }
    metadata
}

/// The one node-type metadata table.
pub const NODE_METADATA: &[NodeMetadata] = &[
    docked(
        with_icon(
            with_section(
                plain(
                    "solid",
                    "box",
                    "Solid",
                    "Solid",
                    "Creates a parametric primitive solid. Dimensions are in model units.",
                ),
                "PARAMETERS",
            ),
            IconKind::Primitive,
        ),
        DockSection::Create,
        "Solids",
        0,
        true,
        Some("box"),
    ),
    with_icon(
        with_section(
            plain(
                "primitive",
                "box",
                "Solid",
                "Solid",
                "Creates a parametric primitive solid. Dimensions are in model units.",
            ),
            "PARAMETERS",
        ),
        IconKind::Primitive,
    ),
    docked(
        with_card_label(
            with_section(
                plain(
                    "stepimporter",
                    "import",
                    "Import",
                    "Import CAD",
                    "Imports CAD solids with cadmpeg: STEP (AP203/AP214/AP242), FreeCAD .FCStd and Rhino .3dm are detected from the file contents.",
                ),
                "CAD FILE",
            ),
            "Import STEP",
        ),
        DockSection::Io,
        "",
        0,
        false,
        None,
    ),
    docked(
        plain(
            "axis",
            "axis",
            "Axis",
            "Axis",
            "Creates a parametric construction axis from world axes, two points, two planes, an edge, or a planar/curved face.",
        ),
        DockSection::Create,
        "Datums",
        30,
        true,
        None,
    ),
    docked(
        plain(
            "plane",
            "plane",
            "Axis",
            "Plane",
            "Creates a 3D reference plane (world XY/XZ/YZ, on a face, tangent to a curved face, midplane, or along a path). Move or rotate it with Transform.",
        ),
        DockSection::Create,
        "Datums",
        31,
        true,
        None,
    ),
    docked(
        plain(
            "translate",
            "translate",
            "Transform",
            "Transform",
            "Moves and rotates the incoming shape. Select it in the graph or use the viewport gizmo.",
        ),
        DockSection::Modify,
        "",
        0,
        false,
        None,
    ),
    docked(
        plain(
            "scale",
            "scale",
            "Transform",
            "Scale",
            "Scales the incoming shape uniformly or per axis about a center point.",
        ),
        DockSection::Modify,
        "",
        2,
        false,
        None,
    ),
    docked(
        plain(
            "mirror",
            "mirror",
            "Node",
            "Mirror",
            "Reflects the incoming shape across a world plane.",
        ),
        DockSection::BooleanPattern,
        "",
        2,
        false,
        None,
    ),
    docked(
        with_section(
            plain(
                "combine",
                "combine",
                "Part",
                "Combine to Part",
                "Collects every connected shape into a single Part.",
            ),
            "SHAPES",
        ),
        DockSection::Assemble,
        "Parts",
        1,
        false,
        None,
    ),
    docked(
        with_description(
            with_icon(
                with_section(
                    plain(
                        "boolean",
                        "union",
                        "Boolean",
                        "Boolean",
                        "Combines both input shapes into one result.",
                    ),
                    "OPERATION",
                ),
                IconKind::BooleanMode,
            ),
            DescriptionKind::BooleanMode,
        ),
        DockSection::BooleanPattern,
        "",
        0,
        false,
        None,
    ),
    docked(
        plain(
            "split",
            "split",
            "Boolean",
            "Split",
            "Splits a solid by a plane or tool sheet, or imprints tool edges onto it.",
        ),
        DockSection::BooleanPattern,
        "",
        1,
        false,
        None,
    ),
    with_description(
        with_icon(
            with_card_label(
                with_section(
                    plain(
                        "fuse",
                        "union",
                        "Boolean",
                        "Fuse",
                        "Combines both input shapes into one result.",
                    ),
                    "OPERATION",
                ),
                "Boolean",
            ),
            IconKind::BooleanMode,
        ),
        DescriptionKind::BooleanMode,
    ),
    docked(
        plain(
            "chamfer",
            "chamfer",
            "Feature",
            "Chamfer",
            "Cuts selected edges of the incoming shape.",
        ),
        DockSection::Modify,
        "",
        6,
        false,
        None,
    ),
    docked(
        plain(
            "fillet",
            "fillet",
            "Feature",
            "Fillet",
            "Rounds selected edges of the incoming shape.",
        ),
        DockSection::Modify,
        "",
        4,
        false,
        None,
    ),
    docked(
        plain(
            "shell",
            "shell",
            "Feature",
            "Shell",
            "Hollows the incoming shape by removing selected faces.",
        ),
        DockSection::Modify,
        "",
        7,
        false,
        None,
    ),
    docked(
        with_section(
            plain(
                "offsetfaces",
                "offsetfaces",
                "Feature",
                "Offset Faces",
                "Moves the selected faces along their normals or in any direction.",
            ),
            "OFFSET",
        ),
        DockSection::Modify,
        "",
        9,
        false,
        None,
    ),
    docked(
        plain(
            "draft",
            "draft",
            "Feature",
            "Draft",
            "Applies a taper draft angle to selected faces along a pull axis.",
        ),
        DockSection::Modify,
        "",
        8,
        false,
        None,
    ),
    docked(
        plain(
            "hole",
            "hole",
            "Feature",
            "Hole",
            "Drills a simple, counterbored, or countersunk hole.",
        ),
        DockSection::HolesRibs,
        "",
        0,
        false,
        None,
    ),
    docked(
        plain(
            "thicken",
            "thicken",
            "Feature",
            "Thicken",
            "Thickens a sheet into a solid or offsets its surface along face normals.",
        ),
        DockSection::SurfaceEdit,
        "",
        6,
        false,
        None,
    ),
    docked(
        plain(
            "sheettosolid",
            "sheettosolid",
            "Feature",
            "Sheet to Solid",
            "Sews open sheet bodies into a closed solid or thickens them.",
        ),
        DockSection::SurfaceEdit,
        "",
        7,
        false,
        None,
    ),
    docked(
        with_section(
            plain(
                "extrude",
                "extrude",
                "Operation",
                "Extrude",
                "Extrudes a sketch or a picked face, as a new solid or to join or cut a part.",
            ),
            "EXTRUSION",
        ),
        DockSection::Create,
        "Build",
        20,
        false,
        None,
    ),
    docked(
        plain(
            "revolve",
            "revolve",
            "Operation",
            "Revolve",
            "Revolves a sketch profile around an axis by the given angle.",
        ),
        DockSection::Create,
        "Build",
        21,
        false,
        None,
    ),
    docked(
        plain(
            "sweep",
            "sweep",
            "Operation",
            "Sweep",
            "Sweeps a sketch profile along a path curve.",
        ),
        DockSection::Create,
        "Build",
        23,
        false,
        None,
    ),
    docked(
        plain(
            "pipe",
            "pipe",
            "Operation",
            "Pipe",
            "Sweeps a solid or hollow circular pipe directly along any path curve (sketch, spline, or helix).",
        ),
        DockSection::Create,
        "Build",
        24,
        false,
        None,
    ),
    docked(
        with_section(
            plain(
                "loft",
                "loft",
                "Node",
                "Loft",
                "Runs a solid or surface through two or more outlines or curves, along optional guide rails. Wire a point into top to end in a tip.",
            ),
            "VALUES",
        ),
        DockSection::Create,
        "Build",
        22,
        false,
        None,
    ),
    docked(
        plain(
            "scatter",
            "scatter",
            "Generator",
            "Scatter",
            "Repeats a shape across a seeded area.",
        ),
        DockSection::BooleanPattern,
        "",
        7,
        false,
        None,
    ),
    docked(
        plain(
            "circularpattern",
            "circular-pattern",
            "Pattern",
            "Circular Pattern",
            "Repeats a shape around an axis.",
        ),
        DockSection::BooleanPattern,
        "",
        4,
        false,
        None,
    ),
    docked(
        plain(
            "linearpattern",
            "linearpattern",
            "Pattern",
            "Linear Pattern",
            "Repeats a shape in a linear or 3D grid array.",
        ),
        DockSection::BooleanPattern,
        "",
        3,
        false,
        None,
    ),
    docked(
        with_ports(
            plain("sketch", "sketch", "Sketch", "Sketch", ""),
            &["plane", "scaleX", "scaleY", "offsetX", "offsetY"],
            &["sketch"],
        ),
        DockSection::Create,
        "Sketch",
        10,
        false,
        None,
    ),
    in_submenu(
        docked(
            plain("spline", "spline", "Curve", "Spline", ""),
            DockSection::Create,
            "Sketch",
            14,
            false,
            None,
        ),
        "Profiles & Curves",
    ),
    in_submenu(
        docked(
            plain(
                "helix",
                "helix",
                "Curve",
                "Helix",
                "Creates a 3D helical or conical spiral curve path.",
            ),
            DockSection::Create,
            "Sketch",
            15,
            false,
            None,
        ),
        "Profiles & Curves",
    ),
    in_submenu(
        docked(
            with_ports(
                plain(
                    "pattern2d",
                    "pattern2d",
                    "Sketch",
                    "Pattern 2D",
                    "Generates a 2D Voronoi, hex, triangular, square, or radial cellular sketch clipped to an arbitrary boundary profile (with holes).",
                ),
                &[
                    "boundary",
                    "plane",
                    "points",
                    "count",
                    "radius",
                    "inset",
                    "cornerRadius",
                    "seed",
                ],
                &["sketch"],
            ),
            DockSection::Create,
            "Sketch",
            12,
            false,
            None,
        ),
        "Profiles & Curves",
    ),
    with_ports(
        plain("voronoi", "pattern2d", "Sketch", "Pattern 2D", "Legacy alias for Pattern 2D."),
        &["boundary", "plane", "points", "count", "radius", "inset", "cornerRadius", "seed"],
        &["sketch"],
    ),
    in_submenu(
        docked(
            with_ports(
                plain(
                    "profile2d",
                    "profile2d",
                    "Sketch",
                    "Profile 2D",
                    "Parametric 2D sketch primitives (rectangle, circle/ring, slot/stadium, tapered link, polygon) with optional inner holes.",
                ),
                &["plane", "width", "height", "radius", "radiusB", "innerRadius", "cornerRadius"],
                &["sketch"],
            ),
            DockSection::Create,
            "Sketch",
            11,
            false,
            None,
        ),
        "Profiles & Curves",
    ),
    in_submenu(
        docked(
            with_ports(
                plain(
                    "offsetcurve",
                    "offsetcurve",
                    "Sketch",
                    "Offset Curve",
                    "Offsets closed 2D sketch loops inward or outward and optionally rounds polygon corners.",
                ),
                &["profile", "distance", "cornerRadius"],
                &["sketch"],
            ),
            DockSection::Create,
            "Sketch",
            13,
            false,
            None,
        ),
        "Profiles & Curves",
    ),
    docked(
        with_ports(
            plain(
                "point",
                "point",
                "Datum",
                "Point",
                "Defines a 3D reference point from coordinates or a geometry bounding anchor, emitting XYZ and X/Y/Z data.",
            ),
            &["shape", "pos"],
            &["shape", "pos", "x", "y", "z"],
        ),
        DockSection::Create,
        "Datums",
        32,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "frame",
                "frame",
                "Datum",
                "Coordinate Frame",
                "Defines a 3D (origin, X, Y, Z) mate frame for alignment, joints, and local machining origins.",
            ),
            &["shape", "pos", "rot"],
            &["plane"],
        ),
        DockSection::Create,
        "Datums",
        33,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "align",
                "align",
                "Transform",
                "Align",
                "Transforms a body from one coordinate frame to another with optional local offset and Z flip.",
            ),
            &["shape", "from", "to", "offset"],
            &["shape"],
        ),
        DockSection::Modify,
        "",
        1,
        false,
        None,
    ),
    in_submenu(
        docked(
            with_ports(
                plain(
                    "selectbody",
                    "selectbody",
                    "Modify",
                    "Select Body",
                    "Extracts one or more bodies from a multi-body part by index, name, size, or elevation.",
                ),
                &["shape", "index"],
                &["shape"],
            ),
            DockSection::Modify,
            "",
            20,
            false,
            None,
        ),
        "Select",
    ),
    in_submenu(
        docked(
            with_ports(
                plain(
                    "selectfaces",
                    "selectfaces",
                    "Modify",
                    "Select Faces",
                    "Parametrically queries faces by normal, surface kind, area, or elevation for downstream features.",
                ),
                &["shape", "tolerance"],
                &["shape", "faces", "count"],
            ),
            DockSection::Modify,
            "",
            21,
            false,
            None,
        ),
        "Select",
    ),
    in_submenu(
        docked(
            with_ports(
                plain(
                    "selectedges",
                    "selectedges",
                    "Modify",
                    "Select Edges",
                    "Parametrically queries edges by convexity, orientation, radius range, or elevation for fillets and chamfers.",
                ),
                &["shape", "minRadius", "maxRadius"],
                &["shape", "edges", "count"],
            ),
            DockSection::Modify,
            "",
            22,
            false,
            None,
        ),
        "Select",
    ),
    docked(
        with_ports(
            plain(
                "part",
                "part",
                "Assembly",
                "Part",
                "Tags geometry with part number, name, engineering material density, manufacturing process, and quantity.",
            ),
            &["shape", "quantity"],
            &["shape"],
        ),
        DockSection::Assemble,
        "Parts",
        0,
        false,
        None,
    ),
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
        DockSection::Assemble,
        "Joints",
        10,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "measure",
                "measure",
                "Inspect",
                "Measure",
                "Computes exact volume, area, mass, bounding box, and center of mass and publishes them as data outputs.",
            ),
            &["shape", "density"],
            &[
                "shape", "mass", "volume", "area", "sizeX", "sizeY", "sizeZ", "minZ", "maxZ",
                "comX", "comY", "comZ", "bbox", "com",
            ],
        ),
        DockSection::Analyse,
        "",
        0,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "clearance",
                "clearance",
                "Inspect",
                "Clearance Check",
                "Detects solid overlaps and checks minimum clearance between parts, reporting collisions and pass/fail data.",
            ),
            &["a", "b", "minClearance"],
            &["shape", "collisions", "minDistance", "passed", "interfering"],
        ),
        DockSection::Analyse,
        "",
        1,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "dfmcnc",
                "dfmcnc",
                "Inspect",
                "CNC DFM Check",
                "Checks a solid against 3-axis CNC rules (min tool radius, min wall thickness, pocket depth ratio).",
            ),
            &["shape", "minToolRadius", "minWall", "maxDepthRatio"],
            &["shape", "issues", "passed"],
        ),
        DockSection::Analyse,
        "",
        2,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "curvepattern",
                "curvepattern",
                "Pattern",
                "Curve Pattern",
                "Arrays a body along a 3D spline or helix path with optional tangent alignment.",
            ),
            &["shape", "path", "count", "start", "end"],
            &["shape"],
        ),
        DockSection::BooleanPattern,
        "",
        5,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "pointpattern",
                "pointpattern",
                "Pattern",
                "Point Pattern",
                "Instantiates a body at every [x, y] or [x, y, z] coordinate in a wired Points list.",
            ),
            &["shape", "points", "z"],
            &["shape"],
        ),
        DockSection::BooleanPattern,
        "",
        6,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "offsetsolid",
                "offsetsolid",
                "Modify",
                "Offset Solid",
                "Uniformly expands or shrinks a 3D solid for clearance envelopes, tolerances, or keep-out zones.",
            ),
            &["shape", "distance"],
            &["shape"],
        ),
        DockSection::Modify,
        "",
        10,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "hardware",
                "hardware",
                "Hardware",
                "COTS Hardware",
                "Generates parametric ISO bolts, nuts, washers, dowel pins, and ball bearings (or mating clearance cutters).",
            ),
            &["frame", "length"],
            &["shape"],
        ),
        DockSection::Hardware,
        "",
        0,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "rib",
                "rib",
                "Feature",
                "Rib / Web",
                "Builds a structural stiffening rib from a 2D curve profile and fuses it to the target solid.",
            ),
            &["shape", "profile", "thickness", "height"],
            &["shape"],
        ),
        DockSection::HolesRibs,
        "",
        2,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "boss",
                "boss",
                "Feature",
                "Mounting Boss",
                "Creates a cylindrical screw/pin standoff with central bore and optional radial gusset ribs.",
            ),
            &["shape", "frame", "diameter", "innerDiameter", "height", "x", "y", "z", "gussets"],
            &["shape"],
        ),
        DockSection::HolesRibs,
        "",
        3,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "deform",
                "deform",
                "Feature",
                "Deform",
                "Applies an exact closed-form B-rep bend or twist deformation along a chosen axis.",
            ),
            &["shape", "angle", "radius"],
            &["shape"],
        ),
        DockSection::Modify,
        "",
        3,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "fabrication",
                "fabrication",
                "Feature",
                "Fabrication",
                "Cuts exact CNC dogbone inside-corner reliefs or interlocking laser-cut finger joints between crossing plates.",
            ),
            &["shape", "mate", "toolRadius", "depth", "fingerCount", "tabWidth"],
            &["shape"],
        ),
        DockSection::SheetWeld,
        "",
        4,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "weld",
                "weld",
                "Feature",
                "Fillet Weld",
                "Builds exact fillet weld beads along selected inside-corner edges with configurable legs and crown.",
            ),
            &["shape", "leg1", "leg2", "crown"],
            &["shape"],
        ),
        DockSection::SheetWeld,
        "",
        2,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "sheetmetal",
                "sheetmetal",
                "Feature",
                "Sheet Metal",
                "Creates sheet-metal base plates, bent edge flanges with K-factor allowance, and unfolded 2D flat patterns.",
            ),
            &[
                "shape",
                "profile",
                "thickness",
                "bendRadius",
                "kFactor",
                "flangeLength",
                "bendAngle",
                "edgeIndex",
            ],
            &["shape", "flat", "bendAllowance"],
        ),
        DockSection::SheetWeld,
        "",
        0,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "tubebend",
                "tubebend",
                "Feature",
                "Tube Bend",
                "Sweeps a hollow bent tube along a 3D path, validating minimum CLR and outputting cut length and bend table.",
            ),
            &["path", "outerDiameter", "wallThickness", "minBendRadius"],
            &["shape", "cutLength", "bends"],
        ),
        DockSection::SheetWeld,
        "",
        1,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "cableroute",
                "cableroute",
                "Feature",
                "Cable Route",
                "Routes a cylindrical wire harness along a 3D path, validating bend radius and computing wire length with slack.",
            ),
            &["path", "diameter", "minBendRadius", "slackPercent"],
            &["shape", "wireLength", "valid"],
        ),
        DockSection::SheetWeld,
        "",
        3,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "gear",
                "gear",
                "Hardware",
                "Spur Gear",
                "Generates an exact involute spur gear solid from tooth count, module, pressure angle, face width, bore, and profile shift.",
            ),
            &["frame", "teeth", "module", "thickness", "boreDiameter"],
            &["shape"],
        ),
        DockSection::Hardware,
        "",
        1,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "projectcurve",
                "projectcurve",
                "Curve",
                "Project Curve",
                "Projects a 2D curve or sketch onto a 3D solid's surface along a chosen axis.",
            ),
            &["curve", "shape", "samples"],
            &["sketch"],
        ),
        DockSection::Curves,
        "",
        0,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "patch",
                "patch",
                "Surface",
                "Boundary Patch",
                "Fills a closed curve, or every open rim of a surface, with a flat, domed or smooth patch, optionally thickened to a solid.",
            ),
            &["profile", "bulge", "thickness"],
            &["shape"],
        ),
        DockSection::Surfaces,
        "",
        0,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "parametric_surface",
                "surface",
                "Surface",
                "Parametric Surface",
                "Generates an exact NURBS surface from a preset, custom UV equations X/Y/Z(u, v), or a 3D control-point grid.",
            ),
            &["amplitude", "width", "depth", "thickness"],
            &["shape"],
        ),
        DockSection::Surfaces,
        "",
        2,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "network_surface",
                "surface",
                "Surface",
                "Network / Coons Surface",
                "Interpolates an exact NURBS surface across U and V boundary/interior curves (Coons patch or Gordon network).",
            ),
            &["u_curves", "v_curves", "thickness"],
            &["shape"],
        ),
        DockSection::Surfaces,
        "",
        1,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "surface_extrude",
                "extrude",
                "Surface",
                "Surface Extrude",
                "Extrudes an open or closed curve into an uncapped open B-rep sheet surface.",
            ),
            &["profile", "distance"],
            &["shape"],
        ),
        DockSection::Surfaces,
        "",
        4,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "surface_revolve",
                "revolve",
                "Surface",
                "Surface Revolve",
                "Revolves an open or closed curve around an axis into an uncapped open B-rep sheet surface.",
            ),
            &["profile", "axis", "angle"],
            &["shape"],
        ),
        DockSection::Surfaces,
        "",
        5,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "surface_sweep",
                "sweep",
                "Surface",
                "Surface Sweep",
                "Sweeps an open or closed profile along a 3D path curve with twist and scale into an open B-rep sheet.",
            ),
            &["profile", "path", "twist", "scale"],
            &["shape"],
        ),
        DockSection::Surfaces,
        "",
        6,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "surface_trim",
                "split",
                "Surface",
                "Trim Surface",
                "Trims a sheet or solid using a curve, datum plane, or intersecting body.",
            ),
            &["shape", "tool"],
            &["shape"],
        ),
        DockSection::SurfaceEdit,
        "",
        0,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "surface_untrim",
                "patch",
                "Surface",
                "Untrim Surface",
                "Copies the selected faces as surfaces: the whole surface under each, its outline, or its outline and holes.",
            ),
            &["shape"],
            &["shape"],
        ),
        DockSection::SurfaceEdit,
        "",
        1,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "surface_extend",
                "offsetfaces",
                "Surface",
                "Extend Surface",
                "Extends free boundary edges of an open sheet tangentially or with curvature continuity.",
            ),
            &["shape", "distance"],
            &["shape"],
        ),
        DockSection::SurfaceEdit,
        "",
        2,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "delete_face",
                "shell",
                "Surface",
                "Delete Face",
                "Removes selected faces from a solid (opening it into a sheet) or heals/caps the opening.",
            ),
            &["shape"],
            &["shape"],
        ),
        DockSection::SurfaceEdit,
        "",
        3,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "replace_face",
                "patch",
                "Surface",
                "Replace Face",
                "Replaces selected solid faces with a freeform surface body or datum plane.",
            ),
            &["shape", "surface"],
            &["shape"],
        ),
        DockSection::SurfaceEdit,
        "",
        4,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "variable_fillet",
                "fillet",
                "Modify",
                "Variable / G2 Fillet",
                "Applies variable-radius, chordal-width, G2 smooth, or face-to-face fillets along selected edges.",
            ),
            &["shape", "startRadius", "endRadius", "midRadius"],
            &["shape"],
        ),
        DockSection::Modify,
        "",
        5,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "intersection_curve",
                "projectcurve",
                "Curve",
                "Intersection Curve",
                "Finds the exact curves where two bodies meet, or the outline where a plane cuts a body.",
            ),
            &["a", "b"],
            &["sketch"],
        ),
        DockSection::Curves,
        "",
        1,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "extract_curve",
                "projectcurve",
                "Curve",
                "Extract Edge / Isocurve",
                "Extracts live 3D curves from B-rep edges or U/V surface isocurves.",
            ),
            &["shape", "param"],
            &["sketch"],
        ),
        DockSection::Curves,
        "",
        2,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "blend_curve",
                "spline",
                "Curve",
                "Blend / Bridge Curve",
                "Connects two curves smoothly with G1 tangent or G2 curvature continuity.",
            ),
            &["a", "b", "tension"],
            &["sketch"],
        ),
        DockSection::Curves,
        "",
        3,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "join_curves",
                "joincurves",
                "Curve",
                "Join Curves",
                "Joins touching curves into one path, or into an outline when they close.",
            ),
            &["curves", "gap"],
            &["sketch"],
        ),
        DockSection::Curves,
        "",
        4,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "blend_surface",
                "blendsurface",
                "Surface",
                "Blend Surface",
                "Bridges the edges of two surfaces or solids with a smooth surface.",
            ),
            &["a", "b", "tension"],
            &["shape"],
        ),
        DockSection::Surfaces,
        "",
        7,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "text_3d",
                "sketch",
                "Create",
                "3D Text",
                "Generates vector 2D text profiles or extruded 3D solid lettering.",
            ),
            &["plane", "height", "depth"],
            &["shape"],
        ),
        DockSection::Create,
        "Solids",
        1,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "wrap_surface",
                "projectcurve",
                "Modify",
                "Wrap / Emboss on Surface",
                "Wraps a 2D sketch or text onto a cylindrical or curved surface to emboss, deboss, or scribe.",
            ),
            &["shape", "profile", "depth"],
            &["shape"],
        ),
        DockSection::SurfaceEdit,
        "",
        5,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "thread",
                "helix",
                "Create",
                "Thread (ISO / UNC)",
                "Creates modeled helical or cosmetic ISO Metric and UNC internal or external threads.",
            ),
            &["shape", "diameter", "pitch", "length"],
            &["shape"],
        ),
        DockSection::HolesRibs,
        "",
        4,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "bom",
                "bom",
                "Output",
                "BOM / Cut List",
                "Aggregates assembly parts into a grouped Bill of Materials with quantities, stock bounding boxes, and mass, optionally exporting CSV or JSON.",
            ),
            &["shape", "density"],
            &["shape", "rows", "totalMass", "partCount"],
        ),
        DockSection::Io,
        "",
        3,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "drawing",
                "drawing",
                "Output",
                "2D Drawing",
                "Generates multi-view orthographic SVG engineering drawings with overall dimensions and a title block.",
            ),
            &["shape", "scale"],
            &["shape", "svg", "edgeCount"],
        ),
        DockSection::Io,
        "",
        4,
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
        DockSection::Assemble,
        "Joints",
        11,
        false,
        None,
    ),
    docked(
        with_section(
            with_ports(
                plain(
                    "exporter",
                    "export",
                    "Output",
                    "Export STEP",
                    "Writes the connected shape to a STEP file on disk.",
                ),
                &["shape"],
                &[],
            ),
            "OUTPUT FILE",
        ),
        DockSection::Io,
        "",
        2,
        false,
        None,
    ),
    docked(
        with_dock_label(
            with_card_label(
                with_section(plain("linkedpart", "linked", "Output", "Linkedpart", ""), "VALUES"),
                "Linked Part",
            ),
            "Linked Part",
        ),
        DockSection::Io,
        "",
        1,
        false,
        None,
    ),
    docked(
        plain("graph", "graph", "Graph", "Graph", ""),
        DockSection::Logic,
        "Graph",
        30,
        false,
        None,
    ),
    with_description(
        plain(
            "group",
            "group",
            "Graph",
            "Graph",
            "Graph with {count} child node(s), {inputs} input port(s) and {outputs} output port(s). It is flattened into the parent graph during evaluation.",
        ),
        DescriptionKind::GroupSummary,
    ),
    with_section(plain("groupinput", "box", "Interface", "Graph Input", ""), "GRAPH INTERFACE"),
    with_section(plain("groupoutput", "box", "Interface", "Graph Output", ""), "GRAPH INTERFACE"),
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
        "",
        0,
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
        "",
        1,
        false,
        None,
    ),
    docked(
        plain(
            "rigidbody",
            "box",
            "Physics",
            "Rigid Body",
            "Marks the incoming Part as a rigid body (dynamic, fixed, or kinematic) with density, friction, and collider shape.",
        ),
        DockSection::Animate,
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
        DockSection::Animate,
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
        DockSection::Animate,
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
        DockSection::Animate,
        "Physics",
        40,
        false,
        None,
    ),
    docked(
        plain(
            "optical_material",
            "look",
            "Optics",
            "Optical Material",
            "Assigns glass/mirror/diffuser optical properties (IOR, Abbe dispersion, absorption, roughness) while passing the cached B-Rep through.",
        ),
        DockSection::Analyse,
        "Optics",
        10,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "light_source",
                "point",
                "Optics",
                "Light Source",
                "Emits collimated, point, cone, or slit spectral ray bundles (Mono, RGB, or full 400-680 nm spectrum) into an optical simulation.",
            ),
            &["frame"],
            &["shape"],
        ),
        DockSection::Analyse,
        "Optics",
        20,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "optical_screen",
                "plane",
                "Optics",
                "Optical Screen",
                "Virtual optical sensor and lumia projection screen that captures GPU caustic irradiance maps and spot diagrams.",
            ),
            &["frame"],
            &["shape"],
        ),
        DockSection::Analyse,
        "Optics",
        30,
        false,
        None,
    ),
    docked(
        plain(
            "optical_sim",
            "clearance",
            "Optics",
            "Optical Sim",
            "Runs Rust + WGSL GPU spectral ray tracing over the mesh sidecar (Snell, Fresnel, TIR, dispersion) while passing exact B-Reps downstream.",
        ),
        DockSection::Analyse,
        "Optics",
        40,
        false,
        None,
    ),
    docked(
        plain(
            "look",
            "look",
            "Feature",
            "Look",
            "Applies a colour to every body in the incoming Part. The geometry is unchanged.",
        ),
        DockSection::Assemble,
        "Parts",
        2,
        false,
        None,
    ),
    docked(
        plain(
            "nodegroup",
            "nodegroup",
            "Organise",
            "Frame",
            "Wraps nodes inside a named, coloured visual frame on the canvas.",
        ),
        DockSection::Logic,
        "Graph",
        31,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "note",
                "note",
                "Organise",
                "Note",
                "A markdown note card on the canvas, for writing down how and why a graph was built. It never affects the result.",
            ),
            &[],
            &[],
        ),
        DockSection::Logic,
        "Graph",
        32,
        false,
        None,
    ),
    docked(
        plain(
            "parameters",
            "parameters",
            "Data",
            "Parameters",
            "Named key/value parameters (numbers, XY/XYZ/XYZW vectors, bools, text, lists) or loaded JSON config with one orange output port per key.",
        ),
        DockSection::Logic,
        "Values",
        0,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "vector",
                "vector",
                "Data",
                "Vector / Quat",
                "Packs, unpacks, and computes XY (Vec2), XYZ (Vec3), and XYZW (Quaternion) values — including Euler°/Axis-Angle to Quat, dot, cross, normalize, and slerp.",
            ),
            &["a", "b", "x", "y", "z", "w", "angle", "t"],
            &["vec", "x", "y", "z", "w"],
        ),
        DockSection::Logic,
        "Values",
        11,
        false,
        None,
    ),
    docked(
        with_ports(
            plain(
                "convert",
                "convert",
                "Data",
                "Convert / Swizzle",
                "Explicitly converts and swizzles values between **Float**, **Int**, **XY**, **XYZ**, and **XYZW** — e.g. `x`, `z`, `len`, `xzy`, `xxx`, `euler`.",
            ),
            &["value"],
            &["value"],
        ),
        DockSection::Logic,
        "Values",
        12,
        false,
        None,
    ),
    in_submenu(
        docked(
            with_ports(
                plain(
                    "valuelist",
                    "valuelist",
                    "Data",
                    "Value List",
                    "Holds an editable list or JSON array, or relays and previews an upstream list live.",
                ),
                &["list"],
                &["list"],
            ),
            DockSection::Logic,
            "Values",
            20,
            false,
            None,
        ),
        "List",
    ),
    in_submenu(
        docked(
            with_ports(
                plain(
                    "range",
                    "range",
                    "Data",
                    "Range",
                    "Generates a numeric list by count (linspace), step increment, or seeded random.",
                ),
                &["start", "end", "n", "seed"],
                &["list"],
            ),
            DockSection::Logic,
            "Values",
            21,
            false,
            None,
        ),
        "List",
    ),
    in_submenu(
        docked(
            with_ports(
                plain(
                    "listop",
                    "listtransform",
                    "Data",
                    "List Transform",
                    "Unary list transforms and reductions (reverse, flatten, graft, transpose, sort, unique, stats).",
                ),
                &["list"],
                &["list"],
            ),
            DockSection::Logic,
            "Values",
            22,
            false,
            None,
        ),
        "List",
    ),
    in_submenu(
        docked(
            with_ports(
                plain(
                    "liststep",
                    "liststep",
                    "Data",
                    "List Step",
                    "Single-parameter list operations (get item, shift, chunk, repeat, cull Nth, take, drop).",
                ),
                &["list", "n"],
                &["list"],
            ),
            DockSection::Logic,
            "Values",
            23,
            false,
            None,
        ),
        "List",
    ),
    in_submenu(
        docked(
            with_ports(
                plain(
                    "listslice",
                    "listslice",
                    "Data",
                    "List Slice",
                    "Extracts a sub-list by start + count or start + end.",
                ),
                &["list", "start", "end"],
                &["list"],
            ),
            DockSection::Logic,
            "Values",
            24,
            false,
            None,
        ),
        "List",
    ),
    in_submenu(
        docked(
            with_ports(
                plain(
                    "listcombine",
                    "listcombine",
                    "Data",
                    "List Combine",
                    "Combines two lists via join, zip, weave, or boolean mask filter.",
                ),
                &["a", "b"],
                &["list"],
            ),
            DockSection::Logic,
            "Values",
            25,
            false,
            None,
        ),
        "List",
    ),
    in_submenu(
        docked(
            with_ports(
                plain(
                    "listdispatch",
                    "listdispatch",
                    "Data",
                    "List Dispatch",
                    "Splits one list into two outputs (A and B) by boolean mask or split index.",
                ),
                &["list", "key"],
                &["a", "b"],
            ),
            DockSection::Logic,
            "Values",
            26,
            false,
            None,
        ),
        "List",
    ),
    in_submenu(
        docked(
            with_ports(
                plain(
                    "populate",
                    "populate",
                    "Data",
                    "Populate",
                    "Generates a deterministic 2D list of [x, y] points inside any wired boundary sketch (or fallback circle).",
                ),
                &["boundary", "count", "radius", "seed"],
                &["points"],
            ),
            DockSection::Logic,
            "Values",
            27,
            false,
            None,
        ),
        "List",
    ),
    docked(
        with_outputs(
            plain(
                "math",
                "maths",
                "Maths",
                "Math",
                "Evaluates a formula over wired numbers or nested lists.",
            ),
            &["value"],
        ),
        DockSection::Logic,
        "Values",
        10,
        false,
        None,
    ),
    docked(
        with_dock_label(
            plain(
                "script",
                "graph",
                "Script",
                "Script",
                "Generates or modifies geometry using a Rhai script and custom controls.",
            ),
            "New Script",
        ),
        DockSection::Logic,
        "Graph",
        40,
        false,
        None,
    ),
    // Legacy document node types: the canvas and inspector still resolve them so
    // an older file keeps its icon and title.
    with_section(plain("box", "box", "Node", "Box", ""), "VALUES"),
    with_section(plain("cylinder", "cylinder", "Node", "Cylinder", ""), "VALUES"),
    with_section(plain("cone", "cone", "Node", "Cone", ""), "VALUES"),
    with_section(plain("sphere", "sphere", "Node", "Sphere", ""), "VALUES"),
    with_section(plain("torus", "torus", "Node", "Torus", ""), "VALUES"),
    with_section(plain("wedge", "wedge", "Node", "Wedge", ""), "VALUES"),
];

/// Primitive kind icon keys and dock order. Labels remain in [`PRIMITIVE_TYPES`].
pub const PRIMITIVE_METADATA: &[PrimitiveMetadata] = &[
    PrimitiveMetadata { kind: "box", icon: "box", dock_order: 0, dock_label: "Box" },
    PrimitiveMetadata { kind: "sphere", icon: "sphere", dock_order: 1, dock_label: "Sphere" },
    PrimitiveMetadata { kind: "cylinder", icon: "cylinder", dock_order: 2, dock_label: "Cylinder" },
    PrimitiveMetadata { kind: "cone", icon: "cone", dock_order: 3, dock_label: "Cone" },
    PrimitiveMetadata { kind: "torus", icon: "torus", dock_order: 4, dock_label: "Torus" },
    PrimitiveMetadata { kind: "pyramid", icon: "pyramid", dock_order: 5, dock_label: "Pyramid" },
    PrimitiveMetadata { kind: "wedge", icon: "wedge", dock_order: 6, dock_label: "Wedge" },
    PrimitiveMetadata {
        kind: "partialSphere",
        icon: "sphere",
        dock_order: 7,
        dock_label: "Partial Sphere",
    },
    PrimitiveMetadata {
        kind: "partialTorus",
        icon: "torus",
        dock_order: 8,
        dock_label: "Partial Torus",
    },
];

const BOOLEAN_ICONS: &[(&str, &str)] = &[
    ("intersect", "intersection"),
    ("intersection", "intersection"),
    ("subtract-reverse", "subtract-reverse"),
    ("subtract-b-a", "subtract-reverse"),
    ("subtract", "subtract"),
    ("difference", "subtract"),
    ("subtract-a-b", "subtract"),
];

const BOOLEAN_DESCRIPTIONS: &[(&str, &str)] = &[
    ("subtract", "A minus B: removes the second shape from the first."),
    ("subtract-reverse", "B minus A: removes the first shape from the second."),
    ("intersect", "Shared volume of both input shapes."),
];

/// The metadata row for a node type.
#[must_use]
pub fn metadata(node_type: &str) -> Option<&'static NodeMetadata> {
    NODE_METADATA.iter().find(|metadata| metadata.node_type == node_type)
}

/// Every metadata row.
pub fn metadata_rows() -> impl Iterator<Item = &'static NodeMetadata> {
    NODE_METADATA.iter()
}

/// What a wire from an output port carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputPortKind {
    /// The node's Part, sketch or datum.
    Geometry,
    /// A face or edge query, read by the `faces`/`edges` input of a feature.
    Selection,
    /// Numbers, points, text or lists. It can drive any field and any data node.
    Data,
}

/// The output ports of `node_type`, in card order: the one port table for every
/// node whose ports do not depend on its values.
///
/// `None` for the nodes whose ports are stored in the document (`parameters`,
/// `script`, `group`, `graph` and the group markers) and for an unknown type.
#[must_use]
pub fn output_ports(node_type: &str) -> Option<&'static [&'static str]> {
    if matches!(
        node_type,
        "parameters"
            | "script"
            | "keyframe"
            | "motionplan"
            | "group"
            | "graph"
            | "groupinput"
            | "groupoutput"
    ) {
        return None;
    }
    let row = metadata(node_type)?;
    Some(row.output_ports.unwrap_or_else(|| {
        match crate::descriptor(node_type).map(|descriptor| descriptor.output) {
            Some(crate::ValueKind::Sketch) => &["sketch"],
            Some(crate::ValueKind::Plane) => &["plane"],
            Some(crate::ValueKind::Axis) => &["axis"],
            _ => &["shape"],
        }
    }))
}

/// What the output `port` of `node_type` carries, or `None` when that node type
/// has no such port (or its ports are stored in the document).
#[must_use]
pub fn output_port_kind(node_type: &str, port: &str) -> Option<OutputPortKind> {
    if !output_ports(node_type)?.contains(&port) {
        return None;
    }
    Some(match port {
        _ if crate::is_data_node(node_type) => OutputPortKind::Data,
        "shape" | "sketch" | "plane" | "axis" | "flat" => OutputPortKind::Geometry,
        "faces" | "edges" => OutputPortKind::Selection,
        _ => OutputPortKind::Data,
    })
}

/// The primitive-kind metadata for a `primitiveType` selector.
#[must_use]
pub fn primitive_metadata(kind: &str) -> Option<&'static PrimitiveMetadata> {
    PRIMITIVE_METADATA.iter().find(|metadata| metadata.kind == kind)
}

/// The label for a primitive kind, from the contract's label table.
#[must_use]
pub fn primitive_label(kind: &str) -> Option<&'static str> {
    PRIMITIVE_TYPES.iter().find(|(name, _)| *name == kind).map(|(_, label)| *label)
}

/// The icon key for a Boolean mode. Unknown modes use the Union icon, matching
/// the canvas's previous fallback.
#[must_use]
pub fn boolean_icon(mode: &str) -> &'static str {
    BOOLEAN_ICONS.iter().find(|(name, _)| *name == mode).map_or("union", |(_, icon)| *icon)
}

/// The description text for a Boolean mode. Unknown modes use Union's text.
#[must_use]
pub fn boolean_description(mode: &str) -> &'static str {
    BOOLEAN_DESCRIPTIONS
        .iter()
        .find(|(name, _)| *name == mode)
        .map_or("Combines both input shapes into one result.", |(_, text)| *text)
}

fn mode_or_primitive_description(node_type: &str, values: &Value) -> Option<&'static str> {
    let mode = values.get("mode").and_then(Value::as_str);
    match node_type {
        "axis" => match mode {
            Some("through-face") => Some(
                "Creates a construction axis along the centerline of a cylindrical or conical face.",
            ),
            Some("edge") => {
                Some("Creates a construction axis aligned to a selected straight edge.")
            }
            Some("two-planes") => {
                Some("Creates a construction axis along the intersection line of two datum planes.")
            }
            Some("two-points") => Some(
                "Creates a construction axis passing through two 3D points (origin -> point B).",
            ),
            _ => None,
        },
        "plane" => match mode {
            Some("face") => {
                Some("Creates a construction plane on or offset from a planar face or base plane.")
            }
            Some("tangent") => {
                Some("Creates a construction plane tangent to a curved face at an angle.")
            }
            Some("midplane") => {
                Some("Creates a construction plane centered halfway between two faces or planes.")
            }
            Some("along-path") => Some(
                "Creates a construction plane perpendicular to a curve or edge at parameter t.",
            ),
            _ => None,
        },
        "solid" | "primitive" => match values.get("primitiveType").and_then(Value::as_str) {
            Some("box") => Some("Creates an exact parametric rectangular box solid."),
            Some("cylinder") => Some("Creates an exact parametric cylinder solid."),
            Some("cone") => Some("Creates an exact parametric cone or frustum solid."),
            Some("sphere") => Some("Creates an exact parametric sphere solid."),
            Some("torus") => Some("Creates an exact parametric torus ring solid."),
            Some("wedge") => Some("Creates an exact parametric tapered wedge solid."),
            Some("pyramid") => Some("Creates an exact parametric square-base pyramid solid."),
            Some("partialSphere") => {
                Some("Creates an exact partial sphere solid between start and end angles.")
            }
            Some("partialTorus") => {
                Some("Creates an exact partial torus solid between start and end angles.")
            }
            _ => None,
        },
        _ => None,
    }
}

/// The description shown for a node, or `None` when the type has none.
///
/// Boolean and Group descriptions depend on the node's values; both are
/// resolved here from data so every UI reader shows the same text.
#[must_use]
pub fn description(node_type: &str, values: &Value) -> Option<String> {
    let metadata = metadata(node_type)?;
    match metadata.description_kind {
        DescriptionKind::Static => {
            if let Some(specific) = mode_or_primitive_description(node_type, values) {
                return Some(specific.to_owned());
            }
            (!metadata.description.is_empty()).then(|| metadata.description.to_owned())
        }
        DescriptionKind::BooleanMode => {
            let mode = resolve_choice(node_type, values, "mode")
                .unwrap_or_else(|| std::borrow::Cow::Borrowed("union"));
            Some(boolean_description(mode.as_ref()).to_owned())
        }
        DescriptionKind::GroupSummary => {
            let count = values.get("nodes").and_then(Value::as_array).map_or(0, |nodes| {
                nodes
                    .iter()
                    .filter(|node| {
                        !matches!(
                            node.get("type").and_then(Value::as_str),
                            Some("groupinput" | "groupoutput")
                        )
                    })
                    .count()
            });
            let inputs = values.get("inputs").and_then(Value::as_array).map_or(0, Vec::len);
            let outputs = values.get("outputs").and_then(Value::as_array).map_or(0, Vec::len);
            Some(
                metadata
                    .description
                    .replace("{count}", &count.to_string())
                    .replace("{inputs}", &inputs.to_string())
                    .replace("{outputs}", &outputs.to_string()),
            )
        }
    }
}

/// Accent palette hint for an on-card pill badge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardBadgeAccent {
    /// Warm data-flow accent (orange) for data / math / conversion nodes.
    Data,
    /// Primary geometry accent (blue) for modeling nodes.
    Geometry,
}

/// Optional on-card pill badge declared by a node's contract (for example
/// `convert` showing its active swizzle `.XZY` and output type `XYZ`).
///
/// The canvas renders any `CardBadge` generically without branching on node
/// types, so each node's contract owns what appears on its tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardBadge {
    pub primary: String,
    pub secondary: Option<String>,
    pub accent: CardBadgeAccent,
}

/// Resolve the optional on-card pill badge for `node_type` and its current
/// `values`, or `None` when the node should show its standard center icon.
#[must_use]
pub fn card_badge(node_type: &str, values: &Value) -> Option<CardBadge> {
    match node_type {
        "convert" => {
            let raw_swizzle = crate::resolve_text("convert", values, "swizzle")
                .unwrap_or(std::borrow::Cow::Borrowed("x"));
            let trimmed = raw_swizzle.trim().trim_start_matches('.');
            let primary = if trimmed.is_empty() {
                ".X".to_owned()
            } else {
                format!(".{}", trimmed.to_ascii_uppercase())
            };
            let target =
                match resolve_choice("convert", values, "targetType").as_deref().unwrap_or("float")
                {
                    "int" => "INT",
                    "xy" => "XY",
                    "xyz" => "XYZ",
                    "xyzw" => "XYZW",
                    _ => "FLOAT",
                };
            Some(CardBadge {
                primary,
                secondary: Some(target.to_owned()),
                accent: CardBadgeAccent::Data,
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convert_card_badge_formats_swizzle_and_target_type() {
        assert_eq!(
            card_badge("convert", &serde_json::json!({})),
            Some(CardBadge {
                primary: ".X".to_owned(),
                secondary: Some("FLOAT".to_owned()),
                accent: CardBadgeAccent::Data,
            })
        );
        assert_eq!(
            card_badge("convert", &serde_json::json!({"targetType": "xyz", "swizzle": "xzy"})),
            Some(CardBadge {
                primary: ".XZY".to_owned(),
                secondary: Some("XYZ".to_owned()),
                accent: CardBadgeAccent::Data,
            })
        );
        assert_eq!(
            card_badge("convert", &serde_json::json!({"targetType": "float", "swizzle": ".len"})),
            Some(CardBadge {
                primary: ".LEN".to_owned(),
                secondary: Some("FLOAT".to_owned()),
                accent: CardBadgeAccent::Data,
            })
        );
        assert_eq!(
            card_badge("convert", &serde_json::json!({"targetType": "xyzw", "swizzle": "euler"})),
            Some(CardBadge {
                primary: ".EULER".to_owned(),
                secondary: Some("XYZW".to_owned()),
                accent: CardBadgeAccent::Data,
            })
        );
        assert_eq!(card_badge("translate", &serde_json::json!({})), None);
    }

    /// Every contract node type has one metadata row. The engine has a
    /// companion test for its registry ids.
    #[test]
    fn every_contract_node_type_has_metadata() {
        for descriptor in crate::descriptors() {
            assert!(
                metadata(descriptor.node_type).is_some(),
                "contract node type {:?} has no metadata row",
                descriptor.node_type
            );
        }
    }

    /// Search and the docks only reach nodes through a mode's sections, so a
    /// section no mode shows would hide its nodes.
    #[test]
    fn every_docked_node_is_in_a_mode_and_no_section_is_empty() {
        for row in metadata_rows() {
            let Some(dock) = row.dock else { continue };
            assert!(DockSection::ALL.contains(&dock.section), "{} not in ALL", row.node_type);
            assert!(
                !(dock.split && dock.submenu.is_some()),
                "{} would nest a submenu inside a submenu",
                row.node_type
            );
            assert!(
                DockMode::first_showing(dock.section).is_some(),
                "{} is in {:?}, which no dock mode shows",
                row.node_type,
                dock.section
            );
        }
        for section in DockSection::ALL {
            assert!(
                metadata_rows().any(|row| row.dock.is_some_and(|dock| dock.section == section)),
                "{section:?} has no nodes"
            );
        }
    }

    #[test]
    fn dock_modes_share_leading_slots_and_never_repeat_a_section() {
        for mode in DockMode::ALL {
            let sections: Vec<DockSection> = mode.sections().collect();
            assert!(sections.starts_with(&DockSection::SHARED), "{mode:?} moves a shared button");
            let unique: std::collections::HashSet<_> = sections.iter().collect();
            assert_eq!(unique.len(), sections.len(), "{mode:?} repeats a section");
            assert_eq!(DockMode::from_key(mode.key()), Some(mode));
        }
        assert_eq!(DockMode::from_key(""), None);
    }

    #[test]
    fn metadata_rows_are_unique_and_complete() {
        let mut seen = std::collections::BTreeSet::new();
        for row in metadata_rows() {
            assert!(seen.insert(row.node_type), "duplicate metadata row {}", row.node_type);
            assert!(!row.icon.is_empty(), "{} has no icon key", row.node_type);
            assert!(!row.category.is_empty(), "{} has no category", row.node_type);
            assert!(!row.section_title().is_empty(), "{} has no section", row.node_type);
            assert!(!row.label.is_empty(), "{} has no label", row.node_type);
            assert!(!row.card_label.is_empty(), "{} has no card label", row.node_type);
            assert!(!row.dock_label.is_empty(), "{} has no dock label", row.node_type);
            if let Some(dock) = row.dock {
                let has_mode_choices =
                    crate::fields(row.node_type).unwrap_or(&[]).iter().any(|field| {
                        field.key == "mode" && matches!(field.kind, crate::FieldKind::Choice(_))
                    });
                assert!(
                    !dock.split || dock.primitive.is_some() || has_mode_choices,
                    "{} split dock entry has neither primitive nor mode choices",
                    row.node_type
                );
            }
        }
    }

    #[test]
    fn every_primitive_kind_has_metadata_and_a_label() {
        for (kind, label) in PRIMITIVE_TYPES {
            let metadata = primitive_metadata(kind)
                .unwrap_or_else(|| panic!("primitive {kind} has no metadata"));
            assert!(!metadata.icon.is_empty());
            assert!(!metadata.dock_label.is_empty());
            assert_eq!(primitive_label(kind), Some(*label));
        }
        let mut orders: Vec<u16> = PRIMITIVE_METADATA.iter().map(|row| row.dock_order).collect();
        orders.sort_unstable();
        orders.dedup();
        assert_eq!(orders.len(), PRIMITIVE_METADATA.len(), "duplicate primitive dock order");
    }

    #[test]
    fn descriptions_keep_the_value_selected_text() {
        let union = serde_json::json!({});
        assert_eq!(
            description("boolean", &union).as_deref(),
            Some("Combines both input shapes into one result."),
        );
        assert_eq!(
            description("boolean", &serde_json::json!({"mode": "subtract"})).as_deref(),
            Some("A minus B: removes the second shape from the first."),
        );
        assert_eq!(
            description("boolean", &serde_json::json!({"mode": "subtract-reverse"})).as_deref(),
            Some("B minus A: removes the first shape from the second."),
        );
        assert_eq!(
            description("fuse", &serde_json::json!({"op": "intersect"})).as_deref(),
            Some("Shared volume of both input shapes."),
        );
        let group = serde_json::json!({
            "nodes": [{"type": "box"}, {"type": "groupinput"}],
            "inputs": [{"name": "in"}],
            "outputs": []
        });
        assert_eq!(
            description("group", &group).as_deref(),
            Some(
                "Graph with 1 child node(s), 1 input port(s) and 0 output port(s). It is flattened into the parent graph during evaluation."
            ),
        );
        assert_eq!(description("graph", &serde_json::json!({})), None);
        let script = metadata("script").expect("script metadata");
        assert_eq!(script.icon, "graph");
        assert_eq!(script.label, "Script");
        assert_eq!(script.card_label, "Script");
        assert_eq!(script.dock_label, "New Script");
        assert_eq!(script.category, "Script");
        assert_eq!(script.section_title(), "SCRIPT");
        assert_eq!(
            script.dock.map(|dock| (dock.section, dock.group, dock.order)),
            Some((DockSection::Logic, "Graph", 40))
        );
        assert!(description("script", &serde_json::json!({})).is_some());
    }

    #[test]
    fn output_ports_cover_every_node_with_fixed_ports() {
        let ports = |node_type: &str| output_ports(node_type).unwrap_or_default().join(" ");
        for (node_type, expected) in [
            (
                "measure",
                "shape mass volume area sizeX sizeY sizeZ minZ maxZ comX comY comZ bbox com",
            ),
            ("clearance", "shape collisions minDistance passed interfering"),
            ("point", "shape pos x y z"),
            ("time", "time phase frame"),
            ("wave", "value"),
            ("keyframe", ""),
            ("motionplan", ""),
            ("selectedges", "shape edges count"),
            ("selectfaces", "shape faces count"),
            ("sketch", "sketch"),
            ("projectcurve", "sketch"),
            ("spline", "sketch"),
            ("helix", "sketch"),
            ("plane", "plane"),
            ("axis", "axis"),
            ("frame", "plane"),
            ("exporter", ""),
            ("note", ""),
            ("linkedpart", "shape"),
            ("primitive", "shape"),
            ("valuelist", "list"),
            ("range", "list"),
            ("listop", "list"),
            ("liststep", "list"),
            ("listslice", "list"),
            ("listcombine", "list"),
            ("listdispatch", "a b"),
            ("math", "value"),
        ] {
            assert_eq!(ports(node_type), expected, "{node_type}");
        }
        for row in metadata_rows() {
            let stored = matches!(
                row.node_type,
                "parameters"
                    | "script"
                    | "keyframe"
                    | "motionplan"
                    | "group"
                    | "graph"
                    | "groupinput"
                    | "groupoutput"
            );
            assert_eq!(output_ports(row.node_type).is_none(), stored, "{}", row.node_type);
        }
    }

    #[test]
    fn output_ports_carry_geometry_a_selection_or_data() {
        for (node_type, port, kind) in [
            ("measure", "shape", Some(OutputPortKind::Geometry)),
            ("measure", "volume", Some(OutputPortKind::Data)),
            ("measure", "bbox", Some(OutputPortKind::Data)),
            ("measure", "vol", None),
            ("sheetmetal", "flat", Some(OutputPortKind::Geometry)),
            ("selectedges", "edges", Some(OutputPortKind::Selection)),
            ("selectedges", "count", Some(OutputPortKind::Data)),
            ("listdispatch", "a", Some(OutputPortKind::Data)),
            ("parameters", "width", None),
        ] {
            assert_eq!(output_port_kind(node_type, port), kind, "{node_type}.{port}");
        }
    }

    /// Every wire saved in `examples/` and `samples/` starts at a port of [`output_ports`], or
    /// at `shape`, the name every geometry output also answers to.
    #[test]
    fn saved_wires_start_at_contract_output_ports() {
        fn check(value: &Value, file: &std::path::Path, checked: &mut usize) {
            let Value::Object(object) = value else {
                if let Value::Array(items) = value {
                    items.iter().for_each(|item| check(item, file, checked));
                }
                return;
            };
            if let (Some(Value::Array(nodes)), Some(Value::Array(wires))) =
                (object.get("nodes"), object.get("connections"))
            {
                for wire in wires {
                    let source = nodes.iter().find(|node| node["id"] == wire["from"]);
                    let kind = source.and_then(|node| node["type"].as_str()).unwrap_or_default();
                    let port = wire["out"].as_str().unwrap_or("shape");
                    let Some(ports) = output_ports(kind) else { continue };
                    assert!(
                        ports.contains(&port) || port == "shape",
                        "{}: {kind}.{port} is not one of {ports:?}",
                        file.display()
                    );
                    *checked += 1;
                }
            }
            object.values().for_each(|item| check(item, file, checked));
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        if !root.join("examples").is_dir() {
            eprintln!("skipped: this checkout has no examples");
            return;
        }
        let mut checked = 0;
        for folder in ["examples", "samples"] {
            let Ok(entries) = std::fs::read_dir(root.join(folder)) else { continue };
            for path in entries.flatten().map(|entry| entry.path()) {
                if path.extension().is_some_and(|extension| extension == "nodecraft") {
                    let text = std::fs::read_to_string(&path).expect("read example");
                    check(&serde_json::from_str(&text).expect("example JSON"), &path, &mut checked);
                }
            }
        }
        assert!(checked > 100, "only {checked} saved wires checked");
    }

    #[test]
    fn pattern_and_sketch_metadata_ports_match_contract() {
        let populate = metadata("populate").expect("populate metadata");
        assert_eq!(populate.label, "Populate");
        assert_eq!(populate.category, "Data");
        assert_eq!(populate.input_ports, Some(&["boundary", "count", "radius", "seed"][..]));
        assert_eq!(populate.output_ports, Some(&["points"][..]));

        let pattern2d = metadata("pattern2d").expect("pattern2d metadata");
        assert_eq!(pattern2d.label, "Pattern 2D");
        assert_eq!(pattern2d.category, "Sketch");
        assert_eq!(
            pattern2d.input_ports,
            Some(
                &[
                    "boundary",
                    "plane",
                    "points",
                    "count",
                    "radius",
                    "inset",
                    "cornerRadius",
                    "seed"
                ][..]
            )
        );
        assert_eq!(pattern2d.output_ports, Some(&["sketch"][..]));

        let offsetcurve = metadata("offsetcurve").expect("offsetcurve metadata");
        assert_eq!(offsetcurve.label, "Offset Curve");
        assert_eq!(offsetcurve.category, "Sketch");
        assert_eq!(offsetcurve.input_ports, Some(&["profile", "distance", "cornerRadius"][..]));
        assert_eq!(offsetcurve.output_ports, Some(&["sketch"][..]));

        let sketch = metadata("sketch").expect("sketch metadata");
        assert_eq!(
            sketch.input_ports,
            Some(&["plane", "scaleX", "scaleY", "offsetX", "offsetY"][..])
        );
        assert_eq!(sketch.output_ports, Some(&["sketch"][..]));
    }
}
