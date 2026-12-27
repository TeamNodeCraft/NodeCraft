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
    Physics,
    Optics,
}

impl DockSection {
    /// Every section, shared ones first.
    pub const ALL: [Self; 17] = [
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
        Self::Physics,
        Self::Optics,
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
            Self::Physics => "Physics",
            Self::Optics => "Optics",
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
    Optics,
}

impl DockMode {
    pub const ALL: [Self; 5] =
        [Self::Cad, Self::Surfacing, Self::Fabrication, Self::Motion, Self::Optics];

    /// Stable key stored in the app settings.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Cad => "cad",
            Self::Surfacing => "surfacing",
            Self::Fabrication => "fabrication",
            Self::Motion => "motion",
            Self::Optics => "optics",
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
            Self::Optics => "OPT",
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cad => "CAD",
            Self::Surfacing => "Surfacing",
            Self::Fabrication => "Fabrication",
            Self::Motion => "Motion",
            Self::Optics => "Optics",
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
            Self::Motion => &[DockSection::Drivers, DockSection::Animate, DockSection::Physics],
            Self::Optics => &[DockSection::Optics],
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

pub(crate) const fn plain(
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

pub(crate) const fn with_ports(
    mut metadata: NodeMetadata,
    input_ports: &'static [&'static str],
    output_ports: &'static [&'static str],
) -> NodeMetadata {
    metadata.input_ports = Some(input_ports);
    metadata.output_ports = Some(output_ports);
    metadata
}

/// Output ports only, for a node whose inputs [`crate::descriptor`] (or its values) already names.
pub(crate) const fn with_outputs(
    mut metadata: NodeMetadata,
    output_ports: &'static [&'static str],
) -> NodeMetadata {
    metadata.output_ports = Some(output_ports);
    metadata
}

pub(crate) const fn with_section(
    mut metadata: NodeMetadata,
    section: &'static str,
) -> NodeMetadata {
    metadata.section = Some(section);
    metadata
}

pub(crate) const fn with_card_label(
    mut metadata: NodeMetadata,
    card_label: &'static str,
) -> NodeMetadata {
    metadata.card_label = card_label;
    metadata
}

pub(crate) const fn with_dock_label(
    mut metadata: NodeMetadata,
    dock_label: &'static str,
) -> NodeMetadata {
    metadata.dock_label = dock_label;
    metadata
}

pub(crate) const fn with_icon(mut metadata: NodeMetadata, icon_kind: IconKind) -> NodeMetadata {
    metadata.icon_kind = icon_kind;
    metadata
}

pub(crate) const fn with_description(
    mut metadata: NodeMetadata,
    description_kind: DescriptionKind,
) -> NodeMetadata {
    metadata.description_kind = description_kind;
    metadata
}

pub(crate) const fn docked(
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
pub(crate) const fn in_submenu(mut metadata: NodeMetadata, submenu: &'static str) -> NodeMetadata {
    if let Some(mut dock) = metadata.dock {
        dock.submenu = Some(submenu);
        metadata.dock = Some(dock);
    }
    metadata
}

/// The one node-type metadata table, assembled at compile time from
/// `crate::nodes::*` domain modules.
pub const NODE_METADATA: &[NodeMetadata] = crate::nodes::ALL;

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
    fn dock_taxonomy_places_motion_physics_optics_and_assemble_nodes() {
        assert_eq!(DockSection::ALL.len(), 17);
        assert_eq!(DockSection::SHARED.len(), 7);
        assert_eq!(DockSection::Assemble.label(), "Assemble");
        assert_eq!(DockSection::Physics.label(), "Physics");
        assert_eq!(DockSection::Optics.label(), "Optics");

        assert_eq!(
            DockMode::ALL,
            [
                DockMode::Cad,
                DockMode::Surfacing,
                DockMode::Fabrication,
                DockMode::Motion,
                DockMode::Optics,
            ]
        );
        assert_eq!(DockMode::Optics.key(), "optics");
        assert_eq!(DockMode::Optics.badge(), "OPT");
        assert_eq!(DockMode::Optics.label(), "Optics");
        assert_eq!(
            DockMode::Motion.own_sections(),
            &[DockSection::Drivers, DockSection::Animate, DockSection::Physics]
        );
        assert_eq!(DockMode::Optics.own_sections(), &[DockSection::Optics]);

        let placement = |node_type: &str| {
            let dock = metadata(node_type).and_then(|row| row.dock).expect(node_type);
            (dock.section, dock.group, dock.order)
        };
        assert_eq!(placement("joint"), (DockSection::Animate, "Joints", 0));
        assert_eq!(placement("ik"), (DockSection::Animate, "Joints", 1));
        assert_eq!(placement("sceneTransform"), (DockSection::Animate, "Animate", 10));
        assert_eq!(placement("animjoint"), (DockSection::Animate, "Animate", 11));

        assert_eq!(placement("rigidbody"), (DockSection::Physics, "Physics", 10));
        assert_eq!(placement("physics"), (DockSection::Physics, "Physics", 20));
        assert_eq!(placement("simcheck"), (DockSection::Physics, "Physics", 30));
        assert_eq!(placement("motionplan"), (DockSection::Physics, "Physics", 40));

        assert_eq!(placement("part"), (DockSection::Assemble, "Parts", 0));
        assert_eq!(placement("combine"), (DockSection::Assemble, "Parts", 1));
        assert_eq!(placement("look"), (DockSection::Assemble, "Parts", 2));
        assert_eq!(placement("graph"), (DockSection::Assemble, "Graph", 10));
        assert_eq!(placement("nodegroup"), (DockSection::Assemble, "Graph", 11));
        assert_eq!(placement("note"), (DockSection::Assemble, "Graph", 12));
        assert_eq!(placement("script"), (DockSection::Logic, "Graph", 40));

        assert_eq!(placement("optical_material"), (DockSection::Optics, "Optics", 10));
        assert_eq!(placement("light_source"), (DockSection::Optics, "Optics", 20));
        assert_eq!(placement("optical_screen"), (DockSection::Optics, "Optics", 30));
        assert_eq!(placement("optical_sim"), (DockSection::Optics, "Optics", 40));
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
        assert!(description("graph", &serde_json::json!({})).is_some());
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
    fn every_docked_node_has_a_non_empty_description() {
        for meta in metadata_rows() {
            if meta.dock.is_none() {
                continue;
            }
            let text = description(meta.node_type, &serde_json::json!({}))
                .unwrap_or_else(|| panic!("docked node {:?} has no description", meta.node_type));
            assert!(
                text.trim().len() >= 15,
                "docked node {:?} description is too short ({} chars): {:?}",
                meta.node_type,
                text.trim().len(),
                text
            );
        }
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
