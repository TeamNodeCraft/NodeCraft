//! Fabrication dock nodes: holes & ribs, sheet metal & welding, and COTS hardware & gears.

use crate::metadata::{DockSection, NodeMetadata, docked, plain, with_ports};

pub(crate) const NODES: &[NodeMetadata] = &[
    // --- Holes & Ribs ---
    docked(
        plain(
            "hole",
            "hole",
            "Feature",
            "Hole",
            "Drills simple, counterbored, or countersunk holes into a solid at specified coordinates or sketch points.",
        ),
        DockSection::HolesRibs,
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
    // --- Sheet & Weld ---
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
    // --- Hardware & Gears ---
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
];
