//! Boolean & Pattern dock nodes: CSG booleans, split, mirror, linear/circular/curve/point patterns, and scatter.

use crate::metadata::{
    DescriptionKind, DockSection, IconKind, NodeMetadata, docked, plain, with_card_label,
    with_description, with_icon, with_ports, with_section,
};

pub(crate) const NODES: &[NodeMetadata] = &[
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
    docked(
        plain(
            "mirror",
            "mirror",
            "Node",
            "Mirror",
            "Reflects the incoming shape across a world or datum plane.",
        ),
        DockSection::BooleanPattern,
        "",
        2,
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
        plain(
            "circularpattern",
            "circular-pattern",
            "Pattern",
            "Circular Pattern",
            "Repeats copies of a shape evenly around a world or datum axis.",
        ),
        DockSection::BooleanPattern,
        "",
        4,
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
        plain(
            "scatter",
            "scatter",
            "Generator",
            "Scatter",
            "Distributes copies of a shape across a seeded area.",
        ),
        DockSection::BooleanPattern,
        "",
        7,
        false,
        None,
    ),
];
