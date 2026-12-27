//! Assemble dock nodes: parts, appearance, reusable sub-graphs, frames, and notes.

use crate::metadata::{
    DescriptionKind, DockSection, NodeMetadata, docked, plain, with_description, with_ports,
    with_section,
};

pub(crate) const NODES: &[NodeMetadata] = &[
    // --- Parts ---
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
    // --- Graph & Canvas Organization ---
    docked(
        plain(
            "graph",
            "graph",
            "Graph",
            "Graph",
            "Packages a reusable sub-graph with its own exposed input and output ports, flattened into the parent graph during evaluation.",
        ),
        DockSection::Assemble,
        "Graph",
        10,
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
    with_section(
        plain(
            "groupinput",
            "box",
            "Interface",
            "Graph Input",
            "Defines the incoming interface ports exposed on the boundary of a reusable sub-graph.",
        ),
        "GRAPH INTERFACE",
    ),
    with_section(
        plain(
            "groupoutput",
            "box",
            "Interface",
            "Graph Output",
            "Defines the outgoing interface ports exposed on the boundary of a reusable sub-graph.",
        ),
        "GRAPH INTERFACE",
    ),
    docked(
        plain(
            "nodegroup",
            "nodegroup",
            "Organise",
            "Frame",
            "Wraps nodes inside a named, coloured visual frame on the canvas.",
        ),
        DockSection::Assemble,
        "Graph",
        11,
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
        DockSection::Assemble,
        "Graph",
        12,
        false,
        None,
    ),
];
