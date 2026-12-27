//! Input / Output dock nodes: CAD import, linked parts, STEP export, BOM/cut list, and 2D drawings.

use crate::metadata::{
    DockSection, NodeMetadata, docked, plain, with_card_label, with_dock_label, with_outputs,
    with_ports, with_section,
};

pub(crate) const NODES: &[NodeMetadata] = &[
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
        with_outputs(
            with_dock_label(
                with_card_label(
                    with_section(
                        plain(
                            "linkedpart",
                            "linked",
                            "Output",
                            "Linkedpart",
                            "Links an external .nodecraft file into this graph as a reusable part, staying in sync when the source file changes.",
                        ),
                        "VALUES",
                    ),
                    "Linked Part",
                ),
                "Linked Part",
            ),
            &["shape"],
        ),
        DockSection::Io,
        "",
        1,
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
];
