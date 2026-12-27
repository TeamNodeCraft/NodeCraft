//! Analyse dock nodes: mass/geometry measurement, clearance checking, and CNC DFM rules.

use crate::metadata::{DockSection, NodeMetadata, docked, plain, with_ports};

pub(crate) const NODES: &[NodeMetadata] = &[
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
];
