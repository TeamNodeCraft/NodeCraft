//! Create dock nodes: solids, sketches, profiles & curves, solid build ops, datums, and legacy primitive aliases.

use crate::metadata::{
    DockSection, IconKind, NodeMetadata, docked, in_submenu, plain, with_icon, with_ports,
    with_section,
};

pub(crate) const NODES: &[NodeMetadata] = &[
    // --- Solids ---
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
    // --- Sketch & Profiles / Curves ---
    docked(
        with_ports(
            plain(
                "sketch",
                "sketch",
                "Sketch",
                "Sketch",
                "Creates a 2D parametric sketch on a datum plane with constrained geometry and dimensions for downstream features.",
            ),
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
        plain(
            "voronoi",
            "pattern2d",
            "Sketch",
            "Pattern 2D",
            "Legacy alias for Pattern 2D. Generates a 2D Voronoi, hex, triangular, square, or radial cellular sketch clipped to a boundary profile.",
        ),
        &["boundary", "plane", "points", "count", "radius", "inset", "cornerRadius", "seed"],
        &["sketch"],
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
    in_submenu(
        docked(
            plain(
                "spline",
                "spline",
                "Curve",
                "Spline",
                "Creates a smooth 2D or 3D NURBS spline curve passing through or guided by control points.",
            ),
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
    // --- Build ---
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
            "sweep",
            "sweep",
            "Operation",
            "Sweep",
            "Sweeps a closed or open sketch profile along a 2D or 3D path curve.",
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
    // --- Datums ---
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
    // --- Legacy primitive aliases ---
    // Kept so older files continue to resolve their icons, titles, and descriptions.
    with_section(
        plain(
            "box",
            "box",
            "Node",
            "Box",
            "Legacy primitive node. Creates an exact parametric rectangular box solid.",
        ),
        "VALUES",
    ),
    with_section(
        plain(
            "cylinder",
            "cylinder",
            "Node",
            "Cylinder",
            "Legacy primitive node. Creates an exact parametric cylinder solid.",
        ),
        "VALUES",
    ),
    with_section(
        plain(
            "cone",
            "cone",
            "Node",
            "Cone",
            "Legacy primitive node. Creates an exact parametric cone or frustum solid.",
        ),
        "VALUES",
    ),
    with_section(
        plain(
            "sphere",
            "sphere",
            "Node",
            "Sphere",
            "Legacy primitive node. Creates an exact parametric sphere solid.",
        ),
        "VALUES",
    ),
    with_section(
        plain(
            "torus",
            "torus",
            "Node",
            "Torus",
            "Legacy primitive node. Creates an exact parametric torus ring solid.",
        ),
        "VALUES",
    ),
    with_section(
        plain(
            "wedge",
            "wedge",
            "Node",
            "Wedge",
            "Legacy primitive node. Creates an exact parametric tapered wedge solid.",
        ),
        "VALUES",
    ),
];
