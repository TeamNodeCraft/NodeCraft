//! Logic dock nodes: parameters, math, vectors/quaternions, conversions, list operations, and scripts.

use crate::metadata::{
    DockSection, NodeMetadata, docked, in_submenu, plain, with_dock_label, with_outputs, with_ports,
};

pub(crate) const NODES: &[NodeMetadata] = &[
    // --- Values ---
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
    // --- List submenu ---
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
    // --- Graph / Scripting ---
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
];
