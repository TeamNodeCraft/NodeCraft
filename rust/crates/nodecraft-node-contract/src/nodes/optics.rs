//! Optics dock nodes: optical materials, light sources, sensor screens, and GPU spectral ray tracing.

use crate::metadata::{DockSection, NodeMetadata, docked, plain, with_ports};

pub(crate) const NODES: &[NodeMetadata] = &[
    docked(
        plain(
            "optical_material",
            "look",
            "Optics",
            "Optical Material",
            "Assigns glass/mirror/diffuser optical properties (IOR, Abbe dispersion, absorption, roughness) while passing the cached B-Rep through.",
        ),
        DockSection::Optics,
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
        DockSection::Optics,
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
        DockSection::Optics,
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
        DockSection::Optics,
        "Optics",
        40,
        false,
        None,
    ),
];
