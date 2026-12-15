//! Test-only fixtures: B-rep solids built with `scx-make`, the kernel-free replacement
//! for the retired `solidcore` primitive API.

use nodecraft_solidcore::scx_make;
use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::units::Length;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::{Brep, with_cx};

fn frame_at(origin: [f64; 3]) -> Frame {
    Frame::new(Point3::new(origin[0], origin[1], origin[2]), Vec3::Z, Vec3::X).expect("test frame")
}

/// Box with its minimum corner at `min` and the given edge lengths.
pub(crate) fn box_brep(min: [f64; 3], size: [f64; 3]) -> Brep {
    let frame = frame_at(min);
    let made = with_cx(|cx| scx_make::block(&frame, size.map(Length::from_mm), cx)).expect("box");
    Brep::new(made.body)
}

/// Sphere of `radius` centred on `centre`.
pub(crate) fn sphere_brep(centre: [f64; 3], radius: f64) -> Brep {
    let made = with_cx(|cx| scx_make::sphere(&frame_at(centre), Length::from_mm(radius), cx))
        .expect("sphere");
    Brep::new(made.body)
}

/// Cylinder on +Z with its base centre at `base`.
pub(crate) fn cylinder_brep(base: [f64; 3], radius: f64, height: f64) -> Brep {
    let made = with_cx(|cx| {
        scx_make::cylinder(&frame_at(base), Length::from_mm(radius), Length::from_mm(height), cx)
    })
    .expect("cylinder");
    Brep::new(made.body)
}

/// Cone on +Z with its base centre at `base`, base radius `base_radius` and top radius
/// `top_radius` (zero for an apex), `height` above the base.
pub(crate) fn cone_brep(base: [f64; 3], base_radius: f64, top_radius: f64, height: f64) -> Brep {
    let made = with_cx(|cx| {
        scx_make::cone(
            &frame_at(base),
            [Length::from_mm(base_radius), Length::from_mm(top_radius)],
            Length::from_mm(height),
            cx,
        )
    })
    .expect("cone");
    Brep::new(made.body)
}
