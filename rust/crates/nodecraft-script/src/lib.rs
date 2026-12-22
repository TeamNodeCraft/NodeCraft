//! Sandboxed Rhai and PartDown 2 scripting runtimes backed by [`scx_host::ScxHost`].

pub mod script_partdown;
pub mod script_rhai;
pub mod scx_host;
pub mod scx_ops;
pub mod topo;

pub use nodecraft_solidcore::ScxSession as Kernel;

/// Small deterministic SplitMix64 generator for surface sampling.
pub struct ScatterRng(u64);

impl ScatterRng {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1_u64 << 53) as f64)
    }
}

#[cfg(test)]
pub(crate) fn scx_test_box(origin: [f64; 3], size: [f64; 3]) -> nodecraft_solidcore::Brep {
    use nodecraft_solidcore::scx_make;
    use nodecraft_solidcore::scx_num::frame::Frame;
    use nodecraft_solidcore::scx_num::units::Length;
    use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
    let frame = Frame::new(Point3::new(origin[0], origin[1], origin[2]), Vec3::Z, Vec3::X)
        .expect("box frame");
    let made =
        nodecraft_solidcore::with_cx(|cx| scx_make::block(&frame, size.map(Length::from_mm), cx))
            .expect("box block");
    nodecraft_solidcore::Brep::new(made.body)
}

#[cfg(test)]
pub(crate) fn scx_test_inside_out_box(
    origin: [f64; 3],
    size: [f64; 3],
) -> nodecraft_solidcore::Brep {
    let boxed = scx_test_box(origin, size);
    let mut draft = boxed.edit();
    let faces: Vec<_> = draft.faces().map(|face| face.id()).collect();
    for face in faces {
        draft.face_mut(face).expect("face").sides.swap(0, 1);
    }
    let (brep, _) =
        draft.finish_unoriented(&nodecraft_solidcore::default_document()).expect("inside-out body");
    nodecraft_solidcore::Brep::new(brep)
}
