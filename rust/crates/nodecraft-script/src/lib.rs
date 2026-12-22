//! Sandboxed Rhai and PartDown 2 scripting runtimes backed by [`scx_host::ScxHost`].

pub mod script_partdown;
pub mod script_rhai;
pub mod scx_host;
pub mod scx_ops;
pub mod topo;

pub use nodecraft_solidcore::ScxSession as Kernel;

/// A live 3D curve or polyline emitted by a Rhai or PartDown script so a
/// `script` node can drive downstream surfacing, sweep, pipe, trim, or
/// curve-pattern nodes directly.
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptPath {
    pub points: Vec<[f64; 3]>,
    pub fit_points: Option<Vec<[f64; 3]>>,
}

/// Combined exact output of a Rhai or PartDown script: 3D bodies and/or live 3D paths.
#[derive(Debug)]
pub struct ScriptOutput {
    pub bodies: Vec<nodecraft_solidcore::SolidBody>,
    pub paths: Vec<ScriptPath>,
    pub warnings: Vec<String>,
}

/// Smoothly interpolate a 3D point sequence via centripetal Catmull-Rom splines
/// (open or closed). Returns the original polyline when fewer than 3 points are given.
#[must_use]
pub fn sample_catmull_rom_3d(
    pts: &[[f64; 3]],
    samples_per_seg: usize,
    closed: bool,
) -> Vec<[f64; 3]> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    if pts.len() == 2 {
        let mut out = pts.to_vec();
        if closed {
            out.push(pts[0]);
        }
        return out;
    }
    let steps = samples_per_seg.clamp(2, 64);
    let n = pts.len();
    let seg_count = if closed { n } else { n - 1 };
    let mut out = Vec::with_capacity(seg_count * steps + 1);
    let get = |idx: isize| -> [f64; 3] {
        if closed {
            pts[idx.rem_euclid(n as isize) as usize]
        } else if idx < 0 {
            [2.0 * pts[0][0] - pts[1][0], 2.0 * pts[0][1] - pts[1][1], 2.0 * pts[0][2] - pts[1][2]]
        } else if idx >= n as isize {
            [
                2.0 * pts[n - 1][0] - pts[n - 2][0],
                2.0 * pts[n - 1][1] - pts[n - 2][1],
                2.0 * pts[n - 1][2] - pts[n - 2][2],
            ]
        } else {
            pts[idx as usize]
        }
    };
    for i in 0..seg_count {
        let p0 = get(i as isize - 1);
        let p1 = get(i as isize);
        let p2 = get(i as isize + 1);
        let p3 = get(i as isize + 2);
        let start_s = if i == 0 { 0 } else { 1 };
        for s in start_s..=steps {
            let t = s as f64 / steps as f64;
            let t2 = t * t;
            let t3 = t2 * t;
            let mut pt = [0.0; 3];
            for k in 0..3 {
                pt[k] = 0.5
                    * ((2.0 * p1[k])
                        + (-p0[k] + p2[k]) * t
                        + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
                        + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3);
            }
            out.push(pt);
        }
    }
    out
}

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
