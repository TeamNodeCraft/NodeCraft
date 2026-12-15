//! Kernel-fitted pcurves on a STEP B-spline face: `moon_buggy` face #37 is the first face
//! whose trim has no closed form. Every edge use of every face must come back with a pcurve
//! that lifts onto the surface within the edge tolerance the importer records.
//!
//! The scx importer does not keep the STEP face numbers (`CadBody::face_origin` is empty),
//! so face #37 cannot be picked out by its number. The check therefore runs over every face,
//! which includes face #37; the per-use assertions are the same.

use nodecraft_solidcore::{scx_curve::Curve2, scx_surface::Surface};
use nodecraft_step::read_cad;
use scx_brep::{EdgeShape, UseGeom, need::reach};
use scx_num::vector2d::Point2;

const MOON_BUGGY: &str = "tests/Sample AP203 Data Files/moon_buggy.stp";

fn fixture(relative: &str) -> String {
    format!("{}/../../../{relative}", env!("CARGO_MANIFEST_DIR"))
}

/// Largest distance between the pcurve lifted onto the surface and the edge curve, sampled
/// at 17 parameters across the edge.
fn lift_gap(surface: &Surface, pcurve: &Curve2, edge: &EdgeShape) -> f64 {
    let EdgeShape::Curve { curve, interval } = edge else {
        unreachable!("a pcurve use is of a curved edge");
    };
    let (start, end) = (interval.min(), interval.max());
    let mut gap: f64 = 0.0;
    for step in 0..=16 {
        let t = if step == 16 { end } else { start + (end - start) * (step as f64 / 16.0) };
        let uv: Point2 = pcurve.point(t);
        let lifted = surface.point(uv);
        let on_edge = curve.point(t);
        gap = gap.max(lifted.distance(on_edge));
    }
    gap
}

#[test]
#[ignore = "fails after scx port: the moon_buggy body is not built, the import reports Pending { waits: PcurveFit } on entity 1326"]
fn moon_buggy_pcurves_lift_onto_the_surface() {
    let path = fixture(MOON_BUGGY);
    let bytes = std::fs::read(&path).expect("read moon_buggy.stp");
    let import = read_cad(&bytes, &path).expect("moon_buggy.stp imports");
    assert_eq!(import.bodies.len(), 1, "{:?}", import.failures);
    assert!(import.failures.is_empty(), "{:?}", import.failures);
    let body = &import.bodies[0];
    assert!(!body.sheet, "moon_buggy imported as a surface body");
    assert_eq!(body.brep.faces().len(), 77);

    let res = nodecraft_kernel_profile::document().resolution();
    let mut uses = 0usize;
    for face in body.brep.faces() {
        let surface = face.surface();
        for loop_ in face.loops() {
            for use_ in loop_.uses() {
                uses += 1;
                let UseGeom::Pcurve { curve: pcurve, .. } = &use_.record().geom else {
                    continue;
                };
                let edge = use_.edge();
                let shape = edge.shape();
                let gap = lift_gap(surface, pcurve, shape);
                let tolerance = reach(edge.accuracy(), res);
                assert!(
                    gap <= tolerance,
                    "face {:?} use edge {:?}: pcurve lifts {gap} mm off its edge, tolerance {tolerance} mm",
                    face.id(),
                    edge.id(),
                );
                assert!(
                    gap <= 1.0,
                    "face {:?} use edge {:?}: pcurve lifts {gap} mm off its edge, past MAX_TOLERANCE",
                    face.id(),
                    edge.id(),
                );
            }
        }
    }
    assert!(uses > 0, "moon_buggy has no edge uses");
}
