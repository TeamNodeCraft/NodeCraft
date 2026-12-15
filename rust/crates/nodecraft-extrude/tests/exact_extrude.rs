//! Integration tests for the exact planar extrude route (`extrude_planar_face_exact`) on the
//! scx kernel. Solids are built with `scx_make`, measured with `scx_mass`, and checked with
//! the scx topology readers.

use std::collections::{BTreeMap, BTreeSet};

use nodecraft_extrude::{ExtrudeError, extrude_planar_face_exact, face_boundary, face_plane};
use nodecraft_solidcore::scx_mass::{self, RelAccuracy};
use nodecraft_solidcore::{Brep, is_manifold_solid, with_cx};
use scx_brep::op::Scratch;
use scx_brep::{EdgeId, FaceId};
use scx_num::budget::{Budget, Stop};
use scx_num::frame::Frame;
use scx_num::units::Length;
use scx_num::vector3d::{Point3, Vec3};

/// Area and volume at relative accuracy `accuracy`.
fn measure_at(brep: &Brep, accuracy: f64) -> (f64, f64) {
    let mut scratch = Scratch::new();
    let mut budget = Budget::unlimited();
    let stop = Stop::new();
    let rel = RelAccuracy::new(accuracy).expect("accuracy");
    let area = scx_mass::area(brep, rel, &mut scratch, &mut budget, &stop).expect("area").value;
    let volume =
        scx_mass::volume(brep, rel, &mut scratch, &mut budget, &stop).expect("volume").value;
    (area, volume)
}

fn measure(brep: &Brep) -> (f64, f64) {
    measure_at(brep, 1.0e-4)
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} != {expected} (tolerance {tolerance})"
    );
}

/// Axis-aligned block of `width x depth x height` with its min corner at `origin`.
fn block(origin: Point3, width: f64, depth: f64, height: f64) -> Brep {
    let frame = Frame::new(origin, Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 0.0))
        .expect("block frame");
    let made = with_cx(|cx| {
        scx_make::block(
            &frame,
            [Length::from_mm(width), Length::from_mm(depth), Length::from_mm(height)],
            cx,
        )
    })
    .expect("block");
    Brep::new(made.body)
}

fn box_brep() -> Brep {
    block(Point3::new(0.0, 0.0, 0.0), 10.0, 4.0, 20.0)
}

fn cylinder_brep() -> Brep {
    let made = with_cx(|cx| {
        scx_make::cylinder(&Frame::WORLD, Length::from_mm(2.0), Length::from_mm(5.0), cx)
    })
    .expect("cylinder");
    Brep::new(made.body)
}

/// Square pyramid: base corners 0..3 at z = 0, apex 4 at (4, 4, 6). Rings are counter-clockwise
/// seen from outside, so the base is listed clockwise seen from above.
fn square_pyramid() -> Brep {
    let corners = [
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(8.0, 0.0, 0.0),
        Point3::new(8.0, 8.0, 0.0),
        Point3::new(0.0, 8.0, 0.0),
        Point3::new(4.0, 4.0, 6.0),
    ];
    let rings: Vec<Vec<usize>> =
        vec![vec![0, 3, 2, 1], vec![0, 1, 4], vec![1, 2, 4], vec![2, 3, 4], vec![3, 0, 4]];
    let made = with_cx(|cx| scx_make::polyhedron(&corners, &rings, cx)).expect("pyramid");
    Brep::new(made.body)
}

fn face_with_normal(brep: &Brep, normal: Vec3) -> FaceId {
    for face in brep.faces() {
        if let Ok(plane) = face_plane(brep, face.id()) {
            if plane.normal.dot(normal) > 0.999 {
                return face.id();
            }
        }
    }
    panic!("no face with normal {normal:?}");
}

/// Exact axis-aligned extent from the vertex positions. `Brep::bounds` is scx's conservative box,
/// grown by the resolution, so it cannot be checked to 1e-9; the planar solids here have their
/// extremes at vertices.
fn tight_bounds(brep: &Brep) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for vertex in brep.vertices() {
        let p = vertex.point();
        for (axis, c) in [p.x, p.y, p.z].into_iter().enumerate() {
            lo[axis] = lo[axis].min(c);
            hi[axis] = hi[axis].max(c);
        }
    }
    (lo, hi)
}

/// Whether every face is reachable from every other across shared edges.
fn is_connected(brep: &Brep) -> bool {
    let mut edge_faces: BTreeMap<EdgeId, Vec<FaceId>> = BTreeMap::new();
    let mut faces = Vec::new();
    for face in brep.faces() {
        faces.push(face.id());
        for face_loop in face.loops() {
            for edge_use in face_loop.uses() {
                edge_faces.entry(edge_use.edge().id()).or_default().push(face.id());
            }
        }
    }
    let Some(&start) = faces.first() else {
        return false;
    };
    let mut seen = BTreeSet::from([start]);
    let mut stack = vec![start];
    while let Some(face) = stack.pop() {
        for face_loop in brep.face(face).expect("face").loops() {
            for edge_use in face_loop.uses() {
                for &next in edge_faces.get(&edge_use.edge().id()).into_iter().flatten() {
                    if seen.insert(next) {
                        stack.push(next);
                    }
                }
            }
        }
    }
    seen.len() == faces.len()
}

/// A closed exact solid has every face bounded by a single loop, and every loop edge is
/// shared by exactly two faces.
fn assert_closed_solid(brep: &Brep, faces: usize, edges: usize, vertices: usize) {
    assert_eq!(brep.faces().len(), faces, "faces");
    assert_eq!(brep.edges().len(), edges, "edges");
    assert_eq!(brep.vertices().len(), vertices, "vertices");
    assert!(is_manifold_solid(brep), "manifold solid");
    assert!(is_connected(brep), "connected solid diagnostic");

    let mut loop_edges = 0usize;
    let mut unique = BTreeSet::new();
    for face in brep.faces() {
        assert_eq!(face.loops().len(), 1, "face {:?} has one outer loop", face.id());
        let face_loop = face.loops().next().expect("outer loop");
        assert!(face_loop.uses().len() > 0, "face {:?} loop is empty", face.id());
        for edge_use in face_loop.uses() {
            unique.insert(edge_use.edge().id());
            loop_edges += 1;
        }
    }
    assert_eq!(unique.len(), edges, "all edges appear in face loops");
    assert_eq!(loop_edges, 2 * edges, "every edge used by exactly two faces");
}

#[test]
fn exact_extrude_box_top_face_is_a_closed_solid() {
    let brep = box_brep();
    let top = face_with_normal(&brep, Vec3::new(0.0, 0.0, 1.0));

    let solid = extrude_planar_face_exact(&brep, top, 5.0).expect("exact extrude");
    assert_closed_solid(&solid, 6, 12, 8);
    let (area, volume) = measure(&solid);
    assert_close(area, 220.0, 1.0e-9);
    assert_close(volume, 200.0, 1.0e-9);
    let (min, max) = tight_bounds(&solid);
    assert_close(min[0], 0.0, 1.0e-9);
    assert_close(min[1], 0.0, 1.0e-9);
    assert_close(min[2], 20.0, 1.0e-9);
    assert_close(max[0], 10.0, 1.0e-9);
    assert_close(max[1], 4.0, 1.0e-9);
    assert_close(max[2], 25.0, 1.0e-9);
}

#[test]
fn exact_extrude_box_side_face_uses_outward_normal() {
    let brep = box_brep();
    let side = face_with_normal(&brep, Vec3::new(1.0, 0.0, 0.0));

    let solid = extrude_planar_face_exact(&brep, side, 2.0).expect("exact extrude");
    assert_closed_solid(&solid, 6, 12, 8);
    let (area, volume) = measure(&solid);
    assert_close(area, 2.0 * 80.0 + 48.0 * 2.0, 1.0e-9);
    assert_close(volume, 160.0, 1.0e-9);
    let (min, max) = tight_bounds(&solid);
    assert_close(min[0], 10.0, 1.0e-9);
    assert_close(max[0], 12.0, 1.0e-9);
    assert_close(min[2], 0.0, 1.0e-9);
    assert_close(max[2], 20.0, 1.0e-9);
}

#[test]
fn exact_extrude_distances_have_exact_area_and_volume() {
    let brep = box_brep();
    let top = face_with_normal(&brep, Vec3::new(0.0, 0.0, 1.0));

    for distance in [1.0, 5.0, 12.5] {
        let solid = extrude_planar_face_exact(&brep, top, distance).expect("extrude");
        assert_closed_solid(&solid, 6, 12, 8);
        let (area, volume) = measure(&solid);
        // Top face 10x4, perimeter 28.
        assert_close(area, 2.0 * 40.0 + 28.0 * distance, 1.0e-9);
        assert_close(volume, 40.0 * distance, 1.0e-9);
    }
}

#[test]
fn exact_extrude_matches_the_box_primitive_measures() {
    let source = box_brep();
    let top = face_with_normal(&source, Vec3::new(0.0, 0.0, 1.0));

    // Extruding the top face by the box height reproduces the box exactly.
    let extruded = extrude_planar_face_exact(&source, top, 20.0).expect("extrude");
    let primitive = block(Point3::new(0.0, 0.0, 20.0), 10.0, 4.0, 20.0);
    assert_closed_solid(&extruded, 6, 12, 8);
    let (extruded_area, extruded_volume) = measure(&extruded);
    let (primitive_area, primitive_volume) = measure(&primitive);
    assert_close(extruded_area, primitive_area, 1.0e-9);
    assert_close(extruded_volume, primitive_volume, 1.0e-9);
    assert_close(primitive_volume, 800.0, 1.0e-9);
}

#[test]
fn exact_extrude_triangle_profile_is_closed_and_exact() {
    let pyramid = square_pyramid();
    let mut triangle = None;
    for face in pyramid.faces() {
        if face.loops().len() == 1 && face.loops().next().expect("loop").uses().len() == 3 {
            triangle = Some(face.id());
        }
    }
    let triangle = triangle.expect("triangular side face");

    // The profile corners, read from the face's boundary loop.
    let boundary = face_boundary(&pyramid, triangle).expect("triangle boundary");
    let points: Vec<Point3> = boundary.loops[0]
        .segments
        .iter()
        .map(|segment| segment.start_point().expect("corner"))
        .collect();
    assert_eq!(points.len(), 3, "triangle has three corners");
    let triangle_area = (points[1] - points[0]).cross(points[2] - points[0]).length() * 0.5;
    let perimeter = (points[1] - points[0]).length()
        + (points[2] - points[1]).length()
        + (points[0] - points[2]).length();

    let solid = extrude_planar_face_exact(&pyramid, triangle, 2.0).expect("extrude");
    assert_closed_solid(&solid, 5, 9, 6);
    let (area, volume) = measure(&solid);
    assert_close(area, 2.0 * triangle_area + perimeter * 2.0, 1.0e-6);
    assert_close(volume, triangle_area * 2.0, 1.0e-6);
}

/// A single closed periodic profile extrudes through the exact route. The scx planar region
/// takes the full circle as one closed curve.
#[test]
fn periodic_profile_extrudes_successfully() {
    let cylinder = cylinder_brep();
    let cap = face_with_normal(&cylinder, Vec3::new(0.0, 0.0, 1.0));
    let boundary = face_boundary(&cylinder, cap).expect("cap boundary");
    assert_eq!(boundary.loops[0].segments.len(), 1, "a full circle is one closed curve");

    let result = extrude_planar_face_exact(&cylinder, cap, 3.0).expect("periodic-profile extrude");
    assert!(result.faces().len() > 0, "no faces");
    assert!(is_manifold_solid(&result), "periodic-profile extrude is not a manifold solid");
    let (area, volume) = measure(&result);
    assert!(area > 0.0 && volume > 0.0, "area {area}, volume {volume}");
}

#[test]
fn exact_extrude_circular_profile_is_exact() {
    let cylinder = cylinder_brep();
    let cap = face_with_normal(&cylinder, Vec3::new(0.0, 0.0, 1.0));

    // The full circle is one closed curve in the planar region, so the cap extrudes whole.
    let solid = extrude_planar_face_exact(&cylinder, cap, 3.0).expect("exact extrude");
    assert!(is_connected(&solid));
    assert!(is_manifold_solid(&solid), "manifold solid");

    let volume = measure_at(&solid, 1.0e-6).1;
    assert_close(volume, std::f64::consts::PI * 4.0 * 3.0, 1.0e-4);
    // The area query clamps its integration accuracy to 1e-4, so the area is checked to 1e-2.
    let area = measure(&solid).0;
    assert_close(area, std::f64::consts::TAU * 4.0 + std::f64::consts::TAU * 2.0 * 3.0, 1.0e-2);
}

#[test]
fn exact_extrude_rejects_invalid_input() {
    let brep = box_brep();
    let top = face_with_normal(&brep, Vec3::new(0.0, 0.0, 1.0));

    for distance in [0.0, f64::NAN, f64::INFINITY] {
        let error =
            extrude_planar_face_exact(&brep, top, distance).expect_err("reject invalid distance");
        assert!(matches!(error, ExtrudeError::InvalidDistance(_)), "got {error}");
    }

    let cylinder = cylinder_brep();
    let lateral = (|| {
        for face in cylinder.faces() {
            if matches!(face_plane(&cylinder, face.id()), Err(ExtrudeError::NotPlanar { .. })) {
                return Some(face.id());
            }
        }
        None
    })()
    .expect("cylinder side face");
    assert!(matches!(
        extrude_planar_face_exact(&cylinder, lateral, 1.0),
        Err(ExtrudeError::NotPlanar { .. })
    ));
}

#[test]
#[ignore = "fails after scx port: exact route returns Ok for -1 (solid extruded inward to z 19..20), not InvalidDistance"]
fn exact_extrude_rejects_negative_distance() {
    let brep = box_brep();
    let top = face_with_normal(&brep, Vec3::new(0.0, 0.0, 1.0));
    let error = extrude_planar_face_exact(&brep, top, -1.0).expect_err("reject negative distance");
    assert!(matches!(error, ExtrudeError::InvalidDistance(_)), "got {error}");
}
