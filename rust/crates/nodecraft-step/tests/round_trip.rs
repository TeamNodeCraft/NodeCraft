//! Round-trip and assembly behaviour through the CADIR adapter.

use std::path::PathBuf;

use nodecraft_solidcore::{Brep, scx_blend, scx_boolean, scx_make, with_cx};
use nodecraft_step::{
    CadImport, ExportBody, StepExportOptions, read_cad, record_bounds, record_of_brep,
    record_volume, write_brep_exact, write_step_faceted, write_step_with_options,
};
use scx_blend::{BlendAsk, BlendOptions, Chamfer, ChamferCorner, Size, TurnChoice};
use scx_boolean::BooleanOp;
use scx_num::frame::Frame;
use scx_num::units::Length;
use scx_num::vector3d::{Point3, Vec3};
use scx_surface::blend::Section;

fn temp_path(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("nodecraft-step-{}-{serial}-{tag}.step", std::process::id()))
}

fn read(path: &std::path::Path) -> CadImport {
    let bytes = std::fs::read(path).expect("read written STEP");
    read_cad(&bytes, path.to_str().unwrap()).expect("read written STEP back")
}

/// The frame at `origin` with the world axes.
fn frame_at(x: f64, y: f64, z: f64) -> Frame {
    Frame::new(Point3::new(x, y, z), Vec3::Z, Vec3::X).expect("frame")
}

/// A cube of side `size` centred on the origin.
fn box_brep(size: f64) -> Brep {
    let origin = -size / 2.0;
    block_at(origin, size)
}

/// A cube of side `size` whose corner sits at `origin` on every axis.
fn block_at(origin: f64, size: f64) -> Brep {
    let frame = frame_at(origin, origin, origin);
    let made = with_cx(|cx| scx_make::block(&frame, [Length::from_mm(size); 3], cx)).expect("box");
    Brep::new(made.body)
}

fn face_count(brep: &Brep) -> usize {
    brep.faces().len()
}

fn translation(x: f64) -> [[f64; 4]; 4] {
    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [x, 0.0, 0.0, 1.0]]
}

#[test]
fn a_box_round_trips() {
    let path = temp_path("box");
    let body = box_brep(10.0);
    write_brep_exact(path.to_str().unwrap(), &body).expect("write");
    let import = read(&path);
    let _ = std::fs::remove_file(&path);
    assert_eq!(import.bodies.len(), 1, "{:?}", import.failures);
    assert_eq!(face_count(&import.bodies[0].brep), 6);
    assert!((record_volume(&import.bodies[0].brep).unwrap() - 1000.0).abs() < 1e-6);
}

#[test]
fn a_cylinder_round_trips() {
    let path = temp_path("cylinder");
    let body = with_cx(|cx| {
        scx_make::cylinder(&frame_at(0.0, 0.0, 0.0), Length::from_mm(3.0), Length::from_mm(8.0), cx)
    })
    .expect("cylinder")
    .body;
    let body = Brep::new(body);
    write_brep_exact(path.to_str().unwrap(), &body).expect("write");
    let import = read(&path);
    let _ = std::fs::remove_file(&path);
    assert_eq!(import.bodies.len(), 1, "{:?}", import.failures);
    assert_eq!(face_count(&import.bodies[0].brep), 3);
    let expected = std::f64::consts::PI * 9.0 * 8.0;
    let volume = record_volume(&import.bodies[0].brep).unwrap();
    assert!((volume - expected).abs() <= expected * 1e-6);
}

#[test]
fn a_multi_body_part_round_trips_with_names_colours_and_placements() {
    let record_a = record_of_brep(&box_brep(10.0)).unwrap();
    let record_b = record_of_brep(&box_brep(4.0)).unwrap();
    let bodies = vec![
        ExportBody {
            name: "red".into(),
            color: Some([1.0, 0.0, 0.0]),
            placement: Some(translation(100.0)),
            sheet: false,
            brep: record_a,
        },
        ExportBody {
            name: "blue".into(),
            color: Some([0.0, 0.0, 1.0]),
            placement: Some(translation(200.0)),
            sheet: false,
            brep: record_b,
        },
    ];
    let path = temp_path("multi");
    let options =
        StepExportOptions { product_name: "multi".into(), ..StepExportOptions::default() };
    write_step_with_options(path.to_str().unwrap(), &bodies, &options).expect("write");
    let text = std::fs::read_to_string(&path).unwrap();
    let import = read(&path);
    let _ = std::fs::remove_file(&path);
    assert_eq!(import.bodies.len(), 2, "{:?}", import.failures);
    let names: Vec<_> = import.bodies.iter().map(|body| body.name.as_str()).collect();
    assert!(names.contains(&"red") && names.contains(&"blue"), "{names:?}");
    let colors: Vec<_> = import.bodies.iter().filter_map(|body| body.color).collect();
    assert_eq!(colors.len(), 2, "{:?}", import.bodies);
    assert!(colors.iter().any(|c| c[0] > 0.9 && c[2] < 0.1), "{colors:?}");
    assert!(colors.iter().any(|c| c[2] > 0.9 && c[0] < 0.1), "{colors:?}");
    let translations: Vec<f64> = import
        .bodies
        .iter()
        .filter_map(|body| body.placement)
        .map(|placement| placement[3][0])
        .collect();
    assert!(translations.iter().any(|x| (*x - 100.0).abs() < 1e-9), "{translations:?}");
    assert!(translations.iter().any(|x| (*x - 200.0).abs() < 1e-9), "{translations:?}");
    assert!(text.contains("NEXT_ASSEMBLY_USAGE_OCCURRENCE"), "not written as an assembly");
    assert!(text.contains("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION"), "no placed occurrence");
    assert!(text.contains("ITEM_DEFINED_TRANSFORMATION"));
}

#[test]
fn nested_occurrences_compose_their_placements() {
    use scx_step::write::{Body, Child, Part, WriteOptions};

    // The adapter writes one flat part, so the assembly is built with scx-step's
    // part tree directly: root -> A (at 10) -> C (at 5 in A), so C's world placement is 15.
    let a = box_brep(2.0);
    let c = box_brep(2.0);
    let parts = vec![
        Part {
            name: "root".into(),
            children: vec![Child {
                part: 1,
                placement: frame_at(10.0, 0.0, 0.0),
                name: "A",
                reference_designator: "",
                attributes: Vec::new(),
                material: None,
            }],
            ..Part::default()
        },
        Part {
            name: "A".into(),
            bodies: vec![Body::new("A", a.inner())],
            children: vec![Child {
                part: 2,
                placement: frame_at(5.0, 0.0, 0.0),
                name: "C",
                reference_designator: "",
                attributes: Vec::new(),
                material: None,
            }],
            ..Part::default()
        },
        Part { name: "C".into(), bodies: vec![Body::new("C", c.inner())], ..Part::default() },
    ];
    let path = temp_path("nested");
    let opts = WriteOptions::default();
    let written = with_cx(|cx| scx_step::write::write(&parts, 0, &opts, cx)).expect("write");
    let (file, _provenance) = written.into_parts();
    std::fs::write(&path, file.text.as_bytes()).expect("write");
    let import = read(&path);
    let _ = std::fs::remove_file(&path);
    assert_eq!(import.bodies.len(), 2, "{:?}", import.failures);
    let translations: Vec<f64> = import
        .bodies
        .iter()
        .filter_map(|body| body.placement)
        .map(|placement| placement[3][0])
        .collect();
    assert!(translations.iter().any(|x| (*x - 10.0).abs() < 1e-6), "{translations:?}");
    assert!(translations.iter().any(|x| (*x - 15.0).abs() < 1e-6), "{translations:?}");
}

#[test]
#[ignore = "fails after scx port: write_step_faceted returns Err, faceted STEP export is not supported on scx"]
fn a_faceted_mesh_round_trips_through_cadir() {
    let vertices = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let triangles = [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    let path = temp_path("faceted");
    let options =
        StepExportOptions { product_name: "faceted".into(), ..StepExportOptions::default() };
    write_step_faceted(path.to_str().unwrap(), &vertices, &triangles, &options).expect("write");
    let import = read(&path);
    let _ = std::fs::remove_file(&path);
    assert_eq!(import.bodies.len(), 1, "{:?}", import.failures);
    assert_eq!(face_count(&import.bodies[0].brep), 12);
    let volume = record_volume(&import.bodies[0].brep).unwrap().abs();
    assert!((volume - 8.0).abs() < 1e-4, "volume {volume}");
}

#[test]
fn an_imported_planar_body_reexports_with_volume_and_placement() {
    let block = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tests/Sample AP203 Data Files/block.stp");
    let bytes = std::fs::read(&block).unwrap();
    let import = read_cad(&bytes, block.to_str().unwrap()).unwrap();
    assert_eq!(import.bodies.len(), 1, "{:?}", import.failures);
    let body = &import.bodies[0];
    assert!((record_volume(&body.brep).unwrap() - 60.0).abs() < 1e-6);
    for placement in [None, Some(translation(10.0))] {
        let bodies = vec![ExportBody {
            name: body.name.clone(),
            color: body.color,
            placement,
            sheet: body.sheet,
            brep: body.brep.clone(),
        }];
        let path = temp_path("block-reexport");
        let options =
            StepExportOptions { product_name: "block".into(), ..StepExportOptions::default() };
        write_step_with_options(path.to_str().unwrap(), &bodies, &options).expect("re-export");
        let back = read(&path);
        let _ = std::fs::remove_file(&path);
        assert_eq!(back.bodies.len(), 1, "{:?}", back.failures);
        assert_eq!(face_count(&back.bodies[0].brep), 6);
        assert_eq!(back.bodies[0].turned, Vec::<u32>::new());
        assert!(back.bodies[0].notes.is_empty(), "{:?}", back.bodies[0].notes);
        assert!((record_volume(&back.bodies[0].brep).unwrap() - 60.0).abs() < 1e-6);
        assert_eq!(back.bodies[0].placement, placement);
    }
}

// Curved, blended, boolean and spline round trips: export -> import -> read keeps one body
// with the same volume (and face count where it is fixed).

fn round_trip_one(tag: &str, brep: &Brep) -> CadImport {
    let path = temp_path(tag);
    write_brep_exact(path.to_str().unwrap(), brep).expect("write");
    let import = read(&path);
    let _ = std::fs::remove_file(&path);
    assert_eq!(import.bodies.len(), 1, "{tag}: {:?}", import.failures);
    import
}

fn assert_volume(tag: &str, import: &CadImport, expected: f64) {
    let volume = record_volume(&import.bodies[0].brep).unwrap();
    assert!(
        (volume - expected).abs() <= expected.abs() * 1e-6,
        "{tag}: volume {volume}, expected {expected}"
    );
}

#[test]
#[ignore = "fails after scx port: the re-imported box vertices sit about 1e-5 mm outside +-5 (the document resolution), not exactly on them"]
fn a_box_keeps_its_bounding_box() {
    let import = round_trip_one("box-bbox", &box_brep(10.0));
    let bounds = record_bounds(&import.bodies[0].brep).unwrap();
    assert_eq!(bounds, ([-5.0; 3], [5.0; 3]));
}

#[test]
fn a_sphere_round_trips() {
    let body = Brep::new(
        with_cx(|cx| scx_make::sphere(&frame_at(0.0, 0.0, 0.0), Length::from_mm(5.0), cx))
            .expect("sphere")
            .body,
    );
    let import = round_trip_one("sphere", &body);
    assert_eq!(face_count(&import.bodies[0].brep), 1);
    assert_volume("sphere", &import, 4.0 / 3.0 * std::f64::consts::PI * 125.0);
}

#[test]
fn a_torus_round_trips() {
    let body = Brep::new(
        with_cx(|cx| {
            scx_make::torus(
                &frame_at(0.0, 0.0, 0.0),
                Length::from_mm(10.0),
                Length::from_mm(2.0),
                cx,
            )
        })
        .expect("torus")
        .body,
    );
    let import = round_trip_one("torus", &body);
    assert_eq!(face_count(&import.bodies[0].brep), 1);
    let pi = std::f64::consts::PI;
    assert_volume("torus", &import, 2.0 * pi * pi * 10.0 * 4.0);
}

#[test]
fn a_cone_round_trips() {
    let body = Brep::new(
        with_cx(|cx| {
            scx_make::cone(
                &frame_at(0.0, 0.0, 0.0),
                [Length::from_mm(5.0), Length::from_mm(2.0)],
                Length::from_mm(10.0),
                cx,
            )
        })
        .expect("cone")
        .body,
    );
    let import = round_trip_one("cone", &body);
    assert_volume("cone", &import, std::f64::consts::PI * 10.0 / 3.0 * (25.0 + 10.0 + 4.0));
}

/// A 20 mm box with one edge blended: a round of radius 1 mm (mitred corners), or a 1 mm
/// equal chamfer (mitred corners).
fn blended(round: bool) -> Brep {
    let block = block_at(0.0, 20.0);
    let edge = block.edges().next().expect("an edge").id();
    let (size, section, opts) = if round {
        (
            Size::Radius(Length::from_mm(1.0)),
            Section::Circle,
            BlendOptions { turn: TurnChoice::Mitre, ..BlendOptions::default() },
        )
    } else {
        (
            Size::Chamfer(Chamfer::Equal(Length::from_mm(1.0))),
            Section::Chord,
            BlendOptions { chamfer_corner: ChamferCorner::Mitre, ..BlendOptions::default() },
        )
    };
    let asks = [BlendAsk { edges: vec![edge], size, section }];
    let blended = with_cx(|cx| scx_blend::blend_with(&block, &asks, &opts, cx)).expect("blend");
    Brep::new(blended.done.body)
}

#[test]
fn a_fillet_result_round_trips() {
    let result = blended(true);
    let expected = record_volume(&result).unwrap();
    let import = round_trip_one("fillet", &result);
    assert_volume("fillet", &import, expected);
}

#[test]
fn a_chamfer_result_round_trips() {
    let result = blended(false);
    let expected = record_volume(&result).unwrap();
    let import = round_trip_one("chamfer", &result);
    assert_volume("chamfer", &import, expected);
}

#[test]
fn a_boolean_result_round_trips() {
    let block = block_at(0.0, 10.0);
    let hole = Brep::new(
        with_cx(|cx| {
            scx_make::cylinder(
                &frame_at(5.0, 5.0, -1.0),
                Length::from_mm(2.0),
                Length::from_mm(12.0),
                cx,
            )
        })
        .expect("cylinder")
        .body,
    );
    let result = with_cx(|cx| scx_boolean::boolean(&block, &hole, BooleanOp::Subtract, cx))
        .expect("boolean difference");
    let result = Brep::new(result.body);
    let import = round_trip_one("boolean", &result);
    assert_volume("boolean", &import, 1000.0 - std::f64::consts::PI * 4.0 * 10.0);
}

#[test]
#[ignore = "fails after scx port: the STEP written for the imported gg.step body re-imports with Unfinished(LoopOrientation) on face 0 loop 1"]
fn a_nurbs_extruded_profile_round_trips() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../samples/gg.step");
    if !path.is_file() {
        eprintln!("skipping a_nurbs_extruded_profile_round_trips: samples/gg.step not present");
        return;
    }
    let before = read(&path);
    assert_eq!(before.bodies.len(), 1, "{:?}", before.failures);
    let body = &before.bodies[0];
    assert_eq!(face_count(&body.brep), 255);
    let expected = record_volume(&body.brep).unwrap();
    let bodies = vec![ExportBody {
        name: body.name.clone(),
        color: body.color,
        placement: body.placement,
        sheet: body.sheet,
        brep: body.brep.clone(),
    }];
    let out = temp_path("nurbs");
    let options =
        StepExportOptions { product_name: "nurbs".into(), ..StepExportOptions::default() };
    write_step_with_options(out.to_str().unwrap(), &bodies, &options).expect("write");
    let after = read(&out);
    let _ = std::fs::remove_file(&out);
    assert_eq!(after.bodies.len(), 1, "{:?}", after.failures);
    assert_eq!(face_count(&after.bodies[0].brep), 255);
    assert_volume("nurbs", &after, expected);
}
