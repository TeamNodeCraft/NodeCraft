//! Loft: sections in order from `bottom`, then every wire of `sections`, then `top`, with
//! optional `rails`. Two bodies into `bottom` and `top` are joined by the outlines of the flat
//! faces that look at each other.
//!
//! A point is the first or last section: a flat closed section lofts to it, as a cone.

use nodecraft_solidcore::SolidBody;

use crate::SketchOutput;
use crate::exact_curves::{CurveSpan, chains, point3, touching};
use crate::loft_run::{End, LoftRun, Section};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex, contract_number, contract_text};

use super::{BuiltinNode, InputSection, NodeView, PartEval, section_sketch};

/// Registered for the `loft` contract id.
pub(crate) struct Loft;

/// One wire of a loft: a body, or a section (a point included).
enum Wire {
    Body(std::sync::Arc<Part>),
    Section(Section),
}

/// The section a sketch wire is. A drawn profile with a record does not need its curves to be
/// one exact path to loft as a solid; a loose extra curve is then left alone.
fn drawn_section(sketch: &SketchOutput, from: &str) -> Result<Section, String> {
    let chain = sketch.exact_path(&format!("Loft section {from}"));
    match crate::sketch_record_section(sketch) {
        Some(record) => Ok(Section::Drawn { chain, record }),
        None => Ok(Section::Curve(chain?)),
    }
}

/// Classify one wire: a body, a sketch's curves, or a point (a part with a plane and nothing
/// else, which is what the Point node outputs).
fn wire_section(input: InputSection) -> Result<Wire, String> {
    let part = input.part?;
    if !part.bodies.is_empty() {
        return Ok(Wire::Body(part));
    }
    if let Some(sketch) = section_sketch(&part) {
        return drawn_section(&sketch, &input.from).map(Wire::Section);
    }
    if super::is_point_part(&part) {
        if let Some(plane) = part.datum_plane() {
            return Ok(Wire::Section(Section::Point(point3(plane.origin))));
        }
    }
    Err(format!("Loft section {} must be one sketch or spline curve, or a point", input.from))
}

/// One end shape from its contract choice.
fn end_choice(text: &str) -> Result<End, String> {
    match text {
        "free" => Ok(End::Free),
        "tangent" => Ok(End::Tangent),
        "curvature" => Ok(End::Curvature),
        other => Err(format!("unsupported loft end shape {other:?}")),
    }
}

impl BuiltinNode for Loft {
    fn node_types(&self) -> &'static [&'static str] {
        &["loft"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let mut wires = Vec::new();
        for port in nodecraft_node_contract::LOFT_SECTION_PORTS {
            for input in ctx.input_sections(port) {
                wires.push(wire_section(input)?);
            }
            if wires.is_empty() {
                return Err("Loft has no bottom section".into());
            }
        }
        if wires.len() < 2 {
            return Err("Loft has no top section".into());
        }
        let rails_in = ctx.input_sections("rails");

        let ruled = contract_number("loft", node.values, "ruled") >= 0.5;
        let ends = [
            end_choice(&contract_text("loft", node.values, "startContinuity"))?,
            end_choice(&contract_text("loft", node.values, "endContinuity"))?,
        ];
        let solid = contract_text("loft", node.values, "result") != "surface";
        let rails = rails_in
            .into_iter()
            .map(|input| {
                let from = input.from.clone();
                let part = input.part?;
                let sketch = section_sketch(&part)
                    .ok_or_else(|| format!("Loft rail {from} must be a sketch or spline curve"))?;
                sketch.exact_path(&format!("Loft rail {from}"))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let sections = sections_of(wires)?;
        let run = LoftRun { sections, rails, ruled, ends, solid };
        let result = ctx
            .execute_warned(ExactNodeTask::custom(move |kernel| {
                let out = run.run(kernel)?;
                Ok(TaskResult {
                    output: NodeOutput::Shape(SolidBody::new(out.brep)),
                    warnings: out.warnings,
                })
            }))
            .map_err(|error| format!("Loft: {error}"))?;
        if !result.warnings.is_empty() {
            ctx.warn(result.warnings);
        }
        let brep =
            result.output.into_brep().ok_or_else(|| "Loft task returned no shape".to_owned())?;
        Ok(Part::from_brep(brep))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        10
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
        // Loft is a generator over its sections: suppressing it turns it off.
        None
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(vec![node.id.to_owned()])
    }
}

/// The sections of the wires: all sketches and points, or two bodies, which are joined from the
/// top face of the bottom one to the bottom face of the top one.
fn sections_of(wires: Vec<Wire>) -> Result<Vec<Section>, String> {
    if let [Wire::Body(bottom), Wire::Body(top)] = wires.as_slice() {
        return Ok(vec![
            face_section(bottom, true).map_err(|error| format!("Loft bottom {error}"))?,
            face_section(top, false).map_err(|error| format!("Loft top {error}"))?,
        ]);
    }
    wires
        .into_iter()
        .map(|wire| match wire {
            Wire::Section(section) => Ok(section),
            Wire::Body(_) => Err("Loft sections must all be sketches, or be two bodies".into()),
        })
        .collect()
}

/// The outline of a body's highest flat face that looks up, or its lowest that looks down.
fn face_section(part: &Part, up: bool) -> Result<Section, String> {
    let solids = part.realized_solids()?;
    let [brep] = solids.as_slice() else {
        return Err(format!("needs exactly one body, got {}", solids.len()));
    };
    let way = if up { 1.0 } else { -1.0 };
    let face = brep
        .faces()
        .filter_map(|face| {
            let plane = nodecraft_extrude::face_plane(brep, face.id()).ok()?;
            (way * plane.normal.z > 0.5).then_some((way * plane.point.z, face))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, face)| face)
        .ok_or("body has no flat face towards the other")?;
    let outline = face.loops().next().ok_or("face has no outline")?;
    let spans = outline
        .uses()
        .map(|edge| {
            CurveSpan::of_edge(brep, edge.edge().id()).ok_or("face has an edge with no curve")
        })
        .collect::<Result<Vec<_>, _>>()?;
    chains(spans, touching())
        .into_iter()
        .next()
        .map(Section::Curve)
        .ok_or_else(|| "face has no outline".into())
}

/// The loft route: flat closed sections, points and their volumes, measured by hand.
#[cfg(test)]
mod route_tests {
    use super::*;
    use crate::nodes::testing::{self, area, body, circle, close, polygon, square};
    use nodecraft_solidcore::Brep;
    use std::sync::Arc;

    /// A point (the Point node's output) at height `z`.
    fn point_at(z: f64) -> Arc<Part> {
        let plane = nodecraft_exact::DatumPlane {
            origin: [0.0, 0.0, z],
            x: [1.0, 0.0, 0.0],
            y: [0.0, 1.0, 0.0],
            normal: [0.0, 0.0, 1.0],
        };
        Arc::new(Part::from_datum(nodecraft_exact::Datum::Plane(plane)))
    }

    /// Squares of 10, 20 and 10 at z 0, 10, 20, lofted ruled: two frustums, 2·(10/3)·700.
    #[test]
    fn ruled_three_sections_are_two_frustums() {
        let (a, b, c) = (square(10.0, 0.0), square(20.0, 10.0), square(10.0, 20.0));
        let made = testing::run(
            "loft",
            serde_json::json!({"ruled": 1.0}),
            &[("bottom", &a), ("sections", &b), ("top", &c)],
        );
        let solid = body(&made.part.expect("loft"));
        close(testing::volume(&solid), 4666.6666667, 1.0e-4);
    }

    /// Ruled sections of unlike shapes pair as they do two at a time: circle, square, circle is
    /// the circle-to-square loft twice.
    #[test]
    fn ruled_unlike_sections_are_the_two_section_lofts_stacked() {
        let ruled = serde_json::json!({"ruled": 1.0});
        let (low, middle, high) = (circle(5.0, 0.0), square(10.0, 10.0), circle(5.0, 20.0));
        let volume = |wires: &[(&str, &Arc<Part>)]| {
            let made = testing::run("loft", ruled.clone(), wires);
            testing::volume(&body(&made.part.expect("loft")))
        };
        let half = volume(&[("bottom", &low), ("top", &middle)]);
        let whole = volume(&[("bottom", &low), ("sections", &middle), ("top", &high)]);
        close(whole, 2.0 * half, 1.0e-3);
    }

    /// Circles set to one side by more than their size loft without a twist: every way of
    /// lofting them is the sheared cylinder of volume 25·π·height.
    #[test]
    fn circles_set_to_one_side_do_not_twist() {
        let at = |x: f64, z: f64| {
            let values = serde_json::json!({"pos": [x, 0.0, z]});
            let moved = testing::run("translate", values, &[("shape", &circle(5.0, 0.0))]);
            Arc::new(moved.part.expect("moved circle"))
        };
        let (low, middle, high) = (at(0.0, 0.0), at(12.0, 10.0), at(24.0, 20.0));
        let two = [("bottom", &low), ("top", &high)];
        let three = [("bottom", &low), ("sections", &middle), ("top", &high)];
        for ruled in [0.0, 1.0] {
            for wires in [&two[..], &three[..]] {
                for result in ["solid", "surface"] {
                    let values = serde_json::json!({"ruled": ruled, "result": result});
                    let mut part = testing::run("loft", values, wires).part.expect("loft");
                    if result == "surface" {
                        let sheet = Arc::new(part);
                        let closed =
                            testing::run("patch", serde_json::json!({}), &[("profile", &sheet)]);
                        part = closed.part.expect("closed");
                    }
                    let found = testing::volume(&body(&part));
                    let expected = 500.0 * std::f64::consts::PI;
                    assert!(
                        (found - expected).abs() < 1.0e-2,
                        "ruled {ruled}, {} sections, {result}: {found}, expected {expected}",
                        wires.len()
                    );
                }
            }
        }
    }

    /// An outline that runs back over itself, as an undercut tooth does, lofts as the shape it
    /// encloses, and extrudes as it too, with walls the display can mesh.
    #[test]
    fn an_outline_that_doubles_back_lofts_as_what_it_encloses() {
        // A 20 by 10 rectangle whose lower side runs out to 12, back to 6 and out again.
        let outline = [[0.0, 0.0], [12.0, 0.0], [6.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]];
        let at = |z: f64| polygon(&outline, true, z);
        let (low, high) = (at(0.0), at(4.0));
        let lofted =
            testing::run("loft", serde_json::json!({}), &[("bottom", &low), ("top", &high)]);
        let extruded =
            testing::run("extrude", serde_json::json!({"amount": 4.0}), &[("profile", &low)]);
        for made in [lofted, extruded] {
            let made = body(&made.part.expect("solid"));
            assert_eq!(made.faces().count(), 7);
            close(testing::volume(&made), 800.0, 1.0e-6);
            nodecraft_layers::plan_kernel(&made, 0.05, None).expect("it draws");
        }
    }

    /// The gear sample's outline doubles back at both sides of each of its 20 teeth. Its loft
    /// drew nothing: two walls lay on each other at every fold.
    #[test]
    fn the_gear_sample_lofts_to_a_body_that_draws() {
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../samples/gear.nodecraft");
        let text = std::fs::read_to_string(file).expect("sample");
        let project: serde_json::Value = serde_json::from_str(&text).expect("json");
        let nodes = project["root"]["nodes"].as_array().expect("nodes");
        let sketch = nodes.iter().find(|node| node["id"] == "sketch").expect("sketch");
        let low = testing::run("sketch", sketch["values"].clone(), &[]).part.expect("outline");
        let low = Arc::new(low);
        let up = testing::run("translate", serde_json::json!({"z": 4.0}), &[("shape", &low)]);
        let high = Arc::new(up.part.expect("moved"));
        let made = testing::run("loft", serde_json::json!({}), &[("bottom", &low), ("top", &high)]);
        let made = body(&made.part.expect("loft"));
        close(testing::volume(&made), 688.772_856 * 4.0, 1.0e-3);
        nodecraft_layers::plan_kernel(&made, 0.05, None).expect("it draws");
    }

    /// Any two of the section ports make a loft; one section alone says which is missing.
    #[test]
    fn a_loft_needs_a_bottom_and_one_more_section() {
        let (low, high) = (square(10.0, 0.0), square(10.0, 10.0));
        let run = |wires: &[(&str, &Arc<Part>)]| {
            testing::run("loft", serde_json::json!({"result": "surface"}), wires).part
        };
        for port in ["sections", "top"] {
            let made = body(&run(&[("bottom", &low), (port, &high)]).expect("two sections"));
            assert_eq!(made.faces().count(), 4, "{port}");
        }
        for (wires, missing) in [
            (&[("bottom", &low)][..], "no top section"),
            (&[("sections", &low), ("top", &high)][..], "no bottom section"),
        ] {
            let error = run(wires).err().expect("refused");
            assert!(error.contains(missing), "{error}");
        }
    }

    /// An outline that crosses itself, or whose corner lies on another of its sides, encloses
    /// no one shape, so Loft refuses it as Extrude does.
    #[test]
    fn an_outline_that_meets_itself_is_refused() {
        let crossing = [[0.0, 0.0], [10.0, 10.0], [10.0, 0.0], [0.0, 7.0]];
        let touching = [[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [10.0, 0.0], [0.0, 10.0]];
        for outline in [&crossing[..], &touching[..]] {
            let (low, high) = (polygon(outline, true, 0.0), polygon(outline, true, 4.0));
            let wires = [("bottom", &low), ("top", &high)];
            let lofted = testing::run("loft", serde_json::json!({}), &wires).part;
            let error = lofted.err().expect("refused");
            assert!(error.contains("not one clean shape"), "{error}");
            let values = serde_json::json!({"amount": 4.0});
            assert!(testing::run("extrude", values, &[("profile", &low)]).part.is_err());
        }
    }

    /// Two solids are joined by the faces that look at each other, however their edges run: a
    /// 40 square to a 20 square over 10 is the frustum of 28000/3.
    #[test]
    fn two_solids_join_by_their_facing_faces() {
        let block = |shape: serde_json::Value, z: f64| {
            let made = Arc::new(testing::run("primitive", shape, &[]).part.expect("block"));
            let values = serde_json::json!({"pos": [0.0, 0.0, z]});
            Arc::new(testing::run("translate", values, &[("shape", &made)]).part.expect("moved"))
        };
        let cube = |side: f64| serde_json::json!({"primitiveType": "box", "length": side, "width": side, "height": 10});
        let (low, high) = (block(cube(40.0), 0.0), block(cube(20.0), 20.0));
        // Blocks of one height 20 apart have 10 between them.
        for ruled in [0.0, 1.0] {
            let values = serde_json::json!({"ruled": ruled});
            let made = testing::run("loft", values, &[("bottom", &low), ("top", &high)]);
            let found = testing::volume(&body(&made.part.expect("loft")));
            close(found, 28000.0 / 3.0, 1.0e-6);
        }
    }

    /// The same through closed curves that are not flat.
    #[test]
    fn waved_rings_set_to_one_side_do_not_twist() {
        let ring = |x: f64, z: f64, wave: f64| {
            let points: Vec<[f64; 3]> = (0..=16)
                .map(|k| {
                    let turn = f64::from(k % 16) * std::f64::consts::TAU / 16.0;
                    [x + 5.0 * turn.cos(), 5.0 * turn.sin(), z + wave * (2.0 * turn).sin()]
                })
                .collect();
            testing::spline(&points)
        };
        let area_of = |shift: f64, wave: f64| {
            let (a, b) = (ring(0.0, 0.0, wave), ring(shift, 20.0, wave));
            let values = serde_json::json!({"result": "surface"});
            let made = testing::run("loft", values, &[("bottom", &a), ("top", &b)]);
            area(&body(&made.part.expect("ring loft")))
        };
        // A sheared tube is longer than the upright one, a twisted one pinches and is smaller.
        for wave in [0.0, 1.0] {
            let (upright, sheared) = (area_of(0.0, wave), area_of(24.0, wave));
            assert!(sheared > upright, "wave {wave}: {sheared} against {upright}");
        }
    }

    /// Ruled circles of 5, 10 and 5 at z 0, 10, 20 are two cone frustums, 2·(π·10/3)·175; as a
    /// surface, their walls alone, 2·π·15·√125.
    #[test]
    fn ruled_circles_are_cone_frustums() {
        let wires: [(&str, &Arc<Part>); 3] = [
            ("bottom", &circle(5.0, 0.0)),
            ("sections", &circle(10.0, 10.0)),
            ("top", &circle(5.0, 20.0)),
        ];
        let solid = testing::run("loft", serde_json::json!({"ruled": 1.0}), &wires);
        let pi = std::f64::consts::PI;
        close(testing::volume(&body(&solid.part.expect("solid"))), 3500.0 / 3.0 * pi, 1.0e-3);
        let walls =
            testing::run("loft", serde_json::json!({"ruled": 1.0, "result": "surface"}), &wires);
        close(area(&body(&walls.part.expect("walls"))), 30.0 * pi * 125f64.sqrt(), 1.0e-3);
    }

    /// The same three squares, not ruled: the half-width runs 5, 10, 5 along a smooth curve,
    /// so the volume is 4·∫(10 − u²/20)² du over u in [−10, 10] = 4·(1433⅓) = 5733⅓.
    #[test]
    fn smooth_three_sections_pass_through_the_middle() {
        let (a, b, c) = (square(10.0, 0.0), square(20.0, 10.0), square(10.0, 20.0));
        let made = testing::run(
            "loft",
            serde_json::json!({}),
            &[("bottom", &a), ("sections", &b), ("top", &c)],
        );
        let solid = body(&made.part.expect("loft"));
        close(testing::volume(&solid), 5733.3333333, 1.0e-3);
    }

    /// A circle of 5 at z 0 and a point at z 12: a cone of volume 25·π·12/3.
    #[test]
    fn circle_to_a_point_is_a_cone() {
        let circle5 = circle(5.0, 0.0);
        let made = testing::run(
            "loft",
            serde_json::json!({}),
            &[("bottom", &circle5), ("top", &point_at(12.0))],
        );
        close(
            testing::volume(&body(&made.part.expect("cone"))),
            25.0 * std::f64::consts::PI * 12.0 / 3.0,
            1.0e-4,
        );
    }

    /// The same cone with the point at the bottom: the loft runs the other way round.
    #[test]
    fn a_point_at_the_bottom_makes_the_same_cone() {
        let circle5 = circle(5.0, 12.0);
        let made = testing::run(
            "loft",
            serde_json::json!({}),
            &[("bottom", &point_at(0.0)), ("top", &circle5)],
        );
        close(
            testing::volume(&body(&made.part.expect("cone"))),
            25.0 * std::f64::consts::PI * 12.0 / 3.0,
            1.0e-4,
        );
    }

    /// Two equal squares as a surface: four faces and the area of the four walls, 800 mm².
    #[test]
    fn surface_result_is_the_open_walls() {
        let (a, b) = (square(10.0, 0.0), square(10.0, 20.0));
        let made = testing::run(
            "loft",
            serde_json::json!({"result": "surface"}),
            &[("bottom", &a), ("top", &b)],
        );
        let surface = body(&made.part.expect("surface"));
        assert_eq!(surface.faces().len(), 4);
        close(area(&surface), 800.0, 1.0e-3);
    }

    /// A circle of radius 5 at z 0 and another at z 20, joined by one straight rail through
    /// (5, 0, 0) and (5, 0, 20): a cylinder of volume 25·π·20.
    #[test]
    fn straight_rail_makes_a_cylinder() {
        let (bottom, top) = (circle(5.0, 0.0), circle(5.0, 20.0));
        let rail = testing::spline(&[[5.0, 0.0, 0.0], [5.0, 0.0, 10.0], [5.0, 0.0, 20.0]]);
        let made = testing::run(
            "loft",
            serde_json::json!({}),
            &[("bottom", &bottom), ("top", &top), ("rails", &rail)],
        );
        close(
            testing::volume(&body(&made.part.expect("rail loft"))),
            500.0 * std::f64::consts::PI,
            1.0e-3,
        );
    }

    /// The same sections with the rail bowed out through (8, 0, 10): the body is fatter.
    #[test]
    fn bowed_rail_bulges_the_loft() {
        let (bottom, top) = (circle(5.0, 0.0), circle(5.0, 20.0));
        let rail = testing::spline(&[[5.0, 0.0, 0.0], [8.0, 0.0, 10.0], [5.0, 0.0, 20.0]]);
        let made = testing::run(
            "loft",
            serde_json::json!({}),
            &[("bottom", &bottom), ("top", &top), ("rails", &rail)],
        );
        let solid = body(&made.part.expect("rail loft"));
        assert!(
            testing::volume(&solid) > 500.0 * std::f64::consts::PI,
            "{}",
            testing::volume(&solid)
        );
    }

    /// Three squares as a surface. Half-width w(z) = 10 − (z−10)²/20 runs along each corner's
    /// diagonal, so a side's area element is 2w·√(1 + w′²) dz. Four sides give
    /// 4·∫₀²⁰ 2w·√(1 + w′²) dz, which is integrated here by Simpson's rule.
    #[test]
    fn three_squares_make_a_surface_of_four_walls() {
        let (a, b, c) = (square(10.0, 0.0), square(20.0, 10.0), square(10.0, 20.0));
        let made = testing::run(
            "loft",
            serde_json::json!({"result": "surface"}),
            &[("bottom", &a), ("sections", &b), ("top", &c)],
        );
        let surface = body(&made.part.expect("surface"));
        assert_eq!(surface.faces().len(), 4);
        let steps = 2000;
        let h = 20.0 / steps as f64;
        let integrand = |z: f64| {
            let w = 10.0 - (z - 10.0).powi(2) / 20.0;
            let slope = -(z - 10.0) / 10.0;
            8.0 * w * (1.0 + slope * slope).sqrt()
        };
        let mut expected = integrand(0.0) + integrand(20.0);
        for i in 1..steps {
            let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
            expected += weight * integrand(i as f64 * h);
        }
        expected *= h / 3.0;
        close(area(&surface), expected, 1.0e-3 * expected);
    }

    /// Sections in wiring order: swapping the middle two (z 10 and z 20) folds the loft back
    /// on itself, so it is an error and not an inside-out body.
    #[test]
    fn wiring_order_of_middle_sections_is_respected() {
        let (a, b, c) = (square(10.0, 0.0), square(20.0, 10.0), square(10.0, 20.0));
        let in_order = testing::run(
            "loft",
            serde_json::json!({}),
            &[("bottom", &a), ("sections", &b), ("top", &c)],
        );
        let v_in = testing::volume(&body(&in_order.part.expect("in order")));
        close(v_in, 5733.3333333, 1.0e-3);
        let swapped = testing::run(
            "loft",
            serde_json::json!({}),
            &[("bottom", &a), ("sections", &c), ("top", &b)],
        );
        let error = swapped.part.expect_err("zigzag order");
        assert!(error.contains("fold back on themselves"), "{error}");
    }

    /// Sections wired top-down (z 20, 10, 0) are the same loft as bottom-up: the same volume.
    #[test]
    fn top_down_sections_give_the_same_body() {
        let (a, b, c) = (square(10.0, 20.0), square(20.0, 10.0), square(10.0, 0.0));
        let made = testing::run(
            "loft",
            serde_json::json!({}),
            &[("bottom", &a), ("sections", &b), ("top", &c)],
        );
        let solid = body(&made.part.expect("top-down loft"));
        assert!(testing::volume(&solid) > 0.0);
        close(testing::volume(&solid), 5733.3333333, 1.0e-3);
    }

    /// Two squares wired top-down (bottom at z 20, top at z 0): the same 2000 mm³ solid.
    #[test]
    fn two_sections_top_down_give_the_same_volume() {
        let (a, b) = (square(10.0, 20.0), square(10.0, 0.0));
        let made = testing::run("loft", serde_json::json!({}), &[("bottom", &a), ("top", &b)]);
        close(testing::volume(&body(&made.part.expect("top-down"))), 2000.0, 1.0e-6);
    }

    /// An open section and a closed one in one loft: the error names the open section.
    #[test]
    fn open_and_closed_sections_cannot_mix() {
        let (closed, open) =
            (square(10.0, 0.0), polygon(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]], false, 20.0));
        let made = testing::run(
            "loft",
            serde_json::json!({"result": "surface"}),
            &[("bottom", &closed), ("top", &open)],
        );
        let error = made.part.expect_err("mixed loft");
        assert!(error.contains("section 2 is open"), "{error}");
    }

    /// A point in the middle of the sections is refused.
    #[test]
    fn a_point_in_the_middle_is_refused() {
        let (a, c) = (square(10.0, 0.0), square(10.0, 20.0));
        let made = testing::run(
            "loft",
            serde_json::json!({}),
            &[("bottom", &a), ("sections", &point_at(10.0)), ("top", &c)],
        );
        let error = made.part.expect_err("point in the middle");
        assert!(error.contains("only be the first or the last"), "{error}");
    }

    /// Three open 3D splines make a surface through all three.
    #[test]
    fn three_open_splines_make_a_surface() {
        let a = testing::spline(&[[0.0, 0.0, 0.0], [5.0, 3.0, 0.0], [10.0, 0.0, 0.0]]);
        let b = testing::spline(&[[0.0, 0.0, 10.0], [5.0, 4.0, 10.0], [10.0, 0.0, 10.0]]);
        let c = testing::spline(&[[0.0, 0.0, 20.0], [5.0, 3.0, 20.0], [10.0, 0.0, 20.0]]);
        let made = testing::run(
            "loft",
            serde_json::json!({"result": "surface"}),
            &[("bottom", &a), ("sections", &b), ("top", &c)],
        );
        let surface = body(&made.part.expect("spline surface"));
        assert!(surface.faces().len() > 0);
    }

    /// A one-curve spline and a two-segment open polyline are sections with different curve
    /// counts: the surface runs through them as an open space.
    #[test]
    fn sections_with_different_curve_counts_make_a_surface() {
        let a = testing::spline(&[[0.0, 0.0, 0.0], [5.0, 3.0, 0.0], [10.0, 0.0, 0.0]]);
        let b = polygon(&[[0.0, 0.0], [5.0, 4.0], [10.0, 0.0]], false, 20.0);
        let made = testing::run(
            "loft",
            serde_json::json!({"result": "surface"}),
            &[("bottom", &a), ("top", &b)],
        );
        assert!(made.part.is_ok(), "{:?}", made.part.err());
    }

    /// Three circles as a surface of revolution: radius r(z) = 10 − (z−10)²/20, so the area is
    /// ∫₀²⁰ 2π·r·√(1 + r′²) dz, integrated here by Simpson's rule.
    #[test]
    fn three_circles_make_a_surface_of_revolution() {
        let (a, b, c) = (circle(5.0, 0.0), circle(10.0, 10.0), circle(5.0, 20.0));
        let made = testing::run(
            "loft",
            serde_json::json!({"result": "surface"}),
            &[("bottom", &a), ("sections", &b), ("top", &c)],
        );
        let surface = body(&made.part.expect("surface"));
        let steps = 2000;
        let h = 20.0 / steps as f64;
        let integrand = |z: f64| {
            let r = 10.0 - (z - 10.0).powi(2) / 20.0;
            let slope = -(z - 10.0) / 10.0;
            2.0 * std::f64::consts::PI * r * (1.0 + slope * slope).sqrt()
        };
        let mut expected = integrand(0.0) + integrand(20.0);
        for i in 1..steps {
            expected += if i % 2 == 1 { 4.0 } else { 2.0 } * integrand(i as f64 * h);
        }
        expected *= h / 3.0;
        close(area(&surface), expected, 1.0e-3 * expected);
    }

    /// Three open flat polylines make a surface through all three.
    #[test]
    fn three_open_flat_curves_make_a_surface() {
        let a = polygon(&[[0.0, 0.0], [5.0, 3.0], [10.0, 0.0]], false, 0.0);
        let b = polygon(&[[0.0, 0.0], [5.0, 4.0], [10.0, 0.0]], false, 10.0);
        let c = polygon(&[[0.0, 0.0], [5.0, 3.0], [10.0, 0.0]], false, 20.0);
        let made = testing::run(
            "loft",
            serde_json::json!({"result": "surface"}),
            &[("bottom", &a), ("sections", &b), ("top", &c)],
        );
        let surface = body(&made.part.expect("surface"));
        assert!(surface.faces().len() > 0);
    }

    /// Tangent ends change the solid, and a point cannot be made into a surface.
    #[test]
    fn tangent_ends_change_the_solid() {
        let (bottom, top) = (circle(5.0, 0.0), circle(10.0, 20.0));
        let free =
            testing::run("loft", serde_json::json!({}), &[("bottom", &bottom), ("top", &top)]);
        let tangent = testing::run(
            "loft",
            serde_json::json!({"startContinuity": "tangent", "endContinuity": "tangent"}),
            &[("bottom", &bottom), ("top", &top)],
        );
        let v_free = testing::volume(&body(&free.part.expect("free")));
        let v_tangent = testing::volume(&body(&tangent.part.expect("tangent")));
        assert!((v_free - v_tangent).abs() > 1.0e-3, "{v_free} vs {v_tangent}");
    }

    /// Two open polylines with a rail through their first points: a surface through both.
    #[test]
    fn open_sections_with_a_rail_make_a_surface() {
        let a = polygon(&[[0.0, 0.0], [5.0, 3.0], [10.0, 0.0]], false, 0.0);
        let b = polygon(&[[0.0, 0.0], [5.0, 4.0], [10.0, 0.0]], false, 20.0);
        let rail = testing::spline(&[[0.0, 0.0, 0.0], [0.0, 0.0, 10.0], [0.0, 0.0, 20.0]]);
        let made = testing::run(
            "loft",
            serde_json::json!({"result": "surface"}),
            &[("bottom", &a), ("top", &b), ("rails", &rail)],
        );
        let surface = body(&made.part.expect("rail surface"));
        assert!(surface.faces().len() > 0);
    }

    /// Open sections with Result solid cannot make a solid: a surface is made and it says so.
    #[test]
    fn open_sections_with_solid_warn_and_make_a_surface() {
        let a = polygon(&[[0.0, 0.0], [5.0, 3.0], [10.0, 0.0]], false, 0.0);
        let b = polygon(&[[0.0, 0.0], [5.0, 4.0], [10.0, 0.0]], false, 20.0);
        let made = testing::run("loft", serde_json::json!({}), &[("bottom", &a), ("top", &b)]);
        assert!(made.warnings.iter().any(|w| w.contains("make a surface")), "{:?}", made.warnings);
        let surface = body(&made.part.expect("surface"));
        // Each of the two polyline segments makes one wall.
        assert_eq!(surface.faces().len(), 2);
    }

    /// Volume of `brep` inside the box from `low` to `high`, found by intersecting with a box.
    fn volume_in_box(brep: &Brep, low: [f64; 3], high: [f64; 3]) -> f64 {
        let size = [high[0] - low[0], high[1] - low[1], high[2] - low[2]];
        let slab = body(&testing::block(low, size));
        match nodecraft_layers::boolean_breps_ops(
            brep,
            &slab,
            nodecraft_layers::BooleanOp::Intersect,
        ) {
            Ok(Some(part)) => testing::volume(&part),
            Ok(None) => 0.0,
            Err(error) => panic!("box intersection: {error}"),
        }
    }

    /// Radius of a body of revolution at height `z`, from the volume of a 0.02 slab through it.
    fn radius_at(brep: &Brep, z: f64) -> f64 {
        let (low, high) = (z - 0.01, z + 0.01);
        let volume = volume_in_box(brep, [-20.0, -20.0, low], [20.0, 20.0, high]);
        (volume / (std::f64::consts::PI * (high - low))).sqrt()
    }

    /// A circle of 5 at z 0 to a circle of 10 at z 20, both ends tangent: the wall is square to
    /// the section, so the radius at z 0.2 stays within 0.02 of 5 (the free end is 0.05 off).
    #[test]
    fn tangent_end_wall_is_square_to_the_section() {
        let (bottom, top) = (circle(5.0, 0.0), circle(10.0, 20.0));
        let tangent = testing::run(
            "loft",
            serde_json::json!({"startContinuity": "tangent", "endContinuity": "tangent"}),
            &[("bottom", &bottom), ("top", &top)],
        );
        let r_tangent = radius_at(&body(&tangent.part.expect("tangent")), 0.2);
        assert!((r_tangent - 5.0).abs() < 0.02, "tangent radius at z 0.2: {r_tangent}");
        let free =
            testing::run("loft", serde_json::json!({}), &[("bottom", &bottom), ("top", &top)]);
        let r_free = radius_at(&body(&free.part.expect("free")), 0.2);
        assert!((r_free - 5.0).abs() > 0.03, "free radius at z 0.2: {r_free}");
    }

    /// The same check with curvature (G2) ends.
    #[test]
    fn curvature_end_wall_is_square_to_the_section() {
        let (bottom, top) = (circle(5.0, 0.0), circle(10.0, 20.0));
        let curved = testing::run(
            "loft",
            serde_json::json!({"startContinuity": "curvature", "endContinuity": "curvature"}),
            &[("bottom", &bottom), ("top", &top)],
        );
        let r = radius_at(&body(&curved.part.expect("curvature")), 0.2);
        assert!((r - 5.0).abs() < 0.02, "curvature radius at z 0.2: {r}");
    }

    /// The bowed rail through (8, 0, 10) reaches x > 7 at z 10; the straight one does not.
    #[test]
    fn bowed_rail_reaches_past_seven() {
        let (bottom, top) = (circle(5.0, 0.0), circle(5.0, 20.0));
        let rail = testing::spline(&[[5.0, 0.0, 0.0], [8.0, 0.0, 10.0], [5.0, 0.0, 20.0]]);
        let made = testing::run(
            "loft",
            serde_json::json!({}),
            &[("bottom", &bottom), ("top", &top), ("rails", &rail)],
        );
        let reach =
            volume_in_box(&body(&made.part.expect("bowed")), [7.0, -20.0, 9.9], [20.0, 20.0, 10.1]);
        assert!(reach > 0.01, "volume past x 7 near z 10: {reach}");
    }

    /// A point at the start with a rail along the generatrix: the cone of volume 25·π·12/3.
    #[test]
    fn point_at_the_start_with_a_rail_makes_the_cone() {
        let (apex, top) = (point_at(0.0), circle(5.0, 12.0));
        let rail = testing::spline(&[[0.0, 0.0, 0.0], [2.5, 0.0, 6.0], [5.0, 0.0, 12.0]]);
        let made = testing::run(
            "loft",
            serde_json::json!({}),
            &[("bottom", &apex), ("top", &top), ("rails", &rail)],
        );
        close(
            testing::volume(&body(&made.part.expect("apex rail"))),
            25.0 * std::f64::consts::PI * 12.0 / 3.0,
            1.0e-3,
        );
    }

    /// A point end with a tangent shape is a dome: between a cone (131) and a half sphere (262).
    #[test]
    fn tangent_point_end_is_a_dome() {
        let made = testing::run(
            "loft",
            serde_json::json!({"endContinuity": "tangent"}),
            &[("bottom", &circle(5.0, 0.0)), ("top", &point_at(5.0))],
        );
        let loft = made.part.expect("dome");
        assert!(made.warnings.is_empty(), "{:?}", made.warnings);
        let volume = testing::volume(&body(&loft));
        assert!((200.0..270.0).contains(&volume), "dome volume {volume}");
    }

    /// A cone as a surface: the lateral area π·5·13, with the base cap taken off.
    #[test]
    fn cone_as_a_surface_has_no_base() {
        let made = testing::run(
            "loft",
            serde_json::json!({"result": "surface"}),
            &[("bottom", &circle(5.0, 0.0)), ("top", &point_at(12.0))],
        );
        let surface = body(&made.part.expect("cone surface"));
        close(
            area(&surface),
            std::f64::consts::PI * 5.0 * 13.0,
            1.0e-3 * std::f64::consts::PI * 65.0,
        );
    }

    /// The straight rail cylinder as a surface: 2·π·5·20 with both caps taken off.
    #[test]
    fn rail_cylinder_as_a_surface_has_no_caps() {
        let (bottom, top) = (circle(5.0, 0.0), circle(5.0, 20.0));
        let rail = testing::spline(&[[5.0, 0.0, 0.0], [5.0, 0.0, 10.0], [5.0, 0.0, 20.0]]);
        let made = testing::run(
            "loft",
            serde_json::json!({"result": "surface"}),
            &[("bottom", &bottom), ("top", &top), ("rails", &rail)],
        );
        let surface = body(&made.part.expect("cylinder surface"));
        close(area(&surface), 2.0 * std::f64::consts::PI * 5.0 * 20.0, 1.0e-3 * 628.0);
    }

    /// A square with a separate loose line still lofts to its 2000 mm³ solid.
    #[test]
    fn a_loose_line_beside_a_profile_is_left_alone() {
        let mut sketch = crate::sketch::Sketch::new();
        let pts = [[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]]
            .map(|p| sketch.add_point(crate::sketch::Vec2::new(p[0], p[1]), None).expect("point"));
        for i in 0..4 {
            sketch.add_line_pts(pts[i], pts[(i + 1) % 4], None).expect("line");
        }
        let a = sketch.add_point(crate::sketch::Vec2::new(50.0, 50.0), None).expect("point");
        let b = sketch.add_point(crate::sketch::Vec2::new(60.0, 50.0), None).expect("point");
        sketch.add_line_pts(a, b, None).expect("loose line");
        let bottom = testing::at_height(sketch, 0.0);
        let top = square(10.0, 20.0);
        let made =
            testing::run("loft", serde_json::json!({}), &[("bottom", &bottom), ("top", &top)]);
        close(testing::volume(&body(&made.part.expect("loose line loft"))), 2000.0, 1.0e-6);
    }

    /// Two parallel 10 mm lines 20 apart, one drawn backwards: the sheet is the 10 × 20 plane.
    #[test]
    fn opposite_open_sections_do_not_twist() {
        let a = polygon(&[[0.0, 0.0], [10.0, 0.0]], false, 0.0);
        let b = polygon(&[[10.0, 0.0], [0.0, 0.0]], false, 20.0);
        let made = testing::run(
            "loft",
            serde_json::json!({"result": "surface"}),
            &[("bottom", &a), ("top", &b)],
        );
        close(area(&body(&made.part.expect("sheet"))), 200.0, 1.0e-3);
    }
}
