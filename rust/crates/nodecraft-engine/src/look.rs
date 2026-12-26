//! Look-node colour attributes and display-mesh colour transfer.

use nodecraft_solidcore::Brep;

pub(crate) fn parse_look_color(values: &serde_json::Value) -> Result<[f64; 3], String> {
    let text = values.get("color").and_then(serde_json::Value::as_str).unwrap_or("#7fa0cf");
    let hex = text.trim_start_matches('#');
    if hex.len() != 6 || !hex.chars().all(|ch| ch.is_ascii_hexdigit()) {
        return Err(format!("Look color must be #RRGGBB, got {text:?}"));
    }
    let channel = |range: std::ops::Range<usize>| {
        u8::from_str_radix(&hex[range], 16)
            .map(|value| f64::from(value) / 255.0)
            .map_err(|error| error.to_string())
    };
    Ok([channel(0..2)?, channel(2..4)?, channel(4..6)?])
}

/// Parse the `look` node's PBR material (`[roughness, metallic]`), clamped to
/// `[0.045..=1.0]` and `[0.0..=1.0]`.
///
/// Returns `None` when `material` is `"custom"` (or omitted) and neither
/// `roughness` nor `metallic` is explicitly set in `values`, so legacy `look`
/// nodes that only specify `color` keep the viewport defaults.
pub(crate) fn parse_look_material(values: &serde_json::Value) -> Option<[f32; 2]> {
    let preset = nodecraft_node_contract::resolve_choice("look", values, "material");
    let explicit_roughness = values
        .get("roughness")
        .filter(|v| !v.is_null())
        .and_then(|_| nodecraft_node_contract::resolve_number("look", values, "roughness"));
    let explicit_metallic = values
        .get("metallic")
        .filter(|v| !v.is_null())
        .and_then(|_| nodecraft_node_contract::resolve_number("look", values, "metallic"));
    let [roughness, metallic] = if let Some([pr, pm]) =
        preset.as_deref().and_then(nodecraft_node_contract::look_material_preset)
    {
        [explicit_roughness.unwrap_or(pr), explicit_metallic.unwrap_or(pm)]
    } else {
        if explicit_roughness.is_none() && explicit_metallic.is_none() {
            return None;
        }
        [explicit_roughness.unwrap_or(0.42), explicit_metallic.unwrap_or(0.0)]
    };
    Some([roughness.clamp(0.045, 1.0) as f32, metallic.clamp(0.0, 1.0) as f32])
}

pub(crate) fn apply_look_color(brep: &mut Brep, color: [f64; 3]) -> Result<(), String> {
    *brep = brep.with_uniform_color([color[0] as f32, color[1] as f32, color[2] as f32]);
    Ok(())
}

/// Copy each B-rep face's colour attribute into the display mesh's per-face
/// colour channel. Faces without a colour keep the renderer default.
pub(crate) fn apply_brep_face_colors(brep: &Brep, mesh: &mut nodecraft_protocol::Mesh) {
    let face_colors = brep.face_colors();
    if face_colors.is_empty() {
        mesh.face_colors.clear();
        return;
    }
    let mut by_face: std::collections::BTreeMap<usize, [f32; 3]> =
        std::collections::BTreeMap::new();
    for (position, face) in brep.faces().enumerate() {
        if let Some(&color) = face_colors.get(&face.id()) {
            by_face.insert(position, color);
        }
    }
    if by_face.is_empty() {
        mesh.face_colors.clear();
        return;
    }
    mesh.face_colors = mesh
        .face_groups
        .iter()
        .map(|group| {
            group
                .rsplit_once("face:")
                .and_then(|(_, tail)| tail.parse::<usize>().ok())
                .and_then(|index| by_face.get(&index).copied())
                .unwrap_or([0.32, 0.34, 0.37])
        })
        .collect();
}

#[cfg(test)]
mod tests {
    use crate::sketch::{Sketch, Vec2};
    use nodecraft_solidcore::Brep;
    use serde_json::{Value, json};

    const RED: [f32; 3] = [1.0, 0.0, 0.0];
    const BLUE: [f32; 3] = [0.0, 0.0, 1.0];

    fn node(id: &str, kind: &str, values: Value) -> Value {
        json!({"id": id, "type": kind, "values": values})
    }

    fn link(from: &str, to: &str, port: &str) -> Value {
        json!({"from": from, "to": to, "in": port, "out": "shape"})
    }

    fn block(id: &str, size: [f64; 3]) -> Value {
        let [length, width, height] = size;
        let values = json!({
            "primitiveType": "box", "length": length, "width": width, "height": height});
        node(id, "primitive", values)
    }

    /// A 10 by 10 square round `x`, or just its lower side.
    fn sketch(x: f64, closed: bool) -> Value {
        let mut sketch = Sketch::new();
        let corners = [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)];
        let points =
            corners.map(|(dx, y)| sketch.add_point(Vec2::new(x + dx, y), None).expect("point"));
        for k in 0..if closed { 4 } else { 1 } {
            sketch.add_line_pts(points[k], points[(k + 1) % 4], None).expect("line");
        }
        node("sketch", "sketch", json!({"sketch": serde_json::to_value(sketch).expect("sketch")}))
    }

    /// The body that the node `feature` makes of the `part` node's.
    fn featured(mut nodes: Vec<Value>, mut links: Vec<Value>, feature: (&str, Value)) -> Brep {
        nodes.push(node("feature", feature.0, feature.1));
        if nodes.iter().any(|node| node["id"] == "sketch") {
            links
                .push(json!({"from": "sketch", "to": "feature", "in": "profile", "out": "sketch"}));
        }
        links.push(link("part", "feature", "shape"));
        let request = serde_json::from_value(json!({
            "requestId": 1, "targets": ["feature"], "meshTargets": [],
            "nodes": nodes, "connections": links,
        }))
        .expect("request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("feature").expect("the feature's part");
        assert_eq!(part.bodies.len(), 1);
        (*part.bodies[0].brep).clone()
    }

    /// Each face's inner point with its colour.
    fn colours(brep: &Brep) -> Vec<([f64; 3], Option<[f32; 3]>)> {
        brep.faces()
            .map(|face| {
                let p = face.inner_point().expect("a point inside the face");
                ([p.x, p.y, p.z], brep.face_colors().get(&face.id()).copied())
            })
            .collect()
    }

    /// Every node that adds to a part or cuts into it, with the values that make it do so round
    /// `x`, and the sketch it takes.
    fn features(x: f64) -> Vec<(&'static str, Value, Option<Value>)> {
        vec![
            ("boss", json!({"x": x}), None),
            ("boss", json!({"x": x, "gussets": 3}), None),
            ("hole", json!({"x": x, "diameter": 4.0}), None),
            ("extrude", json!({"operation": "join", "amount": 20.0}), Some(sketch(x, true))),
            ("extrude", json!({"operation": "cut", "amount": 20.0}), Some(sketch(x, true))),
            ("rib", json!({"thickness": 3.0, "height": 20.0}), Some(sketch(x, false))),
        ]
    }

    #[test]
    fn the_faces_a_feature_adds_take_the_parts_colour() {
        let part = || {
            let look = node("part", "look", json!({"color": "#ff0000"}));
            (vec![block("box", [60.0, 60.0, 10.0]), look], vec![link("box", "part", "shape")])
        };
        let blends = ["fillet", "chamfer", "variable_fillet"];
        let blends = blends.map(|kind| (kind, json!({"edges": [{"ordinal": 0}]}), None));
        for (kind, values, sketch) in features(0.0).into_iter().chain(blends) {
            let (mut nodes, links) = part();
            nodes.extend(sketch);
            let brep = featured(nodes, links, (kind, values.clone()));
            let found = colours(&brep);
            assert!(found.len() > 6, "{kind} {values} changed nothing");
            for (p, colour) in found {
                assert_eq!(colour, Some(RED), "{kind} {values}: the face at {p:?}");
            }
        }
    }

    /// The nodes and links of a part of two blocks: a plate over |x| < 30, |z| < 5 in `plate`'s
    /// colour, and a wider blue block at its end over 30 < x < 70, |z| < 7.
    fn two_blocks(plate: Option<[f32; 3]>) -> (Vec<Value>, Vec<Value>) {
        let mut nodes = vec![
            block("plate", [60.0, 60.0, 10.0]),
            block("end", [40.0, 64.0, 14.0]),
            node("blue", "look", json!({"color": "#0000ff"})),
            node("moved", "translate", json!({"x": 50.0})),
            node("part", "boolean", json!({"mode": "union"})),
        ];
        let mut links = vec![
            link("end", "blue", "shape"),
            link("blue", "moved", "shape"),
            link("moved", "part", "b"),
        ];
        if plate.is_some() {
            nodes.push(node("red", "look", json!({"color": "#ff0000"})));
            links.extend([link("plate", "red", "shape"), link("red", "part", "a")]);
        } else {
            links.push(link("plate", "part", "a"));
        }
        (nodes, links)
    }

    /// On a part of several colours, a feature's faces take the colour where they meet the part,
    /// and nothing where it has none. The other faces keep what they had.
    #[test]
    fn a_features_faces_match_the_colour_they_stand_on() {
        let places = [Some(RED), None].into_iter().flat_map(|plate| [(plate, 0.0), (plate, 50.0)]);
        let cases = places.flat_map(|(plate, x)| features(x).into_iter().map(move |f| (plate, f)));
        for (plate, (kind, values, sketch)) in cases {
            let (mut nodes, links) = two_blocks(plate);
            nodes.extend(sketch);
            let found = colours(&featured(nodes, links, (kind, values.clone())));
            assert!(found.len() > 11, "{kind} {values} changed nothing");
            for (p, colour) in found {
                let expected = if p[0] < 30.0 - 1.0e-6 { plate } else { Some(BLUE) };
                assert_eq!(colour, expected, "{kind} {values}, plate {plate:?}: the face at {p:?}");
            }
        }
    }

    /// A face pulled out of a part or pushed into it keeps its own colour, not that of the
    /// faces beside it.
    #[test]
    fn an_extruded_face_keeps_its_colour() {
        use scx_boolean::BooleanOp::{Subtract, Union};
        let plain = crate::scx_test_box([0.0; 3], [20.0, 20.0, 10.0]).with_uniform_color(BLUE);
        let (index, top) = plain
            .faces()
            .enumerate()
            .find(|(_, face)| face.inner_point().is_some_and(|p| (p.z - 10.0).abs() < 1.0e-9))
            .map(|(index, face)| (index, face.id()))
            .expect("the top");
        for (colour, op, height) in
            [(Some(RED), Union, 15.0), (None, Union, 15.0), (Some(RED), Subtract, 5.0)]
        {
            let mut painted = plain.face_colors().clone();
            painted.remove(&top);
            painted.extend(colour.map(|colour| (top, colour)));
            let task = crate::node_task::ExactNodeTask::ExtrudeFeature {
                body: nodecraft_solidcore::SolidBody::new(plain.with_face_colors(painted)),
                face_index: index,
                run: crate::extrude_run::Run {
                    side: crate::extrude_run::Side::Forward,
                    amount: 5.0,
                    through_all: false,
                    from_surface: None,
                },
                op,
            };
            let result = task
                .run(&mut crate::kernel_pool::Kernel::new())
                .expect("extrude")
                .into_brep()
                .expect("a body");
            for (p, found) in colours(&result) {
                let expected = if p[2] > height - 1.0e-6 { colour } else { Some(BLUE) };
                assert_eq!(found, expected, "{op:?}: the face at {p:?}");
            }
        }
    }
}
