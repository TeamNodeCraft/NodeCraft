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
    let [roughness, metallic] = match preset.as_deref() {
        Some("plastic") => [0.32, 0.0],
        Some("matte") => [0.78, 0.0],
        Some("painted") => [0.22, 0.08],
        Some("anodized") => [0.28, 0.82],
        Some("brushed_metal") => [0.30, 0.92],
        Some("chrome") => [0.07, 0.98],
        Some("rubber") => [0.88, 0.0],
        _ => {
            let has_roughness = values.get("roughness").is_some_and(|v| !v.is_null());
            let has_metallic = values.get("metallic").is_some_and(|v| !v.is_null());
            if !has_roughness && !has_metallic {
                return None;
            }
            let roughness = nodecraft_node_contract::resolve_number("look", values, "roughness")
                .unwrap_or(0.42);
            let metallic =
                nodecraft_node_contract::resolve_number("look", values, "metallic").unwrap_or(0.0);
            [roughness, metallic]
        }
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
