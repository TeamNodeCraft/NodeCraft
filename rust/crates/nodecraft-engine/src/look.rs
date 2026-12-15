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
