//! 3D Text & Wrap Surface:
//! - [`Text3dNode`] (`text_3d`): offline geometric vector-stroke typography
//!   emitting either a 2D [`SketchOutput`] profile (`depth == 0`) or extruded
//!   3D solid letters (`depth > 0`), optionally aligned to a `plane` / `frame`.
//! - [`WrapSurfaceNode`] (`wrap_surface`): wrap a 2D sketch or `text_3d`
//!   profile onto a target cylindrical or freeform body surface as `emboss`,
//!   `deboss`, or `scribe` 3D curves.

use std::sync::Arc;

use nodecraft_solidcore::scx_brep::{EdgeShape, Face, FaceSide};
use nodecraft_solidcore::scx_nurbs::Approach;
use nodecraft_solidcore::scx_surface::Surface;
use nodecraft_solidcore::{Brep, SolidBody, with_cx};
use scx_boolean::BooleanOp;
use scx_make::Span;
use scx_num::frame::Frame;
use scx_num::units::Length;
use scx_num::vector2d::Point2;
use scx_num::vector3d::{Point3, Vec3};
use scx_planar::{Region, Segment};

use super::frame::{align_frames_affine, apply_rigid_affine, world_xy_plane};
use super::{BuiltinNode, NodeView, OutputKind, PartEval};
use crate::{Part, RequestIndex, SketchInstance, SketchOutput};

const GLYPH_WIDTH_RATIO: f64 = 0.62;
const SCRIBE_MAX_STEP_MM: f64 = 1.0;

/// Registered for the `text_3d` contract id.
pub(crate) struct Text3dNode;

/// Registered for the `wrap_surface` contract id.
pub(crate) struct WrapSurfaceNode;

fn resolve_number_or(node_type: &str, values: &serde_json::Value, key: &str, default: f64) -> f64 {
    nodecraft_node_contract::resolve_number(node_type, values, key)
        .or_else(|| values.get(key).and_then(serde_json::Value::as_f64))
        .unwrap_or(default)
}

fn resolve_text_or<'a>(
    node_type: &str,
    values: &'a serde_json::Value,
    key: &str,
    default: &'a str,
) -> std::borrow::Cow<'a, str> {
    if let Some(text) = nodecraft_node_contract::resolve_text(node_type, values, key) {
        return text;
    }
    if let Some(text) = values.get(key).and_then(serde_json::Value::as_str) {
        return std::borrow::Cow::Borrowed(text);
    }
    std::borrow::Cow::Borrowed(default)
}

// ---------------------------------------------------------------------------
// Text3dNode
// ---------------------------------------------------------------------------

impl BuiltinNode for Text3dNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["text_3d"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let text_raw = resolve_text_or("text_3d", node.values, "text", "NODECRAFT");
        let text = text_raw.as_ref();
        if text.trim().is_empty() {
            return Err("Text 3D: `text` must contain at least one visible character.".into());
        }

        let height = resolve_number_or("text_3d", node.values, "height", 12.0);
        let spacing = resolve_number_or("text_3d", node.values, "spacing", 1.15);
        let stroke_width = resolve_number_or("text_3d", node.values, "strokeWidth", 1.6);
        let depth = resolve_number_or("text_3d", node.values, "depth", 2.0);
        let align_raw = resolve_text_or("text_3d", node.values, "align", "left");
        let align = align_raw.trim().to_ascii_lowercase();

        if !height.is_finite() || height <= 0.1 {
            return Err("Text 3D: `height` must be finite and greater than 0.1.".into());
        }
        if !spacing.is_finite() || spacing <= 0.1 {
            return Err("Text 3D: `spacing` must be finite and greater than 0.1.".into());
        }
        if !stroke_width.is_finite() || stroke_width <= 0.05 {
            return Err("Text 3D: `strokeWidth` must be finite and greater than 0.05.".into());
        }
        if !depth.is_finite() || depth < 0.0 {
            return Err("Text 3D: `depth` must be non-negative and finite.".into());
        }
        if !matches!(align.as_str(), "left" | "center" | "right") {
            return Err(format!(
                "Text 3D: unsupported alignment `{align}` (expected `left`, `center`, or `right`)."
            ));
        }

        let char_polygons = layout_text_polygons(text, height, spacing, stroke_width, &align);
        if char_polygons.is_empty() {
            return Err("Text 3D: no renderable glyphs found in text.".into());
        }

        let target_plane =
            ctx.input_part(&["plane", "frame"])?.as_deref().and_then(Part::datum_plane);

        if depth <= 1.0e-6 {
            // 2D sketch output mode
            let mut sketch = crate::sketch::Sketch::new();
            for polys in &char_polygons {
                for poly in polys {
                    add_closed_polygon_to_sketch(&mut sketch, poly)?;
                }
            }
            let mut output = SketchOutput::new(sketch);
            if let Some(plane) = target_plane {
                let affine = align_frames_affine(world_xy_plane(), plane, [0.0, 0.0, 0.0], false);
                output = output.with_affine(affine);
            }
            let output = Arc::new(output);
            ctx.publish_sketch(node, output.clone());
            return Ok(Part::from_sketch(output));
        }

        // 3D solid extrusion mode: extrude each glyph's strokes and union per character.
        let frame = Frame::WORLD;
        let span = Span::new(Length::from_mm(0.0), Length::from_mm(depth));
        let mut solid_bodies: Vec<SolidBody> = Vec::new();
        for polys in &char_polygons {
            let mut char_brep: Option<Brep> = None;
            for poly in polys {
                let region = polygon_to_region(poly)?;
                let made = with_cx(|cx| scx_make::extrude(&region, &frame, span, cx))
                    .map_err(|error| format!("Text 3D extrude: {error}"))?;
                let stroke_brep = Brep::new(made.body);
                char_brep = match char_brep {
                    None => Some(stroke_brep),
                    Some(acc) => {
                        match with_cx(|cx| {
                            scx_boolean::boolean(
                                acc.inner(),
                                stroke_brep.inner(),
                                BooleanOp::Union,
                                cx,
                            )
                        }) {
                            Ok(done) => Some(Brep::new(done.body)),
                            Err(_) => {
                                // Keep both bodies if a stroke union hits a tangent degeneracy.
                                solid_bodies.push(SolidBody::new(acc));
                                Some(stroke_brep)
                            }
                        }
                    }
                };
            }
            if let Some(brep) = char_brep {
                solid_bodies.push(SolidBody::new(brep));
            }
        }

        let mut part = Part::from_bodies(solid_bodies);
        if let Some(plane) = target_plane {
            let affine = align_frames_affine(world_xy_plane(), plane, [0.0, 0.0, 0.0], false);
            part = apply_rigid_affine(&part, affine);
        }
        Ok(part)
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        3
    }

    fn mesh_bodies(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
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

/// Lay out `text` into per-character lists of closed CCW 2D stroke polygons.
fn layout_text_polygons(
    text: &str,
    height: f64,
    spacing: f64,
    stroke_width: f64,
    align: &str,
) -> Vec<Vec<Vec<[f64; 2]>>> {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }

    let cell_w = height * GLYPH_WIDTH_RATIO;
    let advance = cell_w * spacing;
    let total_w =
        if chars.len() == 1 { cell_w } else { advance * (chars.len() - 1) as f64 + cell_w };
    let x_start = match align {
        "center" => -0.5 * total_w,
        "right" => -total_w,
        _ => 0.0,
    };

    let hw = (stroke_width * 0.5).min(cell_w * 0.35);
    let mut out = Vec::new();

    for (idx, ch) in chars.iter().enumerate() {
        let strokes = glyph_strokes(*ch);
        if strokes.is_empty() {
            continue;
        }
        let cx = x_start + idx as f64 * advance;
        let mut char_polys = Vec::new();
        for stroke in strokes {
            for seg in stroke.windows(2) {
                let p0 = [cx + seg[0][0] * cell_w, seg[0][1] * height];
                let p1 = [cx + seg[1][0] * cell_w, seg[1][1] * height];
                if let Some(poly) = thicken_segment_ccw(p0, p1, hw) {
                    char_polys.push(poly);
                }
            }
        }
        if !char_polys.is_empty() {
            out.push(char_polys);
        }
    }
    out
}

/// Convert a 2D line segment `(p0, p1)` into a closed CCW rectangle of width
/// `2 * hw` with `hw * 0.5` end-cap extension so connected stroke joints meet
/// cleanly without notches.
fn thicken_segment_ccw(p0: [f64; 2], p1: [f64; 2], hw: f64) -> Option<Vec<[f64; 2]>> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let len = (dx * dx + dy * dy).sqrt();
    if len <= 1.0e-6 {
        // Single dot (e.g. period or colon) -> crisp square.
        return Some(vec![
            [p0[0] - hw, p0[1] - hw],
            [p0[0] + hw, p0[1] - hw],
            [p0[0] + hw, p0[1] + hw],
            [p0[0] - hw, p0[1] + hw],
        ]);
    }
    let tx = dx / len;
    let ty = dy / len;
    let nx = -ty * hw;
    let ny = tx * hw;
    let ext = hw * 0.6;
    let a = [p0[0] - tx * ext, p0[1] - ty * ext];
    let b = [p1[0] + tx * ext, p1[1] + ty * ext];
    // CCW order: a - n, b - n, b + n, a + n
    Some(vec![
        [a[0] - nx, a[1] - ny],
        [b[0] - nx, b[1] - ny],
        [b[0] + nx, b[1] + ny],
        [a[0] + nx, a[1] + ny],
    ])
}

/// Offline geometric vector-stroke glyph table in normalized `[0, 1] x [0, 1]`
/// cell coordinates. Covers `A-Z`, `0-9`, space, `-`, `.`, `_`, `/`, `+`, `:`,
/// `(`, `)`.
fn glyph_strokes(ch: char) -> &'static [&'static [[f64; 2]]] {
    match ch.to_ascii_uppercase() {
        'A' => &[&[[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]], &[[0.22, 0.36], [0.78, 0.36]]],
        'B' => &[
            &[
                [0.0, 0.0],
                [0.0, 1.0],
                [0.75, 1.0],
                [0.95, 0.85],
                [0.95, 0.65],
                [0.75, 0.52],
                [0.0, 0.52],
            ],
            &[[0.75, 0.52], [1.0, 0.38], [1.0, 0.15], [0.75, 0.0], [0.0, 0.0]],
        ],
        'C' => &[&[
            [1.0, 0.82],
            [0.78, 1.0],
            [0.25, 1.0],
            [0.0, 0.78],
            [0.0, 0.22],
            [0.25, 0.0],
            [0.78, 0.0],
            [1.0, 0.18],
        ]],
        'D' => &[&[
            [0.0, 0.0],
            [0.0, 1.0],
            [0.68, 1.0],
            [1.0, 0.75],
            [1.0, 0.25],
            [0.68, 0.0],
            [0.0, 0.0],
        ]],
        'E' => &[&[[1.0, 1.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0]], &[[0.0, 0.52], [0.8, 0.52]]],
        'F' => &[&[[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]], &[[0.0, 0.52], [0.78, 0.52]]],
        'G' => &[&[
            [1.0, 0.82],
            [0.78, 1.0],
            [0.25, 1.0],
            [0.0, 0.78],
            [0.0, 0.22],
            [0.25, 0.0],
            [0.82, 0.0],
            [1.0, 0.18],
            [1.0, 0.48],
            [0.55, 0.48],
        ]],
        'H' => &[&[[0.0, 0.0], [0.0, 1.0]], &[[1.0, 0.0], [1.0, 1.0]], &[[0.0, 0.52], [1.0, 0.52]]],
        'I' => {
            &[&[[0.15, 1.0], [0.85, 1.0]], &[[0.5, 1.0], [0.5, 0.0]], &[[0.15, 0.0], [0.85, 0.0]]]
        }
        'J' => &[&[[0.2, 1.0], [0.85, 1.0], [0.85, 0.22], [0.62, 0.0], [0.22, 0.0], [0.0, 0.2]]],
        'K' => &[&[[0.0, 0.0], [0.0, 1.0]], &[[1.0, 1.0], [0.0, 0.45], [1.0, 0.0]]],
        'L' => &[&[[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]],
        'M' => &[&[[0.0, 0.0], [0.0, 1.0], [0.5, 0.42], [1.0, 1.0], [1.0, 0.0]]],
        'N' => &[&[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]],
        'O' => &[&[
            [0.25, 1.0],
            [0.75, 1.0],
            [1.0, 0.78],
            [1.0, 0.22],
            [0.75, 0.0],
            [0.25, 0.0],
            [0.0, 0.22],
            [0.0, 0.78],
            [0.25, 1.0],
        ]],
        'P' => &[&[
            [0.0, 0.0],
            [0.0, 1.0],
            [0.75, 1.0],
            [1.0, 0.82],
            [1.0, 0.62],
            [0.75, 0.45],
            [0.0, 0.45],
        ]],
        'Q' => &[
            &[
                [0.25, 1.0],
                [0.75, 1.0],
                [1.0, 0.78],
                [1.0, 0.22],
                [0.75, 0.0],
                [0.25, 0.0],
                [0.0, 0.22],
                [0.0, 0.78],
                [0.25, 1.0],
            ],
            &[[0.58, 0.26], [1.0, 0.0]],
        ],
        'R' => &[
            &[
                [0.0, 0.0],
                [0.0, 1.0],
                [0.75, 1.0],
                [1.0, 0.82],
                [1.0, 0.62],
                [0.75, 0.45],
                [0.0, 0.45],
            ],
            &[[0.55, 0.45], [1.0, 0.0]],
        ],
        'S' => &[&[
            [1.0, 0.84],
            [0.78, 1.0],
            [0.24, 1.0],
            [0.0, 0.84],
            [0.0, 0.66],
            [0.24, 0.52],
            [0.76, 0.48],
            [1.0, 0.34],
            [1.0, 0.16],
            [0.76, 0.0],
            [0.22, 0.0],
            [0.0, 0.16],
        ]],
        'T' => &[&[[0.0, 1.0], [1.0, 1.0]], &[[0.5, 1.0], [0.5, 0.0]]],
        'U' => &[&[[0.0, 1.0], [0.0, 0.22], [0.24, 0.0], [0.76, 0.0], [1.0, 0.22], [1.0, 1.0]]],
        'V' => &[&[[0.0, 1.0], [0.5, 0.0], [1.0, 1.0]]],
        'W' => &[&[[0.0, 1.0], [0.22, 0.0], [0.5, 0.55], [0.78, 0.0], [1.0, 1.0]]],
        'X' => &[&[[0.0, 1.0], [1.0, 0.0]], &[[0.0, 0.0], [1.0, 1.0]]],
        'Y' => &[&[[0.0, 1.0], [0.5, 0.5], [1.0, 1.0]], &[[0.5, 0.5], [0.5, 0.0]]],
        'Z' => &[&[[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]]],
        '0' => &[
            &[
                [0.25, 1.0],
                [0.75, 1.0],
                [1.0, 0.78],
                [1.0, 0.22],
                [0.75, 0.0],
                [0.25, 0.0],
                [0.0, 0.22],
                [0.0, 0.78],
                [0.25, 1.0],
            ],
            &[[0.15, 0.2], [0.85, 0.8]],
        ],
        '1' => &[&[[0.2, 0.78], [0.55, 1.0], [0.55, 0.0]], &[[0.15, 0.0], [0.95, 0.0]]],
        '2' => &[&[
            [0.0, 0.78],
            [0.24, 1.0],
            [0.76, 1.0],
            [1.0, 0.8],
            [1.0, 0.62],
            [0.0, 0.0],
            [1.0, 0.0],
        ]],
        '3' => &[
            &[
                [0.0, 0.84],
                [0.24, 1.0],
                [0.76, 1.0],
                [1.0, 0.82],
                [1.0, 0.66],
                [0.76, 0.52],
                [0.35, 0.52],
            ],
            &[[0.76, 0.52], [1.0, 0.36], [1.0, 0.18], [0.76, 0.0], [0.24, 0.0], [0.0, 0.16]],
        ],
        '4' => &[&[[0.75, 0.0], [0.75, 1.0], [0.0, 0.32], [1.0, 0.32]]],
        '5' => &[&[
            [0.95, 1.0],
            [0.05, 1.0],
            [0.05, 0.55],
            [0.75, 0.55],
            [1.0, 0.38],
            [1.0, 0.16],
            [0.75, 0.0],
            [0.22, 0.0],
            [0.0, 0.16],
        ]],
        '6' => &[&[
            [0.88, 1.0],
            [0.3, 1.0],
            [0.0, 0.72],
            [0.0, 0.2],
            [0.24, 0.0],
            [0.76, 0.0],
            [1.0, 0.2],
            [1.0, 0.42],
            [0.76, 0.56],
            [0.0, 0.56],
        ]],
        '7' => &[&[[0.0, 1.0], [1.0, 1.0], [0.32, 0.0]]],
        '8' => &[
            &[
                [0.25, 0.52],
                [0.04, 0.68],
                [0.04, 0.84],
                [0.26, 1.0],
                [0.74, 1.0],
                [0.96, 0.84],
                [0.96, 0.68],
                [0.75, 0.52],
                [0.25, 0.52],
            ],
            &[
                [0.25, 0.52],
                [0.0, 0.36],
                [0.0, 0.16],
                [0.25, 0.0],
                [0.75, 0.0],
                [1.0, 0.16],
                [1.0, 0.36],
                [0.75, 0.52],
            ],
        ],
        '9' => &[&[
            [0.12, 0.0],
            [0.72, 0.0],
            [1.0, 0.26],
            [1.0, 0.8],
            [0.76, 1.0],
            [0.24, 1.0],
            [0.0, 0.8],
            [0.0, 0.58],
            [0.24, 0.44],
            [1.0, 0.44],
        ]],
        '-' => &[&[[0.15, 0.5], [0.85, 0.5]]],
        '.' => &[&[[0.5, 0.08], [0.5, 0.08]]],
        '_' => &[&[[0.0, 0.02], [1.0, 0.02]]],
        '/' => &[&[[0.1, 0.0], [0.9, 1.0]]],
        '+' => &[&[[0.15, 0.5], [0.85, 0.5]], &[[0.5, 0.15], [0.5, 0.85]]],
        ':' => &[&[[0.5, 0.25], [0.5, 0.25]], &[[0.5, 0.72], [0.5, 0.72]]],
        '(' => &[&[[0.72, 1.0], [0.38, 0.72], [0.38, 0.28], [0.72, 0.0]]],
        ')' => &[&[[0.28, 1.0], [0.62, 0.72], [0.62, 0.28], [0.28, 0.0]]],
        ' ' => &[],
        _ => &[],
    }
}

fn add_closed_polygon_to_sketch(
    sketch: &mut crate::sketch::Sketch,
    poly: &[[f64; 2]],
) -> Result<(), String> {
    if poly.len() < 3 {
        return Ok(());
    }
    let mut pt_ids = Vec::with_capacity(poly.len());
    for &[x, y] in poly {
        let id = sketch
            .add_point(crate::sketch::Vec2::new(x, y), None)
            .map_err(|e| format!("Text 3D sketch point: {e:?}"))?;
        pt_ids.push(id);
    }
    for i in 0..pt_ids.len() {
        let a = pt_ids[i];
        let b = pt_ids[(i + 1) % pt_ids.len()];
        sketch.add_line_pts(a, b, None).map_err(|e| format!("Text 3D sketch line: {e:?}"))?;
    }
    Ok(())
}

fn polygon_to_region(poly: &[[f64; 2]]) -> Result<Region, String> {
    let mut pts = poly.to_vec();
    if signed_area_2d(&pts) < 0.0 {
        pts.reverse();
    }
    let segments: Vec<Segment> = (0..pts.len())
        .map(|i| {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            Segment::line(Point2::new(a[0], a[1]), Point2::new(b[0], b[1]))
        })
        .collect();
    let doc = nodecraft_kernel_profile::document();
    Region::new_collapsing(segments, Vec::new(), doc.resolution())
        .map_err(|error| format!("Polygon region failed: {error}"))
}

fn signed_area_2d(pts: &[[f64; 2]]) -> f64 {
    let mut area = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        area += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * area
}

// ---------------------------------------------------------------------------
// WrapSurfaceNode
// ---------------------------------------------------------------------------

impl BuiltinNode for WrapSurfaceNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["wrap_surface"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(shape_part) = ctx.input_part(&["shape"])? else {
            return Err("Wrap Surface requires a target `shape` body input.".into());
        };
        let Some(profile_part) = ctx.input_part(&["profile"])? else {
            return Err("Wrap Surface requires a 2D `profile` sketch input.".into());
        };
        let bodies = shape_part.realized_bodies()?;
        if bodies.is_empty() {
            return Err("Wrap Surface target `shape` contains no solid or surface bodies.".into());
        }

        let loops_2d = extract_2d_loops(&profile_part)?;
        if loops_2d.is_empty() {
            return Err("Wrap Surface `profile` contains no non-construction 2D curves.".into());
        }

        let mode_raw = resolve_text_or("wrap_surface", node.values, "mode", "emboss");
        let mode = mode_raw.trim().to_ascii_lowercase();
        let depth = resolve_number_or("wrap_surface", node.values, "depth", 1.5);
        let u_offset = resolve_number_or("wrap_surface", node.values, "uOffset", 0.0);
        let v_offset = resolve_number_or("wrap_surface", node.values, "vOffset", 0.0);
        let scale = resolve_number_or("wrap_surface", node.values, "scale", 1.0);

        if !depth.is_finite() || (mode != "scribe" && depth <= 1.0e-4) {
            return Err(
                "Wrap Surface `depth` must be positive and finite for emboss/deboss.".into()
            );
        }
        if !scale.is_finite() || scale <= 1.0e-4 {
            return Err("Wrap Surface `scale` must be positive and finite.".into());
        }
        if !u_offset.is_finite() || !v_offset.is_finite() {
            return Err("Wrap Surface `uOffset` and `vOffset` must be finite.".into());
        }

        let target_body = &bodies[0];
        let mapper = WrapMapper::from_body(target_body)?;

        match mode.as_str() {
            "scribe" => {
                let mut scribed_curves = Vec::new();
                for poly in &loops_2d {
                    let dense = subdivide_2d_polyline(poly, SCRIBE_MAX_STEP_MM / scale.max(0.1));
                    let pts_3d: Vec<[f64; 3]> = dense
                        .into_iter()
                        .map(|[x, y]| {
                            mapper.map_point(x * scale + u_offset, y * scale + v_offset, 0.0).0
                        })
                        .collect();
                    if pts_3d.len() >= 2 {
                        scribed_curves.push(pts_3d);
                    }
                }
                if scribed_curves.is_empty() {
                    return Err("Wrap Surface: scribe produced no 3D curves.".into());
                }
                let outputs: Vec<Arc<SketchOutput>> = scribed_curves
                    .into_iter()
                    .map(|pts| Arc::new(SketchOutput::from_spline_3d(pts, None)))
                    .collect();
                ctx.publish_sketch(node, outputs[0].clone());
                if outputs.len() == 1 {
                    return Ok(Part::from_sketch(outputs.into_iter().next().expect("one output")));
                }
                let sketches = outputs
                    .into_iter()
                    .map(|output| SketchInstance {
                        placement: nodecraft_exact::Placement::from_matrix(
                            nodecraft_exact::Affine3::from_linear_translation(
                                output.rotation,
                                output.offset,
                            ),
                        ),
                        output,
                    })
                    .collect();
                Ok(Part {
                    bodies: Vec::new(),
                    sketches,
                    datums: Vec::new(),
                    physics: None,
                    optics: None,
                })
            }
            "emboss" | "deboss" => {
                let is_emboss = mode == "emboss";
                let mut result_brep = target_body.brep().clone();

                for poly in &loops_2d {
                    if poly.len() < 3 {
                        continue;
                    }
                    let scaled: Vec<[f64; 2]> = poly
                        .iter()
                        .map(|&[x, y]| [x * scale + u_offset, y * scale + v_offset])
                        .collect();
                    let feature_brep =
                        build_wrapped_feature_brep(&mapper, &scaled, depth, is_emboss)?;
                    let op = if is_emboss { BooleanOp::Union } else { BooleanOp::Subtract };
                    let done = with_cx(|cx| {
                        scx_boolean::boolean(result_brep.inner(), feature_brep.inner(), op, cx)
                    })
                    .map_err(|error| format!("Wrap Surface {mode} boolean failed: {error}"))?;
                    result_brep =
                        result_brep.carry_changes(done.body, &done.changes, &[&feature_brep]);
                }

                let mut out_bodies = Vec::with_capacity(bodies.len());
                out_bodies.push(super::feature::in_part_colour(
                    &SolidBody::new(result_brep),
                    &bodies[..1],
                )?);
                for extra in &bodies[1..] {
                    out_bodies.push(extra.clone());
                }
                Ok(Part::from_bodies(out_bodies))
            }
            other => Err(format!(
                "Wrap Surface: unsupported mode `{other}` (expected `emboss`, `deboss`, or `scribe`)."
            )),
        }
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        5
    }

    fn output_kind(&self) -> OutputKind {
        OutputKind::Part
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(ToOwned::to_owned)
    }
}

/// Surface parameterization for wrapping 2D `(u_mm, v_mm)` coordinates onto a
/// target B-rep face.
enum WrapMapper {
    Cylinder {
        origin: [f64; 3],
        rx: [f64; 3],
        ry: [f64; 3],
        axis: [f64; 3],
        radius: f64,
        h_mid: f64,
        h_span: f64,
        sense: f64,
    },
    Plane {
        origin: [f64; 3],
        ux: [f64; 3],
        uy: [f64; 3],
        normal: [f64; 3],
    },
    Freeform {
        surface: Surface,
        sense: f64,
        u_scale: f64,
        v_scale: f64,
    },
}

impl WrapMapper {
    fn from_body(body: &SolidBody) -> Result<Self, String> {
        let brep = body.brep();
        // Prefer cylindrical face, then freeform/curved face, then planar face.
        let mut chosen_cyl: Option<Face<'_>> = None;
        let mut chosen_other: Option<Face<'_>> = None;
        let mut chosen_plane: Option<Face<'_>> = None;

        for face in brep.faces() {
            match face.surface() {
                Surface::Cylinder(_) if chosen_cyl.is_none() => chosen_cyl = Some(face),
                Surface::Plane(_) if chosen_plane.is_none() => chosen_plane = Some(face),
                _ if chosen_other.is_none() => chosen_other = Some(face),
                _ => {}
            }
        }

        if let Some(face) = chosen_cyl {
            let Surface::Cylinder(cyl) = face.surface() else { unreachable!() };
            let f = cyl.frame();
            let origin = [f.origin().x, f.origin().y, f.origin().z];
            let rx = [f.x().as_vec().x, f.x().as_vec().y, f.x().as_vec().z];
            let ry = [f.y().as_vec().x, f.y().as_vec().y, f.y().as_vec().z];
            let axis = [f.z().as_vec().x, f.z().as_vec().y, f.z().as_vec().z];
            let radius = cyl.radius().mm();
            let sense = face_outward_sense(face);

            let (mut h_min, mut h_max) = (f64::INFINITY, f64::NEG_INFINITY);
            for face_loop in face.loops() {
                for edge_use in face_loop.uses() {
                    let p = edge_use.edge().start().point();
                    let h = dot3(sub3([p.x, p.y, p.z], origin), axis);
                    h_min = h_min.min(h);
                    h_max = h_max.max(h);
                }
            }
            if !h_min.is_finite() {
                h_min = 0.0;
                h_max = 20.0;
            }
            return Ok(Self::Cylinder {
                origin,
                rx,
                ry,
                axis,
                radius,
                h_mid: 0.5 * (h_min + h_max),
                h_span: (h_max - h_min).max(1.0),
                sense,
            });
        }

        if let Some(face) = chosen_plane {
            let Surface::Plane(plane) = face.surface() else { unreachable!() };
            let f = plane.frame();
            let sense = face_outward_sense(face);
            let ux = [f.x().as_vec().x, f.x().as_vec().y, f.x().as_vec().z];
            let normal = scale3([f.z().as_vec().x, f.z().as_vec().y, f.z().as_vec().z], sense);
            let uy = cross3(normal, ux);
            let origin = face_centroid(face).unwrap_or([f.origin().x, f.origin().y, f.origin().z]);
            return Ok(Self::Plane { origin, ux, uy, normal });
        }

        if let Some(face) = chosen_other {
            let sense = face_outward_sense(face);
            let (lo, hi) = brep.bounds().unwrap_or(([-10.0; 3], [10.0; 3]));
            let span_u = (hi[0] - lo[0]).abs().max(10.0);
            let span_v = (hi[2] - lo[2]).abs().max(10.0);
            return Ok(Self::Freeform {
                surface: face.surface().clone(),
                sense,
                u_scale: 1.0 / span_u,
                v_scale: 1.0 / span_v,
            });
        }

        Err("Wrap Surface: target body has no faces.".into())
    }

    /// Map `(u_mm, v_mm, radial_offset)` to `(world_point, outward_unit_normal,
    /// tangent_u, tangent_v)`.
    fn map_point(
        &self,
        u_mm: f64,
        v_mm: f64,
        offset: f64,
    ) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        match self {
            Self::Cylinder { origin, rx, ry, axis, radius, h_mid, sense, .. } => {
                let theta = u_mm / radius.max(1.0e-6);
                let h = h_mid + v_mm;
                let rad = add3(scale3(*rx, theta.cos()), scale3(*ry, theta.sin()));
                let tangent_u = add3(scale3(*rx, -theta.sin()), scale3(*ry, theta.cos()));
                let normal = scale3(rad, *sense);
                let pt = add3(
                    add3(*origin, scale3(*axis, h)),
                    add3(scale3(rad, *radius), scale3(normal, offset)),
                );
                (pt, normal, tangent_u, *axis)
            }
            Self::Plane { origin, ux, uy, normal } => {
                let pt = add3(
                    *origin,
                    add3(add3(scale3(*ux, u_mm), scale3(*uy, v_mm)), scale3(*normal, offset)),
                );
                (pt, *normal, *ux, *uy)
            }
            Self::Freeform { surface, sense, u_scale, v_scale } => {
                let u = (0.5 + u_mm * u_scale).clamp(0.01, 0.99);
                let v = (0.5 + v_mm * v_scale).clamp(0.01, 0.99);
                let uv = Point2::new(u, v);
                let p = surface.point(uv);
                let n = surface
                    .normal(uv, [Approach::Above; 2])
                    .map(|u| scale3([u.as_vec().x, u.as_vec().y, u.as_vec().z], *sense))
                    .unwrap_or([0.0, 0.0, 1.0]);
                let p_u = surface.point(Point2::new((u + 1.0e-3).min(0.999), v));
                let tu = normalize3(sub3([p_u.x, p_u.y, p_u.z], [p.x, p.y, p.z]))
                    .unwrap_or([1.0, 0.0, 0.0]);
                let tv = normalize3(cross3(n, tu)).unwrap_or([0.0, 1.0, 0.0]);
                let tu = cross3(tv, n);
                let pt = add3([p.x, p.y, p.z], scale3(n, offset));
                (pt, n, tu, tv)
            }
        }
    }
}

/// Build an exact 3D B-rep boss (`is_emboss == true`) or cutter
/// (`is_emboss == false`) for one wrapped 2D polygon loop.
///
/// On a cylindrical target, the radial extrusion is clipped against a coaxial
/// exact analytic cylinder of radius `R + depth` (emboss) or `R - depth`
/// (deboss), so the resulting embossed crest or debossed pocket floor is an
/// exact `Surface::Cylinder`!
fn build_wrapped_feature_brep(
    mapper: &WrapMapper,
    poly_2d: &[[f64; 2]],
    depth: f64,
    is_emboss: bool,
) -> Result<Brep, String> {
    let (mut cx, mut cy) = (0.0, 0.0);
    for &[x, y] in poly_2d {
        cx += x;
        cy += y;
    }
    let n = poly_2d.len() as f64;
    cx /= n;
    cy /= n;

    let (origin_pt, normal, tangent_u, tangent_v) = mapper.map_point(cx, cy, 0.0);
    // Ensure right-handed frame: x = tangent_u, z = normal, y = z × x = tangent_v
    let x_vec = Vec3::new(tangent_u[0], tangent_u[1], tangent_u[2]);
    let z_vec = Vec3::new(normal[0], normal[1], normal[2]);
    let _ = tangent_v;
    let frame = Frame::new(Point3::new(origin_pt[0], origin_pt[1], origin_pt[2]), z_vec, x_vec)
        .ok_or_else(|| "Wrap Surface: degenerate local tangent frame.".to_owned())?;

    // Express polygon vertices relative to the loop centroid in the tangent frame.
    let local_poly: Vec<[f64; 2]> = poly_2d.iter().map(|&[x, y]| [x - cx, y - cy]).collect();
    let region = polygon_to_region(&local_poly)?;

    match mapper {
        WrapMapper::Cylinder { origin, axis, radius, h_mid, h_span, .. } => {
            let max_du = local_poly.iter().map(|p| p[0].abs()).fold(0.0_f64, f64::max);
            let half_angle = (max_du / radius.max(1.0e-6)).min(1.2);
            let sagitta = radius * (1.0 - half_angle.cos());

            let (z_lo, z_hi) = if is_emboss {
                (-(sagitta + depth.min(1.0) + 0.5), depth + 1.0)
            } else {
                (-(sagitta + depth + 1.0), depth.min(1.0) + 1.0)
            };
            let span = Span::new(Length::from_mm(z_lo), Length::from_mm(z_hi));
            let made = with_cx(|cx| scx_make::extrude(&region, &frame, span, cx))
                .map_err(|error| format!("Wrap Surface extrude: {error}"))?;
            let raw_brep = Brep::new(made.body);

            // Build coaxial exact cylinder to shape the outer crest / inner floor.
            let cyl_h = h_span + 40.0;
            let cyl_base = add3(*origin, scale3(*axis, h_mid - 0.5 * cyl_h));
            let ax_vec = Vec3::new(axis[0], axis[1], axis[2]);
            let ref_x = if axis[2].abs() < 0.9 { Vec3::Z } else { Vec3::X };
            let cyl_frame =
                Frame::new(Point3::new(cyl_base[0], cyl_base[1], cyl_base[2]), ax_vec, ref_x)
                    .ok_or_else(|| "Wrap Surface: degenerate cylinder frame.".to_owned())?;

            if is_emboss {
                let outer_r = radius + depth;
                let outer_cyl = with_cx(|cx| {
                    scx_make::cylinder(
                        &cyl_frame,
                        Length::from_mm(outer_r),
                        Length::from_mm(cyl_h),
                        cx,
                    )
                })
                .map_err(|error| format!("Wrap Surface emboss cap cylinder: {error}"))?;
                let clipped = with_cx(|cx| {
                    scx_boolean::boolean(
                        raw_brep.inner(),
                        &outer_cyl.body,
                        BooleanOp::Intersect,
                        cx,
                    )
                })
                .map_err(|error| format!("Wrap Surface emboss clip: {error}"))?;
                Ok(Brep::new(clipped.body))
            } else {
                let inner_r = (radius - depth).max(0.1);
                let inner_cyl = with_cx(|cx| {
                    scx_make::cylinder(
                        &cyl_frame,
                        Length::from_mm(inner_r),
                        Length::from_mm(cyl_h),
                        cx,
                    )
                })
                .map_err(|error| format!("Wrap Surface deboss floor cylinder: {error}"))?;
                let clipped = with_cx(|cx| {
                    scx_boolean::boolean(raw_brep.inner(), &inner_cyl.body, BooleanOp::Subtract, cx)
                })
                .map_err(|error| format!("Wrap Surface deboss clip: {error}"))?;
                Ok(Brep::new(clipped.body))
            }
        }
        _ => {
            let overlap = depth.min(1.0) * 0.25 + 0.1;
            let (z_lo, z_hi) = if is_emboss { (-overlap, depth) } else { (-depth, overlap) };
            let span = Span::new(Length::from_mm(z_lo), Length::from_mm(z_hi));
            let made = with_cx(|cx| scx_make::extrude(&region, &frame, span, cx))
                .map_err(|error| format!("Wrap Surface extrude: {error}"))?;
            Ok(Brep::new(made.body))
        }
    }
}

/// Extract closed 2D loops (or open polylines) from a sketch `Part`.
fn extract_2d_loops(profile_part: &Part) -> Result<Vec<Vec<[f64; 2]>>, String> {
    let mut raw_segs: Vec<Vec<[f64; 2]>> = Vec::new();
    for sketch_inst in &profile_part.sketches {
        let realized = sketch_inst.realized();
        for (idx, curve) in realized.sketch.curves.iter().enumerate() {
            if curve.construction || curve.centerline {
                continue;
            }
            let pts = realized.sketch.polyline(idx);
            if pts.len() >= 2 {
                raw_segs.push(pts.into_iter().map(|p| [p.x, p.y]).collect());
            }
        }
    }
    Ok(chain_2d_polylines(raw_segs))
}

fn chain_2d_polylines(mut segs: Vec<Vec<[f64; 2]>>) -> Vec<Vec<[f64; 2]>> {
    let tol = 1.0e-4;
    let mut chains = Vec::new();
    while !segs.is_empty() {
        let mut chain = segs.remove(0);
        if dist2(chain[0], *chain.last().expect("non-empty")) <= tol {
            // Remove closing duplicate vertex so polygon vertices are unique.
            if chain.len() > 3 {
                chain.pop();
            }
            chains.push(chain);
            continue;
        }
        loop {
            let tail = *chain.last().expect("non-empty");
            let head = chain[0];
            let mut merged = false;
            for i in 0..segs.len() {
                let s_head = segs[i][0];
                let s_tail = *segs[i].last().expect("non-empty");
                if dist2(tail, s_head) <= tol {
                    let s = segs.remove(i);
                    chain.extend_from_slice(&s[1..]);
                    merged = true;
                    break;
                }
                if dist2(tail, s_tail) <= tol {
                    let mut s = segs.remove(i);
                    s.reverse();
                    chain.extend_from_slice(&s[1..]);
                    merged = true;
                    break;
                }
                if dist2(head, s_tail) <= tol {
                    let mut s = segs.remove(i);
                    s.extend_from_slice(&chain[1..]);
                    chain = s;
                    merged = true;
                    break;
                }
                if dist2(head, s_head) <= tol {
                    let mut s = segs.remove(i);
                    s.reverse();
                    s.extend_from_slice(&chain[1..]);
                    chain = s;
                    merged = true;
                    break;
                }
            }
            if !merged || dist2(chain[0], *chain.last().expect("non-empty")) <= tol {
                break;
            }
        }
        if chain.len() > 3 && dist2(chain[0], *chain.last().expect("non-empty")) <= tol {
            chain.pop();
        }
        chains.push(chain);
    }
    chains
}

fn subdivide_2d_polyline(poly: &[[f64; 2]], max_step: f64) -> Vec<[f64; 2]> {
    if poly.len() < 2 {
        return poly.to_vec();
    }
    let step = max_step.max(0.25);
    let mut out = Vec::new();
    let count = poly.len();
    for i in 0..count {
        let a = poly[i];
        let b = poly[(i + 1) % count];
        let d = dist2(a, b);
        let segs = (d / step).ceil().max(1.0) as usize;
        for s in 0..segs {
            let t = s as f64 / segs as f64;
            out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        }
    }
    if let Some(&first) = out.first() {
        out.push(first);
    }
    out
}

fn face_outward_sense(face: Face<'_>) -> f64 {
    let front_solid = face.shell(FaceSide::Front).region().is_solid();
    let back_solid = face.shell(FaceSide::Back).region().is_solid();
    if front_solid && !back_solid { -1.0 } else { 1.0 }
}

fn face_centroid(face: Face<'_>) -> Option<[f64; 3]> {
    let mut sum = [0.0; 3];
    let mut count = 0usize;
    for face_loop in face.loops() {
        for edge_use in face_loop.uses() {
            let edge = edge_use.edge();
            match edge.shape() {
                EdgeShape::Curve { curve, interval } => {
                    let pm = curve.point(0.5 * (interval.min() + interval.max()));
                    sum[0] += pm.x;
                    sum[1] += pm.y;
                    sum[2] += pm.z;
                    count += 1;
                }
                _ => {
                    let p = edge.start().point();
                    sum[0] += p.x;
                    sum[1] += p.y;
                    sum[2] += p.z;
                    count += 1;
                }
            }
        }
    }
    (count > 0).then(|| [sum[0] / count as f64, sum[1] / count as f64, sum[2] / count as f64])
}

#[inline]
fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize3(a: [f64; 3]) -> Option<[f64; 3]> {
    let len = dot3(a, a).sqrt();
    (len > 1.0e-12).then(|| scale3(a, 1.0 / len))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestWrapTextEval {
        plane: Option<Arc<Part>>,
        shape: Option<Arc<Part>>,
        profile: Option<Arc<Part>>,
        published: Option<Arc<SketchOutput>>,
    }

    impl PartEval for TestWrapTextEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"plane") || ports.contains(&"frame") {
                Ok(self.plane.clone())
            } else if ports.contains(&"shape") {
                Ok(self.shape.clone())
            } else if ports.contains(&"profile") {
                Ok(self.profile.clone())
            } else {
                Ok(None)
            }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in wrap_text tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            match port {
                "plane" | "frame" if self.plane.is_some() => InputState::Active,
                "shape" if self.shape.is_some() => InputState::Active,
                "profile" if self.profile.is_some() => InputState::Active,
                _ => InputState::Unconnected,
            }
        }

        fn union_run(&mut self, _node: NodeView<'_>) -> Option<UnionRun> {
            None
        }

        fn input_parts(&mut self, _port: &str) -> Vec<Result<Arc<Part>, String>> {
            Vec::new()
        }

        fn input_sketch(&mut self, _port: &str) -> Result<Option<Arc<SketchOutput>>, String> {
            Ok(None)
        }

        fn input_sections(&mut self, _port: &str) -> Vec<InputSection> {
            Vec::new()
        }

        fn input_profile(&mut self, _ports: &[&str]) -> Result<ProfileInput, String> {
            Err("unused".into())
        }

        fn publish_sketch(&mut self, _node: NodeView<'_>, sketch: Arc<SketchOutput>) {
            self.published = Some(sketch);
        }

        fn cached_brep(
            &mut self,
            _node: NodeView<'_>,
        ) -> Result<Arc<nodecraft_solidcore::Brep>, String> {
            Err("unused".into())
        }

        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "wrap-text-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, _warnings: Vec<String>) {}

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn rect_sketch(w: f64, h: f64) -> Part {
        let mut sketch = crate::sketch::Sketch::new();
        let p0 = sketch.add_point(crate::sketch::Vec2::new(-w * 0.5, -h * 0.5), None).unwrap();
        let p1 = sketch.add_point(crate::sketch::Vec2::new(w * 0.5, -h * 0.5), None).unwrap();
        let p2 = sketch.add_point(crate::sketch::Vec2::new(w * 0.5, h * 0.5), None).unwrap();
        let p3 = sketch.add_point(crate::sketch::Vec2::new(-w * 0.5, h * 0.5), None).unwrap();
        sketch.add_line_pts(p0, p1, None).unwrap();
        sketch.add_line_pts(p1, p2, None).unwrap();
        sketch.add_line_pts(p2, p3, None).unwrap();
        sketch.add_line_pts(p3, p0, None).unwrap();
        Part::from_sketch(Arc::new(SketchOutput::new(sketch)))
    }

    fn cylinder_part(radius: f64, height: f64) -> Part {
        let node: nodecraft_protocol::Node = serde_json::from_value(serde_json::json!({
            "id": "cyl",
            "type": "primitive",
            "values": { "primitiveType": "cylinder", "radius": radius, "height": height }
        }))
        .expect("cylinder node");
        Part::from_brep(crate::nodes::primitive_brep(&node).expect("cylinder brep"))
    }

    #[test]
    fn text_3d_extrudes_solid_letters_and_outputs_2d_sketch_when_depth_zero() {
        let mut ctx = TestWrapTextEval { plane: None, shape: None, profile: None, published: None };
        let values = serde_json::json!({
            "text": "NC-01",
            "height": 10.0,
            "spacing": 1.15,
            "strokeWidth": 1.4,
            "depth": 2.5,
            "align": "center"
        });
        let view = NodeView::new("txt-3d", "text_3d", &values, false);
        let solid_part = Text3dNode.evaluate(view, &mut ctx).expect("text_3d solid");
        let bodies = solid_part.realized_bodies().expect("solid bodies");
        assert!(!bodies.is_empty(), "expected solid letter bodies");
        for body in &bodies {
            let (lo, hi) = body.brep().bounds().expect("letter bounds");
            assert!(
                (hi[2] - lo[2] - 2.5).abs() < 1.0e-3,
                "expected depth 2.5, got {}",
                hi[2] - lo[2]
            );
        }

        // Depth = 0 -> 2D sketch output
        let sketch_values = serde_json::json!({
            "text": "HI",
            "height": 12.0,
            "depth": 0.0,
            "align": "left"
        });
        let view2 = NodeView::new("txt-2d", "text_3d", &sketch_values, false);
        let sketch_part = Text3dNode.evaluate(view2, &mut ctx).expect("text_3d sketch");
        assert!(ctx.published.is_some());
        assert_eq!(sketch_part.sketches.len(), 1);
        assert!(!sketch_part.sketches[0].output.sketch.curves.is_empty());
    }

    #[test]
    fn wrap_surface_keeps_the_parts_colour() {
        let red = [1.0, 0.0, 0.0];
        let plain = cylinder_part(15.0, 30.0);
        let painted = Part::from_brep(plain.bodies[0].body.brep().with_uniform_color(red));
        for mode in ["emboss", "deboss"] {
            for (part, colour) in [(&painted, Some(red)), (&plain, None)] {
                let mut ctx = TestWrapTextEval {
                    plane: None,
                    shape: Some(Arc::new(part.clone())),
                    profile: Some(Arc::new(rect_sketch(4.0, 6.0))),
                    published: None,
                };
                let values = serde_json::json!({ "mode": mode, "depth": 1.5 });
                let wrapped = WrapSurfaceNode
                    .evaluate(NodeView::new("w", "wrap_surface", &values, false), &mut ctx)
                    .expect("wrap");
                let brep = wrapped.bodies[0].body.brep();
                assert!(brep.faces().count() > 3, "{mode} changed nothing");
                for face in brep.faces() {
                    assert_eq!(brep.face_colors().get(&face.id()).copied(), colour, "{mode}");
                }
            }
        }
    }

    #[test]
    fn wrap_surface_emboss_deboss_and_scribe_on_cylinder() {
        let cyl = cylinder_part(15.0, 30.0);
        let cyl_vol = nodecraft_layers::kernel_volume(cyl.realized_bodies().unwrap()[0].brep())
            .expect("cyl vol");
        let prof = rect_sketch(4.0, 6.0);

        // Emboss increases volume
        let mut ctx = TestWrapTextEval {
            plane: None,
            shape: Some(Arc::new(cyl.clone())),
            profile: Some(Arc::new(prof.clone())),
            published: None,
        };
        let emboss_vals = serde_json::json!({ "mode": "emboss", "depth": 1.5 });
        let emboss_part = WrapSurfaceNode
            .evaluate(NodeView::new("w-emb", "wrap_surface", &emboss_vals, false), &mut ctx)
            .expect("wrap emboss");
        let emboss_vol =
            nodecraft_layers::kernel_volume(emboss_part.realized_bodies().unwrap()[0].brep())
                .expect("emboss vol");
        assert!(
            emboss_vol > cyl_vol + 10.0,
            "emboss volume ({emboss_vol}) should exceed base cylinder ({cyl_vol})"
        );

        // Deboss decreases volume
        let deboss_vals = serde_json::json!({ "mode": "deboss", "depth": 1.5 });
        let deboss_part = WrapSurfaceNode
            .evaluate(NodeView::new("w-deb", "wrap_surface", &deboss_vals, false), &mut ctx)
            .expect("wrap deboss");
        let deboss_vol =
            nodecraft_layers::kernel_volume(deboss_part.realized_bodies().unwrap()[0].brep())
                .expect("deboss vol");
        assert!(
            deboss_vol < cyl_vol - 10.0,
            "deboss volume ({deboss_vol}) should be less than base cylinder ({cyl_vol})"
        );

        // Scribe emits 3D curve lying on cylinder radius 15.0
        let scribe_vals = serde_json::json!({ "mode": "scribe" });
        let scribe_part = WrapSurfaceNode
            .evaluate(NodeView::new("w-scr", "wrap_surface", &scribe_vals, false), &mut ctx)
            .expect("wrap scribe");
        assert_eq!(scribe_part.sketches.len(), 1);
        let pts = scribe_part.sketches[0].realized().path_3d_world().expect("scribed 3d pts");
        assert!(pts.len() >= 16);
        for p in &pts {
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((r - 15.0).abs() < 1.0e-4, "expected scribed point on R=15, got {r}");
        }
    }
}
