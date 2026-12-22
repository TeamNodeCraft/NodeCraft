//! 2D Drawing: project realized B-rep sharp/feature edges into multi-view
//! orthographic SVG engineering drawings with overall dimensions and a title
//! block, while passing the input `Part` through unchanged.

pub mod hlr;

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;

use nodecraft_data::DataValue;
use nodecraft_solidcore::SolidBody;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::hlr::{OrthoView, PreparedScene};

/// Default engineering sheet width (px, A3 landscape proportion).
const SHEET_WIDTH: f64 = 1100.0;
/// Default engineering sheet height (px, A3 landscape proportion).
const SHEET_HEIGHT: f64 = 780.0;
/// Chord tolerance (mm) for tessellating bodies for 2D drawing HLR & silhouettes.
const DRAWING_TESSELLATION_TOLERANCE_MM: f64 = 0.05;

/// Structured 2D engineering drawing sheet shared between the SVG exporter
/// and the interactive in-canvas 2D Drawing editor.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DrawingSheet {
    pub width: f64,
    pub height: f64,
    pub px_per_mm: f64,
    pub user_scale: f64,
    pub views_mode: String,
    pub title: String,
    pub edge_count: usize,
    pub size_mm: [f64; 3],
    pub views: Vec<DrawingViewData>,
    #[serde(default)]
    pub user_dimensions: Vec<DrawingUserDimension>,
    #[serde(default)]
    pub user_notes: Vec<DrawingUserNote>,
}

/// One projected orthographic/isometric viewport on the drawing sheet.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DrawingViewData {
    /// Lowercase identifier (`"top"`, `"front"`, `"right"`, `"iso"`).
    pub id: String,
    /// Display label (`"TOP"`, `"FRONT"`, `"RIGHT"`, `"ISO"`).
    pub label: String,
    /// Positioned viewport rectangle in sheet coordinates (base rect + offset).
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    /// User-applied translation offset from the default layout.
    pub offset: [f64; 2],
    /// Projected deduplicated 2D visible edge & silhouette segments `[x1, y1, x2, y2]` in sheet coords.
    pub segments: Vec<[f64; 4]>,
    /// Projected deduplicated 2D hidden (occluded) edge & silhouette segments `[x1, y1, x2, y2]`.
    #[serde(default)]
    pub hidden_segments: Vec<[f64; 4]>,
    /// Automatic overall horizontal/vertical dimension callouts for ortho views.
    pub auto_dim: Option<DrawingAutoDim>,
}

/// Overall width/height bounding dimensions for an orthographic view.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DrawingAutoDim {
    pub left: f64,
    pub top: f64,
    pub right: f64,
    pub bottom: f64,
    pub dim_h_mm: f64,
    pub dim_v_mm: f64,
}

/// User-placed point-to-point linear dimension in sheet coordinates.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DrawingUserDimension {
    pub p1: [f64; 2],
    pub p2: [f64; 2],
    pub offset: f64,
    #[serde(default)]
    pub label: String,
}

/// User-placed callout / leader note in sheet coordinates.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DrawingUserNote {
    pub anchor: [f64; 2],
    pub pos: [f64; 2],
    pub text: String,
}

/// Interactive layout/annotation overrides persisted on the `drawing` node's
/// `values` JSON (`viewOffsets`, `dimensions`, `notes`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DrawingLayoutOverrides {
    pub view_offsets: BTreeMap<String, [f64; 2]>,
    pub user_dimensions: Vec<DrawingUserDimension>,
    pub user_notes: Vec<DrawingUserNote>,
}

impl DrawingLayoutOverrides {
    pub fn from_node_values(values: &serde_json::Value) -> Self {
        let mut out = Self::default();
        if let Some(obj) = values.get("viewOffsets").and_then(serde_json::Value::as_object) {
            for (key, val) in obj {
                if let Some(arr) = val.as_array()
                    && arr.len() >= 2
                    && let (Some(dx), Some(dy)) = (arr[0].as_f64(), arr[1].as_f64())
                    && dx.is_finite()
                    && dy.is_finite()
                {
                    out.view_offsets.insert(key.to_ascii_lowercase(), [dx, dy]);
                }
            }
        }
        if let Some(dims) = values.get("dimensions")
            && let Ok(parsed) = serde_json::from_value::<Vec<DrawingUserDimension>>(dims.clone())
        {
            out.user_dimensions = parsed;
        }
        if let Some(notes) = values.get("notes")
            && let Ok(parsed) = serde_json::from_value::<Vec<DrawingUserNote>>(notes.clone())
        {
            out.user_notes = parsed;
        }
        out
    }
}

/// Generated SVG drawing and summary metadata.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DrawingReport {
    pub svg: String,
    pub edge_count: usize,
    pub size_mm: [f64; 3],
    pub sheet: DrawingSheet,
}

impl DrawingReport {
    /// Data outputs matching the `drawing` node contract (`svg`, `edgeCount`).
    #[must_use]
    pub fn data_outputs(&self) -> Vec<(String, DataValue)> {
        vec![
            ("svg".to_owned(), DataValue::Text(self.svg.clone())),
            ("edgeCount".to_owned(), DataValue::Number(self.edge_count as f64)),
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewKind {
    Front,
    Top,
    Right,
    Iso,
}

impl ViewKind {
    fn label(self) -> &'static str {
        match self {
            Self::Front => "FRONT",
            Self::Top => "TOP",
            Self::Right => "RIGHT",
            Self::Iso => "ISO",
        }
    }

    #[must_use]
    pub fn ortho_view(self) -> OrthoView {
        match self {
            // Front: looking from -Y toward +Y with +Z up -> right=+X, up=+Z, back=-Y
            Self::Front => {
                OrthoView::from_basis([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0])
            }
            // Top: looking from +Z toward -Z with +Y up -> right=+X, up=+Y, back=+Z
            Self::Top => OrthoView::from_basis([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            // Right: looking from +X toward -X with +Z up -> right=+Y, up=+Z, back=+X
            Self::Right => OrthoView::from_basis([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            // Iso: front-right-top (+1, -1, +1) looking toward origin with +Z up
            Self::Iso => {
                let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
                let inv_s3 = 1.0 / 3.0_f64.sqrt();
                let inv_s6 = 1.0 / 6.0_f64.sqrt();
                OrthoView::from_basis(
                    [inv_s2, inv_s2, 0.0],
                    [-inv_s6, inv_s6, 2.0 * inv_s6],
                    [inv_s3, -inv_s3, inv_s3],
                )
            }
        }
    }

    fn dim_labels(self, size: [f64; 3]) -> Option<(f64, f64)> {
        match self {
            Self::Front => Some((size[0], size[2])),
            Self::Top => Some((size[0], size[1])),
            Self::Right => Some((size[1], size[2])),
            Self::Iso => None,
        }
    }
}

#[derive(Clone, Copy)]
struct ViewportRect {
    kind: ViewKind,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

fn canonical_seg2_key(a: [f64; 2], b: [f64; 2]) -> Option<([i64; 2], [i64; 2])> {
    let qa = [(a[0] * 20.0).round() as i64, (a[1] * 20.0).round() as i64];
    let qb = [(b[0] * 20.0).round() as i64, (b[1] * 20.0).round() as i64];
    if qa == qb {
        return None;
    }
    if qa <= qb { Some((qa, qb)) } else { Some((qb, qa)) }
}

/// Tessellate all realized bodies (hitting `scx-tess`'s display cache) and
/// compute their combined world bounding box and B-rep edge count.
pub fn collect_drawing_displays(
    realized: &[nodecraft_solidcore::SolidBody],
) -> (Vec<nodecraft_layers::TessDisplay>, usize, [f64; 3], [f64; 3]) {
    let per_body: Vec<_> = realized
        .par_iter()
        .map(|solid| {
            let brep = solid.brep();
            let mut bmin = [f64::INFINITY; 3];
            let mut bmax = [f64::NEG_INFINITY; 3];
            let mut has_bounds = false;
            if let Some((lo, hi)) = brep.bounds() {
                has_bounds = true;
                for axis in 0..3 {
                    bmin[axis] = bmin[axis].min(lo[axis]);
                    bmax[axis] = bmax[axis].max(hi[axis]);
                }
            }
            let Ok(display) =
                nodecraft_layers::tessellate_kernel(brep, DRAWING_TESSELLATION_TOLERANCE_MM)
            else {
                return (None, 0usize, bmin, bmax, has_bounds);
            };
            for face in &display.plan.faces {
                for p in &face.positions {
                    has_bounds = true;
                    bmin[0] = bmin[0].min(p.x);
                    bmin[1] = bmin[1].min(p.y);
                    bmin[2] = bmin[2].min(p.z);
                    bmax[0] = bmax[0].max(p.x);
                    bmax[1] = bmax[1].max(p.y);
                    bmax[2] = bmax[2].max(p.z);
                }
            }
            let edges = display
                .plan
                .edges
                .iter()
                .enumerate()
                .filter(|(i, _)| {
                    let is_seam = display.edge_classes.get(*i).is_some_and(|c| c.is_seam());
                    let is_smooth = display.edge_classes.get(*i).is_some_and(|c| c.is_smooth());
                    !is_seam && !is_smooth
                })
                .count();
            (Some(display), edges, bmin, bmax, has_bounds)
        })
        .collect();

    let mut displays = Vec::with_capacity(per_body.len());
    let mut brep_edges = 0usize;
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    let mut has_bounds = false;

    for (disp, edges, bmin, bmax, body_has_bounds) in per_body {
        if body_has_bounds {
            has_bounds = true;
            for axis in 0..3 {
                min[axis] = min[axis].min(bmin[axis]);
                max[axis] = max[axis].max(bmax[axis]);
            }
        }
        brep_edges += edges;
        if let Some(d) = disp {
            displays.push(d);
        }
    }

    if !has_bounds {
        min = [0.0; 3];
        max = [0.0; 3];
    }
    (displays, brep_edges, min, max)
}

fn viewports_for_mode(views: &str) -> Vec<ViewportRect> {
    // Inner drawable area: x = 24..1076 (w = 1052), y = 24..756 (h = 732).
    // Title block occupies bottom-right: x = 736..1076, y = 656..756.
    match views {
        "top" => vec![ViewportRect { kind: ViewKind::Top, x: 40.0, y: 40.0, w: 1020.0, h: 600.0 }],
        "front" => {
            vec![ViewportRect { kind: ViewKind::Front, x: 40.0, y: 40.0, w: 1020.0, h: 600.0 }]
        }
        "ortho3" => vec![
            ViewportRect { kind: ViewKind::Top, x: 40.0, y: 40.0, w: 495.0, h: 325.0 },
            ViewportRect { kind: ViewKind::Front, x: 40.0, y: 390.0, w: 495.0, h: 335.0 },
            ViewportRect { kind: ViewKind::Right, x: 565.0, y: 390.0, w: 495.0, h: 250.0 },
        ],
        _ => vec![
            ViewportRect { kind: ViewKind::Top, x: 40.0, y: 40.0, w: 495.0, h: 325.0 },
            ViewportRect { kind: ViewKind::Iso, x: 565.0, y: 40.0, w: 495.0, h: 325.0 },
            ViewportRect { kind: ViewKind::Front, x: 40.0, y: 390.0, w: 495.0, h: 335.0 },
            ViewportRect { kind: ViewKind::Right, x: 565.0, y: 390.0, w: 495.0, h: 250.0 },
        ],
    }
}

fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn format_scale_label(scale: f64) -> String {
    if scale >= 1.0 {
        format!("{scale:.2}:1")
    } else if scale > 0.0 {
        format!("1:{:.2}", 1.0 / scale)
    } else {
        "1.00:1".to_owned()
    }
}

/// Generate a multi-view orthographic SVG engineering drawing from realized solid bodies.
pub fn generate_drawing(
    realized: &[SolidBody],
    views: &str,
    scale: f64,
    title: &str,
) -> Result<DrawingReport, String> {
    generate_drawing_with_overrides(
        realized,
        views,
        scale,
        title,
        &DrawingLayoutOverrides::default(),
    )
}

/// Generate a multi-view orthographic SVG engineering drawing and structured
/// [`DrawingSheet`] from realized solid bodies, honoring interactive view
/// offsets, user dimensions, and notes.
pub fn generate_drawing_with_overrides(
    realized: &[SolidBody],
    views: &str,
    scale: f64,
    title: &str,
    overrides: &DrawingLayoutOverrides,
) -> Result<DrawingReport, String> {
    let user_scale = if scale.is_finite() && scale > 0.0 { scale.clamp(0.01, 100.0) } else { 1.0 };
    let (displays, edge_count, min, max) = collect_drawing_displays(realized);
    let size_mm =
        [(max[0] - min[0]).max(0.0), (max[1] - min[1]).max(0.0), (max[2] - min[2]).max(0.0)];

    let viewports = viewports_for_mode(views);

    // Parallel BVH mesh-HLR (`hlr`) with true curved silhouettes and exact
    // triangle-plane occlusion, prepared once and projected across all views
    // in parallel. Guaranteed bounded work (never hangs on NURBS intersections).
    struct ProjectedView {
        rect: ViewportRect,
        offset: [f64; 2],
        visible_segs: Vec<([f64; 2], [f64; 2])>,
        hidden_segs: Vec<([f64; 2], [f64; 2])>,
        bounds_min: [f64; 2],
        bounds_max: [f64; 2],
    }

    let prepared_scene = PreparedScene::new(&displays);
    let projected_views: Vec<ProjectedView> = viewports
        .into_par_iter()
        .map(|base_rect| {
            let key = base_rect.kind.label().to_ascii_lowercase();
            let offset = overrides.view_offsets.get(&key).copied().unwrap_or([0.0, 0.0]);
            let rect = ViewportRect {
                kind: base_rect.kind,
                x: base_rect.x + offset[0],
                y: base_rect.y + offset[1],
                w: base_rect.w,
                h: base_rect.h,
            };
            let (visible_segs, hidden_segs) = prepared_scene.project_view(rect.kind.ortho_view());
            let mut pmin = [f64::INFINITY; 2];
            let mut pmax = [f64::NEG_INFINITY; 2];
            for &(pa, pb) in visible_segs.iter().chain(hidden_segs.iter()) {
                for p in [pa, pb] {
                    pmin[0] = pmin[0].min(p[0]);
                    pmin[1] = pmin[1].min(p[1]);
                    pmax[0] = pmax[0].max(p[0]);
                    pmax[1] = pmax[1].max(p[1]);
                }
            }
            if visible_segs.is_empty() && hidden_segs.is_empty() {
                pmin = [0.0, 0.0];
                pmax = [1.0, 1.0];
            }
            ProjectedView {
                rect,
                offset,
                visible_segs,
                hidden_segs,
                bounds_min: pmin,
                bounds_max: pmax,
            }
        })
        .collect();

    let mut shared_fit_scale = f64::INFINITY;
    for pv in &projected_views {
        let span_x = (pv.bounds_max[0] - pv.bounds_min[0]).max(1.0e-3);
        let span_y = (pv.bounds_max[1] - pv.bounds_min[1]).max(1.0e-3);
        let pad_x = 90.0;
        let pad_y = 80.0;
        let avail_w = (pv.rect.w - pad_x).max(40.0);
        let avail_h = (pv.rect.h - pad_y).max(40.0);
        let fit = (avail_w / span_x).min(avail_h / span_y);
        if fit.is_finite() && fit > 0.0 {
            shared_fit_scale = shared_fit_scale.min(fit);
        }
    }

    if !shared_fit_scale.is_finite() || shared_fit_scale <= 0.0 {
        shared_fit_scale = 1.0;
    }
    let px_per_mm = shared_fit_scale * user_scale;

    let mut sheet_views = Vec::with_capacity(projected_views.len());
    for pv in &projected_views {
        let r = pv.rect;
        let mid_x = 0.5 * (pv.bounds_min[0] + pv.bounds_max[0]);
        let mid_y = 0.5 * (pv.bounds_min[1] + pv.bounds_max[1]);
        let cx = r.x + r.w * 0.5;
        let cy = r.y + r.h * 0.52;

        let map_pt = |p: [f64; 2]| -> [f64; 2] {
            [cx + (p[0] - mid_x) * px_per_mm, cy + (p[1] - mid_y) * px_per_mm]
        };

        let mut seen_vis: HashSet<([i64; 2], [i64; 2])> = HashSet::new();
        let mut segments = Vec::with_capacity(pv.visible_segs.len());
        for &(a, b) in &pv.visible_segs {
            let sa = map_pt(a);
            let sb = map_pt(b);
            if let Some(key) = canonical_seg2_key(sa, sb)
                && seen_vis.insert(key)
            {
                segments.push([sa[0], sa[1], sb[0], sb[1]]);
            }
        }

        let mut seen_hid: HashSet<([i64; 2], [i64; 2])> = HashSet::new();
        let mut hidden_segments = Vec::with_capacity(pv.hidden_segs.len());
        for &(a, b) in &pv.hidden_segs {
            let sa = map_pt(a);
            let sb = map_pt(b);
            if let Some(key) = canonical_seg2_key(sa, sb)
                && !seen_vis.contains(&key)
                && seen_hid.insert(key)
            {
                hidden_segments.push([sa[0], sa[1], sb[0], sb[1]]);
            }
        }

        let auto_dim = if let Some((dim_h_mm, dim_v_mm)) = r.kind.dim_labels(size_mm)
            && (!pv.visible_segs.is_empty() || !pv.hidden_segs.is_empty())
        {
            let b_lo = map_pt(pv.bounds_min);
            let b_hi = map_pt(pv.bounds_max);
            Some(DrawingAutoDim {
                left: b_lo[0].min(b_hi[0]),
                top: b_lo[1].min(b_hi[1]),
                right: b_lo[0].max(b_hi[0]),
                bottom: b_lo[1].max(b_hi[1]),
                dim_h_mm,
                dim_v_mm,
            })
        } else {
            None
        };

        sheet_views.push(DrawingViewData {
            id: r.kind.label().to_ascii_lowercase(),
            label: r.kind.label().to_owned(),
            x: r.x,
            y: r.y,
            w: r.w,
            h: r.h,
            offset: pv.offset,
            segments,
            hidden_segments,
            auto_dim,
        });
    }

    let sheet = DrawingSheet {
        width: SHEET_WIDTH,
        height: SHEET_HEIGHT,
        px_per_mm,
        user_scale,
        views_mode: views.to_owned(),
        title: if title.trim().is_empty() { "Drawing".to_owned() } else { title.trim().to_owned() },
        edge_count,
        size_mm,
        views: sheet_views,
        user_dimensions: overrides.user_dimensions.clone(),
        user_notes: overrides.user_notes.clone(),
    };

    let svg = render_sheet_svg(&sheet);
    Ok(DrawingReport { svg, edge_count, size_mm, sheet })
}

/// Render a [`DrawingSheet`] into a standalone engineering SVG document.
pub fn render_sheet_svg(sheet: &DrawingSheet) -> String {
    let mut svg = String::with_capacity(8192);
    let _ = writeln!(
        svg,
        r#"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <defs>
    <style>
      .sheet-bg {{ fill: #ffffff; }}
      .border-outer {{ fill: none; stroke: #0f172a; stroke-width: 2; }}
      .border-inner {{ fill: none; stroke: #334155; stroke-width: 1; }}
      .vp-frame {{ fill: none; stroke: #e2e8f0; stroke-width: 0.75; stroke-dasharray: 4 3; }}
      .edge {{ stroke: #0f172a; stroke-width: 1.25; stroke-linecap: round; fill: none; }}
      .edge-hidden {{ stroke: #94a3b8; stroke-width: 0.85; stroke-dasharray: 5 3; stroke-linecap: round; fill: none; }}
      .dim-line {{ stroke: #2563eb; stroke-width: 0.9; fill: none; }}
      .dim-ext {{ stroke: #94a3b8; stroke-width: 0.7; fill: none; }}
      .dim-text {{ fill: #1d4ed8; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }}
      .note-leader {{ stroke: #0f172a; stroke-width: 0.9; fill: none; }}
      .note-text {{ fill: #0f172a; font-family: ui-sans-serif, system-ui, sans-serif; font-size: 11px; font-weight: 600; }}
      .vp-label {{ fill: #334155; font-family: ui-sans-serif, system-ui, sans-serif; font-size: 12px; font-weight: 700; letter-spacing: 1.2px; }}
      .tb-box {{ fill: #f8fafc; stroke: #0f172a; stroke-width: 1.4; }}
      .tb-div {{ stroke: #475569; stroke-width: 0.9; }}
      .tb-title {{ fill: #0f172a; font-family: ui-sans-serif, system-ui, sans-serif; font-size: 15px; font-weight: 700; }}
      .tb-meta {{ fill: #334155; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }}
      .tb-cap {{ fill: #64748b; font-family: ui-sans-serif, system-ui, sans-serif; font-size: 9px; font-weight: 600; letter-spacing: 0.8px; }}
    </style>"#,
        w = sheet.width as u32,
        h = sheet.height as u32,
    );

    for (idx, view) in sheet.views.iter().enumerate() {
        let _ = writeln!(
            svg,
            r#"    <clipPath id="vp-clip-{idx}"><rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}"/></clipPath>"#,
            view.x, view.y, view.w, view.h
        );
    }
    svg.push_str("  </defs>\n");

    // Sheet background and double engineering border.
    let _ = writeln!(
        svg,
        r#"  <rect class="sheet-bg" x="0" y="0" width="{w}" height="{h}"/>
  <rect class="border-outer" x="14" y="14" width="{ow}" height="{oh}"/>
  <rect class="border-inner" x="22" y="22" width="{iw}" height="{ih}"/>"#,
        w = sheet.width as u32,
        h = sheet.height as u32,
        ow = (sheet.width - 28.0) as u32,
        oh = (sheet.height - 28.0) as u32,
        iw = (sheet.width - 44.0) as u32,
        ih = (sheet.height - 44.0) as u32,
    );

    // Render each viewport from the shared sheet data.
    for (idx, view) in sheet.views.iter().enumerate() {
        let _ = writeln!(
            svg,
            r#"  <g id="view-{}" clip-path="url(#vp-clip-{idx})">
    <rect class="vp-frame" x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}"/>
    <text class="vp-label" x="{:.1}" y="{:.1}">{}</text>"#,
            view.id,
            view.x,
            view.y,
            view.w,
            view.h,
            view.x + 10.0,
            view.y + 18.0,
            view.label,
        );

        for seg in &view.hidden_segments {
            let _ = writeln!(
                svg,
                r#"    <line class="edge-hidden" x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}"/>"#,
                seg[0], seg[1], seg[2], seg[3]
            );
        }

        for seg in &view.segments {
            let _ = writeln!(
                svg,
                r#"    <line class="edge" x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}"/>"#,
                seg[0], seg[1], seg[2], seg[3]
            );
        }

        if let Some(dim) = &view.auto_dim {
            let dim_y = (dim.bottom + 18.0).min(view.y + view.h - 14.0);
            let _ = writeln!(
                svg,
                r#"    <line class="dim-ext" x1="{left:.2}" y1="{bottom:.2}" x2="{left:.2}" y2="{ey:.2}"/>
    <line class="dim-ext" x1="{right:.2}" y1="{bottom:.2}" x2="{right:.2}" y2="{ey:.2}"/>
    <line class="dim-line" x1="{left:.2}" y1="{dim_y:.2}" x2="{right:.2}" y2="{dim_y:.2}"/>
    <line class="dim-line" x1="{left:.2}" y1="{t0:.2}" x2="{left:.2}" y2="{t1:.2}"/>
    <line class="dim-line" x1="{right:.2}" y1="{t0:.2}" x2="{right:.2}" y2="{t1:.2}"/>
    <text class="dim-text" x="{mx:.2}" y="{ty:.2}" text-anchor="middle">{dim_h:.1} mm</text>"#,
                left = dim.left,
                right = dim.right,
                bottom = dim.bottom,
                ey = dim_y + 4.0,
                t0 = dim_y - 3.5,
                t1 = dim_y + 3.5,
                mx = 0.5 * (dim.left + dim.right),
                ty = dim_y + 12.0,
                dim_h = dim.dim_h_mm,
            );

            let dim_x = (dim.right + 18.0).min(view.x + view.w - 42.0);
            let _ = writeln!(
                svg,
                r#"    <line class="dim-ext" x1="{right:.2}" y1="{top:.2}" x2="{ex:.2}" y2="{top:.2}"/>
    <line class="dim-ext" x1="{right:.2}" y1="{bottom:.2}" x2="{ex:.2}" y2="{bottom:.2}"/>
    <line class="dim-line" x1="{dim_x:.2}" y1="{top:.2}" x2="{dim_x:.2}" y2="{bottom:.2}"/>
    <line class="dim-line" x1="{x0:.2}" y1="{top:.2}" x2="{x1:.2}" y2="{top:.2}"/>
    <line class="dim-line" x1="{x0:.2}" y1="{bottom:.2}" x2="{x1:.2}" y2="{bottom:.2}"/>
    <text class="dim-text" x="{tx:.2}" y="{my:.2}" text-anchor="start">{dim_v:.1} mm</text>"#,
                right = dim.right,
                top = dim.top,
                bottom = dim.bottom,
                ex = dim_x + 4.0,
                x0 = dim_x - 3.5,
                x1 = dim_x + 3.5,
                tx = dim_x + 6.0,
                my = 0.5 * (dim.top + dim.bottom) + 4.0,
                dim_v = dim.dim_v_mm,
            );
        }

        svg.push_str("  </g>\n");
    }

    // User-placed point-to-point dimensions.
    if !sheet.user_dimensions.is_empty() {
        svg.push_str("  <g id=\"user-dimensions\">\n");
        for dim in &sheet.user_dimensions {
            let dx = dim.p2[0] - dim.p1[0];
            let dy = dim.p2[1] - dim.p1[1];
            let len_px = (dx * dx + dy * dy).sqrt();
            if len_px < 1.0e-3 {
                continue;
            }
            let nx = -dy / len_px;
            let ny = dx / len_px;
            let d1 = [dim.p1[0] + nx * dim.offset, dim.p1[1] + ny * dim.offset];
            let d2 = [dim.p2[0] + nx * dim.offset, dim.p2[1] + ny * dim.offset];
            let label = if dim.label.trim().is_empty() {
                let mm = if sheet.px_per_mm > 1.0e-6 { len_px / sheet.px_per_mm } else { len_px };
                format!("{mm:.1} mm")
            } else {
                xml_escape(dim.label.trim())
            };
            let mx = 0.5 * (d1[0] + d2[0]);
            let my = 0.5 * (d1[1] + d2[1]) - 5.0;
            let _ = writeln!(
                svg,
                r#"    <line class="dim-ext" x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}"/>
    <line class="dim-ext" x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}"/>
    <line class="dim-line" x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}"/>
    <text class="dim-text" x="{mx:.2}" y="{my:.2}" text-anchor="middle">{label}</text>"#,
                dim.p1[0],
                dim.p1[1],
                d1[0],
                d1[1],
                dim.p2[0],
                dim.p2[1],
                d2[0],
                d2[1],
                d1[0],
                d1[1],
                d2[0],
                d2[1],
            );
        }
        svg.push_str("  </g>\n");
    }

    // User-placed callout notes.
    if !sheet.user_notes.is_empty() {
        svg.push_str("  <g id=\"user-notes\">\n");
        for note in &sheet.user_notes {
            let safe = xml_escape(note.text.trim());
            let _ = writeln!(
                svg,
                r##"    <line class="note-leader" x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}"/>
    <circle cx="{:.2}" cy="{:.2}" r="2.2" fill="#0f172a"/>
    <text class="note-text" x="{:.2}" y="{:.2}">{safe}</text>"##,
                note.anchor[0],
                note.anchor[1],
                note.pos[0],
                note.pos[1],
                note.anchor[0],
                note.anchor[1],
                note.pos[0] + 4.0,
                note.pos[1] - 4.0,
            );
        }
        svg.push_str("  </g>\n");
    }

    // Engineering title block (bottom-right).
    let tb_x = 736.0;
    let tb_y = 656.0;
    let tb_w = 340.0;
    let tb_h = 100.0;
    let safe_title = xml_escape(&sheet.title);
    let scale_str = format_scale_label(sheet.user_scale);
    let proj_str = match sheet.views_mode.as_str() {
        "ortho4" => "ORTHO 4-VIEW",
        "ortho3" => "ORTHO 3-VIEW",
        "top" => "TOP VIEW",
        "front" => "FRONT VIEW",
        _ => "ORTHOGRAPHIC",
    };

    let _ = writeln!(
        svg,
        r#"  <g id="title-block">
    <rect class="tb-box" x="{tb_x:.1}" y="{tb_y:.1}" width="{tb_w:.1}" height="{tb_h:.1}"/>
    <line class="tb-div" x1="{tb_x:.1}" y1="{r1:.1}" x2="{rx:.1}" y2="{r1:.1}"/>
    <line class="tb-div" x1="{tb_x:.1}" y1="{r2:.1}" x2="{rx:.1}" y2="{r2:.1}"/>
    <line class="tb-div" x1="{c1:.1}" y1="{r1:.1}" x2="{c1:.1}" y2="{ry:.1}"/>
    <text class="tb-cap" x="{tx:.1}" y="{y_tcap:.1}">TITLE</text>
    <text class="tb-title" x="{tx:.1}" y="{y_title:.1}">{safe_title}</text>
    <text class="tb-cap" x="{tx:.1}" y="{y_r1cap:.1}">OVERALL (W × D × H)</text>
    <text class="tb-meta" x="{tx:.1}" y="{y_r1val:.1}">{w_mm:.1} × {d_mm:.1} × {h_mm:.1} mm</text>
    <text class="tb-cap" x="{c1x:.1}" y="{y_r1cap:.1}">SCALE</text>
    <text class="tb-meta" x="{c1x:.1}" y="{y_r1val:.1}">{scale_str}</text>
    <text class="tb-cap" x="{tx:.1}" y="{y_r2cap:.1}">PROJECTION</text>
    <text class="tb-meta" x="{tx:.1}" y="{y_r2val:.1}">{proj_str}</text>
    <text class="tb-cap" x="{c1x:.1}" y="{y_r2cap:.1}">EDGES</text>
    <text class="tb-meta" x="{c1x:.1}" y="{y_r2val:.1}">{edge_count}</text>
  </g>
</svg>"#,
        r1 = tb_y + 38.0,
        r2 = tb_y + 69.0,
        rx = tb_x + tb_w,
        ry = tb_y + tb_h,
        c1 = tb_x + 215.0,
        tx = tb_x + 10.0,
        c1x = tb_x + 225.0,
        y_tcap = tb_y + 12.0,
        y_title = tb_y + 30.0,
        y_r1cap = tb_y + 49.0,
        y_r1val = tb_y + 63.0,
        y_r2cap = tb_y + 80.0,
        y_r2val = tb_y + 94.0,
        w_mm = sheet.size_mm[0],
        d_mm = sheet.size_mm[1],
        h_mm = sheet.size_mm[2],
        edge_count = sheet.edge_count,
    );

    svg
}

pub fn write_drawing_file(output_folder: &str, output_file: &str, svg: &str) -> Result<(), String> {
    let folder = output_folder.trim();
    if folder.is_empty() {
        return Ok(());
    }
    let dir = Path::new(folder);
    std::fs::create_dir_all(dir)
        .map_err(|err| format!("2D Drawing failed to create directory {}: {err}", dir.display()))?;
    let file_name = output_file.trim();
    let file_name = if file_name.is_empty() { "drawing.svg" } else { file_name };
    let path = dir.join(file_name);
    std::fs::write(&path, svg)
        .map_err(|err| format!("2D Drawing failed to write {}: {err}", path.display()))
}
