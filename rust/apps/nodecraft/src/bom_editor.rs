//! Interactive in-canvas Bill of Materials (BOM) viewer.
//!
//! Renders the structured [`BomReport`] produced by a `bom` node directly
//! inside the node-editor pane (mirroring the 2D Drawing viewer and embedded
//! Script editor), with KPI summary cards, a stacked mass-breakdown bar,
//! live search/sorting, material tag pills, and a bottom export bar.

use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use eframe::egui;
use nodecraft_display::PlanInstance;
use nodecraft_engine::{BomReport, BomRow};
use solidcore_record::Vec3;
use solidcraft_geom::Mesh as CraftMesh;
use solidcraft_viewport::{Camera, Rgb, Scene, SceneLine, SceneMesh};

/// Column used to sort the BOM table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BomSortColumn {
    Index,
    Part,
    Qty,
    UnitMass,
    #[default]
    TotalMass,
}

/// Display layout for the BOM table: grouped git-pipe hierarchy or flat cut-list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BomViewMode {
    #[default]
    Tree,
    Flat,
}

/// Stable selection identity for either a main category/sub-assembly group row
/// or an individual stock-variant BOM row.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BomSelectionKey {
    Group(String),
    Row { part: String, stock_mm: String },
}

/// Cached rasterized isometric thumbnail of the selected part/sub-assembly (or full assembly).
pub struct BomThumbnailCache {
    key: (u64, u64),
    texture: egui::TextureHandle,
}

impl std::fmt::Debug for BomThumbnailCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BomThumbnailCache").field("key", &self.key).finish()
    }
}

/// Persistent UI state for the active BOM viewer session.
#[derive(Clone, Debug)]
pub struct BomEditorState {
    pub node_id: String,
    pub display_name: String,
    pub search: String,
    pub view_mode: BomViewMode,
    pub sort_col: BomSortColumn,
    pub sort_desc: bool,
    /// Currently selected row or main part/category group.
    pub selected_key: Option<BomSelectionKey>,
    /// Main part / category group IDs that are currently collapsed in Tree mode.
    pub collapsed_groups: BTreeSet<String>,
    /// User-adjusted column widths for `[Part, Qty, Stock, Unit, Total, Share]`.
    /// `None` uses the default equal-stretch layout; double-clicking any divider resets.
    pub col_widths: Option<[f32; 6]>,
    /// Last `avail_cols_w` observed so live panel resizing stretches/shrinks
    /// custom column widths evenly until each column hits its max/min cap.
    last_avail_cols_w: Option<f32>,
    pub scroll_to_selected: bool,
    pub status_toast: Option<(String, f64)>,
    thumbnail: Option<Arc<BomThumbnailCache>>,
}

impl BomEditorState {
    pub fn open(node_id: String, display_name: String) -> Self {
        Self {
            node_id,
            display_name,
            search: String::new(),
            view_mode: BomViewMode::Tree,
            sort_col: BomSortColumn::TotalMass,
            sort_desc: true,
            selected_key: None,
            collapsed_groups: BTreeSet::new(),
            col_widths: None,
            last_avail_cols_w: None,
            scroll_to_selected: false,
            status_toast: None,
            thumbnail: None,
        }
    }

    pub fn sync_title(&mut self, display_name: &str) {
        if self.display_name != display_name {
            self.display_name = display_name.to_owned();
        }
    }
}

/// Actions emitted by [`show_bom_editor`] back to `app.rs`.
#[derive(Clone, Debug, Default)]
pub struct BomEditorOutput {
    pub copy_csv: bool,
    pub copy_markdown: bool,
    pub export_csv: bool,
    pub export_json: bool,
    pub close_requested: bool,
    /// Set whenever the selected BOM row/group changes (by click or keyboard).
    pub selection_changed: bool,
    /// 0-based body indices in the evaluated [`Part`] corresponding to the
    /// newly selected BOM row or group (empty when deselected).
    pub selected_body_indices: Vec<usize>,
}

/// Stable identity key for an individual [`BomRow`].
#[must_use]
pub fn bom_row_key(row: &BomRow) -> BomSelectionKey {
    BomSelectionKey::Row { part: row.part.clone(), stock_mm: row.stock_mm.clone() }
}

/// Classify whether a part name represents a COTS / bought-out hardware item.
#[must_use]
pub fn is_cots_part(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower.starts_with("cots")
        || lower.contains("bearing")
        || lower.contains("fastener")
        || lower.contains("screw")
        || lower.contains("bolt")
        || lower.contains("washer")
        || lower.contains("circlip")
        || lower.contains("dowel")
        || lower.contains("o-ring")
        || lower.contains("retaining ring")
}

/// One visible row in the BOM table (either a main trunk part/category or a
/// branched child stock variant).
#[derive(Clone, Debug)]
pub struct BomDisplayEntry {
    pub key: BomSelectionKey,
    pub label: String,
    pub tag: Option<String>,
    pub orig_index: usize,
    pub qty: usize,
    pub stock_mm: String,
    pub unit_mass_g: Option<f64>,
    pub total_mass_g: f64,
    pub volume_mm3: f64,
    pub body_indices: Vec<usize>,
    /// `0` = main trunk (main part / category), `1` = branched child stock row.
    pub lane: usize,
    /// Present for collapsible group headers on lane 0.
    pub group_id: Option<String>,
    /// Index in the visible `entries` slice of this child's parent group.
    pub parent_vis_idx: Option<usize>,
    pub is_collapsed: bool,
    pub is_cots: bool,
    pub child_count: usize,
}

fn compare_rows(
    (ia, a): &(usize, &BomRow),
    (ib, b): &(usize, &BomRow),
    sort_col: BomSortColumn,
    sort_desc: bool,
) -> std::cmp::Ordering {
    let ord = match sort_col {
        BomSortColumn::Index => ia.cmp(ib),
        BomSortColumn::Part => a.part.to_ascii_lowercase().cmp(&b.part.to_ascii_lowercase()),
        BomSortColumn::Qty => a.qty.cmp(&b.qty),
        BomSortColumn::UnitMass => a.unit_mass_g.total_cmp(&b.unit_mass_g),
        BomSortColumn::TotalMass => a.total_mass_g.total_cmp(&b.total_mass_g),
    };
    if sort_desc { ord.reverse() } else { ord }
}

/// Build the visible, filtered, and sorted BOM display entries for either
/// [`BomViewMode::Tree`] (git-pipe grouped main parts & COTS category) or
/// [`BomViewMode::Flat`] (flat cut-list).
#[must_use]
pub fn build_bom_entries(
    report: &BomReport,
    view_mode: BomViewMode,
    search: &str,
    sort_col: BomSortColumn,
    sort_desc: bool,
    collapsed_groups: &BTreeSet<String>,
) -> Vec<BomDisplayEntry> {
    let query = search.trim().to_ascii_lowercase();

    if view_mode == BomViewMode::Flat {
        let mut indexed: Vec<(usize, &BomRow)> = report
            .rows
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                query.is_empty()
                    || r.part.to_ascii_lowercase().contains(&query)
                    || r.stock_mm.to_ascii_lowercase().contains(&query)
            })
            .collect();
        indexed.sort_by(|a, b| compare_rows(a, b, sort_col, sort_desc));
        return indexed
            .into_iter()
            .map(|(orig_idx, r)| {
                let (base, tag) = split_part_tags(&r.part);
                BomDisplayEntry {
                    key: bom_row_key(r),
                    label: base.to_owned(),
                    tag: tag.map(str::to_owned),
                    orig_index: orig_idx,
                    qty: r.qty,
                    stock_mm: r.stock_mm.clone(),
                    unit_mass_g: Some(r.unit_mass_g),
                    total_mass_g: r.total_mass_g,
                    volume_mm3: r.volume_mm3 * (r.qty as f64),
                    body_indices: r.body_indices.clone(),
                    lane: 0,
                    group_id: None,
                    parent_vis_idx: None,
                    is_collapsed: false,
                    is_cots: is_cots_part(&r.part),
                    child_count: 0,
                }
            })
            .collect();
    }

    // Tree mode: group rows by main part / sub-assembly name, and gather
    // bought-out COTS hardware under a dedicated "COTS / Hardware" category
    // when there are 2+ COTS rows.
    let cots_row_count = report.rows.iter().filter(|r| is_cots_part(&r.part)).count();
    let mut grouped: BTreeMap<String, Vec<(usize, &BomRow)>> = BTreeMap::new();
    for (idx, row) in report.rows.iter().enumerate() {
        let (base, _) = split_part_tags(&row.part);
        let group_name = if cots_row_count >= 2 && is_cots_part(&row.part) {
            "COTS / Hardware".to_owned()
        } else {
            base.to_owned()
        };
        grouped.entry(group_name).or_default().push((idx, row));
    }

    struct GroupBucket<'a> {
        name: String,
        is_cots: bool,
        first_idx: usize,
        total_qty: usize,
        total_mass_g: f64,
        total_vol_mm3: f64,
        max_unit_mass_g: f64,
        all_bodies: Vec<usize>,
        tag: Option<String>,
        children: Vec<(usize, &'a BomRow)>,
    }

    let mut buckets: Vec<GroupBucket<'_>> = Vec::with_capacity(grouped.len());
    for (name, mut rows) in grouped {
        let group_matches = !query.is_empty() && name.to_ascii_lowercase().contains(&query);
        if !query.is_empty() && !group_matches {
            rows.retain(|(_, r)| {
                r.part.to_ascii_lowercase().contains(&query)
                    || r.stock_mm.to_ascii_lowercase().contains(&query)
            });
        }
        if rows.is_empty() {
            continue;
        }
        rows.sort_by(|a, b| compare_rows(a, b, sort_col, sort_desc));
        let first_idx = rows.iter().map(|(i, _)| *i).min().unwrap_or(0);
        let total_qty: usize = rows.iter().map(|(_, r)| r.qty).sum();
        let total_mass_g: f64 = rows.iter().map(|(_, r)| r.total_mass_g).sum();
        let total_vol_mm3: f64 = rows.iter().map(|(_, r)| r.volume_mm3 * (r.qty as f64)).sum();
        let max_unit_mass_g: f64 = rows.iter().map(|(_, r)| r.unit_mass_g).fold(0.0_f64, f64::max);
        let all_bodies: Vec<usize> =
            rows.iter().flat_map(|(_, r)| r.body_indices.iter().copied()).collect();
        let is_cots = name == "COTS / Hardware" || rows.iter().all(|(_, r)| is_cots_part(&r.part));
        let tag = rows.first().and_then(|(_, r)| split_part_tags(&r.part).1.map(str::to_owned));
        buckets.push(GroupBucket {
            name,
            is_cots,
            first_idx,
            total_qty,
            total_mass_g,
            total_vol_mm3,
            max_unit_mass_g,
            all_bodies,
            tag,
            children: rows,
        });
    }

    buckets.sort_by(|a, b| {
        let ord = match sort_col {
            BomSortColumn::Index => a.first_idx.cmp(&b.first_idx),
            BomSortColumn::Part => a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()),
            BomSortColumn::Qty => a.total_qty.cmp(&b.total_qty),
            BomSortColumn::UnitMass => a.max_unit_mass_g.total_cmp(&b.max_unit_mass_g),
            BomSortColumn::TotalMass => a.total_mass_g.total_cmp(&b.total_mass_g),
        };
        if sort_desc { ord.reverse() } else { ord }
    });

    let mut entries = Vec::with_capacity(report.rows.len() + buckets.len());
    for bucket in buckets {
        if bucket.children.len() == 1 {
            // Single-stock main part: sits directly on the primary blue trunk.
            let (orig_idx, r) = bucket.children[0];
            let (base, tag) = split_part_tags(&r.part);
            entries.push(BomDisplayEntry {
                key: bom_row_key(r),
                label: base.to_owned(),
                tag: tag.map(str::to_owned),
                orig_index: orig_idx,
                qty: r.qty,
                stock_mm: r.stock_mm.clone(),
                unit_mass_g: Some(r.unit_mass_g),
                total_mass_g: r.total_mass_g,
                volume_mm3: r.volume_mm3 * (r.qty as f64),
                body_indices: r.body_indices.clone(),
                lane: 0,
                group_id: None,
                parent_vis_idx: None,
                is_collapsed: false,
                is_cots: bucket.is_cots,
                child_count: 0,
            });
            continue;
        }

        // Multi-body / category main part: collapsible trunk node + lane-1 children.
        let is_collapsed = query.is_empty() && collapsed_groups.contains(&bucket.name);
        let parent_vis_idx = entries.len();
        let child_count = bucket.children.len();
        entries.push(BomDisplayEntry {
            key: BomSelectionKey::Group(bucket.name.clone()),
            label: bucket.name.clone(),
            tag: if bucket.is_cots { Some("COTS".to_owned()) } else { bucket.tag },
            orig_index: bucket.first_idx,
            qty: bucket.total_qty,
            stock_mm: format!("{child_count} items"),
            unit_mass_g: None,
            total_mass_g: bucket.total_mass_g,
            volume_mm3: bucket.total_vol_mm3,
            body_indices: bucket.all_bodies,
            lane: 0,
            group_id: Some(bucket.name.clone()),
            parent_vis_idx: None,
            is_collapsed,
            is_cots: bucket.is_cots,
            child_count,
        });

        if !is_collapsed {
            for (orig_idx, r) in bucket.children {
                let (base, tag) = split_part_tags(&r.part);
                // Inside a same-named part group, show a compact stock/item label
                // if the child's name duplicates the parent; inside "COTS / Hardware",
                // keep each distinct COTS part's full name.
                let child_label = if base == bucket.name {
                    format!("Part #{} · {}", orig_idx + 1, r.stock_mm)
                } else {
                    base.to_owned()
                };
                entries.push(BomDisplayEntry {
                    key: bom_row_key(r),
                    label: child_label,
                    tag: tag.map(str::to_owned),
                    orig_index: orig_idx,
                    qty: r.qty,
                    stock_mm: r.stock_mm.clone(),
                    unit_mass_g: Some(r.unit_mass_g),
                    total_mass_g: r.total_mass_g,
                    volume_mm3: r.volume_mm3 * (r.qty as f64),
                    body_indices: r.body_indices.clone(),
                    lane: 1,
                    group_id: None,
                    parent_vis_idx: Some(parent_vis_idx),
                    is_collapsed: false,
                    is_cots: is_cots_part(&r.part),
                    child_count: 0,
                });
            }
        }
    }

    entries
}

/// Compute the next selected entry key after stepping `delta` (`-1` for Up,
/// `+1` for Down) over the currently visible `entries`.
#[must_use]
pub fn step_bom_selection(
    current: Option<&BomSelectionKey>,
    entries: &[BomDisplayEntry],
    delta: isize,
) -> Option<BomSelectionKey> {
    if entries.is_empty() {
        return None;
    }
    let next_idx = match current.and_then(|key| entries.iter().position(|e| &e.key == key)) {
        Some(idx) => {
            if delta < 0 {
                idx.saturating_sub((-delta) as usize)
            } else {
                (idx + delta as usize).min(entries.len() - 1)
            }
        }
        None => {
            if delta < 0 {
                entries.len() - 1
            } else {
                0
            }
        }
    };
    Some(entries[next_idx].key.clone())
}

/// Minimum widths for `[Part, Qty, Stock, Unit, Total, Share]`.
const COL_MIN_WIDTHS: [f32; 6] = [90.0, 38.0, 96.0, 64.0, 68.0, 64.0];

/// Maximum auto-stretch widths for `[Part, Qty, Stock, Unit, Total, Share]`.
/// When the BOM pane stretches wider, extra width is distributed equally across
/// all columns until each reaches its cap; `Part` remains uncapped so long part
/// names can use any remaining space.
const COL_MAX_WIDTHS: [f32; 6] = [f32::INFINITY, 64.0, 165.0, 98.0, 102.0, 112.0];

/// Distribute a panel-width change (`delta_w`) evenly across all columns that
/// have not yet reached their cap:
/// - Growing (`delta_w > 0`): stretches every column below [`COL_MAX_WIDTHS`]
///   equally; as columns hit max, remaining width spills equally to the rest.
/// - Shrinking (`delta_w < 0`): shrinks every column above [`COL_MIN_WIDTHS`]
///   equally; as columns hit min, remaining shrink spills equally to the rest.
#[must_use]
fn apply_panel_resize(mut widths: [f32; 6], delta_w: f32) -> [f32; 6] {
    if !delta_w.is_finite() || delta_w.abs() <= 0.05 {
        return widths;
    }
    if delta_w > 0.0 {
        let mut remaining = delta_w;
        for _ in 0..widths.len() {
            if remaining <= 0.05 {
                break;
            }
            let uncapped: Vec<usize> =
                (0..widths.len()).filter(|&i| widths[i] < COL_MAX_WIDTHS[i] - 0.05).collect();
            if uncapped.is_empty() {
                break;
            }
            let share = remaining / (uncapped.len() as f32);
            let mut used = 0.0_f32;
            for i in uncapped {
                let headroom = (COL_MAX_WIDTHS[i] - widths[i]).max(0.0);
                let add = share.min(headroom);
                widths[i] += add;
                used += add;
            }
            if used <= 1.0e-4 {
                break;
            }
            remaining = (remaining - used).max(0.0);
        }
    } else {
        let mut remaining = -delta_w;
        for _ in 0..widths.len() {
            if remaining <= 0.05 {
                break;
            }
            let shrinkable: Vec<usize> =
                (0..widths.len()).filter(|&i| widths[i] > COL_MIN_WIDTHS[i] + 0.05).collect();
            if shrinkable.is_empty() {
                break;
            }
            let share = remaining / (shrinkable.len() as f32);
            let mut used = 0.0_f32;
            for i in shrinkable {
                let slack = (widths[i] - COL_MIN_WIDTHS[i]).max(0.0);
                let sub = share.min(slack);
                widths[i] -= sub;
                used += sub;
            }
            if used <= 1.0e-4 {
                break;
            }
            remaining = (remaining - used).max(0.0);
        }
    }
    widths
}

/// Default column widths for `[Part, Qty, Stock, Unit, Total, Share]`:
/// starts from [`COL_MIN_WIDTHS`] and stretches every column equally until each
/// hits [`COL_MAX_WIDTHS`], eliminating dead space on the right.
#[must_use]
fn default_column_widths(avail_w: f32) -> [f32; 6] {
    let min_sum: f32 = COL_MIN_WIDTHS.iter().sum();
    apply_panel_resize(COL_MIN_WIDTHS, (avail_w - min_sum).max(0.0))
}

/// Resize column `col_idx` independently by `delta_x` pixels, clamping only
/// against its own minimum width (`COL_MIN_WIDTHS[col_idx]`). Columns to the
/// right keep their exact widths and shift across; columns to the left are
/// untouched.
#[must_use]
fn drag_column_divider(mut widths: [f32; 6], col_idx: usize, delta_x: f32) -> [f32; 6] {
    if col_idx >= widths.len() || !delta_x.is_finite() {
        return widths;
    }
    widths[col_idx] = (widths[col_idx] + delta_x).max(COL_MIN_WIDTHS[col_idx]);
    widths
}

/// Paint a crisp vector disclosure triangle (never relies on font Unicode glyphs).
fn paint_disclosure_triangle(
    painter: &egui::Painter,
    center: egui::Pos2,
    expanded: bool,
    color: egui::Color32,
) {
    let pts = if expanded {
        vec![
            egui::pos2(center.x - 3.5, center.y - 2.0),
            egui::pos2(center.x + 3.5, center.y - 2.0),
            egui::pos2(center.x, center.y + 2.5),
        ]
    } else {
        vec![
            egui::pos2(center.x - 2.0, center.y - 3.5),
            egui::pos2(center.x + 2.5, center.y),
            egui::pos2(center.x - 2.0, center.y + 3.5),
        ]
    };
    painter.add(egui::Shape::convex_polygon(pts, color, egui::Stroke::NONE));
}

/// Format a mass in grams cleanly (`12.4 g` or `1.84 kg`).
#[must_use]
pub fn format_mass_g(grams: f64) -> String {
    if !grams.is_finite() || grams <= 0.0 {
        return "0.0 g".to_owned();
    }
    if grams >= 1000.0 {
        format!("{:.2} kg", grams / 1000.0)
    } else if grams >= 100.0 {
        format!("{grams:.1} g")
    } else {
        format!("{grams:.2} g")
    }
}

/// Split an optional trailing `[material, process]` tag from a part name.
#[must_use]
pub fn split_part_tags(name: &str) -> (&str, Option<&str>) {
    let trimmed = name.trim();
    if let Some(open) = trimmed.rfind('[')
        && trimmed.ends_with(']')
        && open > 0
    {
        let base = trimmed[..open].trim_end();
        let tag = trimmed[open + 1..trimmed.len() - 1].trim();
        if !base.is_empty() && !tag.is_empty() {
            return (base, Some(tag));
        }
    }
    (trimmed, None)
}

/// Render a [`BomReport`] as RFC-4180 CSV.
#[must_use]
pub fn format_bom_csv(report: &BomReport) -> String {
    let mut out =
        String::from("Item,Part,Qty,Stock (mm),Unit Mass (g),Total Mass (g),Volume (cm3)\n");
    for (idx, row) in report.rows.iter().enumerate() {
        let escaped = row.part.replace('"', "\"\"");
        out.push_str(&format!(
            "{},\"{}\",{},\"{}\",{:.2},{:.2},{:.2}\n",
            idx + 1,
            escaped,
            row.qty,
            row.stock_mm,
            row.unit_mass_g,
            row.total_mass_g,
            row.volume_mm3 / 1000.0,
        ));
    }
    out
}

/// Render a [`BomReport`] as a GitHub-Flavored Markdown table.
#[must_use]
pub fn format_bom_markdown(report: &BomReport) -> String {
    let mut out = String::from(
        "| # | Part | Qty | Stock (mm) | Unit Mass | Total Mass | Share |\n\
         |---:|---|---:|---|---:|---:|---:|\n",
    );
    let total = report.total_mass_g.max(1.0e-9);
    for (idx, row) in report.rows.iter().enumerate() {
        let pct = (row.total_mass_g / total * 100.0).clamp(0.0, 100.0);
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {:.1}% |\n",
            idx + 1,
            row.part.replace('|', "\\|"),
            row.qty,
            row.stock_mm,
            format_mass_g(row.unit_mass_g),
            format_mass_g(row.total_mass_g),
            pct,
        ));
    }
    out
}

/// Render a [`BomReport`] as pretty-printed JSON.
#[must_use]
pub fn format_bom_json(report: &BomReport) -> String {
    serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".to_owned())
}

const MASS_BAR_PALETTE: [egui::Color32; 6] = [
    egui::Color32::from_rgb(76, 158, 255),
    egui::Color32::from_rgb(245, 166, 35),
    egui::Color32::from_rgb(66, 196, 148),
    egui::Color32::from_rgb(176, 122, 245),
    egui::Color32::from_rgb(235, 107, 134),
    egui::Color32::from_rgb(86, 198, 212),
];

fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn plans_signature(plans: &[PlanInstance]) -> u64 {
    let mut h = DefaultHasher::new();
    plans.len().hash(&mut h);
    for inst in plans {
        inst.body.hash(&mut h);
        (Arc::as_ptr(&inst.plan) as usize).hash(&mut h);
    }
    h.finish()
}

fn bodies_signature(bodies: &[usize]) -> u64 {
    let mut h = DefaultHasher::new();
    bodies.hash(&mut h);
    h.finish()
}

/// Render an isometric 3D preview image for either a subset of bodies
/// (`!body_indices.is_empty()`) or the whole assembly (`body_indices.is_empty()`)
/// using the shared `solidcraft_viewport` renderer.
fn render_bom_thumbnail(
    plans: &[PlanInstance],
    body_indices: &[usize],
    bg_rgb: [u8; 3],
    size: usize,
) -> Option<egui::ColorImage> {
    let subset: Vec<&PlanInstance> = if body_indices.is_empty() {
        plans.iter().collect()
    } else {
        body_indices.iter().filter_map(|&idx| plans.get(idx)).collect()
    };
    if subset.is_empty() {
        return None;
    }

    let mut positions: Vec<Vec3> = Vec::new();
    let mut normals: Vec<Vec3> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut tri_face: Vec<u32> = Vec::new();
    let mut lines: Vec<SceneLine> = Vec::new();

    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut first_linear_colour: Option<[f32; 3]> = None;

    for inst in &subset {
        if first_linear_colour.is_none() {
            first_linear_colour = inst.face_colors.first().copied();
        }
        let matrix = inst.placement.matrix();
        let origin = matrix.apply_point([0.0, 0.0, 0.0]);
        for (face_idx, face) in inst.plan.faces.iter().enumerate() {
            let base = positions.len() as u32;
            for (v_idx, p) in face.positions.iter().enumerate() {
                let w = matrix.apply_point([p.x, p.y, p.z]);
                lo[0] = lo[0].min(w[0]);
                lo[1] = lo[1].min(w[1]);
                lo[2] = lo[2].min(w[2]);
                hi[0] = hi[0].max(w[0]);
                hi[1] = hi[1].max(w[1]);
                hi[2] = hi[2].max(w[2]);
                positions.push(Vec3::new(w[0], w[1], w[2]));

                let (nx, ny, nz) =
                    face.normals.get(v_idx).map_or((0.0, 0.0, 1.0), |n| (n.x, n.y, n.z));
                let nw = matrix.apply_point([nx, ny, nz]);
                let dx = nw[0] - origin[0];
                let dy = nw[1] - origin[1];
                let dz = nw[2] - origin[2];
                let len = (dx * dx + dy * dy + dz * dz).sqrt();
                if len > 1.0e-12 {
                    normals.push(Vec3::new(dx / len, dy / len, dz / len));
                } else {
                    normals.push(Vec3::new(0.0, 0.0, 1.0));
                }
            }
            for &[a, b, c] in &face.triangles {
                triangles.push([base + a, base + b, base + c]);
                tri_face.push(face_idx as u32);
            }
        }
        for (edge_idx, polyline) in inst.plan.edges.iter().enumerate() {
            let is_seam = inst.edge_classes.get(edge_idx).is_some_and(|c| c.is_seam());
            if is_seam || polyline.len() < 2 {
                continue;
            }
            let points: Vec<Vec3> = polyline
                .iter()
                .map(|p| {
                    let w = matrix.apply_point([p.x, p.y, p.z]);
                    Vec3::new(w[0], w[1], w[2])
                })
                .collect();
            lines.push(SceneLine {
                points,
                color: Rgb(28, 34, 42),
                alpha: 0.85,
                width: 1.1,
                on_top: false,
            });
        }
    }

    if positions.is_empty() || !lo[0].is_finite() {
        return None;
    }

    let center = Vec3::new(0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]));
    let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let radius = (0.5 * (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt()).max(1.0);

    let mesh_rgb = match first_linear_colour {
        Some([r, g, b]) => Rgb(linear_to_srgb_u8(r), linear_to_srgb_u8(g), linear_to_srgb_u8(b)),
        None => Rgb(160, 174, 190),
    };
    let craft_mesh = Arc::new(CraftMesh {
        positions,
        normals,
        triangles,
        tri_face,
        edges: Vec::new(),
        display_only_edges: false,
        seams: Vec::new(),
        edge_faces: Vec::new(),
        sharp_edges: Vec::new(),
        smooth_edges: Vec::new(),
    });

    let bg = Rgb(bg_rgb[0], bg_rgb[1], bg_rgb[2]);
    let mut scene = Scene::default();
    scene.radius = radius;
    scene.background = Some((bg, bg));
    scene.meshes.push(SceneMesh::solid(craft_mesh, mesh_rgb));
    scene.lines = lines;

    let mut camera = Camera::default();
    camera.target = center;
    camera.distance = (radius * 2.55).max(1.0);

    let canvas = solidcraft_viewport::render(&scene, &camera, size, size);
    Some(egui::ColorImage::from_rgba_unmultiplied([canvas.w, canvas.h], &canvas.rgba))
}

/// Render the interactive BOM viewer inside `rect`.
pub fn show_bom_editor(
    ui: &mut egui::Ui,
    rect: egui::Rect,
    state: &mut BomEditorState,
    report: Option<&BomReport>,
    plans: &[PlanInstance],
) -> BomEditorOutput {
    let mut output = BomEditorOutput::default();
    if rect.width() <= 1.0 || rect.height() <= 1.0 {
        return output;
    }

    let theme = crate::theme::get();
    let text_color = theme.color(theme.text);
    let muted_color = theme.color(theme.muted);
    let border_color = theme.color(theme.border);
    let accent_color = theme.color(theme.accent);
    let surface_fill = theme.with_alpha(theme.panel, 215);
    let card_fill = theme.with_alpha(theme.control, 150);

    // Reserve top breathing room below the shared breadcrumb bar (36px) and a
    // pinned bottom export/info bar (38px), matching the 2D Drawing viewer.
    let top_inset = 38.0_f32;
    let bottom_bar_h = 38.0_f32;
    let body_rect = egui::Rect::from_min_max(
        egui::pos2(rect.min.x + 12.0, rect.min.y + top_inset),
        egui::pos2(rect.max.x - 12.0, (rect.max.y - bottom_bar_h).max(rect.min.y + top_inset)),
    );
    let bottom_rect = egui::Rect::from_min_max(
        egui::pos2(rect.min.x, (rect.max.y - bottom_bar_h).max(rect.min.y + top_inset)),
        rect.max,
    );

    if ui.ctx().input(|i| i.key_pressed(egui::Key::Escape)) && !ui.ctx().egui_wants_keyboard_input()
    {
        output.close_requested = true;
    }

    let Some(report) = report else {
        ui.scope_builder(egui::UiBuilder::new().max_rect(body_rect), |ui| {
            ui.centered_and_justified(|ui| {
                ui.label(
                    egui::RichText::new("Evaluating Bill of Materials…")
                        .size(13.0)
                        .color(muted_color),
                );
            });
        });
        return output;
    };

    let total_vol_cm3: f64 =
        report.rows.iter().map(|r| r.volume_mm3 * (r.qty as f64)).sum::<f64>() / 1000.0;

    let prev_selection = state.selected_key.clone();

    // Build visible entries (Tree or Flat) and handle keyboard navigation up
    // front so the preview thumbnail and table stay synchronized on the same frame.
    let mut entries = build_bom_entries(
        report,
        state.view_mode,
        &state.search,
        state.sort_col,
        state.sort_desc,
        &state.collapsed_groups,
    );

    if !ui.ctx().egui_wants_keyboard_input() && !entries.is_empty() {
        let move_down =
            ui.ctx().input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowDown));
        let move_up =
            ui.ctx().input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowUp));
        let move_left =
            ui.ctx().input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowLeft));
        let move_right =
            ui.ctx().input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowRight));

        let delta = if move_down {
            1
        } else if move_up {
            -1
        } else {
            0
        };
        if delta != 0 {
            state.selected_key = step_bom_selection(state.selected_key.as_ref(), &entries, delta);
            state.scroll_to_selected = true;
        } else if move_left
            && let Some(cur_idx) =
                state.selected_key.as_ref().and_then(|k| entries.iter().position(|e| &e.key == k))
        {
            let cur = &entries[cur_idx];
            if let Some(gid) = cur.group_id.as_ref()
                && !cur.is_collapsed
            {
                state.collapsed_groups.insert(gid.clone());
                entries = build_bom_entries(
                    report,
                    state.view_mode,
                    &state.search,
                    state.sort_col,
                    state.sort_desc,
                    &state.collapsed_groups,
                );
            } else if let Some(parent_idx) = cur.parent_vis_idx {
                state.selected_key = Some(entries[parent_idx].key.clone());
                state.scroll_to_selected = true;
            }
        } else if move_right
            && let Some(cur_idx) =
                state.selected_key.as_ref().and_then(|k| entries.iter().position(|e| &e.key == k))
        {
            let cur = &entries[cur_idx];
            if let Some(gid) = cur.group_id.as_ref() {
                if cur.is_collapsed {
                    state.collapsed_groups.remove(gid);
                    entries = build_bom_entries(
                        report,
                        state.view_mode,
                        &state.search,
                        state.sort_col,
                        state.sort_desc,
                        &state.collapsed_groups,
                    );
                } else if cur_idx + 1 < entries.len()
                    && entries[cur_idx + 1].parent_vis_idx == Some(cur_idx)
                {
                    state.selected_key = Some(entries[cur_idx + 1].key.clone());
                    state.scroll_to_selected = true;
                }
            }
        }
    }

    // Resolve the currently selected entry for the 3D preview thumbnail:
    // - Main group selected -> render all bodies of that sub-assembly together.
    // - Individual stock row selected -> render one isolated representative body
    //   so multi-instance fasteners/parts fill the thumbnail cleanly.
    // - Nothing selected -> render the full assembly.
    let selected_entry: Option<&BomDisplayEntry> =
        state.selected_key.as_ref().and_then(|k| entries.iter().find(|e| &e.key == k));
    let thumb_bodies: Vec<usize> = match selected_entry {
        Some(entry) if entry.group_id.is_some() => entry.body_indices.clone(),
        Some(entry) => entry.body_indices.first().copied().into_iter().collect(),
        None => Vec::new(),
    };

    // Refresh cached isometric thumbnail only when plans or selected bodies change.
    let thumb_key = (plans_signature(plans), bodies_signature(&thumb_bodies));
    let thumb_needs_rebuild = state.thumbnail.as_ref().is_none_or(|cache| cache.key != thumb_key);
    if thumb_needs_rebuild && !plans.is_empty() {
        let bg = [
            ((u16::from(theme.panel[0]) * 105 + u16::from(theme.control[0]) * 150) / 255) as u8,
            ((u16::from(theme.panel[1]) * 105 + u16::from(theme.control[1]) * 150) / 255) as u8,
            ((u16::from(theme.panel[2]) * 105 + u16::from(theme.control[2]) * 150) / 255) as u8,
        ];
        if let Some(image) = render_bom_thumbnail(plans, &thumb_bodies, bg, 212) {
            let texture = ui.ctx().load_texture(
                format!("bom-preview-thumb-{}", state.node_id),
                image,
                egui::TextureOptions::LINEAR,
            );
            state.thumbnail = Some(Arc::new(BomThumbnailCache { key: thumb_key, texture }));
        } else {
            state.thumbnail = None;
        }
    }

    ui.scope_builder(egui::UiBuilder::new().max_rect(body_rect), |ui| {
        ui.set_clip_rect(body_rect);
        ui.spacing_mut().item_spacing.y = 10.0;

        // Top header block: square 3D preview thumbnail on the left +
        // KPI cards, stacked mass bar, and filter input on the right.
        let show_thumb = !plans.is_empty() && body_rect.width() >= 380.0;
        let thumb_size = 106.0_f32;
        let header_gap = 10.0_f32;
        let right_w = if show_thumb {
            (body_rect.width() - thumb_size - header_gap).max(200.0)
        } else {
            body_rect.width()
        };

        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = header_gap;

            if show_thumb {
                let (t_rect, t_resp) = ui
                    .allocate_exact_size(egui::vec2(thumb_size, thumb_size), egui::Sense::hover());
                let thumb_border = if selected_entry.is_some() {
                    theme.with_alpha(theme.accent, 140)
                } else {
                    border_color
                };
                ui.painter().rect_filled(t_rect, 8.0, card_fill);
                if let Some(cache) = state.thumbnail.as_ref() {
                    let inner = t_rect.shrink(1.0);
                    ui.painter().add(
                        egui::epaint::RectShape::filled(inner, 7.0, egui::Color32::WHITE)
                            .with_texture(
                                cache.texture.id(),
                                egui::Rect::from_min_max(
                                    egui::pos2(0.0, 0.0),
                                    egui::pos2(1.0, 1.0),
                                ),
                            ),
                    );
                }
                ui.painter().rect_stroke(
                    t_rect,
                    8.0,
                    egui::Stroke::new(1.0, thumb_border),
                    egui::StrokeKind::Inside,
                );
                if t_resp.hovered() {
                    let tip = match selected_entry {
                        Some(entry) if entry.group_id.is_some() => {
                            format!(
                                "{} ({} items · {} total)",
                                entry.label, entry.child_count, entry.qty
                            )
                        }
                        Some(entry) if entry.qty > 1 => {
                            format!("{} (×{} instances)", entry.label, entry.qty)
                        }
                        Some(entry) => entry.label.clone(),
                        None => {
                            "Assembly preview — click a row or use ↑/↓ to inspect a part".to_owned()
                        }
                    };
                    t_resp.on_hover_text(tip);
                }
            }

            ui.vertical(|ui| {
                ui.set_width(right_w);
                ui.spacing_mut().item_spacing.y = 10.0;

                // 1. KPI summary strip (4 equal cards)
                let card_gap = 8.0_f32;
                let card_w = ((right_w - card_gap * 3.0) / 4.0).max(54.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = card_gap;
                    for (label, value, highlight) in [
                        ("TOTAL PARTS", format!("{}", report.part_count), false),
                        ("UNIQUE ITEMS", format!("{}", report.rows.len()), false),
                        ("TOTAL MASS", format_mass_g(report.total_mass_g), true),
                        ("VOLUME", format!("{total_vol_cm3:.1} cm³"), false),
                    ] {
                        let (c_rect, _) =
                            ui.allocate_exact_size(egui::vec2(card_w, 50.0), egui::Sense::hover());
                        ui.painter().rect(
                            c_rect,
                            8.0,
                            card_fill,
                            egui::Stroke::new(1.0, border_color),
                            egui::StrokeKind::Inside,
                        );
                        ui.painter().text(
                            egui::pos2(c_rect.min.x + 10.0, c_rect.min.y + 13.0),
                            egui::Align2::LEFT_CENTER,
                            label,
                            egui::FontId::proportional(9.5),
                            muted_color,
                        );
                        ui.painter().text(
                            egui::pos2(c_rect.min.x + 10.0, c_rect.min.y + 33.0),
                            egui::Align2::LEFT_CENTER,
                            value,
                            egui::FontId::monospace(15.5),
                            if highlight { accent_color } else { text_color },
                        );
                    }
                });

                // 2. Stacked mass breakdown bar (top 6 heaviest items + Other)
                if report.total_mass_g > 1.0e-6 && !report.rows.is_empty() {
                    let mut by_mass: Vec<&BomRow> = report.rows.iter().collect();
                    by_mass.sort_by(|a, b| b.total_mass_g.total_cmp(&a.total_mass_g));
                    let (bar_rect, bar_resp) =
                        ui.allocate_exact_size(egui::vec2(right_w, 12.0), egui::Sense::hover());
                    ui.painter().rect_filled(bar_rect, 6.0, card_fill);
                    let mut x = bar_rect.min.x;
                    let total_w = bar_rect.width();
                    let mut hovered_tip: Option<String> = None;
                    let pointer = bar_resp.hover_pos();

                    let top_n = by_mass.len().min(MASS_BAR_PALETTE.len());
                    let mut accounted = 0.0_f64;
                    for (idx, row) in by_mass.iter().take(top_n).enumerate() {
                        let frac = (row.total_mass_g / report.total_mass_g).clamp(0.0, 1.0);
                        accounted += row.total_mass_g;
                        let w = (frac as f32) * total_w;
                        if w < 1.0 {
                            continue;
                        }
                        let seg = egui::Rect::from_min_max(
                            egui::pos2(x, bar_rect.min.y),
                            egui::pos2((x + w).min(bar_rect.max.x), bar_rect.max.y),
                        );
                        let col = MASS_BAR_PALETTE[idx];
                        ui.painter().rect_filled(seg, 3.0, col);
                        if pointer.is_some_and(|p| seg.contains(p)) {
                            let (base, _) = split_part_tags(&row.part);
                            hovered_tip = Some(format!(
                                "{base} — {} ({:.1}%)",
                                format_mass_g(row.total_mass_g),
                                frac * 100.0
                            ));
                        }
                        x += w + 1.0;
                    }
                    let remainder = (report.total_mass_g - accounted).max(0.0);
                    if remainder > 1.0e-6 && x < bar_rect.max.x {
                        let seg =
                            egui::Rect::from_min_max(egui::pos2(x, bar_rect.min.y), bar_rect.max);
                        ui.painter().rect_filled(seg, 3.0, muted_color.gamma_multiply(0.45));
                        if pointer.is_some_and(|p| seg.contains(p)) {
                            hovered_tip = Some(format!(
                                "Other ({} items) — {} ({:.1}%)",
                                by_mass.len().saturating_sub(top_n),
                                format_mass_g(remainder),
                                (remainder / report.total_mass_g) * 100.0
                            ));
                        }
                    }
                    if let Some(tip) = hovered_tip {
                        bar_resp.on_hover_text(tip);
                    }
                }

                // 3. Filter bar + Tree | Flat view toggle
                ui.horizontal(|ui| {
                    let toggle_w = 102.0_f32;
                    let search_w = (right_w - toggle_w - 28.0).clamp(120.0, 320.0);
                    ui.add_sized(
                        [search_w, 24.0],
                        egui::TextEdit::singleline(&mut state.search)
                            .hint_text("Filter parts, material, or stock…"),
                    );
                    if !state.search.is_empty() && ui.small_button("✕").clicked() {
                        state.search.clear();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        for (mode, label) in
                            [(BomViewMode::Flat, "Flat"), (BomViewMode::Tree, "Tree")]
                        {
                            let active = state.view_mode == mode;
                            let btn = egui::Button::new(
                                egui::RichText::new(label)
                                    .size(11.0)
                                    .color(if active { egui::Color32::WHITE } else { muted_color }),
                            )
                            .fill(if active { accent_color } else { card_fill })
                            .stroke(egui::Stroke::new(
                                1.0,
                                if active { accent_color } else { border_color },
                            ))
                            .corner_radius(5.0);
                            if ui.add_sized([46.0, 22.0], btn).clicked() && !active {
                                state.view_mode = mode;
                            }
                        }
                    });
                });
            });
        });

        // Active part full-name banner right underneath the preview/header block
        // so long names remain fully legible even when the Part column is narrow.
        if let Some(active) = selected_entry {
            let (banner_rect, _) = ui.allocate_exact_size(
                egui::vec2(body_rect.width(), 24.0),
                egui::Sense::hover(),
            );
            let dot_col = if active.is_cots {
                egui::Color32::from_rgb(245, 158, 11)
            } else {
                accent_color
            };
            ui.painter().rect(
                banner_rect,
                6.0,
                theme.with_alpha(theme.accent, 22),
                egui::Stroke::new(1.0, theme.with_alpha(theme.accent, 80)),
                egui::StrokeKind::Inside,
            );
            let cy = banner_rect.center().y;
            ui.painter().circle_filled(egui::pos2(banner_rect.min.x + 12.0, cy), 3.2, dot_col);
            let meta_text = if active.group_id.is_some() {
                format!(
                    "{} items · Qty {} · {}",
                    active.child_count,
                    active.qty,
                    format_mass_g(active.total_mass_g),
                )
            } else {
                format!(
                    "Qty {} · {} mm · {}",
                    active.qty,
                    active.stock_mm,
                    format_mass_g(active.total_mass_g),
                )
            };
            let meta_font = egui::FontId::monospace(10.5);
            let meta_w = ui
                .painter()
                .layout_no_wrap(meta_text.clone(), meta_font.clone(), muted_color)
                .size()
                .x;
            ui.painter().text(
                egui::pos2(banner_rect.max.x - 10.0, cy),
                egui::Align2::RIGHT_CENTER,
                meta_text,
                meta_font,
                muted_color,
            );
            let name_clip_right = (banner_rect.max.x - meta_w - 20.0).max(banner_rect.min.x + 40.0);
            nodecraft_node_canvas::canvas::paint_elided_text(
                ui.painter(),
                egui::pos2(banner_rect.min.x + 22.0, cy),
                &active.label,
                egui::FontId::proportional(12.0),
                text_color,
                name_clip_right,
                18.0,
            );
        }

        // Column widths: stretch/shrink evenly with live panel resizing until
        // columns hit their max/min caps, and also allow independent per-column
        // divider dragging (shifting right columns across in horizontal scroll).
        let pane_w = body_rect.width().max(320.0);
        let col_left = if state.view_mode == BomViewMode::Tree { 32.0_f32 } else { 30.0_f32 };
        let avail_cols_w = (pane_w - col_left - 26.0).max(COL_MIN_WIDTHS.iter().sum());
        let mut widths = match state.col_widths {
            Some(saved) => {
                let updated = match state.last_avail_cols_w {
                    Some(prev) if (avail_cols_w - prev).abs() > 0.25 => {
                        apply_panel_resize(saved, avail_cols_w - prev)
                    }
                    _ => saved,
                };
                state.col_widths = Some(updated);
                updated
            }
            None => default_column_widths(avail_cols_w),
        };
        state.last_avail_cols_w = Some(avail_cols_w);
        let cols_sum: f32 = widths.iter().sum();
        let table_w = (col_left + cols_sum + 26.0).max(pane_w);
        let [col_part, col_qty, col_stock, col_unit, col_total, col_share] = widths;
        let mut reset_widths = false;
        let mut dragged_widths = false;
        let mut toggle_group_id: Option<String> = None;

        egui::ScrollArea::horizontal()
            .id_salt(("bom-table-hscroll", &state.node_id))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_min_width(table_w);

                // Header row
                let (hdr_rect, _) =
                    ui.allocate_exact_size(egui::vec2(table_w, 26.0), egui::Sense::hover());
                ui.painter().rect_filled(hdr_rect, 6.0, card_fill);
                ui.painter().line_segment(
                    [egui::pos2(hdr_rect.min.x, hdr_rect.max.y), hdr_rect.max],
                    egui::Stroke::new(1.0, border_color),
                );

                let mut hx = hdr_rect.min.x + 8.0;
                let left_title = if state.view_mode == BomViewMode::Tree { "" } else { "#" };
                let left_sort = if state.view_mode == BomViewMode::Tree {
                    None
                } else {
                    Some(BomSortColumn::Index)
                };
                let headers: [(&str, f32, Option<BomSortColumn>, egui::Align2); 7] = [
                    (left_title, col_left, left_sort, egui::Align2::LEFT_CENTER),
                    ("Part", col_part, Some(BomSortColumn::Part), egui::Align2::LEFT_CENTER),
                    ("Qty", col_qty, Some(BomSortColumn::Qty), egui::Align2::RIGHT_CENTER),
                    ("Stock (mm)", col_stock, None, egui::Align2::RIGHT_CENTER),
                    ("Unit", col_unit, Some(BomSortColumn::UnitMass), egui::Align2::RIGHT_CENTER),
                    ("Total", col_total, Some(BomSortColumn::TotalMass), egui::Align2::RIGHT_CENTER),
                    ("Share", col_share, Some(BomSortColumn::TotalMass), egui::Align2::RIGHT_CENTER),
                ];

                // Right-edge divider x-positions for all 6 resizable columns (Part..Share).
                let mut divider_xs: [f32; 6] = [0.0; 6];
                for (col_idx, (title, w, sort_key, align)) in headers.into_iter().enumerate() {
                    let left_pad = if col_idx >= 2 { 4.0 } else { 0.0 };
                    let right_pad = if col_idx >= 1 { 4.0 } else { 0.0 };
                    let cell = egui::Rect::from_min_max(
                        egui::pos2(hx + left_pad, hdr_rect.min.y),
                        egui::pos2((hx + w - right_pad).max(hx + left_pad + 1.0), hdr_rect.max.y),
                    );
                    let mut label = title.to_owned();
                    if sort_key.is_some() && sort_key == Some(state.sort_col) {
                        label.push_str(if state.sort_desc { " ▼" } else { " ▲" });
                    }
                    let resp =
                        ui.interact(cell, ui.id().with(("bom-hdr", title)), egui::Sense::click());
                    if resp.hovered() && sort_key.is_some() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                    if resp.clicked()
                        && let Some(key) = sort_key
                    {
                        if state.sort_col == key {
                            state.sort_desc = !state.sort_desc;
                        } else {
                            state.sort_col = key;
                            state.sort_desc =
                                !matches!(key, BomSortColumn::Index | BomSortColumn::Part);
                        }
                    }
                    let pos = match align {
                        egui::Align2::RIGHT_CENTER => {
                            egui::pos2(hx + w - 6.0, hdr_rect.center().y)
                        }
                        _ => egui::pos2(hx + 2.0, hdr_rect.center().y),
                    };
                    if !label.is_empty() {
                        ui.painter().text(
                            pos,
                            align,
                            label,
                            egui::FontId::proportional(11.0),
                            if sort_key == Some(state.sort_col) {
                                accent_color
                            } else {
                                muted_color
                            },
                        );
                    }
                    hx += w;
                    if col_idx >= 1 {
                        divider_xs[col_idx - 1] = hx;
                    }
                }

                // Interactive draggable column dividers inside the header bar.
                for (div_idx, &div_x) in divider_xs.iter().enumerate() {
                    let hit = egui::Rect::from_min_max(
                        egui::pos2(div_x - 5.0, hdr_rect.min.y),
                        egui::pos2(div_x + 5.0, hdr_rect.max.y),
                    );
                    let d_resp = ui.interact(
                        hit,
                        ui.id().with(("bom-col-div", &state.node_id, div_idx)),
                        egui::Sense::click_and_drag(),
                    );
                    if d_resp.hovered() || d_resp.dragged() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                    }
                    if d_resp.double_clicked() {
                        reset_widths = true;
                    } else if d_resp.dragged() {
                        let dx = d_resp.drag_delta().x;
                        if dx.abs() > 0.01 {
                            widths = drag_column_divider(widths, div_idx, dx);
                            dragged_widths = true;
                        }
                    }
                    let line_col = if d_resp.dragged() || d_resp.hovered() {
                        accent_color
                    } else {
                        theme.with_alpha(theme.border, 165)
                    };
                    let line_w = if d_resp.dragged() || d_resp.hovered() { 1.6 } else { 1.0 };
                    ui.painter().line_segment(
                        [
                            egui::pos2(div_x, hdr_rect.min.y + 5.0),
                            egui::pos2(div_x, hdr_rect.max.y - 5.0),
                        ],
                        egui::Stroke::new(line_w, line_col),
                    );
                }

                // Scrollable rows + git-pipe rail overlay in Tree mode
                let row_h = 28.0_f32;
                let total_mass = report.total_mass_g.max(1.0e-9);
                let is_tree = state.view_mode == BomViewMode::Tree;

        struct RailMeta {
            base_x: f32,
            y: f32,
            lane: usize,
            is_group: bool,
            is_cots: bool,
            is_selected: bool,
            is_hovered: bool,
            parent_vis_idx: Option<usize>,
        }

        egui::ScrollArea::vertical()
            .id_salt(("bom-table-scroll", &state.node_id))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                let mut rail_metas: Vec<RailMeta> = Vec::with_capacity(entries.len());

                for (vis_idx, entry) in entries.iter().enumerate() {
                    let (r_rect, r_resp) =
                        ui.allocate_exact_size(egui::vec2(table_w, row_h), egui::Sense::click());
                    let is_selected = state.selected_key.as_ref() == Some(&entry.key);
                    let is_group = entry.group_id.is_some();

                    let chev_rect = if is_tree && is_group {
                        Some(egui::Rect::from_min_size(
                            egui::pos2(r_rect.min.x + 8.0 + col_left, r_rect.min.y),
                            egui::vec2(16.0, row_h),
                        ))
                    } else {
                        None
                    };
                    let clicked_chevron = r_resp.clicked()
                        && chev_rect
                            .zip(r_resp.interact_pointer_pos())
                            .is_some_and(|(cr, pos)| cr.contains(pos));

                    if clicked_chevron || (is_group && r_resp.double_clicked()) {
                        if let Some(gid) = entry.group_id.as_ref() {
                            toggle_group_id = Some(gid.clone());
                        }
                    } else if r_resp.clicked() {
                        state.selected_key =
                            if is_selected { None } else { Some(entry.key.clone()) };
                        state.scroll_to_selected = false;
                    }
                    if is_selected && state.scroll_to_selected {
                        r_resp.scroll_to_me(None);
                        state.scroll_to_selected = false;
                    }

                    let bg = if is_selected {
                        theme.with_alpha(theme.accent, 38)
                    } else if r_resp.hovered() {
                        theme.with_alpha(theme.control, 120)
                    } else if is_tree && is_group {
                        theme.with_alpha(theme.control, 72)
                    } else if vis_idx % 2 == 1 {
                        theme.with_alpha(theme.control, 42)
                    } else {
                        egui::Color32::TRANSPARENT
                    };
                    if bg != egui::Color32::TRANSPARENT {
                        ui.painter().rect_filled(r_rect, 5.0, bg);
                    }
                    if is_selected {
                        ui.painter().rect_stroke(
                            r_rect,
                            5.0,
                            egui::Stroke::new(1.0, theme.with_alpha(theme.accent, 140)),
                            egui::StrokeKind::Inside,
                        );
                    }

                    let mut rx = r_rect.min.x + 8.0;
                    let cy = r_rect.center().y;
                    let mono = egui::FontId::monospace(11.5);
                    let prop = egui::FontId::proportional(if entry.lane == 0 { 12.0 } else { 11.5 });

                    if is_tree {
                        rail_metas.push(RailMeta {
                            base_x: rx + 8.0,
                            y: cy,
                            lane: entry.lane,
                            is_group,
                            is_cots: entry.is_cots,
                            is_selected,
                            is_hovered: r_resp.hovered(),
                            parent_vis_idx: entry.parent_vis_idx,
                        });
                    } else {
                        ui.painter().text(
                            egui::pos2(rx + 2.0, cy),
                            egui::Align2::LEFT_CENTER,
                            format!("{}", entry.orig_index + 1),
                            mono.clone(),
                            muted_color,
                        );
                    }
                    rx += col_left;

                    // Part name (+ vector disclosure triangle for collapsible main parts + tag pill)
                    let mut name_x = rx + 2.0;
                    if is_tree && is_group {
                        paint_disclosure_triangle(
                            ui.painter(),
                            egui::pos2(name_x + 5.0, cy),
                            !entry.is_collapsed,
                            if is_selected { accent_color } else { muted_color },
                        );
                        name_x += 14.0;
                    } else if is_tree && entry.lane > 0 {
                        name_x += 8.0;
                    }

                    let part_clip_right = rx + col_part - 6.0;
                    let label_color = if entry.lane == 0 || is_selected {
                        text_color
                    } else {
                        theme.with_alpha(theme.text, 210)
                    };
                    let name_w = nodecraft_node_canvas::canvas::paint_elided_text(
                        ui.painter(),
                        egui::pos2(name_x, cy),
                        &entry.label,
                        prop,
                        label_color,
                        part_clip_right,
                        24.0,
                    );
                    if let Some(tag_str) = entry.tag.as_deref() {
                        let tag_x = name_x + name_w + 6.0;
                        let tag_font = egui::FontId::monospace(9.5);
                        let tag_col = if entry.is_cots {
                            egui::Color32::from_rgb(245, 158, 11)
                        } else {
                            accent_color
                        };
                        let tag_w = ui
                            .painter()
                            .layout_no_wrap(tag_str.to_owned(), tag_font.clone(), tag_col)
                            .size()
                            .x
                            + 8.0;
                        if tag_x + tag_w <= part_clip_right {
                            let pill = egui::Rect::from_min_size(
                                egui::pos2(tag_x, cy - 8.0),
                                egui::vec2(tag_w, 16.0),
                            );
                            ui.painter().rect_filled(pill, 4.0, tag_col.gamma_multiply(0.18));
                            ui.painter().text(
                                pill.center(),
                                egui::Align2::CENTER_CENTER,
                                tag_str,
                                tag_font,
                                tag_col,
                            );
                        }
                    }
                    rx += col_part;

                    // Qty (clipped to cell)
                    let qty_clip = egui::Rect::from_min_max(
                        egui::pos2(rx + 2.0, r_rect.min.y),
                        egui::pos2(rx + col_qty - 2.0, r_rect.max.y),
                    );
                    ui.painter().with_clip_rect(qty_clip).text(
                        egui::pos2(rx + col_qty - 6.0, cy),
                        egui::Align2::RIGHT_CENTER,
                        format!("{}", entry.qty),
                        mono.clone(),
                        text_color,
                    );
                    rx += col_qty;

                    // Stock (mm): right-align when it fits; fade-elide from the
                    // left edge inside the cell if narrower so it never overshoots.
                    let stock_pad_l = 6.0_f32;
                    let stock_pad_r = 6.0_f32;
                    let stock_max_w = (col_stock - stock_pad_l - stock_pad_r).max(8.0);
                    let stock_text_w = ui
                        .painter()
                        .layout_no_wrap(entry.stock_mm.clone(), mono.clone(), muted_color)
                        .size()
                        .x;
                    if stock_text_w <= stock_max_w {
                        ui.painter().text(
                            egui::pos2(rx + col_stock - stock_pad_r, cy),
                            egui::Align2::RIGHT_CENTER,
                            &entry.stock_mm,
                            mono.clone(),
                            muted_color,
                        );
                    } else {
                        nodecraft_node_canvas::canvas::paint_elided_text(
                            ui.painter(),
                            egui::pos2(rx + stock_pad_l, cy),
                            &entry.stock_mm,
                            mono.clone(),
                            muted_color,
                            rx + col_stock - stock_pad_r,
                            18.0,
                        );
                    }
                    rx += col_stock;

                    // Unit mass (clipped to cell)
                    let unit_str =
                        entry.unit_mass_g.map_or_else(|| "—".to_owned(), format_mass_g);
                    let unit_clip = egui::Rect::from_min_max(
                        egui::pos2(rx + 4.0, r_rect.min.y),
                        egui::pos2(rx + col_unit - 2.0, r_rect.max.y),
                    );
                    ui.painter().with_clip_rect(unit_clip).text(
                        egui::pos2(rx + col_unit - 6.0, cy),
                        egui::Align2::RIGHT_CENTER,
                        unit_str,
                        mono.clone(),
                        muted_color,
                    );
                    rx += col_unit;

                    // Total mass (clipped to cell)
                    let total_clip = egui::Rect::from_min_max(
                        egui::pos2(rx + 4.0, r_rect.min.y),
                        egui::pos2(rx + col_total - 2.0, r_rect.max.y),
                    );
                    ui.painter().with_clip_rect(total_clip).text(
                        egui::pos2(rx + col_total - 6.0, cy),
                        egui::Align2::RIGHT_CENTER,
                        format_mass_g(entry.total_mass_g),
                        mono.clone(),
                        text_color,
                    );
                    rx += col_total;

                    // Share % + mini bar
                    let frac = (entry.total_mass_g / total_mass).clamp(0.0, 1.0);
                    ui.painter().text(
                        egui::pos2(rx + col_share - 4.0, cy - 4.0),
                        egui::Align2::RIGHT_CENTER,
                        format!("{:.1}%", frac * 100.0),
                        egui::FontId::monospace(10.0),
                        muted_color,
                    );
                    let bar_w = (col_share - 12.0).max(20.0);
                    let bar_bg = egui::Rect::from_min_size(
                        egui::pos2(rx + 8.0, cy + 5.0),
                        egui::vec2(bar_w, 3.0),
                    );
                    ui.painter().rect_filled(bar_bg, 1.5, card_fill);
                    let fill_w = (bar_w * frac as f32).max(if frac > 0.0 { 2.0 } else { 0.0 });
                    let bar_col = if entry.is_cots {
                        egui::Color32::from_rgb(245, 158, 11)
                    } else {
                        accent_color
                    };
                    ui.painter().rect_filled(
                        egui::Rect::from_min_size(bar_bg.min, egui::vec2(fill_w, 3.0)),
                        1.5,
                        bar_col,
                    );

                    if r_resp.hovered() {
                        let tip = if is_group {
                            format!(
                                "{}\n{} items · Qty: {} · Total: {} · Volume: {:.2} cm³\nClick to select all bodies · ←/→ to collapse/expand",
                                entry.label,
                                entry.child_count,
                                entry.qty,
                                format_mass_g(entry.total_mass_g),
                                entry.volume_mm3 / 1000.0,
                            )
                        } else {
                            format!(
                                "{}\nQty: {} · Stock: {} mm\nUnit: {} · Total: {} · Volume: {:.2} cm³",
                                entry.label,
                                entry.qty,
                                entry.stock_mm,
                                entry.unit_mass_g.map_or_else(|| "—".to_owned(), format_mass_g),
                                format_mass_g(entry.total_mass_g),
                                entry.volume_mm3 / 1000.0,
                            )
                        };
                        r_resp.on_hover_text(tip);
                    }
                }

                // Paint git-pipe trunk, smooth Bezier child branches, and crisp
                // knockout-ring dots matching the provenance menu visual style.
                if is_tree && !rail_metas.is_empty() {
                    const GIT_LANE_STEP: f32 = 11.0;
                    let painter = ui.painter();
                    let trunk_col = theme.with_alpha(theme.accent, 165);
                    let branch_col = theme.with_alpha(theme.muted, 165);
                    let active_col = accent_color;
                    let knockout = theme.color(theme.panel);

                    // 1. Main vertical trunk connecting consecutive lane-0 nodes.
                    let lane0_indices: Vec<usize> = rail_metas
                        .iter()
                        .enumerate()
                        .filter(|(_, m)| m.lane == 0)
                        .map(|(i, _)| i)
                        .collect();
                    for pair in lane0_indices.windows(2) {
                        let a = &rail_metas[pair[0]];
                        let b = &rail_metas[pair[1]];
                        painter.line_segment(
                            [egui::pos2(a.base_x, a.y), egui::pos2(b.base_x, b.y)],
                            egui::Stroke::new(1.5, trunk_col),
                        );
                    }

                    // 2. Smooth cubic-Bezier branch forks from each expanded
                    //    parent group onto lane 1, plus vertical child rail.
                    for (parent_idx, parent) in rail_metas.iter().enumerate() {
                        if !parent.is_group {
                            continue;
                        }
                        let children: Vec<usize> = rail_metas
                            .iter()
                            .enumerate()
                            .filter(|(_, m)| m.parent_vis_idx == Some(parent_idx))
                            .map(|(i, _)| i)
                            .collect();
                        let Some(&first_child) = children.first() else {
                            continue;
                        };
                        let branch_active = parent.is_selected
                            || children.iter().any(|&ci| rail_metas[ci].is_selected);
                        let stroke = egui::Stroke::new(
                            if branch_active { 1.6 } else { 1.3 },
                            if branch_active { active_col } else { branch_col },
                        );
                        let x0 = parent.base_x;
                        let y0 = parent.y;
                        let x1 = parent.base_x + GIT_LANE_STEP;
                        let y1 = rail_metas[first_child].y;
                        let bend_y = (y0 + 26.0).min(y1);
                        let mid_y = 0.5 * (y0 + bend_y);
                        painter.add(egui::epaint::CubicBezierShape::from_points_stroke(
                            [
                                egui::pos2(x0, y0),
                                egui::pos2(x0, mid_y),
                                egui::pos2(x1, mid_y),
                                egui::pos2(x1, bend_y),
                            ],
                            false,
                            egui::Color32::TRANSPARENT,
                            stroke,
                        ));
                        if bend_y < y1 - 0.5 {
                            painter.line_segment(
                                [egui::pos2(x1, bend_y), egui::pos2(x1, y1)],
                                stroke,
                            );
                        }
                        for pair in children.windows(2) {
                            let ca = &rail_metas[pair[0]];
                            let cb = &rail_metas[pair[1]];
                            let seg_active = ca.is_selected || cb.is_selected || parent.is_selected;
                            painter.line_segment(
                                [egui::pos2(x1, ca.y), egui::pos2(x1, cb.y)],
                                egui::Stroke::new(
                                    if seg_active { 1.6 } else { 1.3 },
                                    if seg_active { active_col } else { branch_col },
                                ),
                            );
                        }
                    }

                    // 3. Node dots on top with subtle dark knockout rings.
                    for meta in &rail_metas {
                        let center =
                            egui::pos2(meta.base_x + (meta.lane as f32) * GIT_LANE_STEP, meta.y);
                        let dot_color = if meta.is_cots {
                            egui::Color32::from_rgb(245, 158, 11)
                        } else if meta.lane == 0 || meta.is_selected {
                            accent_color
                        } else if meta.is_hovered {
                            text_color
                        } else {
                            theme.with_alpha(theme.muted, 200)
                        };
                        let r = if meta.is_group {
                            3.8
                        } else if meta.lane == 0 || meta.is_selected {
                            3.2
                        } else {
                            2.4
                        };
                        painter.circle_filled(center, r + 1.2, knockout);
                        painter.circle_filled(center, r, dot_color);
                    }
                }
            });
            });

        if reset_widths {
            state.col_widths = None;
        } else if dragged_widths {
            state.col_widths = Some(widths);
        }

        if let Some(gid) = toggle_group_id {
            if !state.collapsed_groups.remove(&gid) {
                state.collapsed_groups.insert(gid);
            }
        }

        if state.selected_key != prev_selection {
            output.selection_changed = true;
            output.selected_body_indices = state
                .selected_key
                .as_ref()
                .and_then(|k| entries.iter().find(|e| &e.key == k))
                .map(|e| e.body_indices.clone())
                .unwrap_or_default();
        }
    });

    // 5. Pinned bottom export & info bar (matching 2D Drawing viewer)
    ui.painter().rect_filled(bottom_rect, 0.0, surface_fill);
    ui.painter().line_segment(
        [bottom_rect.min, egui::pos2(bottom_rect.max.x, bottom_rect.min.y)],
        egui::Stroke::new(1.0, border_color),
    );
    let bar_inner = bottom_rect.shrink2(egui::vec2(12.0, 6.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(bar_inner), |ui| {
        ui.horizontal_centered(|ui| {
            let now = ui.ctx().input(|i| i.time);
            let status_text = if let Some((msg, until)) = &state.status_toast
                && now < *until
            {
                msg.clone()
            } else {
                format!(
                    "{} unique · {} total · {}",
                    report.rows.len(),
                    report.part_count,
                    format_mass_g(report.total_mass_g),
                )
            };
            ui.label(egui::RichText::new(status_text).size(11.5).color(muted_color));

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if ui.small_button("Export JSON…").clicked() {
                    output.export_json = true;
                }
                if ui.small_button("Export CSV…").clicked() {
                    output.export_csv = true;
                }
                if ui.small_button("Copy Markdown").clicked() {
                    output.copy_markdown = true;
                }
                if ui.small_button("Copy CSV").clicked() {
                    output.copy_csv = true;
                }
            });
        });
    });

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_mass_and_splits_material_tags() {
        assert_eq!(format_mass_g(12.345), "12.35 g");
        assert_eq!(format_mass_g(250.4), "250.4 g");
        assert_eq!(format_mass_g(1840.0), "1.84 kg");
        assert_eq!(
            split_part_tags("PRT-001 — Upper Arm [al6061, cnc]"),
            ("PRT-001 — Upper Arm", Some("al6061, cnc"))
        );
        assert_eq!(split_part_tags("Base Plate"), ("Base Plate", None));
    }

    #[test]
    fn formats_csv_and_markdown_tables() {
        let report = BomReport {
            rows: vec![BomRow {
                part: "Bracket [al6061]".into(),
                qty: 2,
                stock_mm: "60.0 x 40.0 x 50.0".into(),
                unit_mass_g: 42.5,
                total_mass_g: 85.0,
                volume_mm3: 15_740.0,
                body_indices: vec![0, 1],
            }],
            formatted: String::new(),
            total_mass_g: 85.0,
            part_count: 2,
        };
        let csv = format_bom_csv(&report);
        assert!(csv.contains("Item,Part,Qty,Stock (mm),Unit Mass (g),Total Mass (g),Volume (cm3)"));
        assert!(csv.contains("1,\"Bracket [al6061]\",2,\"60.0 x 40.0 x 50.0\",42.50,85.00,15.74"));
        let md = format_bom_markdown(&report);
        assert!(md.contains("| 1 | Bracket [al6061] | 2 |"));
        assert!(md.contains("100.0%"));
    }

    #[test]
    fn groups_main_parts_and_cots_into_git_pipe_tree_and_steps_selection() {
        let report = BomReport {
            rows: vec![
                BomRow {
                    part: "ROB-001 Base Pedestal".into(),
                    qty: 1,
                    stock_mm: "152.0x152.0x60.0".into(),
                    unit_mass_g: 5210.0,
                    total_mass_g: 5210.0,
                    volume_mm3: 660_000.0,
                    body_indices: vec![0],
                },
                BomRow {
                    part: "ROB-005 Upper Arm".into(),
                    qty: 1,
                    stock_mm: "64.7x41.8x183.3".into(),
                    unit_mass_g: 1300.0,
                    total_mass_g: 1300.0,
                    volume_mm3: 166_230.0,
                    body_indices: vec![2],
                },
                BomRow {
                    part: "ROB-005 Upper Arm".into(),
                    qty: 1,
                    stock_mm: "67.1x46.0x61.4".into(),
                    unit_mass_g: 541.4,
                    total_mass_g: 541.4,
                    volume_mm3: 69_000.0,
                    body_indices: vec![5],
                },
                BomRow {
                    part: "COTS Bearing 6804".into(),
                    qty: 2,
                    stock_mm: "36.7x18.1x36.4".into(),
                    unit_mass_g: 26.9,
                    total_mass_g: 53.8,
                    volume_mm3: 3_400.0,
                    body_indices: vec![9, 10],
                },
                BomRow {
                    part: "COTS Bearing 6804".into(),
                    qty: 1,
                    stock_mm: "35.5x17.7x35.1".into(),
                    unit_mass_g: 26.9,
                    total_mass_g: 26.9,
                    volume_mm3: 3_400.0,
                    body_indices: vec![11],
                },
            ],
            formatted: String::new(),
            total_mass_g: 7132.1,
            part_count: 6,
        };

        let mut collapsed = BTreeSet::new();
        let tree = build_bom_entries(
            &report,
            BomViewMode::Tree,
            "",
            BomSortColumn::TotalMass,
            true,
            &collapsed,
        );
        assert_eq!(tree.len(), 7);
        assert_eq!(tree[0].label, "ROB-001 Base Pedestal");
        assert_eq!(tree[0].lane, 0);
        assert!(tree[0].group_id.is_none());

        assert_eq!(tree[1].label, "ROB-005 Upper Arm");
        assert_eq!(tree[1].lane, 0);
        assert_eq!(tree[1].group_id.as_deref(), Some("ROB-005 Upper Arm"));
        assert_eq!(tree[1].qty, 2);
        assert_eq!(tree[1].body_indices, vec![2, 5]);
        assert_eq!(tree[2].lane, 1);
        assert_eq!(tree[2].parent_vis_idx, Some(1));
        assert_eq!(tree[3].lane, 1);
        assert_eq!(tree[3].parent_vis_idx, Some(1));

        assert_eq!(tree[4].label, "COTS / Hardware");
        assert!(tree[4].is_cots);
        assert_eq!(tree[4].body_indices, vec![9, 10, 11]);

        // Collapsing ROB-005 hides its 2 child rows.
        collapsed.insert("ROB-005 Upper Arm".into());
        let collapsed_tree = build_bom_entries(
            &report,
            BomViewMode::Tree,
            "",
            BomSortColumn::TotalMass,
            true,
            &collapsed,
        );
        assert_eq!(collapsed_tree.len(), 5);
        assert!(collapsed_tree[1].is_collapsed);

        // Flat mode lists all 5 rows on lane 0 and steps cleanly.
        let flat = build_bom_entries(
            &report,
            BomViewMode::Flat,
            "",
            BomSortColumn::TotalMass,
            true,
            &collapsed,
        );
        assert_eq!(flat.len(), 5);
        assert!(flat.iter().all(|e| e.lane == 0));

        let sel = step_bom_selection(None, &flat, 1);
        assert_eq!(sel, Some(flat[0].key.clone()));
        let sel = step_bom_selection(sel.as_ref(), &flat, 1);
        assert_eq!(sel, Some(flat[1].key.clone()));
        let sel = step_bom_selection(sel.as_ref(), &flat, 1);
        assert_eq!(sel, Some(flat[2].key.clone()));
    }

    #[test]
    fn column_divider_drag_resizes_only_target_column_and_preserves_right_columns() {
        let base = default_column_widths(560.0);
        // Dragging Part right widens Part and keeps every right column's width unchanged.
        let widened = drag_column_divider(base, 0, 80.0);
        assert!((widened[0] - (base[0] + 80.0)).abs() < 1.0e-3);
        assert_eq!(&widened[1..], &base[1..], "right columns must keep their exact widths");

        // Dragging Stock far left clamps Stock to its minimum and never touches Part or Qty.
        let shrunk = drag_column_divider(base, 2, -500.0);
        assert_eq!(shrunk[2], COL_MIN_WIDTHS[2]);
        assert_eq!(&shrunk[..2], &base[..2], "left columns must never be pushed");
        assert_eq!(&shrunk[3..], &base[3..], "right columns must keep their exact widths");
    }

    #[test]
    fn default_widths_stretch_columns_equally_until_max_caps() {
        let narrow = default_column_widths(480.0);
        let wide = default_column_widths(900.0);
        assert!((wide.iter().sum::<f32>() - 900.0).abs() < 1.0);
        for i in 1..6 {
            assert!(
                wide[i] <= COL_MAX_WIDTHS[i] + 0.01,
                "column {i} must respect its max width cap"
            );
            assert!(wide[i] >= narrow[i], "stretching pane must not shrink column {i}");
        }
        // Extra width beyond all capped columns goes into Part.
        assert!(wide[0] > narrow[0] + 100.0);

        // Live panel resize on custom user widths also grows/shrinks evenly
        // until hitting max/min caps, then spills to remaining uncapped columns.
        let custom = drag_column_divider(narrow, 0, 30.0);
        let grown = apply_panel_resize(custom, 240.0);
        assert!((grown.iter().sum::<f32>() - (custom.iter().sum::<f32>() + 240.0)).abs() < 1.0);
        for i in 1..6 {
            assert!(grown[i] <= COL_MAX_WIDTHS[i] + 0.01);
            assert!(grown[i] >= custom[i]);
        }
        let shrunk = apply_panel_resize(grown, -240.0);
        for i in 0..6 {
            assert!(shrunk[i] >= COL_MIN_WIDTHS[i] - 0.01);
        }
    }
}
