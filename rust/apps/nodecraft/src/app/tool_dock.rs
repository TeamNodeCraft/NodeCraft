//! Tool dock definitions, layout and interaction.

use super::*;
use nodecraft_dock::{DockItem, DockMetrics, DockStyle, paint_background};
use nodecraft_node_contract::{DockMode, DockSection, NodeMetadata, PrimitiveMetadata};

const MODE_BADGE_HEIGHT: f32 = 44.0;

fn mode_icon(mode: DockMode) -> (&'static str, &'static [u8]) {
    match mode {
        DockMode::Cad => {
            ("mode-cad", include_bytes!("../../../../../vendor/iconify-design/nodes/box.svg"))
        }
        DockMode::Surfacing => {
            ("mode-surf", include_bytes!("../../../../../vendor/iconify-design/nodes/patch.svg"))
        }
        DockMode::Fabrication => (
            "mode-fab",
            include_bytes!("../../../../../vendor/iconify-design/nodes/fabrication.svg"),
        ),
        DockMode::Motion => {
            ("mode-mot", include_bytes!("../../../../../vendor/iconify-design/animate.svg"))
        }
        DockMode::Optics => {
            ("mode-opt", include_bytes!("../../../../../vendor/iconify-design/opacity.svg"))
        }
    }
}

use std::sync::OnceLock;

const TOOL_METRICS: DockMetrics = DockMetrics::DEFAULT;

pub(crate) fn tool_dock_style(theme: &crate::theme::Theme) -> DockStyle {
    DockStyle {
        background: theme.color(theme.dock),
        border: theme.color(theme.dock_border),
        accent: theme.color(theme.accent),
        text: theme.color(theme.text),
        icon: theme.color(theme.icon),
        icon_hover: theme.color(theme.icon_hover),
        active_icon: egui::Color32::WHITE,
        shadow: egui::Color32::from_black_alpha(120),
    }
}
const TOOL_DOCK_GAP: f32 = 8.0;
const TOOL_SEARCH_CLEAR_AFTER: std::time::Duration = std::time::Duration::from_secs(5 * 60);

fn parse_shortcut(text: &str) -> Option<egui::KeyboardShortcut> {
    let mut modifiers = egui::Modifiers::NONE;
    let mut key = None;
    for part in text.split('+').map(str::trim).filter(|part| !part.is_empty()) {
        match part.to_lowercase().as_str() {
            "cmd" | "command" | "meta" | "super" => modifiers |= egui::Modifiers::COMMAND,
            "shift" => modifiers |= egui::Modifiers::SHIFT,
            "alt" | "option" => modifiers |= egui::Modifiers::ALT,
            "ctrl" | "control" => modifiers |= egui::Modifiers::CTRL,
            _ => key = egui::Key::from_name(part),
        }
    }
    key.map(|key| egui::KeyboardShortcut::new(modifiers, key))
}

fn shortcut_pressed(ctx: &egui::Context, text: &str) -> bool {
    parse_shortcut(text)
        .is_some_and(|shortcut| ctx.input_mut(|input| input.consume_shortcut(&shortcut)))
}

pub(super) fn tool_dock_height(mode: DockMode) -> f32 {
    // One place for the dock's vertical metrics: search, the shared rows, the
    // mode badge, the mode's rows and the grip, with a divider separating the
    // shared block from the mode badge and a gap between rows.
    let rows = |count: usize| {
        count as f32 * TOOL_METRICS.row_size() + count.saturating_sub(1) as f32 * TOOL_METRICS.gap
    };
    TOOL_METRICS.padding
        + TOOL_METRICS.row_size() // search
        + TOOL_METRICS.search_separator
        + rows(DockSection::SHARED.len())
        + TOOL_METRICS.search_separator
        + MODE_BADGE_HEIGHT
        + TOOL_METRICS.gap
        + rows(mode.own_sections().len())
        + TOOL_METRICS.gap
        + TOOL_METRICS.grip_height
        + TOOL_METRICS.padding
}

/// The tallest mode's height. The dock is placed as if it always had this
/// height, so its top edge, and with it every shared button, stays put when the
/// mode changes.
fn tool_dock_slot_height() -> f32 {
    DockMode::ALL.into_iter().map(tool_dock_height).fold(0.0, f32::max)
}

fn dock_divider(ui: &mut egui::Ui, theme: &crate::theme::Theme) {
    let (rect, _) = ui.allocate_exact_size(
        egui::Vec2::new(TOOL_METRICS.width, TOOL_METRICS.search_separator),
        egui::Sense::hover(),
    );
    let centre = rect.center();
    ui.painter().line_segment(
        [egui::Pos2::new(centre.x - 12.0, centre.y), egui::Pos2::new(centre.x + 12.0, centre.y)],
        egui::Stroke::new(1.0, theme.with_alpha(theme.border, 160)),
    );
}

pub(super) fn tool_dock_rect(panel: egui::Rect, offset_y: f32, height: f32) -> egui::Rect {
    dock_rect_in_slot(panel, offset_y, tool_dock_slot_height(), height)
}

/// Centre a `slot`-tall space in the panel and place the dock at its top.
fn dock_rect_in_slot(panel: egui::Rect, offset_y: f32, slot: f32, height: f32) -> egui::Rect {
    let offset = TOOL_METRICS.edge_offset;
    let top = (panel.center().y - slot * 0.5 + offset_y)
        .clamp(panel.top() + offset, (panel.bottom() - slot - offset).max(panel.top() + offset));
    egui::Rect::from_min_size(
        egui::Pos2::new(panel.min.x + offset, top),
        egui::Vec2::new(TOOL_METRICS.width, height),
    )
}

#[derive(Clone, Copy)]
pub(super) struct ToolItem {
    pub(super) label: &'static str,
    pub(super) node_type: &'static str,
    pub(super) primitive: Option<&'static str>,
    /// Optional initial `mode` field value for mode-driven nodes (e.g. `axis`, `plane`).
    pub(super) mode: Option<&'static str>,
    /// A split item's secondary menu. The primary click adds this item; the
    /// chevron opens the listed variants.
    pub(super) submenu: Option<&'static [ToolItem]>,
    /// The contract submenu that holds this item, if any.
    in_submenu: Option<&'static str>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolDockFocus {
    Search,
    Root { index: usize },
    Menu { section: DockSection },
}

#[derive(Clone, Copy)]
pub(super) struct ToolGroup {
    tools: &'static [ToolItem],
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct DocumentScript {
    pub(super) label: String,
    pub(super) name: String,
    pub(super) language: String,
    pub(super) code: String,
    pub(super) controls: Option<serde_json::Value>,
    pub(super) values: serde_json::Map<String, serde_json::Value>,
}

impl DocumentScript {
    /// Build the `values` map for a new `script` node seeded from this entry.
    pub(super) fn to_node_values(&self) -> serde_json::Value {
        let mut map = self.values.clone();
        map.insert("language".to_owned(), serde_json::Value::String(self.language.clone()));
        map.insert("code".to_owned(), serde_json::Value::String(self.code.clone()));
        if let Some(controls) = &self.controls {
            map.insert("controls".to_owned(), controls.clone());
        }
        if !self.name.is_empty() {
            map.insert("name".to_owned(), serde_json::Value::String(self.name.clone()));
        }
        serde_json::Value::Object(map)
    }
}

/// Collect `script` nodes from the root graph and local graph definitions,
/// deduplicated by `(label, code)` in first-seen order.
pub(super) fn document_scripts(document: &GraphDocument) -> Vec<DocumentScript> {
    let mut seen = HashSet::new();
    let mut scripts = Vec::new();
    let nodes =
        document.nodes.iter().chain(document.definitions.iter().flat_map(|def| def.nodes.iter()));
    for node in nodes {
        if !nodecraft_node_contract::is_script_node(&node.node_type) {
            continue;
        }
        let name = node
            .values
            .get("name")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .unwrap_or_default()
            .to_owned();
        let label = if name.is_empty() { node.id.clone() } else { name.clone() };
        let language = node
            .values
            .get("language")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|lang| !lang.is_empty())
            .unwrap_or(nodecraft_node_contract::DEFAULT_SCRIPT_LANGUAGE)
            .to_owned();
        let code = node
            .values
            .get("code")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(nodecraft_node_contract::DEFAULT_SCRIPT_CODE)
            .to_owned();
        if !seen.insert((label.clone(), code.clone())) {
            continue;
        }
        let controls = node.values.get("controls").filter(|value| !value.is_null()).cloned();
        let mut values = serde_json::Map::new();
        if let Some(object) = node.values.as_object() {
            for (key, value) in object {
                if !nodecraft_node_contract::is_reserved_script_field(key) {
                    values.insert(key.clone(), value.clone());
                }
            }
        }
        scripts.push(DocumentScript { label, name, language, code, controls, values });
    }
    scripts
}

const MENU_ICON_SIZE: f32 = nodecraft_dock::DockMetrics::DEFAULT.icon_size;
const MENU_ICON_SLOT: f32 = MENU_ICON_SIZE + 8.0;

fn menu_action_icon(action: &MenuAction) -> (&'static str, &'static [u8]) {
    match action {
        MenuAction::Tool(tool) => {
            nodecraft_node_canvas::canvas::icon_for_tool(tool.node_type, tool.primitive, tool.mode)
        }
        MenuAction::Script(_) => nodecraft_node_canvas::canvas::icon_for_tool("script", None, None),
    }
}

fn paint_menu_row_icon(
    ui: &egui::Ui,
    rect: egui::Rect,
    left_pad: f32,
    icon_name: &str,
    source: &'static [u8],
    colour: [u8; 4],
) {
    let uri = format!(
        "bytes://tool-menu-icon-{icon_name}-{:02x}{:02x}{:02x}{:02x}.svg",
        colour[0], colour[1], colour[2], colour[3]
    );
    let tinted = nodecraft_node_canvas::canvas::colorized_icon_svg(source, colour).into_bytes();
    let icon_rect = egui::Rect::from_center_size(
        egui::Pos2::new(rect.min.x + left_pad + MENU_ICON_SIZE * 0.5, rect.center().y),
        egui::Vec2::splat(MENU_ICON_SIZE),
    );
    egui::Image::from_bytes(uri, tinted)
        .fit_to_exact_size(egui::Vec2::splat(MENU_ICON_SIZE))
        .paint_at(ui, icon_rect);
}

/// Where a search result lives: its button in the current dock, or the mode
/// that has it when the current dock does not.
fn search_origin(current: DockMode, section: DockSection) -> &'static str {
    if current.shows(section) {
        return section.label();
    }
    DockMode::first_showing(section).map_or(section.label(), DockMode::label)
}

#[derive(Clone)]
enum MenuAction {
    Tool(ToolItem),
    Script(DocumentScript),
}

const SAVED_SCRIPTS: &str = "Saved Scripts";

const MENU_ROW_HEIGHT: f32 = 28.0;
const MENU_ROW_SPACING: f32 = 2.0;
/// Vertical distance from one menu row to the next.
const MENU_ROW_PITCH: f32 = MENU_ROW_HEIGHT + MENU_ROW_SPACING;
/// Height a divider between two groups adds to a menu.
const MENU_DIVIDER_PITCH: f32 = 11.0;
const MENU_MARGIN: i8 = 8;
const MENU_TITLE_HEIGHT: f32 = 18.0;
/// Everything in a menu that is not a row or a divider.
const MENU_CHROME_HEIGHT: f32 = MENU_MARGIN as f32 * 2.0 + 2.0 + MENU_TITLE_HEIGHT;
const MENU_CHEVRON_WIDTH: f32 = 22.0;

/// One menu row. A row with an action and a submenu is a split button: the row
/// runs the action and its chevron opens the submenu. A row without an action
/// only opens its submenu.
#[derive(Clone)]
struct MenuItem {
    label: String,
    hover: String,
    icon: (&'static str, &'static [u8]),
    submenu: Option<Submenu>,
    action: Option<MenuAction>,
}

#[derive(Clone)]
struct Submenu {
    title: &'static str,
    items: Vec<MenuItem>,
}

/// The open submenu, and its keyboard selection once the keyboard has moved
/// into it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct OpenSubmenu {
    title: &'static str,
    index: Option<usize>,
}

/// Turn a group's tools into menu rows. Tools that share a contract submenu
/// collapse into one row, at the first one's place.
fn menu_items(tools: &[ToolItem]) -> Vec<MenuItem> {
    fn leaf(tool: ToolItem) -> MenuItem {
        let action = MenuAction::Tool(tool);
        MenuItem {
            label: tool.label.to_owned(),
            hover: tool_tooltip(tool),
            icon: menu_action_icon(&action),
            submenu: tool.submenu.map(|variants| Submenu {
                title: tool.label,
                items: variants.iter().copied().map(leaf).collect(),
            }),
            action: Some(action),
        }
    }
    let mut rows: Vec<MenuItem> = Vec::new();
    for tool in tools {
        let item = leaf(*tool);
        let Some(title) = tool.in_submenu else {
            rows.push(item);
            continue;
        };
        let existing = rows
            .iter_mut()
            .filter(|row| row.action.is_none())
            .filter_map(|row| row.submenu.as_mut())
            .find(|submenu| submenu.title == title);
        if let Some(submenu) = existing {
            submenu.items.push(item);
        } else {
            rows.push(MenuItem {
                label: title.to_owned(),
                hover: String::new(),
                icon: item.icon,
                submenu: Some(Submenu { title, items: vec![item] }),
                action: None,
            });
        }
    }
    rows
}

fn menu_font() -> egui::FontId {
    egui::FontId::proportional(13.0)
}

fn menu_label_width(ctx: &egui::Context, text: &str) -> f32 {
    ctx.fonts_mut(|fonts| {
        fonts.layout_no_wrap(text.to_owned(), menu_font(), egui::Color32::WHITE).size().x
    })
}

fn menu_width<'a>(ctx: &egui::Context, items: impl Iterator<Item = &'a MenuItem>) -> f32 {
    let longest = items
        .map(|item| {
            let chevron = if item.submenu.is_some() { MENU_CHEVRON_WIDTH } else { 0.0 };
            menu_label_width(ctx, &item.label) + chevron
        })
        .fold(0.0_f32, f32::max);
    (longest + 22.0 + MENU_ICON_SLOT).clamp(164.0, 288.0)
}

fn menu_frame(theme: &crate::theme::Theme) -> egui::Frame {
    egui::Frame::new()
        .fill(theme.color(theme.popup))
        .stroke(egui::Stroke::new(1.0, theme.color(theme.border_strong)))
        .corner_radius(egui::CornerRadius::same(12))
        .inner_margin(egui::Margin::same(MENU_MARGIN))
}

/// Draw a menu's title and set the row spacing for the rest of the menu.
fn menu_title(ui: &mut egui::Ui, theme: &crate::theme::Theme, width: f32, title: &str) {
    ui.set_width(width);
    ui.spacing_mut().item_spacing.y = MENU_ROW_SPACING;
    let (rect, _) =
        ui.allocate_exact_size(egui::Vec2::new(width, MENU_TITLE_HEIGHT), egui::Sense::hover());
    ui.painter().text(
        rect.left_top(),
        egui::Align2::LEFT_TOP,
        title.to_uppercase(),
        egui::FontId::proportional(10.0),
        theme.color(theme.muted),
    );
}

struct MenuRow {
    rect: egui::Rect,
    hovered: bool,
    clicked: bool,
    chevron_clicked: bool,
}

fn menu_row(
    ui: &mut egui::Ui,
    theme: &crate::theme::Theme,
    width: f32,
    item: &MenuItem,
    selected: bool,
) -> MenuRow {
    let (rect, response) =
        ui.allocate_exact_size(egui::Vec2::new(width, MENU_ROW_HEIGHT), egui::Sense::click());
    let chevron_rect = egui::Rect::from_min_max(
        egui::Pos2::new(rect.right() - MENU_CHEVRON_WIDTH, rect.top()),
        rect.max,
    );
    // Only a split row has a separate chevron target.
    let split = item.submenu.is_some() && item.action.is_some();
    let chevron =
        split.then(|| ui.interact(chevron_rect, response.id.with("chevron"), egui::Sense::click()));
    let hovered = response.hovered() || chevron.as_ref().is_some_and(egui::Response::hovered);
    if hovered || selected {
        let fill = if selected {
            theme.with_alpha(theme.accent, 170)
        } else {
            theme.with_alpha(theme.control, 190)
        };
        ui_shape::fill(ui.painter(), rect, fill);
    }
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    paint_menu_row_icon(ui, rect, 8.0, item.icon.0, item.icon.1, theme.text);
    let text_left = rect.min.x + 8.0 + MENU_ICON_SLOT;
    let right_reserve = if item.submenu.is_some() { MENU_CHEVRON_WIDTH + 8.0 } else { 10.0 };
    let max_label_width = (rect.right() - right_reserve - text_left).max(20.0);
    let mut label = item.label.clone();
    let mut cut = item.label.as_str();
    while !cut.is_empty() && menu_label_width(ui.ctx(), &label) > max_label_width {
        cut = &cut[..cut.char_indices().next_back().map_or(0, |(index, _)| index)];
        label = format!("{cut}…");
    }
    ui.painter().text(
        egui::Pos2::new(text_left, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        menu_font(),
        theme.color(theme.text),
    );
    if split {
        // The row adds its node; the chevron offers variants of it.
        ui.painter().line_segment(
            [
                egui::Pos2::new(chevron_rect.left(), rect.top() + 5.0),
                egui::Pos2::new(chevron_rect.left(), rect.bottom() - 5.0),
            ],
            egui::Stroke::new(1.0, theme.with_alpha(theme.border, 170)),
        );
        ui.painter().text(
            chevron_rect.center(),
            egui::Align2::CENTER_CENTER,
            "›",
            egui::FontId::proportional(18.0),
            theme.color(theme.text),
        );
    } else if item.submenu.is_some() {
        // "…" marks a row that only opens a submenu. Painted as dots because the
        // glyph sits on the baseline, below the row's centre.
        for column in [-1.0, 0.0, 1.0] {
            ui.painter().circle_filled(
                chevron_rect.center() + egui::vec2(column * 4.5, 0.0),
                1.3,
                theme.color(theme.text),
            );
        }
    }
    let response = if item.hover.is_empty() {
        response
    } else {
        crate::rich_tooltip::attach(response, &item.hover)
    };
    let chevron_clicked = chevron.is_some_and(|chevron| chevron.clicked());
    MenuRow { rect, hovered, clicked: response.clicked() && !chevron_clicked, chevron_clicked }
}

fn section_icon(section: DockSection) -> (&'static str, &'static [u8]) {
    match section {
        DockSection::Create => {
            ("iconify-create", include_bytes!("../../../../../vendor/iconify-design/create.svg"))
        }
        DockSection::Modify => {
            ("iconify-modify", include_bytes!("../../../../../vendor/iconify-design/modify.svg"))
        }
        DockSection::BooleanPattern => {
            ("iconify-boolean", include_bytes!("../../../../../vendor/iconify-design/boolean.svg"))
        }
        DockSection::Assemble => (
            "iconify-assemble",
            include_bytes!("../../../../../vendor/iconify-design/assemble.svg"),
        ),
        DockSection::Analyse => (
            "iconify-analyse",
            include_bytes!("../../../../../vendor/iconify-design/nodes/measure.svg"),
        ),
        DockSection::Logic => {
            ("iconify-logic", include_bytes!("../../../../../vendor/iconify-design/maths.svg"))
        }
        DockSection::Io => {
            ("iconify-io", include_bytes!("../../../../../vendor/iconify-design/io.svg"))
        }
        DockSection::HolesRibs => {
            ("iconify-holes", include_bytes!("../../../../../vendor/iconify-design/nodes/hole.svg"))
        }
        DockSection::Curves => (
            "iconify-curves",
            include_bytes!("../../../../../vendor/iconify-design/nodes/spline.svg"),
        ),
        DockSection::Surfaces => (
            "iconify-surfaces",
            include_bytes!("../../../../../vendor/iconify-design/nodes/surface.svg"),
        ),
        DockSection::SurfaceEdit => (
            "iconify-surface-edit",
            include_bytes!("../../../../../vendor/iconify-design/nodes/thicken.svg"),
        ),
        DockSection::SheetWeld => (
            "iconify-sheet",
            include_bytes!("../../../../../vendor/iconify-design/nodes/sheetmetal.svg"),
        ),
        DockSection::Hardware => (
            "iconify-hardware",
            include_bytes!("../../../../../vendor/iconify-design/nodes/gear.svg"),
        ),
        DockSection::Drivers => (
            "iconify-drivers",
            include_bytes!("../../../../../vendor/iconify-design/nodes/wave.svg"),
        ),
        DockSection::Animate => (
            "iconify-animate",
            include_bytes!("../../../../../vendor/iconify-design/nodes/scenetransform.svg"),
        ),
        DockSection::Physics => (
            "iconify-physics",
            include_bytes!("../../../../../vendor/iconify-design/nodes/physics.svg"),
        ),
        DockSection::Optics => (
            "iconify-optics",
            include_bytes!("../../../../../vendor/iconify-design/nodes/pyramid.svg"),
        ),
    }
}

/// One entry the dock builds from the contract metadata table.
struct BuiltSection {
    section: DockSection,
    groups: Vec<ToolGroup>,
}

fn section_groups(section: DockSection) -> &'static [ToolGroup] {
    static SECTIONS: OnceLock<Vec<BuiltSection>> = OnceLock::new();
    SECTIONS
        .get_or_init(build_sections)
        .iter()
        .find(|built| built.section == section)
        .map_or(&[], |built| built.groups.as_slice())
}

fn build_sections() -> Vec<BuiltSection> {
    DockSection::ALL
        .into_iter()
        .map(|section| {
            let mut groups: Vec<(u16, &'static str, Vec<&'static NodeMetadata>)> = Vec::new();
            for metadata in nodecraft_node_contract::metadata_rows() {
                let Some(dock) = metadata.dock else { continue };
                if dock.section != section {
                    continue;
                }
                match groups.iter_mut().find(|(_, name, _)| *name == dock.group) {
                    Some((order, _, rows)) => {
                        *order = (*order).min(dock.order);
                        rows.push(metadata);
                    }
                    None => groups.push((dock.order, dock.group, vec![metadata])),
                }
            }
            groups.sort_by_key(|(order, _, _)| *order);
            let groups: Vec<ToolGroup> = groups
                .into_iter()
                .map(|(_, _, mut rows)| {
                    rows.sort_by_key(|metadata| metadata.dock.map_or(0, |dock| dock.order));
                    let tools: Vec<ToolItem> = rows.into_iter().map(tool_item).collect();
                    let tools: &'static [ToolItem] = Box::leak(tools.into_boxed_slice());
                    ToolGroup { tools }
                })
                .collect();
            BuiltSection {
                section,
                groups: if groups.is_empty() { vec![ToolGroup { tools: &[] }] } else { groups },
            }
        })
        .collect()
}

fn tool_item(metadata: &'static NodeMetadata) -> ToolItem {
    let dock = metadata.dock.expect("tool_item is called for dock rows only");
    let submenu = if dock.split {
        if dock.primitive.is_some() {
            Some(solid_variants())
        } else {
            mode_variants(metadata.node_type)
        }
    } else {
        None
    };
    ToolItem {
        label: metadata.dock_label,
        node_type: metadata.node_type,
        primitive: dock.primitive,
        mode: None,
        submenu,
        in_submenu: dock.submenu,
    }
}

fn mode_variants(node_type: &'static str) -> Option<&'static [ToolItem]> {
    let field = nodecraft_node_contract::fields(node_type)?.iter().find(|f| f.key == "mode")?;
    let nodecraft_node_contract::FieldKind::Choice(choices) = field.kind else {
        return None;
    };
    let variants: Vec<ToolItem> = choices
        .iter()
        .map(|&(mode, label)| ToolItem {
            label,
            node_type,
            primitive: None,
            mode: Some(mode),
            submenu: None,
            in_submenu: None,
        })
        .collect();
    Some(Box::leak(variants.into_boxed_slice()))
}

fn solid_variants() -> &'static [ToolItem] {
    static VARIANTS: OnceLock<&'static [ToolItem]> = OnceLock::new();
    *VARIANTS.get_or_init(|| {
        let mut primitives: Vec<&PrimitiveMetadata> =
            nodecraft_node_contract::PRIMITIVE_METADATA.iter().collect();
        primitives.sort_by_key(|primitive| primitive.dock_order);
        let variants: Vec<ToolItem> = primitives
            .into_iter()
            .map(|primitive| ToolItem {
                label: primitive.dock_label,
                node_type: "solid",
                primitive: Some(primitive.kind),
                mode: None,
                submenu: None,
                in_submenu: None,
            })
            .collect();
        Box::leak(variants.into_boxed_slice())
    })
}

/// Rich Markdown-formatted hover tooltip for any dock tool or submenu variant,
/// reading the single source of truth from `nodecraft-node-contract`
/// (title, category badge, description, and actual input/output port badges).
fn tool_tooltip(tool: ToolItem) -> String {
    let mut map = serde_json::Map::new();
    if let Some(primitive) = tool.primitive {
        map.insert("primitiveType".to_owned(), serde_json::Value::String(primitive.to_owned()));
    }
    if let Some(mode) = tool.mode {
        map.insert("mode".to_owned(), serde_json::Value::String(mode.to_owned()));
    }
    let values = serde_json::Value::Object(map);
    let meta = nodecraft_node_contract::metadata(tool.node_type);
    let is_data = nodecraft_node_contract::is_data_node(tool.node_type);
    let cat_label = meta.map_or("Node", |m| m.category);
    let cat_tone = if is_data { "orange" } else { "blue" };

    let mut lines = Vec::new();
    lines.push(format!("# {} [{cat_tone}:{}]", tool.label, cat_label.to_ascii_uppercase()));
    if let Some(desc) = nodecraft_node_contract::description(tool.node_type, &values)
        && !desc.is_empty()
    {
        lines.push(desc);
    }

    // Collect real inputs/outputs from metadata (which covers data & assembly nodes)
    // and descriptor (which covers geometry nodes).
    let mut in_tags: Vec<String> = Vec::new();
    let mut out_tags: Vec<String> = Vec::new();
    if let Some(m) = meta
        && (m.input_ports.is_some() || m.output_ports.is_some())
    {
        for port in m.input_ports.unwrap_or(&[]) {
            let tone = if is_data
                || !matches!(
                    *port,
                    "shape"
                        | "profile"
                        | "sketch"
                        | "a"
                        | "b"
                        | "parent"
                        | "child"
                        | "parentFrame"
                        | "childFrame"
                        | "frame"
                        | "axis"
                        | "plane"
                        | "path"
                        | "points"
                        | "boundary"
                        | "faces"
                        | "edges"
                ) {
                "orange"
            } else {
                "blue"
            };
            in_tags.push(format!("[{tone}:{port}]"));
        }
        for port in m.output_ports.unwrap_or(&[]) {
            let tone = if matches!(*port, "shape" | "sketch" | "plane" | "axis" | "flat") {
                "blue"
            } else {
                "orange"
            };
            out_tags.push(format!("[{tone}:{port}]"));
        }
    } else if let Some(desc) = nodecraft_node_contract::descriptor(tool.node_type) {
        for p in desc.inputs {
            in_tags.push(format!("[blue:{}]", p.name));
        }
        if !matches!(desc.output, nodecraft_node_contract::ValueKind::Empty) {
            out_tags.push(format!("[blue:{:?}]", desc.output));
        }
    }

    if !in_tags.is_empty() || !out_tags.is_empty() {
        lines.push("::: Ports".to_owned());
        if !in_tags.is_empty() {
            lines.push(format!("**In** {}", in_tags.join(" ")));
        }
        if !out_tags.is_empty() {
            lines.push(format!("**Out** {}", out_tags.join(" ")));
        }
        lines.push(":::".to_owned());
    }

    lines.join("\n")
}

impl NodeCraftApp {
    pub(super) fn active_tool_menu(&self) -> Option<DockSection> {
        match self.tool_dock_focus {
            Some(ToolDockFocus::Menu { section }) => Some(section),
            _ => None,
        }
    }

    fn tool_section_index(&self, section: DockSection) -> usize {
        self.tool_dock_mode.sections().position(|candidate| candidate == section).unwrap_or(0)
    }

    pub(super) fn open_tool_menu(&mut self, section: DockSection, select_first: bool) {
        self.tool_dock_focus = Some(ToolDockFocus::Menu { section });
        self.tool_menu_index = select_first.then_some(0);
        self.tool_submenu = None;
        self.tool_mode_menu_open = false;
    }

    pub(super) fn close_tool_dock(&mut self) {
        self.tool_dock_focus = None;
        self.tool_menu_index = None;
        self.tool_submenu = None;
        self.tool_mode_menu_open = false;
        self.tool_search_result_index = None;
        self.tool_dock_keyboard_active = false;
    }

    pub(super) fn focus_tool_search(&mut self) {
        self.tool_dock_focus = Some(ToolDockFocus::Search);
        self.tool_menu_index = None;
        self.tool_dock_keyboard_active = true;
    }

    pub(super) fn focus_tool_root(&mut self, index: usize) {
        self.tool_dock_focus = Some(ToolDockFocus::Root { index });
        self.tool_menu_index = None;
        self.tool_dock_keyboard_active = true;
    }

    pub(super) fn show_drawing_tool_dock(&mut self, ctx: &egui::Context, workspace: egui::Rect) {
        use crate::drawing_editor::DrawingTool;

        let Some(active_tool) = self.drawing_editor.as_ref().map(|e| e.active_tool) else {
            return;
        };
        let show_frames = self.drawing_editor.as_ref().is_some_and(|e| e.show_frames);
        let theme = crate::theme::get();
        let panel = self.node_editor.panel_rect(workspace);
        // 4 tools + separator + 3 actions + grip
        let mut height = TOOL_METRICS.padding * 2.0
            + TOOL_METRICS.row_size() * 7.0
            + TOOL_METRICS.gap * 6.0
            + TOOL_METRICS.search_separator
            + TOOL_METRICS.grip_height;
        if self.tool_dock_measured_height > 0.0 && self.tool_dock_measured_height < height * 1.4 {
            height = self.tool_dock_measured_height;
        }
        let dock = dock_rect_in_slot(panel, self.tool_dock_offset_y, height, height);

        let mut selected_tool: Option<DrawingTool> = None;
        let mut toggle_frames = false;
        let mut reset_layout = false;
        let mut export_svg = false;

        let dock_content = egui::Area::new(egui::Id::new("drawing-tool-dock"))
            .order(super::POPUP_MENU_LAYER_ORDER)
            .fixed_pos(dock.min + TOOL_METRICS.content_offset())
            .show(ctx, |ui| {
                ui.set_width(TOOL_METRICS.width);
                ui.spacing_mut().item_spacing = egui::vec2(0.0, 0.0);
                let style = tool_dock_style(&theme);

                let tools: &[(DrawingTool, &str, &[u8])] = &[
                    (
                        DrawingTool::SelectMove,
                        "drawing-select",
                        include_bytes!("../../../../../vendor/iconify-design/sketch/select.svg"),
                    ),
                    (
                        DrawingTool::Pan,
                        "drawing-pan",
                        include_bytes!("../../../../../vendor/iconify-design/nodes/translate.svg"),
                    ),
                    (
                        DrawingTool::Dimension,
                        "drawing-dim",
                        include_bytes!("../../../../../vendor/iconify-design/nodes/measure.svg"),
                    ),
                    (
                        DrawingTool::Note,
                        "drawing-note",
                        include_bytes!("../../../../../vendor/iconify-design/nodes/drawing.svg"),
                    ),
                ];

                for (index, &(tool, icon_name, icon_bytes)) in tools.iter().enumerate() {
                    let response = nodecraft_dock::icon_button(
                        ui,
                        TOOL_METRICS,
                        style,
                        DockItem::new(tool.label(), icon_name, icon_bytes)
                            .active(active_tool == tool),
                    );
                    if response.clicked_by(egui::PointerButton::Primary) {
                        selected_tool = Some(tool);
                    }
                    if index + 1 < tools.len() {
                        ui.add_space(TOOL_METRICS.gap);
                    }
                }

                dock_divider(ui, &theme);

                let frames_resp = nodecraft_dock::icon_button(
                    ui,
                    TOOL_METRICS,
                    style,
                    DockItem::new(
                        if show_frames { "Hide View Frames" } else { "Show View Frames" },
                        "drawing-frames",
                        include_bytes!(
                            "../../../../../vendor/iconify-design/viewport/orthographic.svg"
                        ),
                    )
                    .active(show_frames),
                );
                if frames_resp.clicked_by(egui::PointerButton::Primary) {
                    toggle_frames = true;
                }
                ui.add_space(TOOL_METRICS.gap);

                let reset_resp = nodecraft_dock::icon_button(
                    ui,
                    TOOL_METRICS,
                    style,
                    DockItem::new(
                        "Reset View Layout",
                        "drawing-reset",
                        include_bytes!("../../../../../vendor/iconify-design/restore.svg"),
                    ),
                );
                if reset_resp.clicked_by(egui::PointerButton::Primary) {
                    reset_layout = true;
                }
                ui.add_space(TOOL_METRICS.gap);

                let export_resp = nodecraft_dock::icon_button(
                    ui,
                    TOOL_METRICS,
                    style,
                    DockItem::new(
                        "Export SVG",
                        "drawing-export",
                        include_bytes!("../../../../../vendor/iconify-design/nodes/export.svg"),
                    ),
                );
                if export_resp.clicked_by(egui::PointerButton::Primary) {
                    export_svg = true;
                }

                ui.add_space(TOOL_METRICS.gap);
                let (grip_rect, grip_response) = ui.allocate_exact_size(
                    egui::Vec2::new(TOOL_METRICS.width, TOOL_METRICS.grip_height),
                    egui::Sense::click_and_drag(),
                );
                if grip_response.double_clicked() {
                    self.tool_dock_offset_y = 0.0;
                    self.view_save_due =
                        Some(Instant::now() + std::time::Duration::from_millis(500));
                    ui.ctx().request_repaint();
                }
                if grip_response.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                }
                if grip_response.dragged() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                    let max_offset =
                        ((panel.height() - self.tool_dock_measured_height) * 0.5 - 12.0).max(0.0);
                    self.tool_dock_offset_y = (self.tool_dock_offset_y
                        + grip_response.drag_delta().y)
                        .clamp(-max_offset, max_offset);
                    self.view_save_due =
                        Some(Instant::now() + std::time::Duration::from_millis(500));
                    ui.ctx().request_repaint();
                }
                let dot = theme.with_alpha(theme.border, 220);
                for row in 0..2 {
                    for column in 0..3 {
                        let centre = grip_rect.center()
                            + egui::vec2((column as f32 - 1.0) * 5.0, (row as f32 - 0.5) * 5.0);
                        ui.painter().circle_filled(centre, 1.4, dot);
                    }
                }
            });

        let content = dock_content.response.rect;
        let bg_dock = nodecraft_dock::background_rect(content, TOOL_METRICS);
        let background = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("drawing-tool-dock-background"),
        ));
        paint_background(&background, bg_dock, TOOL_METRICS, tool_dock_style(&theme));
        self.tool_dock_measured_height = bg_dock.height();

        if let Some(tool) = selected_tool
            && let Some(editor) = self.drawing_editor.as_mut()
        {
            editor.set_tool(tool);
        }
        if toggle_frames && let Some(editor) = self.drawing_editor.as_mut() {
            editor.show_frames = !editor.show_frames;
        }
        if reset_layout {
            self.reset_drawing_layout();
        }
        if export_svg {
            self.export_active_drawing_svg(ctx);
        }
    }

    pub(super) fn show_tool_dock(
        &mut self,
        ctx: &egui::Context,
        workspace: egui::Rect,
        connect_source: Option<String>,
    ) {
        let _ = self.render_tool_dock(ctx, workspace, connect_source);
    }

    fn render_tool_dock(
        &mut self,
        ctx: &egui::Context,
        workspace: egui::Rect,
        connect_source: Option<String>,
    ) -> (Vec<(DockSection, egui::Rect)>, Option<egui::Rect>) {
        let theme = crate::theme::get();
        let panel = self.node_editor.panel_rect(workspace);
        let measured_height = if self.tool_dock_measured_height > 0.0 {
            self.tool_dock_measured_height
        } else {
            tool_dock_height(self.tool_dock_mode)
        };
        let mut dock = tool_dock_rect(panel, self.tool_dock_offset_y, measured_height);

        let mut clicked_section = None;
        let mut hovered_section = None;
        // Only let pointer hover change the open category when the pointer has
        // actually moved. Otherwise a stationary pointer over the old icon
        // immediately undoes an arrow-key category change.
        let pointer_moved = ctx.input(|input| input.pointer.delta().length_sq() > 0.0);
        let mut section_rects = Vec::new();
        let mut mode_badge_rect = None;
        let mut mode_badge_clicked = false;
        let dock_content = egui::Area::new(egui::Id::new("node-tool-dock"))
            .order(super::POPUP_MENU_LAYER_ORDER)
            .fixed_pos(dock.min + TOOL_METRICS.content_offset())
            .show(ctx, |ui| {
                ui.set_width(TOOL_METRICS.width);
                ui.spacing_mut().item_spacing = egui::vec2(0.0, 0.0);
                let search_active = self.tool_search_open
                    || matches!(self.tool_dock_focus, Some(ToolDockFocus::Search));
                let search_response = nodecraft_dock::icon_button(
                    ui,
                    TOOL_METRICS,
                    tool_dock_style(&theme),
                    DockItem::new(
                        "Search tools",
                        "search",
                        include_bytes!("../../../../../vendor/iconify-design/search.svg"),
                    )
                    .active(search_active),
                );
                if search_response.clicked_by(egui::PointerButton::Primary) {
                    self.tool_search_open = !self.tool_search_open;
                    self.tool_search_result_index = None;
                    self.close_tool_dock();
                }
                dock_divider(ui, &theme);
                for (index, section) in self.tool_dock_mode.sections().enumerate() {
                    if index == DockSection::SHARED.len() {
                        dock_divider(ui, &theme);
                        let (badge_rect, badge_response) = ui.allocate_exact_size(
                            egui::Vec2::new(TOOL_METRICS.width, MODE_BADGE_HEIGHT),
                            egui::Sense::click(),
                        );
                        let mode = self.tool_dock_mode;
                        let badge_active = self.tool_mode_menu_open;
                        let pill_rect = badge_rect.shrink2(egui::vec2(2.0, 1.0));
                        let pill_fill = if badge_active {
                            theme.color(theme.accent)
                        } else if badge_response.hovered() {
                            theme.with_alpha(theme.control, 210)
                        } else {
                            theme.with_alpha(theme.control, 120)
                        };
                        let pill_stroke = if badge_active {
                            egui::Stroke::new(1.0, theme.with_alpha(theme.accent, 220))
                        } else {
                            egui::Stroke::new(1.0, theme.with_alpha(theme.border, 140))
                        };
                        let pill_fg_rgba =
                            if badge_active { [255, 255, 255, 255] } else { theme.text };
                        let pill_fg = theme.color(pill_fg_rgba);
                        ui.painter().rect(
                            pill_rect,
                            egui::CornerRadius::same(7),
                            pill_fill,
                            pill_stroke,
                            egui::StrokeKind::Inside,
                        );
                        let (p_icon_name, p_icon_bytes) = mode_icon(mode);
                        let p_icon_uri = format!(
                            "bytes://tool-{p_icon_name}-{:02x}{:02x}{:02x}{:02x}.svg",
                            pill_fg_rgba[0], pill_fg_rgba[1], pill_fg_rgba[2], pill_fg_rgba[3]
                        );
                        let p_tinted = nodecraft_node_canvas::canvas::colorized_icon_svg(
                            p_icon_bytes,
                            pill_fg_rgba,
                        )
                        .into_bytes();
                        let icon_size = TOOL_METRICS.icon_size;
                        let p_icon_rect = egui::Rect::from_center_size(
                            egui::Pos2::new(
                                pill_rect.center().x,
                                pill_rect.min.y + 5.0 + icon_size * 0.5,
                            ),
                            egui::Vec2::splat(icon_size),
                        );
                        egui::Image::from_bytes(p_icon_uri, p_tinted)
                            .fit_to_exact_size(egui::Vec2::splat(icon_size))
                            .paint_at(ui, p_icon_rect);
                        ui.painter().text(
                            egui::Pos2::new(pill_rect.center().x, pill_rect.max.y - 7.5),
                            egui::Align2::CENTER_CENTER,
                            mode.badge(),
                            egui::FontId::monospace(8.5),
                            pill_fg,
                        );
                        if badge_response.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        let badge_tip = format!("Dock mode: {}", mode.label());
                        let badge_response =
                            crate::rich_tooltip::attach(badge_response, &badge_tip);
                        if badge_response.clicked_by(egui::PointerButton::Primary) {
                            mode_badge_clicked = true;
                        }
                        mode_badge_rect = Some(badge_rect);
                        ui.add_space(TOOL_METRICS.gap);
                    } else if index > 0 {
                        ui.add_space(TOOL_METRICS.gap);
                    }
                    let active = match self.tool_dock_focus {
                        Some(ToolDockFocus::Menu { section: active }) => active == section,
                        Some(ToolDockFocus::Root { index: focused }) => focused == index,
                        Some(ToolDockFocus::Search) | None => false,
                    };
                    let (name, source) = section_icon(section);
                    let response = nodecraft_dock::icon_button(
                        ui,
                        TOOL_METRICS,
                        tool_dock_style(&theme),
                        DockItem::new(section.label(), name, source).active(active),
                    );
                    let rect = response.rect;
                    if response.clicked_by(egui::PointerButton::Primary) {
                        clicked_section = Some(section);
                    } else if pointer_moved
                        && response.hovered()
                        && self.active_tool_menu().is_some()
                    {
                        hovered_section = Some(section);
                    }
                    section_rects.push((section, rect));
                }
                ui.add_space(TOOL_METRICS.gap);
                let (grip_rect, grip_response) = ui.allocate_exact_size(
                    egui::Vec2::new(TOOL_METRICS.width, TOOL_METRICS.grip_height),
                    egui::Sense::click_and_drag(),
                );
                if grip_response.double_clicked() {
                    self.tool_dock_offset_y = 0.0;
                    self.view_save_due =
                        Some(Instant::now() + std::time::Duration::from_millis(500));
                    ui.ctx().request_repaint();
                }
                if grip_response.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                }
                if grip_response.dragged() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                    let max_offset =
                        ((panel.height() - tool_dock_slot_height()) * 0.5 - 12.0).max(0.0);
                    self.tool_dock_offset_y = (self.tool_dock_offset_y
                        + grip_response.drag_delta().y)
                        .clamp(-max_offset, max_offset);
                    self.view_save_due =
                        Some(Instant::now() + std::time::Duration::from_millis(500));
                    ui.ctx().request_repaint();
                }
                let dot = theme.with_alpha(theme.border, 220);
                for row in 0..2 {
                    for column in 0..3 {
                        let centre = grip_rect.center()
                            + egui::vec2((column as f32 - 1.0) * 5.0, (row as f32 - 0.5) * 5.0);
                        ui.painter().circle_filled(centre, 1.4, dot);
                    }
                }
            });

        // The background is derived from the rows actually rendered, so its
        // height cannot drift from the icon stack.
        let content = dock_content.response.rect;
        dock = nodecraft_dock::background_rect(content, TOOL_METRICS);
        let background = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("node-tool-dock-background"),
        ));
        paint_background(&background, dock, TOOL_METRICS, tool_dock_style(&theme));
        self.tool_dock_measured_height = dock.height();

        if mode_badge_clicked {
            let next = !self.tool_mode_menu_open;
            self.close_tool_dock();
            self.tool_search_open = false;
            self.tool_mode_menu_open = next;
        }

        let category_clicked = clicked_section.is_some() || mode_badge_clicked;
        if let Some(section) = clicked_section {
            self.tool_search_open = false;
            if self.active_tool_menu() == Some(section) {
                self.close_tool_dock();
            } else {
                self.open_tool_menu(section, false);
                self.tool_dock_keyboard_active = true;
            }
            // Opening the dock must not disturb the canvas selection. If the
            // click-away path cleared it this frame, restore the remembered
            // source the dock was opened for.
            if self.active_tool_menu().is_some()
                && self.selected_nodes.is_empty()
                && let Some(source) = self.tool_add_source.clone()
            {
                self.selected_nodes.insert(source);
            }
        } else if let Some(section) = hovered_section
            && !ctx.input(|input| input.pointer.any_down())
            && self.active_tool_menu() != Some(section)
        {
            self.open_tool_menu(section, false);
        }

        // A root keyboard focus is not a menu, so the menu click-away path
        // below never runs while it is active. Any click that is not a
        // category activation should clear it.
        if self.active_tool_menu().is_none()
            && !self.tool_mode_menu_open
            && !category_clicked
            && ctx.input(|input| input.pointer.any_click())
        {
            self.close_tool_dock();
        }

        if ctx.input(|input| input.key_pressed(egui::Key::Escape)) {
            self.close_tool_dock();
            self.tool_search_open = false;
        }

        if shortcut_pressed(ctx, &self.tool_dock_shortcut) {
            if self.tool_dock_keyboard_active {
                self.close_tool_dock();
                self.tool_search_open = false;
            } else {
                self.focus_tool_search();
                self.tool_search_open = false;
            }
            self.tool_menu_rect = None;
        }
        if shortcut_pressed(ctx, &self.tool_search_shortcut) {
            self.tool_search_query.clear();
            self.tool_search_result_index = None;
            self.tool_search_clear_due = None;
            self.tool_search_open = true;
            self.focus_tool_search();
            self.tool_menu_rect = None;
        }

        if self.tool_search_open {
            let mut chosen = None;
            let search_centre_y = dock.min.y + TOOL_METRICS.padding + TOOL_METRICS.row_size() * 0.5;
            let search_popup_y = (search_centre_y - TOOL_METRICS.row_size() * 0.5 - 8.0)
                .clamp(panel.top() + 8.0, panel.bottom() - 48.0);
            let search_response = egui::Area::new(egui::Id::new("node-tool-search"))
                .order(super::POPUP_MENU_LAYER_ORDER)
                .fixed_pos(egui::Pos2::new(dock.max.x + TOOL_DOCK_GAP, search_popup_y))
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(theme.color(theme.popup))
                        .stroke(egui::Stroke::new(1.0, theme.color(theme.border_strong)))
                        .corner_radius(egui::CornerRadius::same(12))
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_width(260.0);
                            let query_frame = egui::Frame::new()
                                .fill(theme.color(theme.control))
                                .stroke(egui::Stroke::new(1.0, theme.color(theme.border_strong)))
                                .corner_radius(egui::CornerRadius::same(8))
                                .inner_margin(egui::Margin::symmetric(8, 6))
                                .show(ui, |ui| {
                                    let field_height =
                                        ui.text_style_height(&egui::TextStyle::Body) + 6.0;
                                    ui.add_sized(
                                        egui::Vec2::new(244.0, field_height),
                                        egui::TextEdit::singleline(&mut self.tool_search_query)
                                            .id(egui::Id::new("node-tool-search-field"))
                                            .frame(egui::Frame::NONE)
                                            .vertical_align(egui::Align::Center)
                                            .text_color(theme.color(theme.text))
                                            .hint_text(
                                                egui::RichText::new("Search tools")
                                                    .color(theme.with_alpha(theme.muted, 190)),
                                            ),
                                    )
                                });
                            let query = query_frame.inner;
                            // The field and the result list are two modes of the
                            // same search popup; None means text-entry mode.
                            if query.clicked() || query.gained_focus() {
                                self.tool_search_result_index = None;
                            }
                            let field_active = self.tool_search_result_index.is_none();
                            if field_active {
                                if !query.has_focus() {
                                    query.request_focus();
                                }
                                ui.painter().rect_stroke(
                                    query_frame.response.rect,
                                    egui::CornerRadius::same(8),
                                    egui::Stroke::new(1.5, theme.color(theme.accent)),
                                    egui::StrokeKind::Inside,
                                );
                            }
                            let needle = self.tool_search_query.trim().to_lowercase();
                            if needle.is_empty() {
                                return;
                            }
                            ui.add_space(4.0);
                            let mut found: Vec<(usize, DockSection, ToolItem)> = Vec::new();
                            let pattern = format!("*{needle}*");
                            let threshold = (needle.chars().count() / 3).max(1);
                            // Search spans every mode, so a tool is always
                            // reachable without leaving the current dock.
                            for section in DockSection::ALL {
                                for group in section_groups(section) {
                                    for tool in group.tools {
                                        let variants = std::iter::once(tool)
                                            .chain(tool.submenu.unwrap_or(&[]).iter());
                                        for candidate in variants {
                                            let wildcard = nodecraft_search::wildcard_matches(
                                                &pattern,
                                                candidate.label,
                                            ) || nodecraft_search::wildcard_matches(
                                                &pattern,
                                                candidate.node_type,
                                            );
                                            let distance = nodecraft_search::best_levenshtein(
                                                &needle,
                                                candidate.label,
                                            )
                                            .min(nodecraft_search::best_levenshtein(
                                                &needle,
                                                candidate.node_type,
                                            ));
                                            if wildcard || distance <= threshold {
                                                found.push((
                                                    if wildcard { 0 } else { distance },
                                                    section,
                                                    *candidate,
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                            found.sort_by(|a, b| {
                                a.0.cmp(&b.0).then_with(|| a.2.label.cmp(b.2.label))
                            });
                            if found.is_empty() {
                                ui.label(
                                    egui::RichText::new("No matching tools")
                                        .size(11.0)
                                        .color(theme.color(theme.muted)),
                                );
                                self.tool_search_result_index = None;
                            }
                            if query.changed() {
                                self.tool_search_result_index = None;
                                self.tool_search_clear_due =
                                    Some(Instant::now() + TOOL_SEARCH_CLEAR_AFTER);
                            }
                            let result_count = found.len().min(10);
                            // These keys must be consumed here. Otherwise an
                            // unhandled Up/Down can fall through to the native
                            // menu bar while the result list has focus.
                            let enter_pressed = ctx.input_mut(|input| {
                                input.consume_key(egui::Modifiers::NONE, egui::Key::Enter)
                            });
                            let results_focused = self.tool_search_result_index.is_some();
                            let (up_pressed, down_pressed) = if results_focused {
                                ctx.input_mut(|input| {
                                    (
                                        input
                                            .consume_key(egui::Modifiers::NONE, egui::Key::ArrowUp),
                                        input.consume_key(
                                            egui::Modifiers::NONE,
                                            egui::Key::ArrowDown,
                                        ),
                                    )
                                })
                            } else {
                                (false, false)
                            };
                            if result_count > 0 {
                                if enter_pressed {
                                    if let Some(index) = self.tool_search_result_index {
                                        chosen = found.get(index).map(|(_, _, tool)| *tool);
                                    } else {
                                        self.tool_search_result_index = Some(0);
                                        query.surrender_focus();
                                    }
                                }
                                if let Some(current) = self.tool_search_result_index {
                                    let mut index = current.min(result_count - 1);
                                    if down_pressed {
                                        index = (index + 1).min(result_count - 1);
                                    }
                                    let return_to_field = up_pressed && index == 0;
                                    if up_pressed && index > 0 {
                                        index -= 1;
                                    }
                                    self.tool_search_result_index =
                                        (!return_to_field).then_some(index);
                                    if return_to_field {
                                        query.request_focus();
                                    }
                                }
                            }
                            for (index, (_, section, tool)) in found.iter().take(10).enumerate() {
                                let selected = self.tool_search_result_index == Some(index);
                                let (rect, response) = ui.allocate_exact_size(
                                    egui::Vec2::new(260.0, 26.0),
                                    egui::Sense::click(),
                                );
                                if response.hovered() || selected {
                                    let fill = if selected {
                                        theme.with_alpha(theme.accent, 170)
                                    } else {
                                        theme.with_alpha(theme.control, 190)
                                    };
                                    ui_shape::fill(&ui.painter(), rect, fill);
                                    if response.hovered() {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                                    }
                                }
                                let (icon_name, icon_bytes) =
                                    nodecraft_node_canvas::canvas::icon_for_tool(
                                        tool.node_type,
                                        tool.primitive,
                                        tool.mode,
                                    );
                                paint_menu_row_icon(
                                    ui, rect, 8.0, icon_name, icon_bytes, theme.text,
                                );
                                ui.painter().text(
                                    egui::Pos2::new(
                                        rect.min.x + 8.0 + MENU_ICON_SLOT,
                                        rect.center().y,
                                    ),
                                    egui::Align2::LEFT_CENTER,
                                    tool.label,
                                    egui::FontId::proportional(13.0),
                                    theme.color(theme.text),
                                );
                                ui.painter().text(
                                    egui::Pos2::new(rect.max.x - 8.0, rect.center().y),
                                    egui::Align2::RIGHT_CENTER,
                                    search_origin(self.tool_dock_mode, *section),
                                    egui::FontId::proportional(10.0),
                                    theme.color(theme.muted),
                                );
                                if response.clicked() {
                                    chosen = Some(*tool);
                                }
                            }
                        });
                });
            self.tool_menu_rect = Some(search_response.response.rect);
            // The click that opens the popup is outside it, but inside the dock;
            // do not treat that same click as click-away.
            let pointer_on_dock =
                ctx.pointer_latest_pos().is_some_and(|pointer| dock.contains(pointer));
            if search_response.response.clicked_elsewhere() && !pointer_on_dock {
                self.tool_search_open = false;
                self.tool_search_clear_due = None;
                self.close_tool_dock();
                self.tool_menu_rect = None;
            }
            let layout = (section_rects, mode_badge_rect);
            if let Some(tool) = chosen {
                self.tool_search_open = false;
                self.tool_search_query.clear();
                self.tool_search_clear_due = None;
                self.close_tool_dock();
                self.add_tool_node(tool, workspace, connect_source);
            }
            return layout;
        }

        if self.tool_mode_menu_open {
            let anchor_y = mode_badge_rect.map_or(dock.min.y + 12.0, |rect| rect.top());
            let menu_w = 216.0;
            let est_h = 46.0 + 28.0 * DockMode::ALL.len() as f32;
            let y = anchor_y.clamp(
                workspace.top() + 12.0,
                (workspace.bottom() - 12.0 - est_h).max(workspace.top() + 12.0),
            );
            let menu_pos = egui::Pos2::new(dock.max.x + TOOL_DOCK_GAP, y);
            let mut changed = false;
            let mode_resp = egui::Area::new(egui::Id::new("node-tool-dock-mode-menu"))
                .order(super::POPUP_MENU_LAYER_ORDER)
                .fixed_pos(menu_pos)
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(theme.color(theme.popup))
                        .stroke(egui::Stroke::new(1.0, theme.color(theme.border_strong)))
                        .corner_radius(egui::CornerRadius::same(12))
                        .inner_margin(egui::Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_width(menu_w);
                            ui.label(
                                egui::RichText::new("DOCK MODE")
                                    .size(10.0)
                                    .strong()
                                    .color(theme.color(theme.muted)),
                            );
                            ui.add_space(6.0);
                            for mode in DockMode::ALL {
                                let selected = self.tool_dock_mode == mode;
                                let (row_rect, response) = ui.allocate_exact_size(
                                    egui::Vec2::new(menu_w, 28.0),
                                    egui::Sense::click(),
                                );
                                if selected || response.hovered() {
                                    let fill = if selected {
                                        theme.color(theme.accent)
                                    } else {
                                        theme.with_alpha(theme.control, 190)
                                    };
                                    ui_shape::fill(&ui.painter(), row_rect, fill);
                                }
                                if response.hovered() {
                                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                                }
                                let (p_icon_name, p_icon_bytes) = mode_icon(mode);
                                paint_menu_row_icon(
                                    ui,
                                    row_rect,
                                    6.0,
                                    p_icon_name,
                                    p_icon_bytes,
                                    if selected { [255, 255, 255, 255] } else { theme.text },
                                );
                                ui.painter().text(
                                    egui::Pos2::new(
                                        row_rect.min.x + 6.0 + MENU_ICON_SLOT,
                                        row_rect.center().y,
                                    ),
                                    egui::Align2::LEFT_CENTER,
                                    mode.label(),
                                    egui::FontId::proportional(12.5),
                                    if selected {
                                        egui::Color32::WHITE
                                    } else {
                                        theme.color(theme.text)
                                    },
                                );
                                if response.clicked() {
                                    self.tool_dock_mode = mode;
                                    changed = true;
                                }
                            }
                        });
                });
            if changed {
                self.view_save_due = Some(Instant::now() + std::time::Duration::from_millis(500));
            }
            let menu_rect = mode_resp.response.rect;
            self.tool_menu_rect = Some(menu_rect);
            let clicked_outside = !mode_badge_clicked
                && ctx.input(|input| input.pointer.any_click())
                && ctx.pointer_latest_pos().is_none_or(|pointer| !menu_rect.contains(pointer));
            if clicked_outside {
                self.tool_mode_menu_open = false;
                self.tool_menu_rect = None;
            }
            return (section_rects, mode_badge_rect);
        }

        if self.active_tool_menu().is_none() {
            if !self.tool_dock_keyboard_active {
                self.tool_menu_rect = None;
                return (section_rects, mode_badge_rect);
            }
            let keyboard_row_count = self.tool_dock_mode.sections().count() + 1;
            let focused = match self.tool_dock_focus {
                Some(ToolDockFocus::Search) => Some(0),
                Some(ToolDockFocus::Root { index }) => Some(index + 1),
                _ => None,
            };
            if ctx.input(|input| input.key_pressed(egui::Key::ArrowDown)) {
                let index =
                    focused.map(|index| (index + 1).min(keyboard_row_count - 1)).unwrap_or(0);
                if index == 0 {
                    self.focus_tool_search();
                } else {
                    self.focus_tool_root(index - 1);
                }
            }
            if ctx.input(|input| input.key_pressed(egui::Key::ArrowUp)) {
                let index =
                    focused.map(|index| index.saturating_sub(1)).unwrap_or(keyboard_row_count - 1);
                if index == 0 {
                    self.focus_tool_search();
                } else {
                    self.focus_tool_root(index - 1);
                }
            }
            if ctx.input(|input| input.key_pressed(egui::Key::ArrowRight))
                || ctx.input(|input| input.key_pressed(egui::Key::Enter))
            {
                match self.tool_dock_focus {
                    Some(ToolDockFocus::Search) => {
                        self.tool_search_open = true;
                        self.tool_menu_rect = None;
                        return (section_rects, mode_badge_rect);
                    }
                    Some(ToolDockFocus::Root { index }) => {
                        if let Some(section) = self.tool_dock_mode.sections().nth(index) {
                            self.open_tool_menu(section, true);
                        }
                    }
                    _ => self.focus_tool_search(),
                }
            }
            if self.active_tool_menu().is_none() {
                self.tool_menu_rect = None;
                return (section_rects, mode_badge_rect);
            }
        }
        let Some(section) = self.active_tool_menu() else {
            self.tool_menu_rect = None;
            return (section_rects, mode_badge_rect);
        };
        if self.tool_dock_keyboard_active
            && ctx.input(|input| input.key_pressed(egui::Key::ArrowLeft))
        {
            if self.tool_submenu.take().is_some() {
                return (section_rects, mode_badge_rect);
            }
            self.focus_tool_root(self.tool_section_index(section));
            self.tool_menu_rect = None;
            return (section_rects, mode_badge_rect);
        }
        let mut menu_groups: Vec<Vec<MenuItem>> =
            section_groups(section).iter().map(|group| menu_items(group.tools)).collect();
        if section == DockSection::Logic
            && let Some(session) = &self.session
        {
            let scripts: Vec<MenuItem> = document_scripts(session.document())
                .into_iter()
                .map(|script| MenuItem {
                    label: script.label.clone(),
                    hover: format!("Add script {}", script.label),
                    icon: menu_action_icon(&MenuAction::Script(script.clone())),
                    submenu: None,
                    action: Some(MenuAction::Script(script)),
                })
                .collect();
            if let Some(first) = scripts.first() {
                let row = MenuItem {
                    label: SAVED_SCRIPTS.to_owned(),
                    hover: String::new(),
                    icon: first.icon,
                    submenu: Some(Submenu { title: SAVED_SCRIPTS, items: scripts }),
                    action: None,
                };
                match menu_groups.last_mut() {
                    Some(group) => group.push(row),
                    None => menu_groups.push(vec![row]),
                }
            }
        }
        let items: Vec<&MenuItem> = menu_groups.iter().flatten().collect();
        let mut chosen: Option<MenuAction> = None;
        if self.tool_dock_keyboard_active && !items.is_empty() {
            let (up, down, right, enter) = ctx.input(|input| {
                (
                    input.key_pressed(egui::Key::ArrowUp),
                    input.key_pressed(egui::Key::ArrowDown),
                    input.key_pressed(egui::Key::ArrowRight),
                    input.key_pressed(egui::Key::Enter),
                )
            });
            let step = |index: Option<usize>, len: usize| match index {
                Some(index) if down => Some((index + 1).min(len - 1)),
                Some(index) if up => Some(index.saturating_sub(1)),
                None if down => Some(0),
                None if up => Some(len - 1),
                other => other.map(|index| index.min(len - 1)),
            };
            // The arrows drive the submenu while it has the keyboard, and the
            // main menu otherwise.
            let open_items = self.tool_submenu.and_then(|open| {
                items
                    .iter()
                    .filter_map(|item| item.submenu.as_ref())
                    .find(|submenu| submenu.title == open.title)
                    .map(|submenu| submenu.items.as_slice())
            });
            if let Some(open) = self.tool_submenu.as_mut()
                && open.index.is_some()
                && let Some(open_items) = open_items
            {
                open.index = step(open.index, open_items.len());
                if enter {
                    chosen = open
                        .index
                        .and_then(|index| open_items.get(index))
                        .and_then(|item| item.action.clone());
                }
            } else {
                self.tool_menu_index = step(self.tool_menu_index, items.len());
                if let Some(item) = self.tool_menu_index.and_then(|index| items.get(index)) {
                    if enter {
                        chosen = item.action.clone();
                    }
                    if (right || (enter && item.action.is_none()))
                        && let Some(submenu) = &item.submenu
                    {
                        self.tool_submenu =
                            Some(OpenSubmenu { title: submenu.title, index: Some(0) });
                    }
                }
            }
        }
        let menu_width = menu_width(ctx, items.iter().copied());
        let menu_height = MENU_CHROME_HEIGHT
            + items.len() as f32 * MENU_ROW_PITCH
            + menu_groups.len().saturating_sub(1) as f32 * MENU_DIVIDER_PITCH;
        let anchor_y = section_rects
            .iter()
            .find(|(candidate, _)| *candidate == section)
            .map(|(_, rect)| rect.center().y)
            .unwrap_or(dock.min.y + 8.0);
        let y = (anchor_y - menu_height * 0.5).clamp(
            workspace.top() + 12.0,
            (workspace.bottom() - 12.0 - menu_height).max(workspace.top() + 12.0),
        );
        let menu_pos = egui::Pos2::new(dock.max.x + TOOL_DOCK_GAP, y);
        let mut open_submenu: Option<(egui::Rect, &Submenu)> = None;
        let menu_response = egui::Area::new(egui::Id::new("node-tool-dock-menu"))
            .order(super::POPUP_MENU_LAYER_ORDER)
            .fixed_pos(menu_pos)
            .show(ctx, |ui| {
                menu_frame(&theme).show(ui, |ui| {
                    menu_title(ui, &theme, menu_width, section.label());
                    let mut item_index = 0;
                    for (group_index, group) in menu_groups.iter().enumerate() {
                        if group_index > 0 {
                            let (line, _) = ui.allocate_exact_size(
                                egui::Vec2::new(menu_width, MENU_DIVIDER_PITCH - MENU_ROW_SPACING),
                                egui::Sense::hover(),
                            );
                            ui.painter().line_segment(
                                [line.left_center(), line.right_center()],
                                egui::Stroke::new(1.0, theme.with_alpha(theme.border, 140)),
                            );
                        }
                        for item in group {
                            let selected = self.tool_menu_index == Some(item_index);
                            let row = menu_row(ui, &theme, menu_width, item, selected);
                            let is_open_submenu_row =
                                item.submenu.as_ref().is_some_and(|submenu| {
                                    self.tool_submenu
                                        .is_some_and(|open| open.title == submenu.title)
                                });
                            if row.hovered && pointer_moved && !is_open_submenu_row {
                                // Hovering a different main-menu row closes any open submenu
                                // immediately so it does not linger under the new row's tooltip.
                                self.tool_submenu = None;
                                open_submenu = None;
                            }
                            if let Some(submenu) = &item.submenu {
                                let is_open = self
                                    .tool_submenu
                                    .is_some_and(|open| open.title == submenu.title);
                                if row.chevron_clicked && is_open {
                                    self.tool_submenu = None;
                                    open_submenu = None;
                                } else if !is_open
                                    && (row.chevron_clicked
                                        // A row that only holds a submenu opens it
                                        // on hover, like a native menu.
                                        || (item.action.is_none()
                                            && (row.clicked || (row.hovered && pointer_moved))))
                                {
                                    self.tool_submenu =
                                        Some(OpenSubmenu { title: submenu.title, index: None });
                                }
                                if self.tool_submenu.is_some_and(|open| open.title == submenu.title)
                                {
                                    open_submenu = Some((row.rect, submenu));
                                }
                            }
                            if row.clicked && item.action.is_some() {
                                chosen = item.action.clone();
                            }
                            item_index += 1;
                        }
                    }
                });
            });
        // The open submenu sits beside its row and extends the click-away and
        // canvas-blocking region.
        let mut menu_rect = menu_response.response.rect;
        if let Some((anchor, submenu)) = open_submenu {
            let submenu_width = self::menu_width(ctx, submenu.items.iter());
            let submenu_height = MENU_CHROME_HEIGHT + submenu.items.len() as f32 * MENU_ROW_PITCH;
            let y = anchor.top().clamp(
                workspace.top() + 12.0,
                (workspace.bottom() - 12.0 - submenu_height).max(workspace.top() + 12.0),
            );
            let selected = self.tool_submenu.and_then(|open| open.index);
            let response = egui::Area::new(egui::Id::new("node-tool-dock-submenu"))
                .order(super::POPUP_MENU_LAYER_ORDER)
                .fixed_pos(egui::Pos2::new(menu_rect.right() + 4.0, y))
                .show(ctx, |ui| {
                    menu_frame(&theme).show(ui, |ui| {
                        menu_title(ui, &theme, submenu_width, submenu.title);
                        // Scroll only when the rows cannot fit the window, which
                        // needs a long list of saved scripts. The height comes
                        // from the rows: by default the scroll area would shrink
                        // to the size egui remembers from the last submenu.
                        let window_height = workspace.height() - 24.0 - MENU_CHROME_HEIGHT;
                        let rows_height = submenu.items.len() as f32 * MENU_ROW_PITCH;
                        let height = rows_height.min(window_height);
                        egui::ScrollArea::vertical()
                            .max_height(height)
                            .min_scrolled_height(height)
                            .show(ui, |ui| {
                                for (index, item) in submenu.items.iter().enumerate() {
                                    let selected = selected == Some(index);
                                    let row = menu_row(ui, &theme, submenu_width, item, selected);
                                    if selected && self.tool_dock_keyboard_active {
                                        ui.scroll_to_rect(row.rect, None);
                                    }
                                    if row.clicked {
                                        chosen = item.action.clone();
                                    }
                                }
                            });
                    });
                });
            menu_rect = menu_rect.union(response.response.rect);
        }
        self.tool_menu_rect = Some(menu_rect);
        let clicked_outside_menu = !category_clicked
            && ctx.input(|input| input.pointer.any_click())
            && ctx.pointer_latest_pos().is_none_or(|pointer| !menu_rect.contains(pointer));
        if clicked_outside_menu {
            self.close_tool_dock();
            self.tool_add_source = None;
            self.tool_menu_rect = None;
        }
        if let Some(action) = chosen {
            match action {
                MenuAction::Tool(tool) => self.add_tool_node(tool, workspace, connect_source),
                MenuAction::Script(script) => {
                    self.add_script_node(script, workspace, connect_source)
                }
            }
            self.close_tool_dock();
        }
        (section_rects, mode_badge_rect)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn top_level(section: DockSection) -> Vec<&'static ToolItem> {
        section_groups(section).iter().flat_map(|group| group.tools.iter()).collect()
    }

    #[test]
    fn create_menu_has_a_split_solid_with_hidden_primitives() {
        let items = top_level(DockSection::Create);
        let solid = items.iter().find(|tool| tool.label == "Solid").expect("Solid split item");
        assert_eq!(solid.node_type, "solid");
        assert_eq!(solid.primitive, Some("box"));
        let variants = solid.submenu.expect("solid variants");
        assert!(variants.iter().any(|tool| tool.label == "Sphere"));
        assert!(variants.iter().any(|tool| tool.label == "Partial Torus"));
        assert!(items.iter().all(|tool| tool.label != "Sphere"));
    }

    /// Pin every mode's buttons, and every section's groups and items.
    #[test]
    fn tool_dock_order_and_labels_are_pinned() {
        /// Rows as drawn: groups of labels, with a submenu as "Name > items".
        fn shape(section: DockSection) -> Vec<Vec<String>> {
            section_groups(section)
                .iter()
                .map(|group| {
                    menu_items(group.tools)
                        .into_iter()
                        .map(|item| match (item.action, item.submenu) {
                            (None, Some(submenu)) => {
                                let items: Vec<String> =
                                    submenu.items.into_iter().map(|item| item.label).collect();
                                format!("{} > {}", item.label, items.join(", "))
                            }
                            _ => item.label,
                        })
                        .collect()
                })
                .collect()
        }

        let own = |mode: DockMode| -> Vec<&str> {
            mode.own_sections().iter().map(|section| section.label()).collect()
        };
        assert_eq!(
            DockSection::SHARED.map(DockSection::label),
            [
                "Create",
                "Modify",
                "Boolean & Pattern",
                "Assemble",
                "Analyse",
                "Logic",
                "Input / Output",
            ],
        );
        assert_eq!(own(DockMode::Cad), ["Holes & Ribs"]);
        assert_eq!(own(DockMode::Surfacing), ["Curves", "Surfaces", "Surface Edit"]);
        assert_eq!(
            own(DockMode::Fabrication),
            ["Holes & Ribs", "Sheet & Weld", "Hardware & Gears"]
        );
        assert_eq!(own(DockMode::Motion), ["Drivers", "Animate", "Physics"]);
        assert_eq!(own(DockMode::Optics), ["Optics"]);

        assert_eq!(
            shape(DockSection::Create),
            vec![
                vec!["Solid", "3D Text"],
                vec![
                    "Sketch",
                    "Profiles & Curves > Profile 2D, Pattern 2D, Offset Curve, Spline, Helix"
                ],
                vec!["Extrude", "Revolve", "Loft", "Sweep", "Pipe"],
                vec!["Axis", "Plane", "Point", "Coordinate Frame"]
            ]
        );
        assert_eq!(
            shape(DockSection::Modify),
            vec![vec![
                "Transform",
                "Align",
                "Scale",
                "Deform",
                "Fillet",
                "Variable / G2 Fillet",
                "Chamfer",
                "Shell",
                "Draft",
                "Offset Faces",
                "Offset Solid",
                "Select > Select Body, Select Faces, Select Edges"
            ]]
        );
        assert_eq!(
            shape(DockSection::BooleanPattern),
            vec![vec![
                "Boolean",
                "Split",
                "Mirror",
                "Linear Pattern",
                "Circular Pattern",
                "Curve Pattern",
                "Point Pattern",
                "Scatter"
            ]]
        );
        assert_eq!(
            shape(DockSection::Assemble),
            vec![vec!["Part", "Combine to Part", "Look"], vec!["Graph", "Frame", "Note"]]
        );
        assert_eq!(
            shape(DockSection::Analyse),
            vec![vec!["Measure", "Clearance Check", "CNC DFM Check"]]
        );
        assert_eq!(
            shape(DockSection::Logic),
            vec![
                vec![
                    "Parameters",
                    "Math",
                    "Vector / Quat",
                    "Convert / Swizzle",
                    "List > Value List, Range, List Transform, List Step, List Slice, List Combine, List Dispatch, Populate"
                ],
                vec!["New Script"]
            ]
        );
        assert_eq!(
            shape(DockSection::Io),
            vec![vec!["Import CAD", "Linked Part", "Export STEP", "BOM / Cut List", "2D Drawing"]]
        );
        assert_eq!(
            shape(DockSection::HolesRibs),
            vec![vec!["Hole", "Rib / Web", "Mounting Boss", "Thread (ISO / UNC)"]]
        );
        assert_eq!(
            shape(DockSection::Curves),
            vec![vec![
                "Project Curve",
                "Intersection Curve",
                "Extract Edge / Isocurve",
                "Blend / Bridge Curve",
                "Join Curves"
            ]]
        );
        assert_eq!(
            shape(DockSection::Surfaces),
            vec![vec![
                "Boundary Patch",
                "Network / Coons Surface",
                "Parametric Surface",
                "Form (SubD)",
                "Surface Extrude",
                "Surface Revolve",
                "Surface Sweep",
                "Blend Surface"
            ]]
        );
        assert_eq!(
            shape(DockSection::SurfaceEdit),
            vec![vec![
                "Trim Surface",
                "Untrim Surface",
                "Extend Surface",
                "Delete Face",
                "Replace Face",
                "Wrap / Emboss on Surface",
                "Thicken",
                "Sheet to Solid"
            ]]
        );
        assert_eq!(
            shape(DockSection::SheetWeld),
            vec![vec!["Sheet Metal", "Tube Bend", "Fillet Weld", "Cable Route", "Fabrication"]]
        );
        assert_eq!(shape(DockSection::Hardware), vec![vec!["COTS Hardware", "Spur Gear"]]);
        assert_eq!(shape(DockSection::Drivers), vec![vec!["Time", "Wave", "Keyframe"]]);
        assert_eq!(
            shape(DockSection::Animate),
            vec![vec!["Joint", "IK Solver"], vec!["Animate Transform", "Animate Joint"]]
        );
        assert_eq!(
            shape(DockSection::Physics),
            vec![vec!["Rigid Body", "Physics", "Track / Sim Check", "Motion Plan"]]
        );
        assert_eq!(
            shape(DockSection::Optics),
            vec![vec!["Optical Material", "Light Source", "Optical Screen", "Optical Sim"]]
        );

        // Axis and Plane in Create > Datums carry split mode submenus.
        let create = top_level(DockSection::Create);
        for datum_label in ["Axis", "Plane"] {
            let item = create.iter().find(|tool| tool.label == datum_label).expect("datum item");
            assert!(
                item.submenu.is_some_and(|sub| sub.len() >= 4),
                "{datum_label} should expose its mode variants in a split submenu"
            );
        }

        let solid = create.iter().find(|tool| tool.label == "Solid").expect("Solid split item");
        let variants: Vec<&str> =
            solid.submenu.expect("Solid submenu").iter().map(|tool| tool.label).collect();
        assert_eq!(
            variants,
            vec![
                "Box",
                "Sphere",
                "Cylinder",
                "Cone",
                "Torus",
                "Pyramid",
                "Wedge",
                "Partial Sphere",
                "Partial Torus",
            ],
        );
    }

    /// The mode badge sits in the same dock as the section buttons, so an icon
    /// used by both reads as the same thing twice.
    #[test]
    fn no_icon_is_used_twice_across_sections_and_modes() {
        let mut seen: Vec<&'static [u8]> = Vec::new();
        let icons = DockSection::ALL
            .into_iter()
            .map(section_icon)
            .chain(DockMode::ALL.into_iter().map(mode_icon));
        for (name, bytes) in icons {
            assert!(!seen.contains(&bytes), "{name} reuses another dock icon");
            seen.push(bytes);
        }
    }

    #[test]
    fn search_names_the_mode_of_a_tool_the_current_dock_lacks() {
        assert_eq!(search_origin(DockMode::Cad, DockSection::Create), "Create");
        assert_eq!(search_origin(DockMode::Cad, DockSection::Surfaces), "Surfacing");
        assert_eq!(search_origin(DockMode::Surfacing, DockSection::Surfaces), "Surfaces");
        assert_eq!(search_origin(DockMode::Cad, DockSection::Drivers), "Motion");
    }

    #[test]
    fn document_scripts_extracts_and_deduplicates_named_and_unnamed_scripts() {
        let mut document = GraphDocument::new("doc-scripts");
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "box_1".into(),
            node_type: "solid".into(),
            values: serde_json::json!({"primitiveType": "box"}),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "script_1".into(),
            node_type: "script".into(),
            values: serde_json::json!({
                "name": "Bracket",
                "language": "rhai",
                "code": "scx.box(width, 10.0, 5.0)",
                "controls": [{"key": "width", "label": "Width", "kind": "length", "default": 40.0}],
                "width": 55.0,
            }),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        // Duplicate (label, code) in root must be skipped, keeping the first values.
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "script_2".into(),
            node_type: "script".into(),
            values: serde_json::json!({
                "name": "  Bracket  ",
                "language": "rhai",
                "code": "scx.box(width, 10.0, 5.0)",
                "width": 99.0,
            }),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        // Unnamed script falls back to node.id for label and keeps name empty.
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "script_unnamed".into(),
            node_type: "script".into(),
            values: serde_json::json!({
                "name": "   ",
                "code": "scx.sphere(12.0)",
                "radius": 12.0,
            }),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        // Script inside a local graph definition with the same name but different code.
        document.definitions.push(nodecraft_session::GraphDefinition {
            id: "def_1".into(),
            name: "Sub".into(),
            kind: "graph".into(),
            interface: nodecraft_session::GraphInterface::default(),
            nodes: vec![GraphNode {
                expressions: Default::default(),
                id: "def_script".into(),
                node_type: "script".into(),
                values: serde_json::json!({
                    "name": "Bracket",
                    "code": "scx.box(10.0, 20.0, 30.0)",
                }),
                suppressed: false,
                x: 0.0,
                y: 0.0,
            }],
            connections: Vec::new(),
            groups: Vec::new(),
            notes: Vec::new(),
        });

        let scripts = document_scripts(&document);
        assert_eq!(scripts.len(), 3);

        assert_eq!(scripts[0].label, "Bracket");
        assert_eq!(scripts[0].name, "Bracket");
        assert_eq!(scripts[0].language, "rhai");
        assert_eq!(scripts[0].code, "scx.box(width, 10.0, 5.0)");
        assert!(scripts[0].controls.is_some());
        assert_eq!(scripts[0].values.get("width"), Some(&serde_json::json!(55.0)));
        assert!(!scripts[0].values.contains_key("name"));
        assert!(!scripts[0].values.contains_key("code"));
        assert!(!scripts[0].values.contains_key("language"));
        assert!(!scripts[0].values.contains_key("controls"));

        let seeded = scripts[0].to_node_values();
        assert_eq!(seeded.get("name"), Some(&serde_json::json!("Bracket")));
        assert_eq!(seeded.get("language"), Some(&serde_json::json!("rhai")));
        assert_eq!(seeded.get("code"), Some(&serde_json::json!("scx.box(width, 10.0, 5.0)")));
        assert_eq!(seeded.get("width"), Some(&serde_json::json!(55.0)));
        assert!(seeded.get("controls").is_some());

        assert_eq!(scripts[1].label, "script_unnamed");
        assert_eq!(scripts[1].name, "");
        assert_eq!(scripts[1].language, nodecraft_node_contract::DEFAULT_SCRIPT_LANGUAGE);
        assert_eq!(scripts[1].code, "scx.sphere(12.0)");
        assert_eq!(scripts[1].values.get("radius"), Some(&serde_json::json!(12.0)));
        let unnamed_seeded = scripts[1].to_node_values();
        assert!(unnamed_seeded.get("name").is_none());

        assert_eq!(scripts[2].label, "Bracket");
        assert_eq!(scripts[2].code, "scx.box(10.0, 20.0, 30.0)");
    }

    #[test]
    fn mode_menu_opens_and_blocks_canvas_when_no_category_is_open() {
        let ctx = egui::Context::default();
        let cc = eframe::CreationContext::_new_kittest(ctx.clone());
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 720.0));
        let workspace = egui::Rect::from_min_size(egui::pos2(0.0, 32.0), egui::vec2(1280.0, 688.0));
        app.tool_mode_menu_open = true;
        assert!(app.active_tool_menu().is_none());

        let input = egui::RawInput { screen_rect: Some(screen), ..Default::default() };
        let mut out = ctx.run_ui(input, |ui| {
            app.show_tool_dock(ui.ctx(), workspace, None);
        });
        out.textures_delta.clear();
        assert!(app.tool_mode_menu_open, "mode menu must stay open");
        assert!(
            app.tool_menu_rect.is_some(),
            "mode menu must render and publish its rect for canvas pointer blocking"
        );
    }

    #[test]
    fn choosing_note_adds_a_selected_note_in_the_middle_of_the_canvas() {
        let ctx = egui::Context::default();
        let cc = eframe::CreationContext::_new_kittest(ctx);
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let workspace = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 800.0));
        let note = section_groups(DockSection::Assemble)
            .iter()
            .flat_map(|group| group.tools)
            .find(|tool| tool.label == "Note")
            .expect("Note is in the Assemble menu");
        app.replace_active_session(Session::new(GraphDocument::new("empty")), String::new());
        app.add_tool_node(*note, workspace, None);
        app.add_tool_node(*note, workspace, None);

        let document = app.session.as_ref().expect("session").document();
        assert!(document.nodes.is_empty(), "a note is not a node");
        assert_eq!(
            document.notes.iter().map(|note| note.id.as_str()).collect::<Vec<_>>(),
            ["note-1", "note-2"]
        );
        assert!(document.notes.iter().all(|note| !note.collapsed && note.text.is_empty()));
        assert_eq!(app.selected_notes, HashSet::from(["note-2".to_owned()]));
    }

    /// Changing mode must not move the shared buttons, and the live dock must
    /// be exactly as tall as the sizer says in every mode.
    #[test]
    fn dock_top_is_fixed_across_modes_and_matches_the_sizer() {
        let ctx = egui::Context::default();
        let cc = eframe::CreationContext::_new_kittest(ctx.clone());
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 900.0));
        let panel = app.node_editor.panel_rect(screen);
        let mut tops = Vec::new();
        for mode in DockMode::ALL {
            app.tool_dock_mode = mode;
            for _ in 0..2 {
                let input = egui::RawInput { screen_rect: Some(screen), ..Default::default() };
                let mut out = ctx.run_ui(input, |ui| app.show_tool_dock(ui.ctx(), screen, None));
                out.textures_delta.clear();
            }
            let expected = tool_dock_height(mode);
            assert!(
                (app.tool_dock_measured_height - expected).abs() < 0.5,
                "{mode:?}: drawn {} but sized {expected}",
                app.tool_dock_measured_height
            );
            tops.push(tool_dock_rect(panel, 0.0, app.tool_dock_measured_height).top());
        }
        assert!(tops.iter().all(|top| *top == tops[0]), "dock top moves with the mode: {tops:?}");
    }

    /// The workspace selector (mode badge) sits below the shared sections and
    /// above the mode's own sections, and its vertical position never jumps
    /// when switching modes.
    #[test]
    fn mode_badge_sits_above_own_sections_and_stays_fixed_across_modes() {
        let ctx = egui::Context::default();
        let cc = eframe::CreationContext::_new_kittest(ctx.clone());
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 900.0));
        let mut badge_ys = Vec::new();
        let mut shared_ys: Option<Vec<(DockSection, f32)>> = None;
        for mode in DockMode::ALL {
            app.tool_dock_mode = mode;
            let mut layout = (Vec::new(), None);
            for _ in 0..2 {
                let input = egui::RawInput { screen_rect: Some(screen), ..Default::default() };
                let mut out = ctx.run_ui(input, |ui| {
                    layout = app.render_tool_dock(ui.ctx(), screen, None);
                });
                out.textures_delta.clear();
            }
            let (section_rects, badge_rect) = layout;
            let badge = badge_rect.expect("mode badge must render");
            let shared: Vec<_> = section_rects
                .iter()
                .filter(|(section, _)| DockSection::SHARED.contains(section))
                .copied()
                .collect();
            let own: Vec<_> = section_rects
                .iter()
                .filter(|(section, _)| !DockSection::SHARED.contains(section))
                .copied()
                .collect();
            assert_eq!(shared.len(), DockSection::SHARED.len());
            assert_eq!(own.len(), mode.own_sections().len());
            for (section, rect) in &shared {
                assert!(
                    rect.bottom() <= badge.top(),
                    "{mode:?}: shared section {section:?} ({rect:?}) must sit above badge ({badge:?})"
                );
            }
            for (section, rect) in &own {
                assert!(
                    rect.top() >= badge.bottom(),
                    "{mode:?}: own section {section:?} ({rect:?}) must sit below badge ({badge:?})"
                );
            }
            let these_shared_ys: Vec<(DockSection, f32)> =
                shared.into_iter().map(|(section, rect)| (section, rect.top())).collect();
            match &shared_ys {
                None => shared_ys = Some(these_shared_ys),
                Some(expected) => assert_eq!(
                    &these_shared_ys, expected,
                    "{mode:?}: shared section Y positions moved"
                ),
            }
            badge_ys.push((mode, badge.top(), badge.bottom()));
        }
        let (_, first_top, first_bottom) = badge_ys[0];
        for (mode, top, bottom) in badge_ys {
            assert_eq!(
                (top, bottom),
                (first_top, first_bottom),
                "{mode:?}: mode badge moved vertically"
            );
        }
    }

    fn press(
        app: &mut NodeCraftApp,
        ctx: &egui::Context,
        screen: egui::Rect,
        workspace: egui::Rect,
        key: Option<egui::Key>,
    ) {
        let events = key
            .map(|key| egui::Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            })
            .into_iter()
            .collect();
        let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
        let mut out = ctx.run_ui(input, |ui| app.show_tool_dock(ui.ctx(), workspace, None));
        out.textures_delta.clear();
    }

    /// Menus are one column, so the longest must still fit the smallest window
    /// the app allows, with its submenu open.
    #[test]
    fn every_menu_and_submenu_fits_the_smallest_window() {
        let ctx = egui::Context::default();
        let cc = eframe::CreationContext::_new_kittest(ctx.clone());
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(960.0, 600.0));
        let workspace = egui::Rect::from_min_max(egui::pos2(0.0, 50.0), egui::pos2(960.0, 577.0));
        for mode in DockMode::ALL {
            app.tool_dock_mode = mode;
            for section in mode.sections() {
                let titles = section_groups(section)
                    .iter()
                    .flat_map(|group| menu_items(group.tools))
                    .filter_map(|item| item.submenu.map(|submenu| submenu.title));
                for title in std::iter::once(None).chain(titles.map(Some)) {
                    app.open_tool_menu(section, false);
                    app.tool_submenu = title.map(|title| OpenSubmenu { title, index: None });
                    press(&mut app, &ctx, screen, workspace, None);
                    press(&mut app, &ctx, screen, workspace, None);
                    let rect = app.tool_menu_rect.expect("menu is open");
                    assert!(
                        workspace.contains_rect(rect),
                        "{section:?} / {title:?}: {rect:?} leaves {workspace:?}"
                    );
                }
            }
        }
    }

    /// egui remembers a popup's last size. A submenu opened after a shorter one
    /// must still show all its rows instead of scrolling inside the old size.
    #[test]
    fn a_submenu_is_full_height_after_a_shorter_one() {
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 900.0));
        let list_menu_rect = |shorter_first: bool| {
            let ctx = egui::Context::default();
            let cc = eframe::CreationContext::_new_kittest(ctx.clone());
            let mut app = NodeCraftApp::new(&cc, None, None, false, false);
            let mut open = |section, title| {
                app.open_tool_menu(section, false);
                app.tool_submenu = Some(OpenSubmenu { title, index: None });
                for _ in 0..3 {
                    press(&mut app, &ctx, screen, screen, None);
                }
                app.tool_menu_rect.expect("menu is open")
            };
            if shorter_first {
                open(DockSection::Modify, "Select");
            }
            open(DockSection::Logic, "List")
        };
        assert_eq!(list_menu_rect(true), list_menu_rect(false));
    }

    #[test]
    fn keyboard_moves_into_a_submenu_and_back() {
        let ctx = egui::Context::default();
        let cc = eframe::CreationContext::_new_kittest(ctx.clone());
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 900.0));
        app.open_tool_menu(DockSection::Logic, true);
        app.tool_dock_keyboard_active = true;
        let key = |app: &mut NodeCraftApp, key| press(app, &ctx, screen, screen, Some(key));
        for _ in 0..4 {
            key(&mut app, egui::Key::ArrowDown);
        }
        key(&mut app, egui::Key::Enter);
        assert_eq!(app.tool_submenu, Some(OpenSubmenu { title: "List", index: Some(0) }));
        key(&mut app, egui::Key::ArrowDown);
        assert_eq!(app.tool_submenu, Some(OpenSubmenu { title: "List", index: Some(1) }));
        assert_eq!(app.tool_menu_index, Some(4), "the main menu must not move as well");
        key(&mut app, egui::Key::ArrowLeft);
        assert_eq!(app.tool_submenu, None);
        assert_eq!(app.active_tool_menu(), Some(DockSection::Logic));
    }

    #[test]
    fn hovering_another_menu_row_closes_open_submenu() {
        let ctx = egui::Context::default();
        let cc = eframe::CreationContext::_new_kittest(ctx.clone());
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 900.0));
        app.open_tool_menu(DockSection::Logic, false);
        app.tool_submenu = Some(OpenSubmenu { title: "List", index: None });
        // Render twice so the menu rect settles.
        press(&mut app, &ctx, screen, screen, None);
        press(&mut app, &ctx, screen, screen, None);
        let menu_rect = app.tool_menu_rect.expect("Logic menu should be open");

        // Move the pointer onto the first row ("Parameters", not "List").
        let first_row = egui::pos2(menu_rect.left() + 40.0, menu_rect.top() + MENU_CHROME_HEIGHT);
        for pos in [first_row - egui::vec2(2.0, 0.0), first_row] {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events: vec![egui::Event::PointerMoved(pos)],
                    ..Default::default()
                },
                |ui| {
                    app.show_tool_dock(ui.ctx(), screen, None);
                },
            );
            out.textures_delta.clear();
        }
        assert_eq!(
            app.tool_submenu, None,
            "moving hover onto another main-menu row must close the open submenu"
        );
    }
}
