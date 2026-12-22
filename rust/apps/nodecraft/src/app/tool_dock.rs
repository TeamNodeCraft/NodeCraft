//! Tool dock definitions, layout and interaction.

use super::*;
use nodecraft_dock::{DockItem, DockMetrics, DockStyle, paint_background};
use nodecraft_node_contract::{DockSection, NodeMetadata, PrimitiveMetadata};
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

pub(super) fn tool_dock_height() -> f32 {
    // One place for the dock's vertical metrics: search, separator, every
    // category row, the grip, and the gaps between them.
    let mut height = TOOL_METRICS.padding;
    height += TOOL_METRICS.row_size(); // search
    height += TOOL_METRICS.gap;
    height += TOOL_METRICS.search_separator;
    height += TOOL_METRICS.gap;
    for index in 0..ToolSection::ALL.len() {
        height += TOOL_METRICS.row_size();
        if index + 1 < ToolSection::ALL.len() {
            height += TOOL_METRICS.gap;
        }
    }
    height += TOOL_METRICS.gap;
    height += TOOL_METRICS.grip_height;
    height += TOOL_METRICS.padding;
    height
}

pub(super) fn tool_dock_rect(panel: egui::Rect, offset_y: f32, height: f32) -> egui::Rect {
    let offset = TOOL_METRICS.edge_offset;
    let top = (panel.center().y - height * 0.5 + offset_y)
        .clamp(panel.top() + offset, (panel.bottom() - height - offset).max(panel.top() + offset));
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
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolDockFocus {
    Search,
    Root { index: usize },
    Menu { section: ToolSection },
}

#[derive(Clone, Copy)]
pub(super) struct ToolGroup {
    heading: Option<&'static str>,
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

#[derive(Clone)]
enum MenuAction {
    Tool(ToolItem),
    Script(DocumentScript),
}

#[derive(Clone)]
struct MenuItem {
    label: String,
    hover: String,
    submenu: Option<&'static [ToolItem]>,
    action: MenuAction,
}

struct MenuGroup {
    heading: Option<&'static str>,
    items: Vec<MenuItem>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolSection {
    Create,
    Axis,
    Modify,
    Boolean,
    Pattern,
    Organise,
    Animate,
    Io,
    Maths,
    Scripts,
}

impl ToolSection {
    const ALL: [Self; 10] = [
        Self::Create,
        Self::Axis,
        Self::Modify,
        Self::Boolean,
        Self::Pattern,
        Self::Organise,
        Self::Animate,
        Self::Io,
        Self::Maths,
        Self::Scripts,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Create => "Create",
            Self::Axis => "Axis",
            Self::Modify => "Modify",
            Self::Boolean => "Boolean",
            Self::Pattern => "Pattern",
            Self::Organise => "Organise",
            Self::Animate => "Animate",
            Self::Io => "Input / Output",
            Self::Maths => "Maths & List",
            Self::Scripts => "Scripts",
        }
    }

    fn icon(self) -> (&'static str, &'static [u8]) {
        match self {
            Self::Create => (
                "iconify-create",
                include_bytes!("../../../../../vendor/iconify-design/create.svg"),
            ),
            Self::Axis => {
                ("iconify-axis", include_bytes!("../../../../../vendor/iconify-design/axis.svg"))
            }
            Self::Modify => (
                "iconify-modify",
                include_bytes!("../../../../../vendor/iconify-design/modify.svg"),
            ),
            Self::Boolean => (
                "iconify-boolean",
                include_bytes!("../../../../../vendor/iconify-design/boolean.svg"),
            ),
            Self::Pattern => (
                "iconify-pattern",
                include_bytes!("../../../../../vendor/iconify-design/pattern.svg"),
            ),
            Self::Organise => (
                "iconify-organise",
                include_bytes!("../../../../../vendor/iconify-design/organise.svg"),
            ),
            Self::Animate => (
                "iconify-animate",
                include_bytes!("../../../../../vendor/iconify-design/animate.svg"),
            ),
            Self::Io => {
                ("iconify-io", include_bytes!("../../../../../vendor/iconify-design/io.svg"))
            }
            Self::Maths => {
                ("iconify-maths", include_bytes!("../../../../../vendor/iconify-design/maths.svg"))
            }
            Self::Scripts => (
                "iconify-scripts",
                include_bytes!("../../../../../vendor/iconify-design/scripts.svg"),
            ),
        }
    }

    fn groups(self) -> &'static [ToolGroup] {
        let section = match self {
            Self::Create => DockSection::Create,
            Self::Axis => DockSection::Axis,
            Self::Modify => DockSection::Modify,
            Self::Boolean => DockSection::Boolean,
            Self::Pattern => DockSection::Pattern,
            Self::Organise => DockSection::Organise,
            Self::Animate => DockSection::Animate,
            Self::Io => DockSection::Io,
            Self::Maths => DockSection::Maths,
            Self::Scripts => DockSection::Scripts,
        };
        section_groups(section)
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
    const SECTIONS: [DockSection; 10] = [
        DockSection::Create,
        DockSection::Axis,
        DockSection::Modify,
        DockSection::Boolean,
        DockSection::Pattern,
        DockSection::Organise,
        DockSection::Animate,
        DockSection::Io,
        DockSection::Maths,
        DockSection::Scripts,
    ];
    SECTIONS
        .into_iter()
        .map(|section| {
            let mut groups: Vec<(u16, &'static str, Vec<&'static NodeMetadata>)> = Vec::new();
            for metadata in nodecraft_node_contract::metadata_rows() {
                let Some(dock) = metadata.dock else { continue };
                if dock.section != section {
                    continue;
                }
                match groups.iter_mut().find(|(_, heading, _)| *heading == dock.group) {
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
                .map(|(_, heading, mut rows)| {
                    rows.sort_by_key(|metadata| metadata.dock.map_or(0, |dock| dock.order));
                    let tools: Vec<ToolItem> = rows
                        .into_iter()
                        .flat_map(|metadata| {
                            let dock =
                                metadata.dock.expect("tool_item is called for dock rows only");
                            if section == DockSection::Axis
                                && !dock.split
                                && let Some(variants) = mode_variants(metadata.node_type)
                            {
                                variants.to_vec()
                            } else {
                                vec![tool_item(metadata)]
                            }
                        })
                        .collect();
                    let tools: &'static [ToolItem] = Box::leak(tools.into_boxed_slice());
                    ToolGroup { heading: (!heading.is_empty()).then_some(heading), tools }
                })
                .collect();
            BuiltSection {
                section,
                groups: if groups.is_empty() {
                    vec![ToolGroup { heading: None, tools: &[] }]
                } else {
                    groups
                },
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
    pub(super) fn active_tool_menu(&self) -> Option<ToolSection> {
        match self.tool_dock_focus {
            Some(ToolDockFocus::Menu { section }) => Some(section),
            _ => None,
        }
    }

    pub(super) fn tool_section_index(section: ToolSection) -> usize {
        ToolSection::ALL.iter().position(|candidate| *candidate == section).unwrap_or(0)
    }

    pub(super) fn open_tool_menu(&mut self, section: ToolSection, select_first: bool) {
        self.tool_dock_focus = Some(ToolDockFocus::Menu { section });
        self.tool_menu_index = select_first.then_some(0);
        self.tool_solid_submenu_open = false;
    }

    pub(super) fn close_tool_dock(&mut self) {
        self.tool_dock_focus = None;
        self.tool_menu_index = None;
        self.tool_solid_submenu_open = false;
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
            + TOOL_METRICS.gap * 8.0
            + TOOL_METRICS.search_separator
            + TOOL_METRICS.grip_height;
        if self.tool_dock_measured_height > 0.0 && self.tool_dock_measured_height < height * 1.4 {
            height = self.tool_dock_measured_height;
        }
        let dock = tool_dock_rect(panel, self.tool_dock_offset_y, height);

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

                let mut last_tool_rect = None;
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
                    last_tool_rect = Some(response.rect);
                    if index + 1 < tools.len() {
                        ui.add_space(TOOL_METRICS.gap);
                    }
                }

                ui.add_space(TOOL_METRICS.gap);
                let (sep_rect, _) = ui.allocate_exact_size(
                    egui::Vec2::new(TOOL_METRICS.width, TOOL_METRICS.search_separator),
                    egui::Sense::hover(),
                );
                ui.add_space(TOOL_METRICS.gap);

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
                if let Some(last_rect) = last_tool_rect {
                    let centre = egui::Pos2::new(last_rect.center().x, sep_rect.center().y);
                    ui.painter().line_segment(
                        [
                            egui::Pos2::new(centre.x - 12.0, centre.y),
                            egui::Pos2::new(centre.x + 12.0, centre.y),
                        ],
                        egui::Stroke::new(1.0, theme.with_alpha(theme.border, 160)),
                    );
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
        let theme = crate::theme::get();
        let panel = self.node_editor.panel_rect(workspace);
        let measured_height = if self.tool_dock_measured_height > 0.0 {
            self.tool_dock_measured_height
        } else {
            tool_dock_height()
        };
        let mut dock = tool_dock_rect(panel, self.tool_dock_offset_y, measured_height);

        let mut clicked_section = None;
        let mut hovered_section = None;
        // Only let pointer hover change the open category when the pointer has
        // actually moved. Otherwise a stationary pointer over the old icon
        // immediately undoes an arrow-key category change.
        let pointer_moved = ctx.input(|input| input.pointer.delta().length_sq() > 0.0);
        let mut section_rects = Vec::new();
        let mut first_section_rect = None;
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
                let search_rect = search_response.rect;
                if search_response.clicked_by(egui::PointerButton::Primary) {
                    self.tool_search_open = !self.tool_search_open;
                    self.tool_search_result_index = None;
                    self.close_tool_dock();
                }
                ui.add_space(TOOL_METRICS.gap);
                ui.allocate_exact_size(
                    egui::Vec2::new(TOOL_METRICS.width, TOOL_METRICS.search_separator),
                    egui::Sense::hover(),
                );
                ui.add_space(TOOL_METRICS.gap);
                for section in ToolSection::ALL {
                    let active = match self.tool_dock_focus {
                        Some(ToolDockFocus::Menu { section: active }) => active == section,
                        Some(ToolDockFocus::Root { index }) => {
                            ToolSection::ALL.get(index) == Some(&section)
                        }
                        Some(ToolDockFocus::Search) | None => false,
                    };
                    let (name, source) = section.icon();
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
                    if first_section_rect.is_none() {
                        first_section_rect = Some(rect);
                    }
                    section_rects.push((section, rect));
                    if section != ToolSection::ALL[ToolSection::ALL.len() - 1] {
                        ui.add_space(TOOL_METRICS.gap);
                    }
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
                if let Some(first) = first_section_rect {
                    let centre = egui::Pos2::new(
                        search_rect.center().x,
                        (search_rect.center().y + first.center().y) * 0.5,
                    );
                    ui.painter().line_segment(
                        [
                            egui::Pos2::new(centre.x - 12.0, centre.y),
                            egui::Pos2::new(centre.x + 12.0, centre.y),
                        ],
                        egui::Stroke::new(1.0, theme.with_alpha(theme.border, 160)),
                    );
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

        let category_clicked = clicked_section.is_some();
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
                            let mut found: Vec<(usize, ToolSection, ToolItem)> = Vec::new();
                            let pattern = format!("*{needle}*");
                            let threshold = (needle.chars().count() / 3).max(1);
                            for section in ToolSection::ALL {
                                for group in section.groups() {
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
                                    section.label(),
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
            if let Some(tool) = chosen {
                self.tool_search_open = false;
                self.tool_search_query.clear();
                self.tool_search_clear_due = None;
                self.close_tool_dock();
                self.add_tool_node(tool, workspace, connect_source);
            }
            return;
        }

        if self.active_tool_menu().is_none() {
            if !self.tool_dock_keyboard_active {
                self.tool_menu_rect = None;
                return;
            }
            let keyboard_row_count = ToolSection::ALL.len() + 1;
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
                        return;
                    }
                    Some(ToolDockFocus::Root { index }) => {
                        self.open_tool_menu(ToolSection::ALL[index], true);
                    }
                    _ => self.focus_tool_search(),
                }
            }
            if self.active_tool_menu().is_none() {
                self.tool_menu_rect = None;
                return;
            }
        }
        let Some(section) = self.active_tool_menu() else {
            self.tool_menu_rect = None;
            return;
        };
        if self.tool_dock_keyboard_active
            && ctx.input(|input| input.key_pressed(egui::Key::ArrowLeft))
        {
            if self.tool_solid_submenu_open {
                self.tool_solid_submenu_open = false;
                return;
            }
            self.focus_tool_root(Self::tool_section_index(section));
            self.tool_menu_rect = None;
            return;
        }
        let mut menu_groups: Vec<MenuGroup> = section
            .groups()
            .iter()
            .map(|group| MenuGroup {
                heading: group.heading,
                items: group
                    .tools
                    .iter()
                    .map(|tool| MenuItem {
                        label: tool.label.to_owned(),
                        hover: tool_tooltip(*tool),
                        submenu: tool.submenu,
                        action: MenuAction::Tool(*tool),
                    })
                    .collect(),
            })
            .collect();
        if section == ToolSection::Scripts
            && let Some(session) = &self.session
        {
            let scripts = document_scripts(session.document());
            if !scripts.is_empty() {
                menu_groups.push(MenuGroup {
                    heading: Some("Saved Scripts"),
                    items: scripts
                        .into_iter()
                        .map(|script| {
                            let hover = format!("Add script {}", script.label);
                            MenuItem {
                                label: script.label.clone(),
                                hover,
                                submenu: None,
                                action: MenuAction::Script(script),
                            }
                        })
                        .collect(),
                });
            }
        }
        let items: Vec<&MenuItem> =
            menu_groups.iter().flat_map(|group| group.items.iter()).collect();
        if !items.is_empty() {
            if let Some(index) = self.tool_menu_index.as_mut() {
                *index = (*index).min(items.len() - 1);
            }
            if self.tool_dock_keyboard_active
                && ctx.input(|input| input.key_pressed(egui::Key::ArrowDown))
            {
                self.tool_menu_index = Some(match self.tool_menu_index {
                    Some(index) => (index + 1).min(items.len() - 1),
                    None => 0,
                });
            }
            if self.tool_dock_keyboard_active
                && ctx.input(|input| input.key_pressed(egui::Key::ArrowUp))
            {
                self.tool_menu_index = Some(match self.tool_menu_index {
                    Some(index) => index.saturating_sub(1),
                    None => items.len() - 1,
                });
            }
            if self.tool_dock_keyboard_active
                && ctx.input(|input| input.key_pressed(egui::Key::ArrowRight))
                && self
                    .tool_menu_index
                    .and_then(|index| items.get(index))
                    .is_some_and(|item| item.submenu.is_some())
            {
                self.tool_solid_submenu_open = true;
            }
        }
        let heading_count = menu_groups.iter().filter(|group| group.heading.is_some()).count();
        let divider_count = menu_groups.len().saturating_sub(1);
        let menu_height = 40.0
            + items.len() as f32 * 30.0
            + heading_count as f32 * 20.0
            + divider_count as f32 * 9.0
            + if items.is_empty() { 24.0 } else { 0.0 };
        let label_font = egui::FontId::proportional(13.0);
        let label_width = |text: &str| {
            ctx.fonts_mut(|fonts| {
                fonts
                    .layout_no_wrap(text.to_owned(), label_font.clone(), theme.color(theme.text))
                    .size()
                    .x
            })
        };
        let longest = items.iter().map(|item| label_width(&item.label)).fold(0.0_f32, f32::max);
        // Leave room for the row's leading icon and text padding without
        // letting the flyout grow across the canvas.
        let row_width = (longest + 20.0 + MENU_ICON_SLOT).clamp(164.0, 288.0);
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
        let keyboard_choice = if self.tool_dock_keyboard_active
            && ctx.input(|input| input.key_pressed(egui::Key::Enter))
        {
            self.tool_menu_index.and_then(|index| items.get(index)).map(|item| item.action.clone())
        } else {
            None
        };
        let mut chosen = keyboard_choice;
        let mut solid_split_rect = None;
        let mut solid_submenu: Option<&'static [ToolItem]> = None;
        let menu_response = egui::Area::new(egui::Id::new("node-tool-dock-menu"))
            .order(super::POPUP_MENU_LAYER_ORDER)
            .fixed_pos(menu_pos)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(theme.color(theme.popup))
                    .stroke(egui::Stroke::new(1.0, theme.color(theme.border_strong)))
                    .corner_radius(egui::CornerRadius::same(12))
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        ui.set_width(row_width);
                        ui.label(
                            egui::RichText::new(section.label().to_uppercase())
                                .size(10.0)
                                .color(theme.color(theme.muted)),
                        );
                        ui.add_space(3.0);
                        if items.is_empty() {
                            ui.label(
                                egui::RichText::new("No animation nodes yet")
                                    .size(11.0)
                                    .color(theme.color(theme.muted)),
                            );
                        }
                        let mut item_index = 0;
                        for (group_index, group) in menu_groups.iter().enumerate() {
                            if group_index > 0 {
                                ui.add_space(4.0);
                                let (line, _) = ui.allocate_exact_size(
                                    egui::Vec2::new(row_width, 1.0),
                                    egui::Sense::hover(),
                                );
                                ui.painter().line_segment(
                                    [line.left_center(), line.right_center()],
                                    egui::Stroke::new(1.0, theme.with_alpha(theme.border, 140)),
                                );
                                ui.add_space(4.0);
                            }
                            if let Some(heading) = group.heading {
                                ui.add_space(2.0);
                                ui.label(
                                    egui::RichText::new(heading.to_uppercase())
                                        .size(9.0)
                                        .strong()
                                        .color(theme.with_alpha(theme.muted, 220)),
                                );
                                ui.add_space(2.0);
                            }
                            for item in &group.items {
                                let selected = self.tool_menu_index == Some(item_index);
                                let (rect, response) = ui.allocate_exact_size(
                                    egui::Vec2::new(row_width, 28.0),
                                    egui::Sense::click(),
                                );
                                let split = item.submenu.is_some();
                                let chevron_width = 22.0;
                                let chevron_rect = egui::Rect::from_min_max(
                                    egui::Pos2::new(rect.right() - chevron_width, rect.top()),
                                    rect.max,
                                );
                                let chevron = split.then(|| {
                                    ui.interact(
                                        chevron_rect,
                                        egui::Id::new((
                                            "tool-split-chevron",
                                            section.label(),
                                            item_index,
                                        )),
                                        egui::Sense::click(),
                                    )
                                });
                                let row_hovered = response.hovered()
                                    || chevron.as_ref().is_some_and(|response| response.hovered());
                                if row_hovered || selected {
                                    let fill = if selected {
                                        theme.with_alpha(theme.accent, 170)
                                    } else {
                                        theme.with_alpha(theme.control, 190)
                                    };
                                    ui_shape::fill(&ui.painter(), rect, fill);
                                    if row_hovered {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                                    }
                                }
                                let (icon_name, icon_bytes) = menu_action_icon(&item.action);
                                paint_menu_row_icon(
                                    ui, rect, 8.0, icon_name, icon_bytes, theme.text,
                                );
                                let text_left = rect.min.x + 8.0 + MENU_ICON_SLOT;
                                let right_reserve = if split { chevron_width + 8.0 } else { 10.0 };
                                let max_label_width =
                                    (rect.right() - right_reserve - text_left).max(20.0);
                                let text_width = label_width(&item.label);
                                let label = if text_width <= max_label_width {
                                    item.label.clone()
                                } else {
                                    let ellipsis = "…";
                                    let mut cut = item.label.as_str();
                                    while !cut.is_empty()
                                        && label_width(&format!("{cut}{ellipsis}"))
                                            > max_label_width
                                    {
                                        let next = cut
                                            .char_indices()
                                            .next_back()
                                            .map_or(0, |(idx, _)| idx);
                                        cut = &cut[..next];
                                    }
                                    format!("{cut}{ellipsis}")
                                };
                                ui.painter().text(
                                    egui::Pos2::new(text_left, rect.center().y),
                                    egui::Align2::LEFT_CENTER,
                                    label,
                                    label_font.clone(),
                                    theme.color(theme.text),
                                );
                                if split {
                                    let separator_x = rect.right() - chevron_width;
                                    ui.painter().line_segment(
                                        [
                                            egui::Pos2::new(separator_x, rect.top() + 5.0),
                                            egui::Pos2::new(separator_x, rect.bottom() - 5.0),
                                        ],
                                        egui::Stroke::new(1.0, theme.with_alpha(theme.border, 170)),
                                    );
                                    ui.painter().text(
                                        egui::Pos2::new(
                                            rect.right() - chevron_width * 0.5,
                                            rect.center().y,
                                        ),
                                        egui::Align2::CENTER_CENTER,
                                        "›",
                                        egui::FontId::proportional(18.0),
                                        theme.color(theme.text),
                                    );
                                    solid_split_rect = Some(rect);
                                    solid_submenu = item.submenu;
                                }
                                let response = crate::rich_tooltip::attach(response, &item.hover);
                                if chevron.as_ref().is_some_and(|response| response.clicked()) {
                                    self.tool_solid_submenu_open = !self.tool_solid_submenu_open;
                                    solid_submenu = item.submenu;
                                    solid_split_rect = Some(rect);
                                } else if response.clicked() {
                                    chosen = Some(item.action.clone());
                                }
                                item_index += 1;
                            }
                        }
                    });
            });
        // The Solid split item's chevron opens the primitive list beside the
        // main flyout. It is a second Area so it can line up with the split row
        // and extend the click-away/blocking region.
        let mut solid_submenu_rect = None;
        if self.tool_solid_submenu_open
            && let (Some(anchor), Some(tools)) = (solid_split_rect, solid_submenu)
        {
            let submenu_font = egui::FontId::proportional(13.0);
            let longest = tools.iter().map(|tool| label_width(tool.label)).fold(0.0_f32, f32::max);
            let submenu_width = (longest + 20.0 + MENU_ICON_SLOT).clamp(164.0, 288.0);
            let submenu_height = 32.0 + tools.len() as f32 * 28.0;
            let x = menu_response.response.rect.right() + 4.0;
            let y = anchor.top().clamp(
                workspace.top() + 12.0,
                (workspace.bottom() - 12.0 - submenu_height).max(workspace.top() + 12.0),
            );
            let submenu = egui::Area::new(egui::Id::new("node-tool-dock-solid-menu"))
                .order(super::POPUP_MENU_LAYER_ORDER)
                .fixed_pos(egui::Pos2::new(x, y))
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(theme.color(theme.popup))
                        .stroke(egui::Stroke::new(1.0, theme.color(theme.border_strong)))
                        .corner_radius(egui::CornerRadius::same(12))
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_width(submenu_width);
                            ui.label(
                                egui::RichText::new("SOLID")
                                    .size(10.0)
                                    .color(theme.color(theme.muted)),
                            );
                            ui.add_space(3.0);
                            for tool in tools {
                                let (rect, response) = ui.allocate_exact_size(
                                    egui::Vec2::new(submenu_width, 28.0),
                                    egui::Sense::click(),
                                );
                                if response.hovered() {
                                    ui_shape::fill(
                                        &ui.painter(),
                                        rect,
                                        theme.with_alpha(theme.control, 190),
                                    );
                                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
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
                                    submenu_font.clone(),
                                    theme.color(theme.text),
                                );
                                let response =
                                    crate::rich_tooltip::attach(response, &tool_tooltip(*tool));
                                if response.clicked() {
                                    chosen = Some(MenuAction::Tool(*tool));
                                }
                            }
                        });
                });
            solid_submenu_rect = Some(submenu.response.rect);
        }
        let menu_rect = solid_submenu_rect.map_or(menu_response.response.rect, |submenu| {
            menu_response.response.rect.union(submenu)
        });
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_menu_has_a_split_solid_with_hidden_primitives() {
        let groups = ToolSection::Create.groups();
        let top_level: Vec<&str> =
            groups.iter().flat_map(|group| group.tools.iter()).map(|tool| tool.label).collect();
        assert_eq!(
            top_level,
            vec![
                "Sketch",
                "Spline",
                "Helix",
                "Profile 2D",
                "Pattern 2D",
                "Offset Curve",
                "Project Curve",
                "Intersection Curve",
                "Extract Edge / Isocurve",
                "Blend / Bridge Curve",
                "Boundary Patch",
                "Parametric Surface",
                "Network / Coons Surface",
                "Surface Extrude",
                "Surface Revolve",
                "Surface Sweep",
                "Solid",
                "Extrude",
                "Loft",
                "Surface Loft",
                "Revolve",
                "Sweep",
                "Pipe",
                "3D Text",
                "Thread (ISO / UNC)",
                "COTS Hardware",
                "Sheet Metal",
                "Tube Bend",
                "Cable Route",
                "Spur Gear",
            ]
        );
        let solid = groups
            .iter()
            .flat_map(|group| group.tools.iter())
            .find(|tool| tool.label == "Solid")
            .expect("Solid split item");
        assert_eq!(solid.node_type, "solid");
        assert_eq!(solid.primitive, Some("box"));
        let variants = solid.submenu.expect("solid variants");
        assert!(variants.iter().any(|tool| tool.label == "Sphere"));
        assert!(variants.iter().any(|tool| tool.label == "Partial Torus"));
        assert!(top_level.iter().all(|label| *label != "Sphere"));
    }

    /// Pin every dock section/group/item (and the Solid submenu) before the
    /// entries move into the contract table. The move must leave this unchanged.
    #[test]
    fn tool_dock_order_and_labels_are_pinned() {
        fn shape(section: ToolSection) -> Vec<(Option<&'static str>, Vec<&'static str>)> {
            section
                .groups()
                .iter()
                .map(|group| (group.heading, group.tools.iter().map(|tool| tool.label).collect()))
                .collect()
        }

        let section_labels: Vec<&str> =
            ToolSection::ALL.iter().map(|section| section.label()).collect();
        assert_eq!(
            section_labels,
            vec![
                "Create",
                "Axis",
                "Modify",
                "Boolean",
                "Pattern",
                "Organise",
                "Animate",
                "Input / Output",
                "Maths & List",
                "Scripts",
            ],
        );

        assert_eq!(
            shape(ToolSection::Create),
            vec![
                (
                    Some("Sketch"),
                    vec![
                        "Sketch",
                        "Spline",
                        "Helix",
                        "Profile 2D",
                        "Pattern 2D",
                        "Offset Curve",
                        "Project Curve",
                        "Intersection Curve",
                        "Extract Edge / Isocurve",
                        "Blend / Bridge Curve",
                    ],
                ),
                (
                    Some("Surface"),
                    vec![
                        "Boundary Patch",
                        "Parametric Surface",
                        "Network / Coons Surface",
                        "Surface Extrude",
                        "Surface Revolve",
                        "Surface Sweep",
                    ],
                ),
                (None, vec!["Solid"]),
                (
                    Some("Features"),
                    vec![
                        "Extrude",
                        "Loft",
                        "Surface Loft",
                        "Revolve",
                        "Sweep",
                        "Pipe",
                        "3D Text",
                        "Thread (ISO / UNC)",
                    ],
                ),
                (
                    Some("Manufacture"),
                    vec!["COTS Hardware", "Sheet Metal", "Tube Bend", "Cable Route", "Spur Gear"],
                ),
            ],
        );
        assert_eq!(
            shape(ToolSection::Axis),
            vec![
                (
                    Some("Axes"),
                    vec!["Through Cylinder / Face", "Through Edge", "Two Planes", "Two Points"],
                ),
                (
                    Some("Planes"),
                    vec!["Plane / Face", "Tangent to Face", "Midplane", "Plane on Path"],
                ),
                (
                    Some("Points"),
                    vec![
                        "World XYZ",
                        "Body Center",
                        "Top Center (+Z)",
                        "Bottom Center (-Z)",
                        "Min Corner",
                        "Max Corner",
                    ],
                ),
                (
                    Some("Frames"),
                    vec!["World Frame", "Body Center", "Top Face (+Z)", "Bottom Face (-Z)"],
                ),
            ],
        );
        for tool in ToolSection::Axis.groups().iter().flat_map(|group| group.tools.iter()) {
            assert!(tool.submenu.is_none(), "Axis section items should be flat without submenus");
        }
        assert_eq!(
            shape(ToolSection::Modify),
            vec![
                (
                    None,
                    vec![
                        "Transform",
                        "Chamfer",
                        "Align",
                        "Fillet",
                        "Shell",
                        "Offset Faces",
                        "Scale",
                        "Draft",
                        "Hole",
                        "Thicken",
                        "Sheet to Solid",
                        "Offset Solid",
                        "CNC Pocket",
                        "Rib / Web",
                        "Mounting Boss",
                        "Deform",
                        "Fabrication",
                        "Fillet Weld",
                    ]
                ),
                (Some("Select"), vec!["Select Body", "Select Faces", "Select Edges"]),
                (
                    Some("Surface"),
                    vec![
                        "Trim Surface",
                        "Untrim Surface",
                        "Extend Surface",
                        "Delete Face",
                        "Replace Face",
                        "Wrap / Emboss on Surface",
                    ],
                ),
                (Some("Edge"), vec!["Variable / G2 Fillet"]),
            ],
        );
        assert_eq!(shape(ToolSection::Boolean), vec![(None, vec!["Boolean", "Split"])]);
        assert_eq!(
            shape(ToolSection::Pattern),
            vec![(
                None,
                vec![
                    "Mirror",
                    "Circular Pattern",
                    "Scatter",
                    "Linear Pattern",
                    "Curve Pattern",
                    "Point Pattern",
                ]
            )],
        );
        assert_eq!(
            shape(ToolSection::Organise),
            vec![
                (None, vec!["Combine to Part", "Graph", "Look", "Frame"]),
                (Some("Assembly"), vec!["Part", "Joint", "IK Solver"]),
                (Some("Inspect"), vec!["Measure", "Clearance Check", "CNC DFM Check"]),
            ],
        );
        assert_eq!(
            shape(ToolSection::Animate),
            vec![
                (Some("Drivers"), vec!["Time", "Wave", "Keyframe"]),
                (Some("Scene Graph"), vec!["Animate Transform", "Animate Joint"]),
            ],
        );
        assert_eq!(
            shape(ToolSection::Io),
            vec![(
                None,
                vec!["Import CAD", "Linked Part", "Export STEP", "BOM / Cut List", "2D Drawing"],
            )],
        );
        assert_eq!(shape(ToolSection::Scripts), vec![(None, vec!["New Script"])]);

        let solid = ToolSection::Create
            .groups()
            .iter()
            .flat_map(|group| group.tools.iter())
            .find(|tool| tool.label == "Solid")
            .expect("Solid split item");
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
}
