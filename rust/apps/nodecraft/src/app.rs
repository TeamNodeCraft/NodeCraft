//! Application shell and the first Swift/WebView-to-egui port slice.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, Instant};

mod auxiliary_window;
mod commands;
mod debug_ui;
mod document_ops;
mod evaluation;
mod settings;
mod settings_ui;
mod tabs;
mod theme_editor;
mod titlebar;
mod tool_dock;
use auxiliary_window::*;
use document_ops::*;
use evaluation::EvalWorker;
use settings::{
    ActivitySettings, apply_saved_theme, choose_startup_document, default_document,
    load_app_settings, save_app_settings,
};
use tabs::{DocumentTab, TabDrag, TabViewMode};
use theme_editor::*;
pub(crate) use tool_dock::tool_dock_style;
use tool_dock::{ToolDockFocus, ToolItem, tool_dock_height, tool_dock_rect};

use nodecraft_protocol::Mesh;
use nodecraft_session::groups::{
    GraphReference, GroupPayload, GroupPort, group_values, is_graph_interface_node, read_group,
    resize_graph_interface,
};
use nodecraft_session::store::DocumentStore;
use nodecraft_session::{Command, GraphConnection, GraphDocument, GraphNode, Session};
use serde::{Deserialize, Serialize};

const SOLIDCORE_GIT_HASH: &str = match option_env!("SOLIDCORE_GIT_HASH") {
    Some(hash) => hash,
    None => "unknown",
};

const BUILD_GIT_HASH: &str = match option_env!("NODECRAFT_GIT_HASH") {
    Some(hash) => hash,
    None => "unknown",
};

use crate::engine_bridge;
/// Panel overlays that must not cover menus/popups. egui paints same-Order
/// layers by creation order, so a later-created panel overlay would otherwise
/// lose to a menu created earlier in the frame.
pub(super) const CONTENT_OVERLAY_ORDER: egui::Order = egui::Order::Middle;

/// The breadcrumb belongs to the node canvas (Foreground), while menus and
/// popups (File menu, tool dock flyouts, tool search, submenus) are raised to
/// `POPUP_MENU_LAYER_ORDER` so they always paint above the breadcrumb.
pub(super) const BREADCRUMB_LAYER_ORDER: egui::Order = egui::Order::Foreground;
pub(super) const POPUP_MENU_LAYER_ORDER: egui::Order = egui::Order::Tooltip;

use crate::control_server;
use crate::file_dialog::{FileDialogKind, FileDialogResult, PendingFileDialog};
use crate::form_gui::{FormEditAction, FormGui};
use crate::inspector;
use crate::sketch_gui::SketchGui;
use crate::source_service;
use crate::ui_shape;
use crate::viewer_gizmo::Gizmo;
use crate::viewport::Viewport;
use nodecraft_node_canvas::canvas::{
    ConnectionKey, LayoutMode, NODE_HEIGHT, NODE_LEFT_PADDING, NODE_RIGHT_PADDING, NodeEditor,
    NodeEditorAction, node_extent, node_width,
};
use nodecraft_node_canvas::routing::CableRouting;
use nodecraft_node_canvas::theme::CanvasTheme;
use nodecraft_script_editor::{
    DiagnosticSeverity, EditorCaret, EditorTheme, ScriptDiagnostic, ScriptEditor, ScriptEditorState,
};

pub(crate) fn tint_svg(source: &[u8], colour: &str) -> String {
    let mut svg = std::str::from_utf8(source)
        .unwrap_or_default()
        .replace("#212121", colour)
        .replace("#b4b4b4", colour)
        .replace("#d8d8dc", colour)
        .replace("rgb(33,33,33)", colour)
        .replace("rgb(33, 33, 33)", colour)
        .replace("currentColor", colour);
    if let Some(svg_start) = svg.find("<svg")
        && let Some(rel_end) = svg[svg_start..].find('>')
    {
        let root_end = svg_start + rel_end;
        let root = &svg[svg_start..root_end];
        if !root.contains("fill=") && !root.contains("stroke=") {
            svg.insert_str(root_end, &format!(" fill=\"{colour}\""));
        }
    }
    svg
}

const LAYOUT_ANIMATION: Duration = Duration::from_millis(650);
/// Horizontal inset of the inspector's header and body content. Left and right
/// use this one value; the scroll bar gets its own offset so moving it never
/// changes the content margins.
const INSPECTOR_INSET: f32 = 16.0;
/// How far the scroll-area outer edge extends into the right inset. egui puts a
/// floating vertical bar at that outer edge.
const INSPECTOR_SCROLL_BAR_OFFSET: f32 = 9.0;

struct InspectorAnimation {
    started: Instant,
    from: f32,
    to: f32,
}

/// Nodes and notes on their way to a new layout.
struct LayoutAnimation {
    nodes: Vec<Slide>,
    notes: Vec<Slide>,
    gesture: u64,
    started: Instant,
}

struct Slide {
    id: String,
    from: (f64, f64),
    to: (f64, f64),
}

impl Slide {
    fn at(&self, eased: f64) -> (String, f64, f64) {
        let ((x0, y0), (x1, y1)) = (self.from, self.to);
        (self.id.clone(), x0 + (x1 - x0) * eased, y0 + (y1 - y0) * eased)
    }
}

struct NodePositionAnimation {
    start: HashMap<String, (f64, f64)>,
    end: HashMap<String, (f64, f64)>,
    started: Instant,
    duration: Duration,
}

const UNDO_POSITION_ANIMATION: Duration = Duration::from_millis(240);
const INSERT_PUSH_ANIMATION: Duration = Duration::from_millis(160);

impl NodePositionAnimation {
    fn document_at(&self, base: &GraphDocument, progress: f32) -> GraphDocument {
        let eased = progress * progress * (3.0 - 2.0 * progress);
        let mut document = base.clone();
        for node in &mut document.nodes {
            let (Some((x0, y0)), Some((x1, y1))) =
                (self.start.get(&node.id), self.end.get(&node.id))
            else {
                continue;
            };
            node.x = x0 + (x1 - x0) * f64::from(eased);
            node.y = y0 + (y1 - y0) * f64::from(eased);
        }
        document
    }
}

#[derive(Clone, Debug)]
struct EvalProgress {
    total: usize,
    exact_done: usize,
}

impl EvalProgress {
    fn done(&self) -> usize {
        self.exact_done.min(self.total)
    }
}

/// The part of the workspace that is actually the 3D viewer: between the node
/// editor and the inspector overlay. Kept as one helper so overlay placement
/// and hit-testing consumers agree on the viewport bounds.
fn viewer_content_rect(
    viewport: egui::Rect,
    node_panel: egui::Rect,
    inspector: egui::Rect,
) -> egui::Rect {
    let left = node_panel.right().max(viewport.left());
    let right = inspector.left().min(viewport.right()).max(left);
    egui::Rect::from_min_max(
        egui::Pos2::new(left, viewport.top()),
        egui::Pos2::new(right, viewport.bottom()),
    )
}

/// Draw the selected node's evaluation error as a bottom-centered floating
/// banner over the 3D viewer. The inspector no longer owns this state.
fn show_viewer_error(
    ctx: &egui::Context,
    viewport: egui::Rect,
    node_panel: egui::Rect,
    inspector: egui::Rect,
    error: &str,
) {
    show_viewer_message(
        ctx,
        viewport,
        node_panel,
        inspector,
        error,
        "NODE ERROR",
        crate::theme::get().node_error,
    );
}

fn show_viewer_warning(
    ctx: &egui::Context,
    viewport: egui::Rect,
    node_panel: egui::Rect,
    inspector: egui::Rect,
    warning: &str,
) {
    show_viewer_message(
        ctx,
        viewport,
        node_panel,
        inspector,
        warning,
        "NODE WARNING",
        crate::theme::get().node_warning,
    );
}

fn show_viewer_message(
    ctx: &egui::Context,
    viewport: egui::Rect,
    node_panel: egui::Rect,
    inspector: egui::Rect,
    error: &str,
    title: &str,
    accent: [u8; 4],
) {
    if error.trim().is_empty() {
        return;
    }
    let viewer = viewer_content_rect(viewport, node_panel, inspector);
    if viewer.width() < 80.0 || viewer.height() < 40.0 {
        return;
    }
    let max_width = (viewer.width() - 32.0).clamp(180.0, 560.0);
    let theme = crate::theme::get();
    egui::Area::new(egui::Id::new("viewer-node-error"))
        .order(egui::Order::Foreground)
        .fixed_pos(egui::pos2(viewer.center().x, viewer.bottom() - 16.0))
        .pivot(egui::Align2::CENTER_BOTTOM)
        .constrain(true)
        .show(ctx, |ui| {
            ui.set_max_width(max_width);
            egui::Frame::new()
                .fill(theme.with_alpha(accent, 34))
                .stroke(egui::Stroke::new(1.0, theme.with_alpha(accent, 190)))
                .corner_radius(8.0)
                .inner_margin(egui::Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.set_max_width((max_width - 24.0).max(120.0));
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(title)
                                .size(10.0)
                                .strong()
                                .color(theme.color(accent)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let svg = tint_svg(
                                include_bytes!("../../../../vendor/iconify-design/copy.svg"),
                                &crate::theme::Theme::hex(theme.icon),
                            );
                            let response = ui
                                .add(
                                    egui::Image::from_bytes(
                                        "bytes://viewer-error-copy.svg",
                                        svg.into_bytes(),
                                    )
                                    .fit_to_exact_size(egui::Vec2::splat(14.0))
                                    .sense(egui::Sense::click()),
                                )
                                .on_hover_text("Copy error");
                            if response.hovered() {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                            if response.clicked() {
                                ui.ctx().copy_text(error.to_owned());
                            }
                        });
                    });
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(error).size(12.0).color(theme.color(theme.text)),
                        )
                        .wrap(),
                    );
                });
        });
}

fn progress_fraction(progress: &EvalProgress) -> f32 {
    if progress.total == 0 {
        return 0.0;
    }
    (progress.exact_done as f32 / progress.total as f32).clamp(0.0, 1.0)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SettingsTab {
    Appearance,
    Viewport,
    Engine,
    Diagnostics,
    Keys,
}

impl SettingsTab {
    fn label(self) -> &'static str {
        match self {
            Self::Appearance => "Appearance",
            Self::Viewport => "Viewport",
            Self::Engine => "Engine",
            Self::Diagnostics => "Diagnostics",
            Self::Keys => "Keys",
        }
    }
}

/// The Debug window's tabs. The selected tab is persisted with the window
/// switch so reopening the window returns to the last view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum DebugTab {
    #[default]
    Frame,
    Gpu,
    Camera,
}

impl DebugTab {
    pub(super) const ALL: [Self; 3] = [Self::Frame, Self::Gpu, Self::Camera];

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Frame => "Frame",
            Self::Gpu => "GPU",
            Self::Camera => "Camera",
        }
    }
}

struct EvalBinding {
    source_document_id: String,
    instance_path: Vec<String>,
    prefix: String,
    document: GraphDocument,
    body: GraphDocument,
}

#[derive(Clone, Debug)]
struct BreadcrumbEntry {
    label: String,
    definition_id: Option<String>,
}

/// Identity of a graph view over a document definition.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ViewKey {
    document_id: String,
    definition_id: Option<String>,
}

impl ViewKey {
    fn root(document_id: String) -> Self {
        Self { document_id, definition_id: None }
    }

    fn definition(document_id: String, definition_id: String) -> Self {
        Self { document_id, definition_id: Some(definition_id) }
    }
}

#[derive(Clone)]
struct GroupTab {
    view: ViewKey,
    instance_path: Vec<String>,
    breadcrumb: Vec<BreadcrumbEntry>,
    group_id: String,
    inputs: Vec<GroupPort>,
    outputs: Vec<GroupPort>,
    collapsed: bool,
}

/// Node state captured when a transform-gizmo drag starts.
struct GizmoDragPreview {
    node_id: String,
    /// Values before the drag; the preview maps the old evaluated geometry
    /// through the placement delta onto the live values.
    start_values: serde_json::Value,
    /// Downstream placement chain from the edited node to the displayed target.
    /// Topology does not change during a drag, so it is resolved once.
    chain: nodecraft_session::placement::Affine3,
    /// Placement from the edited branch's local space into the viewed target's
    /// space at drag start. Branch previews combine this with the drag delta.
    base_transform: nodecraft_session::placement::Affine3,
    /// Pre-boolean bodies shown while dragging a branch merged by a Boolean.
    /// The merged result has no per-operand provenance, so the drag displays
    /// the inputs instead; the Boolean re-evaluates on release.
    preview_mesh: Option<Mesh>,
    /// The preview mesh is the edited branch input, not the merged breakpoint
    /// body. Draw it solid over the breakpoint mesh as a faint ghost, and map
    /// only the node's own delta onto it.
    branch_preview: bool,
}

/// What to do once a native file dialog closes.
enum DialogAction {
    SaveDocument,
    OpenDocument,
    /// Write the chosen path into a node value (`path` or `directory`).
    SetNodePath {
        node: String,
        field: &'static str,
        open_linked_part: bool,
    },
    /// Pick a replacement for a missing CAD original. The chosen path is stored
    /// in the importer's path mode and then re-checked by content hash.
    LocateImportSource {
        node: String,
    },
    /// Write the embedded copy to a chosen file, then point the importer at it.
    SaveImportCopy {
        node: String,
    },
    /// Save the active 2D Drawing sheet as a standalone SVG file.
    SaveDrawingSvg {
        svg: String,
    },
    /// Save a UTF-8 text export (e.g. BOM CSV or JSON) to a chosen file.
    SaveTextFile {
        content: String,
        label: &'static str,
    },
}

/// Node values for a chosen CAD source, stored in the importer's path mode.
fn import_path_commands(node: &GraphNode, path: &Path, directory: Option<&Path>) -> Vec<Command> {
    let mode = nodecraft_engine::import_io::path_mode(&node.values);
    let (stored, relative, warning) =
        nodecraft_engine::import_io::store_path(path, mode, directory);
    vec![
        Command::SetValue {
            node: node.id.clone(),
            field: "path".to_owned(),
            value: serde_json::Value::String(stored),
        },
        Command::SetValue {
            node: node.id.clone(),
            field: "relativePath".to_owned(),
            value: serde_json::Value::String(relative.unwrap_or_default()),
        },
        Command::SetValue {
            node: node.id.clone(),
            field: "pathWarning".to_owned(),
            value: serde_json::Value::String(warning.unwrap_or_default()),
        },
    ]
}

/// A native dialog running off the event loop, with the action to apply once it
/// closes (see `file_dialog` for why dialogs must not run inline).
struct PendingDialogState {
    action: DialogAction,
    dialog: PendingFileDialog,
    status_before: String,
}

/// The upstream input mesh to ghost under a selected feature's result.
fn transform_edit_input(document: &GraphDocument, edit_target: &str) -> Option<String> {
    let node = document.nodes.iter().find(|node| node.id == edit_target)?;
    if node.node_type != "translate" {
        return None;
    }
    document
        .connections
        .iter()
        .find(|link| link.to == node.id && link.input == "shape")
        .map(|link| link.from.clone())
}

/// The input mesh a feature edit should preview: a transform's shape input or
/// an edge tool's source body. This is what the transform-edit ghost draws and
/// what an edge selection picks against, without replacing the breakpoint.
/// Add or remove one edge pick from a feature's reference list.
fn merge_edge_reference(
    references: &mut Vec<serde_json::Value>,
    pick: &crate::viewport::EdgePick,
    inverse: Option<nodecraft_session::placement::Affine3>,
) {
    let center = inverse.map(|frame| frame.apply_point(pick.center)).unwrap_or(pick.center);
    let existing = references.iter().position(|reference| {
        if inverse.is_none()
            && reference.get("id").and_then(serde_json::Value::as_str) == Some(&pick.id)
        {
            return true;
        }
        let Some(reference_center) = reference.get("center").and_then(serde_json::Value::as_array)
        else {
            return false;
        };
        if reference_center.len() != 3 {
            return false;
        }
        let dx = reference_center[0].as_f64().unwrap_or_default() - center[0];
        let dy = reference_center[1].as_f64().unwrap_or_default() - center[1];
        let dz = reference_center[2].as_f64().unwrap_or_default() - center[2];
        (dx * dx + dy * dy + dz * dz).sqrt() <= 1.0e-4
    });
    if let Some(index) = existing {
        references.remove(index);
    } else if inverse.is_some() {
        references.push(serde_json::json!({"center": center}));
    } else {
        references.push(serde_json::json!({"id": pick.id, "center": center}));
    }
}

fn edit_preview_target_for(document: &GraphDocument, edit_target: &str) -> Option<String> {
    edit_preview_input(document, edit_target)
}

/// One gate for every topology pick: the displayed exact target must be the
/// session's topology target. Edge editing additionally accepts the feature's
/// input preview, which is the pickable ghost over the displayed breakpoint.
fn topology_pick_gate_open(
    eval_target: Option<&str>,
    topology_target: &str,
    face_pick_target: Option<&str>,
    edit_preview_target: Option<&str>,
    mode: crate::viewport::SelectionMode,
) -> bool {
    eval_target.is_some()
        && (eval_target == Some(topology_target)
            || (mode == crate::viewport::SelectionMode::Edge
                && face_pick_target.is_some()
                && face_pick_target == edit_preview_target))
}

fn edit_preview_input(document: &GraphDocument, edit_target: &str) -> Option<String> {
    let node = document.nodes.iter().find(|node| node.id == edit_target)?;
    match node.node_type.as_str() {
        "translate" | "mirror" => transform_edit_input(document, edit_target),
        "chamfer" | "fillet" => NodeCraftApp::single_geometry_input(document, node),
        _ => None,
    }
}

/// The placement from the edited branch into the viewed breakpoint. A transform
/// edit includes its own node's placement; a feature edit uses only the
/// downstream placement.
fn edit_placement(
    document: &GraphDocument,
    edit_target: &str,
    target: &str,
) -> Option<nodecraft_session::placement::Affine3> {
    use nodecraft_session::placement::{Affine3, transform_chain};
    let node = document.nodes.iter().find(|node| node.id == edit_target)?;
    let chain = if edit_target == target {
        Affine3::identity()
    } else {
        transform_chain(document, edit_target, target)?
    };
    Some(match Affine3::from_node(node) {
        Some(local) => chain.compose(local),
        None if matches!(node.node_type.as_str(), "translate" | "mirror") => return None,
        None => chain,
    })
}

fn transform_datum_plane(
    plane: nodecraft_exact::DatumPlane,
    affine: nodecraft_session::placement::Affine3,
) -> nodecraft_exact::DatumPlane {
    let normalize = |v: [f64; 3], fallback: [f64; 3]| -> [f64; 3] {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if len > 1e-12 { [v[0] / len, v[1] / len, v[2] / len] } else { fallback }
    };
    nodecraft_exact::DatumPlane {
        origin: affine.apply_point(plane.origin),
        normal: normalize(affine.apply_vector(plane.normal), plane.normal),
        x: normalize(affine.apply_vector(plane.x), plane.x),
        y: normalize(affine.apply_vector(plane.y), plane.y),
    }
}

fn feature_ghost_input(document: &GraphDocument, selected: &str) -> Option<String> {
    let node = document.nodes.iter().find(|node| node.id == selected)?;
    let port = nodecraft_node_contract::preview_input_if_active(&node.node_type, &node.values)?;
    document
        .connections
        .iter()
        .find(|link| link.to == node.id && link.input == port)
        .map(|link| link.from.clone())
}

/// What a double-click activation does for a node type.
///
/// This is deliberately the single policy point for double-click behaviour. If
/// activation later grows modes (for example opening a linked-part document or
/// entering a subnet), add the mode here and handle it in `activate_node`; do not
/// spread node-type checks through the canvas or the action dispatcher.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeActivation {
    /// Legacy groups switch the canvas into the group's network.
    EnterGroup,
    /// Graph instances open their referenced definition.
    EnterGraph,
    /// Script nodes swap the node canvas for the self-contained script editor.
    EditScript,
    /// 2D Drawing nodes swap the node canvas for the interactive 2D drawing sheet editor.
    EditDrawing,
    /// BOM nodes swap the node canvas for the interactive Bill of Materials viewer.
    EditBom,
    /// Keyframe nodes swap the node canvas for the interactive Keyframe Curve Editor.
    EditKeyframe,
    /// MotionPlan nodes swap the node canvas for the interactive Motion Planner Editor.
    EditMotionPlan,
    /// Form (SubD) nodes enter interactive 3D cage sculpting mode.
    EditForm,
    /// Everything else becomes the explicit edit target and reveals its inspector.
    EditNode,
}

fn node_activation(node_type: &str) -> NodeActivation {
    if nodecraft_node_contract::is_script_node(node_type) {
        return NodeActivation::EditScript;
    }
    match node_type {
        "group" => NodeActivation::EnterGroup,
        "graph" => NodeActivation::EnterGraph,
        "drawing" => NodeActivation::EditDrawing,
        "bom" => NodeActivation::EditBom,
        "keyframe" => NodeActivation::EditKeyframe,
        "motionplan" => NodeActivation::EditMotionPlan,
        "form" => NodeActivation::EditForm,
        _ => NodeActivation::EditNode,
    }
}

/// Resolve a `script` node's declared `inputs`, `outputs`, and `controls` for
/// `code` overlaid on `current_values`, and store them back onto `values`.
fn seed_script_ports(values: &mut serde_json::Value) -> (Vec<String>, Vec<String>) {
    let inputs = nodecraft_engine::script_rhai::resolve_script_inputs(values);
    let outputs = nodecraft_engine::script_rhai::resolve_script_outputs(values);
    let controls = nodecraft_engine::script_rhai::resolve_script_controls(values);
    if let Some(obj) = values.as_object_mut() {
        obj.insert("inputs".to_owned(), serde_json::json!(inputs));
        obj.insert("outputs".to_owned(), serde_json::json!(outputs));
        obj.insert("controls".to_owned(), serde_json::json!(controls));
    }
    (inputs, outputs)
}

/// Compute commands to sync `values["inputs"]`, `values["outputs"]`,
/// `values["controls"]`, and stale connections on `node_id` after `code` or
/// `language` is committed.
fn script_port_sync_commands(
    document: &GraphDocument,
    node_id: &str,
    code: &str,
    current_values: &serde_json::Value,
) -> Vec<Command> {
    let mut merged = match current_values {
        serde_json::Value::Object(map) => map.clone(),
        _ => serde_json::Map::new(),
    };
    merged.insert("code".to_owned(), serde_json::Value::String(code.to_owned()));
    let temp = serde_json::Value::Object(merged);
    let inputs = nodecraft_engine::script_rhai::resolve_script_inputs(&temp);
    let outputs = nodecraft_engine::script_rhai::resolve_script_outputs(&temp);
    let controls = nodecraft_engine::script_rhai::resolve_script_controls(&temp);

    let mut commands = Vec::new();
    let inputs_json = serde_json::json!(inputs);
    if current_values.get("inputs") != Some(&inputs_json) {
        commands.push(Command::SetValue {
            node: node_id.to_owned(),
            field: "inputs".to_owned(),
            value: inputs_json,
        });
    }
    let outputs_json = serde_json::json!(outputs);
    if current_values.get("outputs") != Some(&outputs_json) {
        commands.push(Command::SetValue {
            node: node_id.to_owned(),
            field: "outputs".to_owned(),
            value: outputs_json,
        });
    }
    let controls_json = serde_json::json!(controls);
    if current_values.get("controls") != Some(&controls_json) {
        commands.push(Command::SetValue {
            node: node_id.to_owned(),
            field: "controls".to_owned(),
            value: controls_json,
        });
    }

    for link in &document.connections {
        let valid_input = inputs.iter().any(|port| port == &link.input)
            || controls.iter().any(|c| c.key == link.input);
        let stale_input = link.to == node_id && !valid_input;
        let stale_output = link.from == node_id && !outputs.iter().any(|port| port == &link.out);
        if stale_input || stale_output {
            commands.push(Command::Disconnect {
                from: link.from.clone(),
                to: link.to.clone(),
                input: link.input.clone(),
            });
        }
    }
    commands
}

fn selection_is_edit_target(selected_nodes: &HashSet<String>, edit_target: Option<&str>) -> bool {
    selected_nodes.len() == 1 && edit_target == selected_nodes.iter().next().map(String::as_str)
}

/// Construction datums (`plane` / `axis`) are shown only when the datum node
/// itself is selected/breakpointed, or when a direct downstream consumer of
/// that datum node is selected/breakpointed.
fn visible_datums_for_selection(
    document: &GraphDocument,
    exact_parts: &std::collections::BTreeMap<String, nodecraft_exact::ExactPart>,
    selected_nodes: &HashSet<String>,
    viewer_breakpoint: Option<&str>,
) -> Vec<nodecraft_exact::Datum> {
    let mut active: HashSet<&str> = selected_nodes.iter().map(String::as_str).collect();
    if let Some(bp) = viewer_breakpoint {
        active.insert(bp);
    }
    if active.is_empty() {
        return Vec::new();
    }
    let mut visible_sources: HashSet<&str> = active.clone();
    for link in &document.connections {
        if active.contains(link.to.as_str()) {
            visible_sources.insert(link.from.as_str());
        }
    }
    let mut out = Vec::new();
    for (node_id, part) in exact_parts {
        if !part.datums.is_empty() && visible_sources.contains(node_id.as_str()) {
            out.extend(part.datums.iter().copied());
        }
    }
    out
}

/// Collect world-space 3D polylines for any curve/sketch node currently
/// selected in the NodeEditor (or pinned as the viewer breakpoint), so
/// selecting a spline/sketch shows it in the 3D viewport immediately.
fn visible_curves_for_selection(
    node_curves: &std::collections::BTreeMap<String, Vec<Vec<[f64; 3]>>>,
    selected_nodes: &HashSet<String>,
    viewer_breakpoint: Option<&str>,
    editing_sketch: Option<&str>,
) -> Vec<Vec<[f64; 3]>> {
    let mut out = Vec::new();
    for (node_id, curves) in node_curves {
        if editing_sketch == Some(node_id.as_str()) {
            continue;
        }
        if selected_nodes.contains(node_id) || viewer_breakpoint == Some(node_id.as_str()) {
            out.extend(curves.iter().cloned());
        }
    }
    out
}

fn ghost_alpha(view: &crate::viewport::ViewSettings) -> f32 {
    view.ghost_opacity.clamp(0.0, 1.0)
}

/// Dim the breakpoint mesh for edit mode. The branch is uploaded separately as
/// the ghost layer; it must never be merged into this scene mesh.
fn dim_breakpoint_mesh(breakpoint: &Mesh) -> Mesh {
    let mut mesh = breakpoint.clone();
    if mesh.face_groups.len() != mesh.faces.len() {
        mesh.face_groups = (0..mesh.faces.len()).map(|index| format!("face:{index}")).collect();
    }
    let colors = if mesh.face_colors.is_empty() {
        vec![nodecraft_display::DEFAULT_FACE_COLOUR; mesh.faces.len()]
    } else {
        mesh.face_colors.clone()
    };
    mesh.face_colors =
        colors.into_iter().map(|color| color.map(|channel| channel * 0.45)).collect();
    mesh
}

/// Shared placement frame for a transform node relative to the displayed
/// target. The gizmo and the edit ghost must consume this one resolution;
/// computing their chains separately is how a gizmo can end up at a different
/// pivot from the geometry it edits.
struct TransformFrame {
    chain: nodecraft_session::placement::Affine3,
    placement: nodecraft_session::placement::Affine3,
    /// Contract-resolved Translate fields, shared by the pivot and the gizmo
    /// readouts so the gizmo cannot drift from the geometry placement.
    translate: nodecraft_session::placement::TranslateValues,
    pivot: [f64; 3],
    axes_basis: nodecraft_session::placement::Affine3,
}

fn transform_frame(
    document: &GraphDocument,
    selected: &str,
    target: &str,
) -> Option<TransformFrame> {
    use nodecraft_session::placement::{Affine3, transform_chain, translate_values};
    let node = document.nodes.iter().find(|node| node.id == selected)?;
    if node.node_type != "translate" || node.suppressed {
        return None;
    }
    let chain = if selected == target {
        Affine3::identity()
    } else {
        transform_chain(document, selected, target)?
    };
    let translate = translate_values(&node.values);
    let local = node.values.get("space").and_then(serde_json::Value::as_str) == Some("local");
    let axes_basis = if local { chain.compose(Affine3::rotation(&node.values)) } else { chain };
    Some(TransformFrame {
        chain,
        placement: chain.compose(Affine3::from_node(node)?),
        translate,
        pivot: chain.apply_point([translate.x, translate.y, translate.z]),
        axes_basis,
    })
}

/// The one transform-ghost description: a two-body overlay mesh where body 0 is
/// the edited branch (ghost layer) and body 1 is the dimmed, stationary
/// breakpoint. This is the only constructor for transform ghosts.
struct TransformGhost {
    base: Mesh,
    branch: Mesh,
    base_transform: nodecraft_session::placement::Affine3,
    /// Opacity snapshot taken when the ghost is created. Live view-setting
    /// changes still update the active preview through Viewport::set_view.
    alpha: f32,
}

fn transform_ghost_for(
    document: &GraphDocument,
    edit_target: &str,
    target: &str,
    edit_preview: Option<&Mesh>,
    breakpoint: Option<&Mesh>,
    alpha: f32,
) -> Option<TransformGhost> {
    if edit_target == target {
        return None;
    }
    let node = document.nodes.iter().find(|node| node.id == edit_target)?;
    if node.suppressed {
        return None;
    }
    if !matches!(node.node_type.as_str(), "translate" | "mirror" | "chamfer" | "fillet") {
        return None;
    }
    if matches!(node.node_type.as_str(), "translate" | "mirror")
        && NodeCraftApp::transform_input_contains_sketch(document, edit_target)
    {
        return None;
    }
    let preview = edit_preview?;
    let breakpoint = breakpoint?;
    let placement = edit_placement(document, edit_target, target)?;
    Some(TransformGhost {
        base: dim_breakpoint_mesh(breakpoint),
        branch: preview.clone(),
        base_transform: placement,
        alpha: alpha.clamp(0.0, 1.0),
    })
}

/// One screenshot request. A CLI `--screenshot` request exits once the image is
/// written; a control-server `/capture` request answers its HTTP caller and
/// keeps the app running, because the control API outlives any one capture.
struct CaptureRequest {
    path: PathBuf,
    /// Correlates this request with the `Event::Screenshot` it asked for, so a
    /// late image from an earlier request can never satisfy a newer one.
    id: u64,
    reply: Option<Sender<String>>,
    exit_after: bool,
    /// When true, hide all UI panels, chrome, and (unless overridden) the XY grid
    /// during capture so the saved PNG shows only the 3D model, then restore.
    model_only: bool,
    saved_chrome: Option<bool>,
    saved_grid: Option<bool>,
    saved_camera: Option<solidcraft_viewport::Camera>,
    started: Instant,
    frames: u32,
    requests: u32,
}

/// Write an egui screen capture as PNG. Kept out of the frame loop so the
/// capture state machine can report a save failure to its HTTP caller.
fn save_screenshot(path: &Path, image: &egui::ColorImage) -> Result<(), String> {
    let rgba: Vec<u8> = image.pixels.iter().flat_map(|pixel| pixel.to_array()).collect();
    let buffer = image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(
        image.size[0] as u32,
        image.size[1] as u32,
        rgba,
    )
    .ok_or_else(|| "screenshot buffer dimensions were invalid".to_owned())?;
    buffer.save(path).map_err(|error| error.to_string())
}

/// The id of the capture a screenshot event belongs to. A capture only accepts
/// the event it asked for; a stale image from an earlier request is ignored.
fn screenshot_event_id(user_data: &egui::UserData) -> Option<u64> {
    user_data.data.as_ref().and_then(|data| data.downcast_ref::<u64>()).copied()
}

impl CaptureRequest {
    fn finish(&self, outcome: Result<(u32, u32), String>) -> String {
        match outcome {
            Ok((width, height)) => serde_json::json!({
                "ok": true,
                "path": self.path.to_string_lossy(),
                "width": width,
                "height": height,
            })
            .to_string(),
            Err(error) => serde_json::json!({
                "ok": false,
                "error": error,
            })
            .to_string(),
        }
    }
}

/// An explicit request to view a target. `minimum_revision` is the display
/// submission sequence at activation: only a frame submitted after the click
/// can frame the camera, because an older frame still shows the geometry the
/// user just asked to refresh.
#[derive(Clone, Debug)]
pub(super) struct ViewRequest {
    pub tab_id: u64,
    pub target: String,
    pub minimum_revision: u64,
}

/// Does `request` ask for the frame `(tab_id, target, revision)` to be framed?
/// A stale frame that was already in flight must leave the request pending.
fn view_request_matches(
    request: Option<&ViewRequest>,
    tab_id: u64,
    target: &str,
    revision: u64,
) -> bool {
    request.is_some_and(|request| {
        request.tab_id == tab_id && request.target == target && revision > request.minimum_revision
    })
}

pub struct NodeCraftApp {
    session: Option<Session>,
    active_session_revision: u64,
    path: Option<PathBuf>,
    documents: DocumentStore,
    next_document_id: u64,
    selected_nodes: HashSet<String>,
    selected_notes: HashSet<String>,
    selected_group: Option<String>,
    editing_group: Option<String>,
    /// Whether a widget had the keyboard at the end of the last frame.
    keyboard_was_wanted: bool,
    selected_connections: HashSet<ConnectionKey>,
    /// The node explicitly entered for editing. Selection alone never opens a
    /// gizmo; double-clicking a node sets this independent edit target.
    edit_target: Option<String>,
    viewer_breakpoint: Option<String>,
    /// Selection remembered while the tool dock is open; the canvas click-away
    /// that opens the dock clears `selected_nodes` before the tool item is chosen.
    tool_add_source: Option<String>,
    /// Screen rect of the open tool menu; clicks there belong to the dock, not
    /// to the canvas underneath.
    tool_menu_rect: Option<egui::Rect>,
    face_pick_target: Option<String>,
    /// Downstream target displayed while a topology selection session is active.
    /// When set, picks are mapped back into the edited feature's frame instead
    /// of replacing the downstream view with the feature's input body.
    selection_view_target: Option<String>,
    /// The node whose inspector started the active topology session. If the
    /// selection changes or clears, the session ends rather than silently
    /// reusing the old target.
    selection_node: Option<String>,
    /// Target whose display mesh is currently shown. Picking is only valid when
    /// this is the explicit topology source for the active selection session.
    eval_target: Option<String>,
    /// Live Rapier physics session built from the active target's `ExactPart`
    /// when it carries `PhysicsAssembly` metadata.
    physics_sim: Option<crate::physics_sim::PhysicsSession>,
    /// `(exact_eval_rev, target_node)` for which `physics_sim` colliders were built.
    physics_sim_key: Option<(u64, String)>,
    /// Background worker building `PhysicsSession` (tessellation + VHACD) off the UI thread.
    physics_build_pending: Option<(
        (u64, String),
        std::sync::mpsc::Receiver<Result<Option<crate::physics_sim::PhysicsSession>, String>>,
    )>,
    /// Background worker running RRT-Connect / CEM motion planning off the UI thread.
    motion_plan_pending:
        Option<(String, std::sync::mpsc::Receiver<nodecraft_physics::MotionPlanResult>)>,
    /// Latest optical simulation result (3D spectral rays + GPU lumia/caustic screens).
    optics_output: Option<crate::optics_sim::OpticsRunOutput>,
    /// `(exact_eval_rev, target_node)` for which `optics_output` was solved.
    optics_key: Option<(u64, String)>,
    /// Background worker running WGSL GPU + Rayon CPU optics solve off the UI thread.
    optics_pending: Option<(
        (u64, String),
        std::sync::mpsc::Receiver<Option<crate::optics_sim::OpticsRunOutput>>,
    )>,
    /// Cached egui texture for the active `optical_screen` lumia / caustic map.
    optics_screen_tex: Option<(String, egui::TextureHandle)>,
    /// `active_session_revision` last synced into `physics_sim`'s `AnimScene`.
    physics_anim_rev: u64,
    /// Display-only input ghost for the selected feature.
    preview_ghost: Option<String>,
    /// Selected nodes outside the viewed closure that are evaluated for error
    /// glow even though they do not contribute to the displayed mesh.
    validation_selection: Option<Vec<String>>,
    /// Low-priority validation requests and their per-target diagnostics.
    validation_next: u64,
    validation_pending: HashMap<u64, evaluation::ValidationPending>,
    validation_requested: HashSet<evaluation::ExactKey>,
    validation_results: HashMap<String, evaluation::ValidationDiagnostics>,
    /// Diagnostics from the displayed exact result, before validation merges.
    base_node_errors: std::collections::BTreeMap<String, String>,
    base_node_warnings: std::collections::BTreeMap<String, Vec<String>>,
    node_errors: HashSet<String>,
    node_warnings: std::collections::BTreeMap<String, Vec<String>>,
    node_reports:
        std::collections::BTreeMap<String, std::collections::BTreeMap<String, serde_json::Value>>,
    activity_seen: HashSet<String>,
    activity_active: HashSet<String>,
    node_error_messages: std::collections::BTreeMap<String, String>,
    /// The exact result's background proof generation; a refusing report that names it is
    /// applied to the nodes after the fact.
    proof_generation: Option<u64>,
    /// Developer-only: panic on the first frame to exercise the local crash dialog.
    crash_test: bool,
    feature_overlay: bool,
    engine_threads: usize,
    tessellation_threads: usize,
    workload_profiler: bool,
    kernel_fixes: bool,
    /// Settings > Diagnostics switch. Off means no Debug window, no timer
    /// queries and no ring writes.
    debug_window: bool,
    /// The Debug window tab last shown; persisted beside the switch.
    debug_tab: DebugTab,
    /// Shared with the wgpu paint callback, which scopes the render passes it
    /// owns. It holds no query resources while the setting is off.
    gpu_profiler_slot:
        Option<std::sync::Arc<std::sync::Mutex<crate::gpu_profiler::GpuProfilerSlot>>>,
    profiler_window: crate::gpu_profiler::ProfilerWindow,
    cable_routing: CableRouting,
    eval_worker: EvalWorker,
    source_service: source_service::SourceService,
    source_pending: usize,
    /// Last imported source hash and the nodes whose source changed.
    source_changes: source_service::ChangeTracker,
    /// Checks in flight, so a focus/open burst does not queue duplicates.
    source_checks: HashSet<(String, String)>,
    /// Ingest reloads that should evaluate once the new record is stored.
    reload_after_ingest: HashSet<(String, String)>,
    window_focused: bool,
    commands: commands::CommandManager,
    display_worker: std::sync::Arc<nodecraft_display::service::DisplayWorker>,
    pending_display: Option<(u64, String, bool, Instant)>,
    quality_display: Option<(u64, u64, String, bool, Instant)>,
    /// Per-body display levels and placed bounds. This state survives exact
    /// snapshots: a colour edit keeps it, and only a new or moved body chooses
    /// a level again.
    lod: evaluation::LodState,
    display_snapshot: Option<evaluation::DisplaySnapshot>,
    display_error: Option<String>,
    last_display_us: Option<(u64, u64)>,
    last_applied_display:
        Option<(std::sync::Arc<nodecraft_display::service::DisplayFrame>, String, bool)>,
    /// Target whose explicit breakpoint activation must frame the camera when
    /// its display next applies. Tab-scoped so a stale id cannot match another
    /// document's target, and revision-gated so a frame that was already on its
    /// way when the user clicked cannot consume the request. Consumed by the
    /// apply that honours it.
    view_request: Option<ViewRequest>,
    display_next: u64,
    eval_next: u64,
    eval_pending: Option<u64>,
    /// Bumped whenever the active session is installed. The evaluation cache is
    /// keyed by this too, so a replacement graph that happens to share the old
    /// document id, revision and target cannot be mistaken for the old result.
    session_generation: u64,
    /// Exact results owned by the app, one bounded map per tab. A cached result
    /// is applied here without sending a worker job or restarting evaluation.
    exact_results: HashMap<u64, evaluation::ExactCache>,
    /// Key and display-only inputs of the foreground job in flight.
    pending_exact: Option<(evaluation::ExactKey, evaluation::DisplayFields)>,
    eval_progress: Option<EvalProgress>,
    egui_ctx: egui::Context,
    mesh: Option<Mesh>,
    /// Display mesh for the node being edited, used by a branch-scoped transform
    /// preview when the breakpoint mesh is geometrically merged.
    edit_preview: Option<Mesh>,
    /// Which node's transform input produced `edit_preview`.
    edit_preview_target: Option<String>,
    /// One retry is allowed when an evaluation reports the edit target but no
    /// preview mesh, so a dropped/queued preview request is not permanent.
    viewport: Viewport,
    node_editor: NodeEditor,
    status: String,
    error: Option<String>,
    evaluation_ms: f64,
    cache_hits: u32,
    cache_misses: u32,
    exact_brep_hits: u32,
    exact_part_hits: u32,
    brep_hits: u32,
    part_hits: u32,
    display_mesh_hits: u32,
    /// Planner defects from the latest display tessellation.
    tessellation_diagnostics: Vec<String>,
    /// Legacy provisional display detail reported in the control snapshot.
    ///
    /// The interactive display path no longer requests it: every exact
    /// snapshot is planned at each body's screen-space level, and a body with
    /// no camera yet uses the normal full-plan tolerance. `DisplayQuality`'s
    /// preview variant stays for the engine/export callers that still use it.
    preview_detail: Option<u8>,
    warmup_until: Instant,
    screenshot: Option<CaptureRequest>,
    next_capture_id: u64,
    render_model: bool,
    preserve_view_for_next_mesh: bool,
    /// Values captured when a gizmo drag starts, driving the display-only
    /// preview transform until the kernel re-evaluates on release.
    gizmo_drag: Option<GizmoDragPreview>,
    /// A triad drag is in progress: auto-evaluation is suspended so the preview
    /// geometry is not replaced (and double-transformed) mid-drag.
    gizmo_dragging: bool,
    /// The drag wrote values that the kernel still has to evaluate.
    gizmo_edited: bool,
    /// A drag applied values while document publishing was deferred; publish
    /// once when the drag releases instead of cloning the graph every frame.
    gizmo_publish_pending: bool,
    /// Node and field a click on the transform triad asked the inspector to
    /// focus. Consumed by the inspector draw in the same frame.
    gizmo_focus: Option<(String, String)>,
    /// A native file dialog is open off the event thread; its action runs when
    /// the result arrives (never synchronously inside the event handler).
    pending_dialog: Option<PendingDialogState>,
    /// The profiler's "Save trace" picker; like every native dialog it runs on
    /// a worker thread and is polled from `logic`.
    pending_profiler_trace: Option<PendingFileDialog>,
    camera_initialized: bool,
    last_saved_view: crate::viewport::ViewSettings,
    last_saved_theme: Option<String>,
    activity: ActivitySettings,
    recent_files: Vec<PathBuf>,
    last_saved_recent: Vec<PathBuf>,
    view_save_due: Option<Instant>,
    auto_eval_due: Option<Instant>,
    /// Last exact evaluation, used for display-only LOD swaps.
    last_exact: Option<(u64, engine_bridge::Evaluation)>,
    /// Live evaluated outputs for lightweight `Maths & List` (`f(x)`) dataflow nodes.
    data_eval: nodecraft_engine::data_eval::DataEvalOutput,
    /// Dedicated strictly-realtime animation thread (`nodecraft-anim`).
    animation: crate::animation::AnimationRuntime,
    anim_scene_sig: (u64, u64),
    anim_applied_rev: u64,
    anim_frame: crate::animation::AnimFrame,
    pending_dirty: HashSet<String>,
    layout_animation: Option<LayoutAnimation>,
    node_position_animation: Option<NodePositionAnimation>,
    /// Saved canvas view, traced lineage, and selection when the 3D right-click
    /// provenance menu opens, so hovering menu rows previews that cable tree and
    /// ROI while cancelling cleanly restores the previous state.
    provenance_menu_saved_view: Option<(egui::Vec2, f32)>,
    provenance_menu_saved_trace: Option<(Option<String>, HashSet<String>)>,
    /// Nodes, notes and cables.
    provenance_menu_saved_selection:
        Option<(HashSet<String>, HashSet<String>, HashSet<ConnectionKey>)>,
    provenance_menu_last_hovered: Option<String>,
    provenance_menu_trail: Vec<String>,
    tabs: Vec<DocumentTab>,
    group_tabs: HashMap<u64, GroupTab>,
    graph_tab_icon: Option<(egui::Color32, egui::TextureHandle)>,
    tab_positions: HashMap<u64, f32>,
    tab_drag: Option<TabDrag>,
    tab_strip: Option<egui::Rect>,
    active_tab: usize,
    next_tab_id: u64,
    inspector_width: f32,
    inspector_height: f32,
    inspector_open: bool,
    inspector_reveal: f32,
    inspector_animation: Option<InspectorAnimation>,
    inspector_reflow: bool,
    settings_open: bool,
    settings_open_last: bool,
    settings_tab: SettingsTab,
    theme_dirty: bool,
    theme_save_due: Option<Instant>,
    theme_rename_id: Option<String>,
    theme_rename_name: String,
    theme_rename_focus: bool,
    tool_dock_focus: Option<ToolDockFocus>,
    tool_dock_keyboard_active: bool,
    tool_search_open: bool,
    tool_search_query: String,
    tool_dock_shortcut: String,
    tool_search_shortcut: String,
    canvas_pan_shortcut: String,
    tool_search_result_index: Option<usize>,
    tool_search_clear_due: Option<Instant>,
    tool_menu_index: Option<usize>,
    /// Active split submenu item label (`"Solid"`, `"Axis"`, `"Plane"`), if open.
    tool_submenu: Option<tool_dock::OpenSubmenu>,
    /// Whether the dock's mode popover is open.
    tool_mode_menu_open: bool,
    /// Active dock mode; decides which buttons sit below the shared ones.
    tool_dock_mode: nodecraft_node_contract::DockMode,
    tool_dock_offset_y: f32,
    tool_dock_measured_height: f32,
    sketch_gui: SketchGui,
    /// The sketch node whose 2D editor is open; node values stay authoritative.
    editing_sketch: Option<String>,
    form_gui: FormGui,
    /// The form node whose 3D SubD cage editor is open; node values stay authoritative.
    editing_form: Option<String>,
    /// The self-contained script editor state when editing a `script` node.
    script_editor: Option<ScriptEditorState>,
    /// Tab id and session generation when `script_editor` was opened so tab
    /// switches and session replacements close stale editors immediately.
    script_editor_scope: Option<(u64, u64)>,
    /// Last runtime error synced into `script_editor.diagnostics`.
    script_editor_runtime_error: Option<String>,
    /// In-canvas 2D Drawing editor when a `drawing` node is double-clicked.
    drawing_editor: Option<crate::drawing_editor::DrawingEditorState>,
    /// Tab id and session generation when `drawing_editor` was opened.
    drawing_editor_scope: Option<(u64, u64)>,
    /// In-canvas Bill of Materials viewer when a `bom` node is double-clicked.
    bom_editor: Option<crate::bom_editor::BomEditorState>,
    /// Tab id and session generation when `bom_editor` was opened.
    bom_editor_scope: Option<(u64, u64)>,
    keyframe_editor: Option<crate::keyframe_editor::KeyframeEditorState>,
    /// Tab id and session generation when `keyframe_editor` was opened.
    keyframe_editor_scope: Option<(u64, u64)>,
    motion_plan_editor: Option<crate::motion_plan_editor::MotionPlanEditorState>,
    /// Tab id and session generation when `motion_plan_editor` was opened.
    motion_plan_editor_scope: Option<(u64, u64)>,
    control_requests: Receiver<control_server::Request>,
    last_pointer: Option<egui::Pos2>,
}

/// Whether the next mesh result should keep the current camera.
///
/// Only the user alters the 3D viewport camera: once a document's camera has
/// been initialized, no node evaluation, target switch, eye/breakpoint toggle,
/// or empty-to-non-empty transition ever refits or moves the camera.
fn mesh_preserves_camera(
    camera_initialized: bool,
    _had_mesh: bool,
    _same_target: bool,
    requested: bool,
    _explicit_view: bool,
) -> bool {
    camera_initialized || requested
}

/// Build the atomic command set for resizing an inline graph's body ports.
fn graph_port_commands(
    node_id: &str,
    node: &GraphNode,
    connections: &[GraphConnection],
    inputs: usize,
    outputs: usize,
) -> Option<Vec<Command>> {
    let edit = resize_graph_interface(node, inputs, outputs).ok()?;
    let mut commands = Vec::new();
    for connection in connections {
        let removed_input = connection.to == node_id
            && edit.removed_inputs.iter().any(|port| *port == connection.input);
        let removed_output = connection.from == node_id
            && edit.removed_outputs.iter().any(|port| *port == connection.out);
        if removed_input || removed_output {
            commands.push(Command::Disconnect {
                from: connection.from.clone(),
                to: connection.to.clone(),
                input: connection.input.clone(),
            });
        }
    }
    for (field, value) in [
        ("nodes", serde_json::to_value(&edit.nodes).unwrap_or(serde_json::Value::Null)),
        ("connections", serde_json::to_value(&edit.connections).unwrap_or(serde_json::Value::Null)),
        ("inputs", serde_json::to_value(&edit.inputs).unwrap_or(serde_json::Value::Null)),
        ("outputs", serde_json::to_value(&edit.outputs).unwrap_or(serde_json::Value::Null)),
    ] {
        commands.push(Command::SetValue {
            node: node_id.to_owned(),
            field: field.to_owned(),
            value,
        });
    }
    Some(commands)
}

/// Build the atomic edits for resizing the current document's root interface.
fn root_interface_commands(
    document: &GraphDocument,
    inputs: Option<usize>,
    outputs: Option<usize>,
) -> Option<Vec<Command>> {
    let root = &document.root;
    let input_count = inputs.unwrap_or(root.interface.inputs.len());
    let output_count = outputs.unwrap_or(root.interface.outputs.len());
    let edit =
        nodecraft_session::groups::resize_definition_interface(root, input_count, output_count)
            .ok()?;
    let input_marker =
        root.nodes.iter().find(|node| node.node_type == "groupinput").map(|node| node.id.clone());
    let output_marker =
        root.nodes.iter().find(|node| node.node_type == "groupoutput").map(|node| node.id.clone());
    let mut commands = vec![Command::SetRootDefinition { definition: edit.definition }];
    for connection in &document.connections {
        let removed_input = input_marker.as_deref() == Some(connection.from.as_str())
            && edit.removed_inputs.iter().any(|port| *port == connection.out);
        let removed_output = output_marker.as_deref() == Some(connection.to.as_str())
            && edit.removed_outputs.iter().any(|port| *port == connection.input);
        if removed_input || removed_output {
            commands.push(Command::Disconnect {
                from: connection.from.clone(),
                to: connection.to.clone(),
                input: connection.input.clone(),
            });
        }
    }
    Some(commands)
}

fn map_body_id_to_eval(binding: &EvalBinding, id: &str) -> Option<String> {
    let node = binding.body.nodes.iter().find(|node| node.id == id)?;
    match node.node_type.as_str() {
        "groupinput" => {
            // A first-level graph view can bind a Graph Input to the source
            // connected to its owning graph node.
            if binding.instance_path.len() != 1 {
                return None;
            }
            let graph_id = binding.instance_path.first()?;
            let mut sources =
                binding.document.connections.iter().filter(|connection| &connection.to == graph_id);
            let source = sources.next()?;
            sources.next().is_none().then(|| source.from.clone())
        }
        "groupoutput" => Some(binding.prefix.clone()),
        _ => Some(format!("{}::{id}", binding.prefix)),
    }
}

fn map_eval_id_to_body(binding: &EvalBinding, id: &str) -> Option<String> {
    if id == binding.prefix {
        return binding
            .body
            .nodes
            .iter()
            .rev()
            .find(|node| node.node_type == "groupoutput")
            .map(|node| node.id.clone())
            .or_else(|| Some(binding.prefix.clone()));
    }
    if let Some(id) = id.strip_prefix(&format!("{}::", binding.prefix)) {
        return Some(id.to_owned());
    }
    // External input sources are shared with the parent graph. Reverse-map them
    // to the Graph Input marker so the body sees a body-local preview target.
    binding
        .body
        .nodes
        .iter()
        .find(|node| map_body_id_to_eval(binding, &node.id).as_deref() == Some(id))
        .map(|node| node.id.clone())
}

fn nodecraft_graph_definition(
    definition: &nodecraft_session::GraphDefinition,
) -> nodecraft_session::GraphDefinition {
    nodecraft_session::GraphDefinition {
        id: definition.id.clone(),
        name: definition.name.clone(),
        kind: definition.kind.clone(),
        interface: definition.interface.clone(),
        nodes: definition.nodes.clone(),
        connections: definition.connections.clone(),
        groups: definition.groups.clone(),
        notes: definition.notes.clone(),
    }
}

fn cascade_removed_definitions(
    document: &GraphDocument,
    removed_nodes: &HashSet<String>,
) -> BTreeSet<String> {
    let mut refs: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut count_node = |node: &GraphNode| {
        if node.node_type == "graph"
            && let Some(GraphReference::Local(id)) = GraphReference::from_node(node)
        {
            *refs.entry(id).or_default() += 1;
        }
    };
    for node in &document.nodes {
        if !removed_nodes.contains(&node.id) {
            count_node(node);
        }
    }
    for definition in &document.definitions {
        for node in &definition.nodes {
            count_node(node);
        }
    }
    let mut queue: Vec<String> = document
        .nodes
        .iter()
        .filter(|node| removed_nodes.contains(&node.id))
        .filter_map(|node| match GraphReference::from_node(node) {
            Some(GraphReference::Local(id)) => Some(id),
            _ => None,
        })
        .collect();
    let mut removed = BTreeSet::new();
    while let Some(id) = queue.pop() {
        if removed.contains(&id) || refs.get(&id).copied().unwrap_or(0) > 0 {
            continue;
        }
        removed.insert(id.clone());
        if let Some(definition) = document.definition(&id) {
            for node in &definition.nodes {
                if node.node_type == "graph"
                    && let Some(GraphReference::Local(child)) = GraphReference::from_node(node)
                {
                    if let Some(count) = refs.get_mut(&child) {
                        *count = count.saturating_sub(1);
                    }
                    if refs.get(&child).copied().unwrap_or(0) == 0 {
                        queue.push(child);
                    }
                }
            }
        }
    }
    removed
}

/// Ids and titles of the listed notes, back to front.
fn note_titles(document: &GraphDocument, ids: &[String]) -> Vec<(String, String)> {
    let notes = document.notes.iter().filter(|note| ids.contains(&note.id));
    notes
        .map(|note| {
            let title = nodecraft_node_canvas::note_text::title(&note.text);
            (note.id.clone(), if title.is_empty() { "Empty note".to_owned() } else { title })
        })
        .collect()
}

fn commands_are_layout_only(commands: &[Command]) -> bool {
    !commands.is_empty() && commands.iter().all(Command::is_layout_only)
}

/// The one suppression edit. Every toggle (node editor, inspector, control
/// server) flips the flag this way and then evaluates, so the session edit and
/// the display refresh are identical whichever surface asked for it.
fn suppression_toggle_command(node: &GraphNode) -> Command {
    Command::SetSuppressed { node: node.id.clone(), suppressed: !node.suppressed }
}

/// Build the atomic edits for resizing a graph definition interface.
///
/// Returns the commands plus every definition whose body changed (the target
/// first, then definitions containing nested instances).
fn definition_port_commands(
    document: &GraphDocument,
    definition_id: &str,
    inputs: usize,
    outputs: usize,
) -> Option<(Vec<Command>, Vec<nodecraft_session::GraphDefinition>)> {
    let definition = document.definition(definition_id)?;
    let edit =
        nodecraft_session::groups::resize_definition_interface(definition, inputs, outputs).ok()?;
    let mut commands = vec![Command::SetDefinition { definition: edit.definition.clone() }];
    let mut refreshed = vec![edit.definition.clone()];
    let references = |node: &GraphNode| {
        node.node_type == "graph"
            && matches!(
                GraphReference::from_node(node),
                Some(GraphReference::Local(ref id)) if id == definition_id
            )
    };
    let instances: Vec<String> =
        document.nodes.iter().filter(|node| references(node)).map(|node| node.id.clone()).collect();
    for instance in &instances {
        for connection in &document.connections {
            let removed_input = connection.to == *instance
                && edit.removed_inputs.iter().any(|port| *port == connection.input);
            let removed_output = connection.from == *instance
                && edit.removed_outputs.iter().any(|port| *port == connection.out);
            if removed_input || removed_output {
                commands.push(Command::Disconnect {
                    from: connection.from.clone(),
                    to: connection.to.clone(),
                    input: connection.input.clone(),
                });
            }
        }
        commands.push(Command::SetValue {
            node: instance.clone(),
            field: "inputs".to_owned(),
            value: serde_json::to_value(&edit.definition.interface.inputs)
                .unwrap_or(serde_json::Value::Null),
        });
        commands.push(Command::SetValue {
            node: instance.clone(),
            field: "outputs".to_owned(),
            value: serde_json::to_value(&edit.definition.interface.outputs)
                .unwrap_or(serde_json::Value::Null),
        });
    }
    for definition in document.definitions.clone() {
        if definition.id == definition_id {
            continue;
        }
        let nested_instances: Vec<String> = definition
            .nodes
            .iter()
            .filter(|node| references(node))
            .map(|node| node.id.clone())
            .collect();
        if nested_instances.is_empty() {
            continue;
        }
        let mut updated = definition;
        for node in &mut updated.nodes {
            if nested_instances.iter().any(|id| id == &node.id) {
                node.values["inputs"] = serde_json::to_value(&edit.definition.interface.inputs)
                    .unwrap_or(serde_json::Value::Null);
                node.values["outputs"] = serde_json::to_value(&edit.definition.interface.outputs)
                    .unwrap_or(serde_json::Value::Null);
            }
        }
        updated.connections.retain(|connection| {
            let removed_input = nested_instances.iter().any(|id| id == &connection.to)
                && edit.removed_inputs.iter().any(|port| *port == connection.input);
            let removed_output = nested_instances.iter().any(|id| id == &connection.from)
                && edit.removed_outputs.iter().any(|port| *port == connection.out);
            !removed_input && !removed_output
        });
        commands.push(Command::SetDefinition { definition: updated.clone() });
        refreshed.push(updated);
    }
    Some((commands, refreshed))
}

fn unique_graph_definition_id(base: &str, ids: &BTreeSet<String>) -> String {
    if !ids.contains(base) {
        return base.to_owned();
    }
    let mut suffix = 2;
    loop {
        let candidate = format!("{base}{suffix}");
        if !ids.contains(&candidate) {
            return candidate;
        }
        suffix += 1;
    }
}

fn unique_graph_definition_name(names: &BTreeSet<String>) -> String {
    let base = "Graph";
    if !names.contains(base) {
        return base.to_owned();
    }
    let mut suffix = 2;
    loop {
        let candidate = format!("{base} {suffix}");
        if !names.contains(&candidate) {
            return candidate;
        }
        suffix += 1;
    }
}

/// Fold the current runtime importer-source hashes into the session before it
/// creates a revision.
///
/// The session keeps these hashes as runtime state; setting them before an
/// apply/undo/redo means a changed source dirties the importer and its
/// descendants exactly as a content edit would. The map is tiny (importers only)
/// and replacing it is far cheaper than the hash pass it avoids.
fn set_session_source_hashes(changes: &source_service::ChangeTracker, session: &mut Session) {
    let sources = evaluation::source_hashes(changes, session.document());
    session.set_source_hashes(sources);
}

impl NodeCraftApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        initial: Option<PathBuf>,
        screenshot: Option<PathBuf>,
        render_model: bool,
        crash_test: bool,
    ) -> Self {
        // Until the GPU tessellation pipeline finishes compiling in the
        // background, plan frames carry a CPU mesh so the first window is
        // visible and editable immediately.
        nodecraft_display::service::set_gpu_tess_ready(false);
        // Installed before the first frame so node-type SVG icons can be loaded.
        egui_extras::install_image_loaders(&cc.egui_ctx);
        // Keep egui and the native macOS titlebar in dark mode even on a light system.
        cc.egui_ctx.set_theme(egui::ThemePreference::Dark);
        cc.egui_ctx.send_viewport_cmd(egui::ViewportCommand::SetTheme(egui::SystemTheme::Dark));
        let settings = load_app_settings().unwrap_or_default();
        if std::env::var_os("NODECRAFT_THEME").is_none() {
            apply_saved_theme(settings.theme.as_deref());
        }
        configure_style(&cc.egui_ctx);
        let mut viewport = Viewport::default();
        let mut node_editor = NodeEditor::default();
        let initial_theme = crate::theme::get();
        node_editor.set_theme(canvas_theme(&initial_theme));
        viewport.set_theme(&initial_theme);
        node_editor.set_left_dock_width(0.0);
        if let Some(render_state) = &cc.wgpu_render_state {
            viewport.install_gpu(render_state);
            #[cfg(feature = "gpu-viewport")]
            node_editor.install_gpu(
                render_state,
                crate::gpu_viewport::msaa_samples(),
                crate::gpu_viewport::eframe_depth_format(),
            );
        }
        // The profiler slot is cheap while off: it holds device/queue handles
        // but creates no query sets until the Diagnostics switch is turned on.
        // It is shared with the paint callback through callback resources.
        let debug_window_setting = settings.debug_window;
        let debug_tab = settings.debug_tab;
        let timestamp_query = eframe::wgpu::Features::TIMESTAMP_QUERY;
        let (profiler_device, profiler_queue, profiler_timestamps, profiler_backend) =
            if let Some(render_state) = &cc.wgpu_render_state {
                (
                    Some(render_state.device.clone()),
                    Some(render_state.queue.clone()),
                    render_state.adapter.features().contains(timestamp_query)
                        && render_state.device.features().contains(timestamp_query),
                    Some(render_state.adapter.get_info().backend),
                )
            } else {
                (None, None, false, None)
            };
        // The slot exists even without a wgpu render state so the window can
        // still show CPU timings; enabling GPU queries is lazy.
        let profiler_slot =
            std::sync::Arc::new(std::sync::Mutex::new(crate::gpu_profiler::GpuProfilerSlot::new(
                profiler_device,
                profiler_queue,
                profiler_timestamps,
                profiler_backend,
            )));
        if let Some(render_state) = &cc.wgpu_render_state {
            render_state.renderer.write().callback_resources.insert(profiler_slot.clone());
        }
        let gpu_profiler_slot = Some(profiler_slot);
        if render_model {
            viewport.set_chrome_visible(false);
        }
        let persisted_view = settings.view;
        let activity = settings.activity;
        nodecraft_engine::kernel_pool::configure_exact_threads(settings.engine_threads);
        nodecraft_engine::tessellation::configure_tessellation_threads(
            settings.tessellation_threads,
        );
        nodecraft_engine::configure_workload_profiler(settings.workload_profiler);
        nodecraft_engine::configure_solidcore_fixes(settings.kernel_fixes);
        node_editor.set_activity_timings(
            u64::from(activity.fade_in_ms),
            u64::from(activity.hold_ms),
            u64::from(activity.fade_out_ms),
        );
        let initial_theme_id = Some(crate::theme::active_preset().id);
        let mut recent_files: Vec<PathBuf> =
            settings.recent_files.iter().map(PathBuf::from).filter(|path| path.is_file()).collect();
        recent_files.truncate(10);
        let startup_recent = recent_files.first().cloned();
        viewport.set_view(persisted_view);
        let persisted_recent = recent_files.clone();
        #[cfg(target_os = "macos")]
        nodecraft_macos::round_main_window();
        crate::window_chrome::prepare_main_window();
        let display_worker = std::sync::Arc::new(
            nodecraft_display::service::DisplayWorker::start(16384, {
                let ctx = cc.egui_ctx.clone();
                move || ctx.request_repaint()
            })
            .expect("display worker"),
        );
        let mut app = Self {
            session: None,
            active_session_revision: 0,
            path: None,
            documents: DocumentStore::new(),
            next_document_id: 1,
            selected_nodes: HashSet::new(),
            selected_notes: HashSet::new(),
            selected_group: None,
            editing_group: None,
            keyboard_was_wanted: false,
            edit_target: None,
            selected_connections: HashSet::new(),
            viewer_breakpoint: None,
            tool_add_source: None,
            tool_menu_rect: None,
            face_pick_target: None,
            selection_view_target: None,
            selection_node: None,
            eval_target: None,
            physics_sim: None,
            physics_sim_key: None,
            physics_build_pending: None,
            motion_plan_pending: None,
            optics_output: None,
            optics_key: None,
            optics_pending: None,
            optics_screen_tex: None,
            physics_anim_rev: 0,
            preview_ghost: None,
            validation_selection: None,
            validation_next: 0,
            validation_pending: HashMap::new(),
            validation_requested: HashSet::new(),
            validation_results: HashMap::new(),
            base_node_errors: std::collections::BTreeMap::new(),
            base_node_warnings: std::collections::BTreeMap::new(),
            node_errors: HashSet::new(),
            node_warnings: std::collections::BTreeMap::new(),
            node_reports: std::collections::BTreeMap::new(),
            activity_seen: HashSet::new(),
            activity_active: HashSet::new(),
            node_error_messages: std::collections::BTreeMap::new(),
            proof_generation: None,
            crash_test,
            feature_overlay: settings.feature_overlay,
            engine_threads: settings.engine_threads,
            tessellation_threads: settings.tessellation_threads,
            workload_profiler: settings.workload_profiler,
            kernel_fixes: settings.kernel_fixes,
            debug_window: debug_window_setting,
            debug_tab,
            gpu_profiler_slot,
            profiler_window: crate::gpu_profiler::ProfilerWindow::new(),
            cable_routing: CableRouting::from_setting(&settings.cable_routing),
            eval_worker: EvalWorker::new(),
            source_service: source_service::SourceService::new(),
            source_pending: 0,
            source_changes: source_service::ChangeTracker::default(),
            source_checks: HashSet::new(),
            reload_after_ingest: HashSet::new(),
            window_focused: true,
            commands: commands::CommandManager,
            display_worker,
            pending_display: None,
            quality_display: None,
            lod: evaluation::LodState::default(),
            display_snapshot: None,
            display_error: None,
            last_display_us: None,
            last_applied_display: None,
            view_request: None,
            display_next: 0,
            eval_next: 0,
            eval_pending: None,
            session_generation: 0,
            exact_results: HashMap::new(),
            pending_exact: None,
            eval_progress: None,
            egui_ctx: cc.egui_ctx.clone(),
            mesh: None,
            edit_preview: None,
            edit_preview_target: None,
            viewport,
            node_editor,
            status: "Ready".to_owned(),
            error: None,
            evaluation_ms: 0.0,
            cache_hits: 0,
            cache_misses: 0,
            exact_brep_hits: 0,
            exact_part_hits: 0,
            brep_hits: 0,
            part_hits: 0,
            display_mesh_hits: 0,
            tessellation_diagnostics: Vec::new(),
            preview_detail: None,
            // The SolidCraft callback needs a prepare frame before its first blit.
            warmup_until: Instant::now() + std::time::Duration::from_secs(2),
            screenshot: screenshot.map(|path| CaptureRequest {
                path,
                id: 1,
                reply: None,
                exit_after: true,
                model_only: render_model,
                saved_chrome: None,
                saved_grid: None,
                saved_camera: None,
                started: Instant::now(),
                frames: 0,
                requests: 0,
            }),
            next_capture_id: 2,
            render_model,
            preserve_view_for_next_mesh: false,
            gizmo_drag: None,
            gizmo_dragging: false,
            gizmo_edited: false,
            gizmo_publish_pending: false,
            gizmo_focus: None,
            pending_dialog: None,
            pending_profiler_trace: None,
            camera_initialized: false,
            last_saved_view: persisted_view,
            last_saved_theme: initial_theme_id,
            activity,
            recent_files,
            last_saved_recent: persisted_recent,
            view_save_due: None,
            auto_eval_due: None,
            last_exact: None,
            data_eval: nodecraft_engine::data_eval::DataEvalOutput::default(),
            animation: crate::animation::AnimationRuntime::spawn(Some(cc.egui_ctx.clone())),
            anim_scene_sig: (u64::MAX, u64::MAX),
            anim_applied_rev: 0,
            anim_frame: crate::animation::AnimFrame::default(),
            pending_dirty: HashSet::new(),
            layout_animation: None,
            node_position_animation: None,
            provenance_menu_saved_view: None,
            provenance_menu_saved_trace: None,
            provenance_menu_saved_selection: None,
            provenance_menu_last_hovered: None,
            provenance_menu_trail: Vec::new(),
            tabs: Vec::new(),
            group_tabs: HashMap::new(),
            graph_tab_icon: None,
            tab_positions: HashMap::new(),
            tab_drag: None,
            tab_strip: None,
            active_tab: 0,
            next_tab_id: 1,
            inspector_width: 280.0,
            inspector_height: 0.0,
            inspector_open: true,
            inspector_reveal: 1.0,
            inspector_animation: None,
            inspector_reflow: false,
            settings_open: false,
            settings_open_last: false,
            settings_tab: SettingsTab::Appearance,
            theme_dirty: false,
            theme_save_due: None,
            theme_rename_id: None,
            theme_rename_name: String::new(),
            theme_rename_focus: false,
            tool_dock_focus: None,
            tool_dock_keyboard_active: false,
            tool_search_open: false,
            tool_search_query: String::new(),
            tool_dock_shortcut: settings.tool_dock_shortcut.clone(),
            tool_search_shortcut: settings.tool_search_shortcut.clone(),
            canvas_pan_shortcut: settings.canvas_pan_shortcut.clone(),
            tool_search_result_index: None,
            tool_search_clear_due: None,
            tool_menu_index: None,
            tool_submenu: None,
            tool_mode_menu_open: false,
            tool_dock_mode: nodecraft_node_contract::DockMode::from_key(&settings.dock_mode)
                .unwrap_or_default(),
            tool_dock_offset_y: settings.tool_dock_offset_y,
            tool_dock_measured_height: 0.0,
            sketch_gui: SketchGui::default(),
            editing_sketch: None,
            form_gui: FormGui::default(),
            editing_form: None,
            script_editor: None,
            script_editor_scope: None,
            script_editor_runtime_error: None,
            drawing_editor: None,
            drawing_editor_scope: None,
            bom_editor: None,
            bom_editor_scope: None,
            keyframe_editor: None,
            keyframe_editor_scope: None,
            motion_plan_editor: None,
            motion_plan_editor_scope: None,
            control_requests: control_server::start(cc.egui_ctx.clone()),
            last_pointer: None,
        };
        #[cfg(target_os = "macos")]
        nodecraft_macos::install(cc.egui_ctx.clone());
        if debug_window_setting {
            app.set_debug_window(true);
        }
        app.node_editor.set_cable_routing(app.cable_routing);
        app.node_editor.set_pan_grab_key(nodecraft_node_canvas::canvas::parse_pan_grab_key(
            &app.canvas_pan_shortcut,
        ));
        if let Some(path) = choose_startup_document(initial, startup_recent, default_document()) {
            app.open(path);
        } else {
            app.new_blank();
        }
        app
    }

    /// Forget selected notes that an undo, or an edit in another view, removed.
    fn prune_selected_notes(&mut self) {
        let Some(session) = self.session.as_ref() else { return };
        let notes = &session.document().notes;
        self.selected_notes.retain(|id| notes.iter().any(|note| &note.id == id));
    }

    fn remap_selection(&mut self) {
        self.prune_selected_notes();
        let Some(session) = self.session.as_ref() else { return };
        let document = session.document();
        self.selected_nodes.retain(|id| document.nodes.iter().any(|node| &node.id == id));
        let clear_edit_target = self
            .edit_target
            .as_ref()
            .is_some_and(|id| !document.nodes.iter().any(|node| &node.id == id));
        if self.viewer_breakpoint.as_ref().is_some_and(|id| !self.selected_nodes.contains(id)) {
            self.viewer_breakpoint = None;
        }
        self.selected_connections.retain(|key| {
            document.connections.iter().any(|connection| {
                connection.from == key.from
                    && connection.to == key.to
                    && connection.input == key.input
                    && connection.out == key.out
            })
        });
        if clear_edit_target {
            self.clear_edit_target();
        }
    }

    fn export_document(&mut self) {
        if !self.node_errors.is_empty() {
            self.error = Some(
                "Export refused: the document has failed nodes; partial models are not exported"
                    .to_owned(),
            );
            self.status = "Export failed".to_owned();
            return;
        }
        let Some(session) = &self.session else {
            self.error = Some("No document loaded to export".to_owned());
            self.status = "Export failed".to_owned();
            return;
        };
        let exporter = session
            .document()
            .nodes
            .iter()
            .rev()
            .find(|node| node.node_type == "exporter")
            .map(|node| node.id.clone());
        let Some(exporter) = exporter else {
            self.error = Some("No Export STEP node is connected".to_owned());
            self.status = "Export failed".to_owned();
            return;
        };
        self.viewer_breakpoint = Some(exporter.clone());
        self.status = format!("Exporting via {exporter}…");
        self.evaluate_with_cache_policy(false, true);
    }

    fn non_export_target(document: &GraphDocument, start: Option<&str>) -> Option<String> {
        let mut current = start.map(str::to_owned).or_else(|| {
            document
                .nodes
                .iter()
                .rev()
                .find(|node| node.node_type != "exporter")
                .map(|node| node.id.clone())
        })?;
        let mut seen = HashSet::new();
        while seen.insert(current.clone()) {
            let node = document.nodes.iter().find(|node| node.id == current)?;
            if node.node_type != "exporter" {
                return Some(node.id.clone());
            }
            let link = document
                .connections
                .iter()
                .find(|link| link.to == node.id && link.input == "shape")?;
            current = link.from.clone();
        }
        None
    }

    /// Developer/debug action: force a fresh evaluation and drop every result
    /// cache. Production invalidation must come from the graph content hashes, so
    /// this button is temporary and should not grow a record-cache dependency.
    fn reevaluate_non_export(&mut self) {
        // Re-evaluate bypasses cache lookups instead of freeing every cache.
        // Content hashes already invalidate changed results; dropping large
        // B-rep/mesh maps here only adds deallocation latency and is not needed
        // for a fresh evaluation.
        self.edit_preview = None;
        self.edit_preview_target = None;
        let Some(session) = &self.session else {
            self.error = Some("No document loaded".to_owned());
            self.status = "Re-evaluate failed".to_owned();
            return;
        };
        let Some(target) =
            Self::non_export_target(session.document(), self.viewer_breakpoint.as_deref())
        else {
            self.error = Some("No non-export node to evaluate".to_owned());
            self.status = "Re-evaluate failed".to_owned();
            return;
        };
        self.eval_worker.cancel_active();
        self.finish_remaining_node_activity();
        self.node_errors.clear();
        self.node_error_messages.clear();
        self.node_warnings.clear();
        self.node_reports.clear();
        self.node_editor.set_error_nodes(HashSet::new());
        self.node_editor.set_warning_nodes(HashSet::new());
        self.eval_progress = None;
        // Safe: dirty marks are a hint; the new run's content hashes still
        // catch any branch changed between the cancel and the restart.
        self.pending_dirty.clear();
        self.viewer_breakpoint = Some(target.clone());
        self.error = None;
        self.status = format!("Re-evaluating {target}…");
        self.evaluate_with_cache_policy(true, false);
    }

    /// The primary input a newly-added node should use when inserted downstream
    /// of the selected node. Dataflow nodes (`Maths & List`) auto-connect to
    /// other dataflow nodes; geometry nodes auto-connect to geometry nodes.
    fn primary_geometry_input(node_type: &str) -> Option<&'static str> {
        match node_type {
            "primitive" | "solid" => None,
            "valuelist" | "listop" | "liststep" | "listslice" | "listdispatch" => Some("list"),
            "math" | "listcombine" => Some("a"),
            _ => nodecraft_session::node_descriptor::descriptor(node_type)
                .and_then(|descriptor| descriptor.inputs.first())
                .map(|port| port.name),
        }
    }

    fn primary_output(node_type: &str) -> Option<&'static str> {
        match node_type {
            "exporter" | "time" | "linkedpart" | "groupoutput" => None,
            "sketch" | "spline" | "pattern2d" | "voronoi" | "offsetcurve" | "projectcurve" => {
                Some("sketch")
            }
            "frame" => Some("plane"),
            "populate" => Some("points"),
            "valuelist" | "range" | "listop" | "liststep" | "listslice" | "listcombine" => {
                Some("list")
            }
            "listdispatch" => Some("a"),
            "ik" => Some("j1"),
            "parameters" => Some("width"),
            "math" => Some("value"),
            _ => Some("shape"),
        }
    }

    fn node_primary_output(previous: &GraphNode) -> Option<String> {
        if nodecraft_node_contract::is_script_node(&previous.node_type) {
            return nodecraft_engine::script_rhai::resolve_script_outputs(&previous.values)
                .into_iter()
                .next();
        }
        Self::primary_output(&previous.node_type).map(str::to_owned)
    }

    fn auto_connect_ports(previous: &str, added: &str) -> Option<(&'static str, &'static str)> {
        Some((Self::primary_geometry_input(added)?, Self::primary_output(previous)?))
    }

    /// Build the connection commands for inserting `added_id` off `source`.
    /// Connects `source(source_out) -> added_id(added_in)`, and when the added
    /// node produces the same primary output kind (`added_out == Some(source_out)`),
    /// splices it inline ahead of any existing downstream connections from
    /// If `source` belongs to a visual frame (`document.groups`), return a
    /// [`Command::SetGroup`] that adds `added_id` to that same frame.
    fn inherit_parent_frame_command(
        document: &GraphDocument,
        source: &str,
        added_id: &str,
    ) -> Option<Command> {
        let mut group =
            document.groups.iter().find(|g| g.nodes.iter().any(|m| m == source))?.clone();
        if !group.nodes.iter().any(|m| m == added_id) {
            group.nodes.push(added_id.to_owned());
        }
        Some(Command::SetGroup { group })
    }

    /// `source(source_out)` so inserting a feature like `Fillet` between
    /// `Extrude` and `Transform` rewires `Extrude -> Fillet -> Transform` in one
    /// atomic undoable transaction.
    fn auto_connect_splice_commands(
        document: &GraphDocument,
        source: &str,
        source_out: &str,
        added_id: &str,
        added_in: &str,
        added_out: Option<&str>,
    ) -> Vec<Command> {
        let mut commands = Vec::new();
        commands.push(Command::Connect {
            from: source.to_owned(),
            to: added_id.to_owned(),
            input: added_in.to_owned(),
            out: source_out.to_owned(),
        });
        if let Some(out) = added_out
            && out == source_out
        {
            for link in &document.connections {
                if link.from == source && link.out == source_out {
                    commands.push(Command::Disconnect {
                        from: link.from.clone(),
                        to: link.to.clone(),
                        input: link.input.clone(),
                    });
                    commands.push(Command::Connect {
                        from: added_id.to_owned(),
                        to: link.to.clone(),
                        input: link.input.clone(),
                        out: out.to_owned(),
                    });
                }
            }
        }
        if let Some(group_cmd) = Self::inherit_parent_frame_command(document, source, added_id) {
            commands.push(group_cmd);
        }
        commands
    }

    fn active_eval_binding(&self) -> Option<EvalBinding> {
        let tab = self.tabs.get(self.active_tab)?;
        let meta = self.group_tabs.get(&tab.id)?;
        meta.view.definition_id.as_ref()?;
        if meta.instance_path.is_empty() {
            return None;
        }
        let source_document_id = meta.view.document_id.clone();
        let document = self.documents.session(&source_document_id)?.document().clone();
        let body = self.session.as_ref()?.document().clone();
        Some(EvalBinding {
            source_document_id,
            instance_path: meta.instance_path.clone(),
            prefix: meta.instance_path.join("::"),
            document,
            body,
        })
    }

    fn breadcrumb_entries(&self) -> Vec<BreadcrumbEntry> {
        let Some(tab) = self.tabs.get(self.active_tab) else {
            return Vec::new();
        };
        let mut entries = if let Some(meta) = self.group_tabs.get(&tab.id)
            && !meta.breadcrumb.is_empty()
        {
            meta.breadcrumb.clone()
        } else {
            vec![BreadcrumbEntry { label: self.document_title(tab), definition_id: None }]
        };
        if let Some(editor) = &self.drawing_editor {
            entries
                .push(BreadcrumbEntry { label: editor.display_name.clone(), definition_id: None });
        } else if let Some(editor) = &self.bom_editor {
            entries
                .push(BreadcrumbEntry { label: editor.display_name.clone(), definition_id: None });
        } else if let Some(editor) = &self.keyframe_editor {
            entries
                .push(BreadcrumbEntry { label: editor.display_name.clone(), definition_id: None });
        } else if let Some(editor) = &self.motion_plan_editor {
            entries
                .push(BreadcrumbEntry { label: editor.display_name.clone(), definition_id: None });
        }
        entries
    }

    fn sync_animation_runtime(&mut self) {
        let doc_rev = self.session.as_ref().map_or(0, |s| s.revision());
        let plans = self.viewport.plans();
        let mut plan_sig = plans.len() as u64;
        for p in plans {
            plan_sig = plan_sig.wrapping_mul(0x100000001b3) ^ p.body;
        }
        let sig = (doc_rev, plan_sig);
        if sig != self.anim_scene_sig {
            self.anim_scene_sig = sig;
            let scene = self
                .session
                .as_ref()
                .map(|s| crate::animation::AnimScene::compile(s.document(), plans))
                .unwrap_or_default();
            self.animation.set_scene(scene);
        }
        let frame = self.animation.snapshot();
        if self.physics_sim.is_some() {
            if self.anim_applied_rev != u64::MAX {
                self.anim_applied_rev = u64::MAX;
                self.viewport.set_animation_overrides(std::collections::HashMap::new());
            }
        } else if frame.revision != self.anim_applied_rev {
            self.anim_applied_rev = frame.revision;
            self.viewport.set_animation_overrides(frame.body_overrides.clone());
        }
        self.anim_frame = frame;
    }

    fn show_animation_transport(
        &mut self,
        ctx: &egui::Context,
        viewport_rect: egui::Rect,
        editor_panel: Option<egui::Rect>,
        inspector_rect: egui::Rect,
    ) {
        if self.physics_sim.is_none() && !self.anim_frame.has_animation {
            return;
        }
        let theme = crate::theme::get();
        let left_bound = editor_panel.map_or(viewport_rect.left() + 16.0, |r| r.right() + 16.0);
        let right_bound = (inspector_rect.left() - 16.0).max(left_bound + 240.0);
        let center_x = (left_bound + right_bound) * 0.5;
        let bar_y = viewport_rect.bottom() - 48.0;

        if self.physics_sim.is_some() {
            let mut next_plans: Option<Vec<nodecraft_display::PlanInstance>> = None;
            let mut next_witness: Option<Vec<[f64; 3]>> = None;
            egui::Area::new(egui::Id::new("animation-transport-bar"))
                .order(POPUP_MENU_LAYER_ORDER)
                .pivot(egui::Align2::CENTER_BOTTOM)
                .fixed_pos(egui::pos2(center_x, bar_y))
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(theme.with_alpha(theme.popup, 240))
                        .stroke(egui::Stroke::new(1.0, theme.color(theme.border_strong)))
                        .corner_radius(egui::CornerRadius::same(14))
                        .inner_margin(egui::Margin::symmetric(12, 7))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(8.0, 0.0);
                                let Some(sim) = self.physics_sim.as_mut() else { return };
                                let mut t = sim.current_time as f32;
                                let dur = sim.duration_sec.max(0.1) as f32;
                                let frame_num = (sim.current_time * sim.fps).round() as i64;
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new("|<")
                                                .size(11.0)
                                                .color(theme.color(theme.text)),
                                        )
                                        .fill(theme.color(theme.control))
                                        .corner_radius(egui::CornerRadius::same(6)),
                                    )
                                    .on_hover_text("Reset physics and timeline to 0.00s")
                                    .clicked()
                                    && let Ok(plans) = sim.reset()
                                {
                                    next_plans = Some(plans);
                                    next_witness = Some(Vec::new());
                                }
                                let play_label = if sim.playing { "Pause" } else { "Play" };
                                let play_fill = if sim.playing {
                                    theme.color(theme.accent)
                                } else {
                                    theme.color(theme.control)
                                };
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new(play_label)
                                                .size(11.0)
                                                .strong()
                                                .color(theme.color(theme.text)),
                                        )
                                        .fill(play_fill)
                                        .corner_radius(egui::CornerRadius::same(6)),
                                    )
                                    .on_hover_text("Play / Pause deterministic physics simulation")
                                    .clicked()
                                {
                                    sim.playing = !sim.playing;
                                    if sim.playing {
                                        ctx.request_repaint();
                                    }
                                }
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new("Step")
                                                .size(11.0)
                                                .color(theme.color(theme.text)),
                                        )
                                        .fill(theme.color(theme.control))
                                        .corner_radius(egui::CornerRadius::same(6)),
                                    )
                                    .on_hover_text("Pause and step forward one frame")
                                    .clicked()
                                {
                                    next_plans = Some(sim.step_one_frame());
                                }
                                let slider_w =
                                    (right_bound - left_bound - 460.0).clamp(90.0, 220.0);
                                ui.spacing_mut().slider_width = slider_w;
                                let slider = ui.add(
                                    egui::Slider::new(&mut t, 0.0..=dur)
                                        .show_value(false)
                                        .trailing_fill(true),
                                );
                                if slider.dragged() {
                                    sim.playing = false;
                                }
                                if slider.changed() {
                                    sim.playing = false;
                                    next_plans = Some(sim.seek_to_time(f64::from(t)));
                                }
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{:.2}s / {:.1}s  F{}",
                                        sim.current_time, sim.duration_sec, frame_num
                                    ))
                                    .monospace()
                                    .size(11.0)
                                    .color(theme.color(theme.text)),
                                );
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new(sim.loop_mode.label())
                                                .size(10.5)
                                                .color(theme.color(theme.muted)),
                                        )
                                        .fill(theme.color(theme.control))
                                        .corner_radius(egui::CornerRadius::same(6)),
                                    )
                                    .on_hover_text("Cycle playback loop mode")
                                    .clicked()
                                {
                                    sim.cycle_loop_mode();
                                }
                                let speed_label = if (sim.speed - 0.25).abs() < 0.01 {
                                    "0.25x".to_owned()
                                } else if (sim.speed - 0.5).abs() < 0.01 {
                                    "0.5x".to_owned()
                                } else if (sim.speed - 1.0).abs() < 0.01 {
                                    "1.0x".to_owned()
                                } else if (sim.speed - 2.0).abs() < 0.01 {
                                    "2.0x".to_owned()
                                } else {
                                    format!("{:.2}x", sim.speed)
                                };
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new(speed_label)
                                                .size(10.5)
                                                .color(theme.color(theme.muted)),
                                        )
                                        .fill(theme.color(theme.control))
                                        .corner_radius(egui::CornerRadius::same(6)),
                                    )
                                    .on_hover_text("Cycle playback speed (0.25x / 0.5x / 1x / 2x)")
                                    .clicked()
                                {
                                    sim.cycle_speed();
                                }
                                ui.label(
                                    egui::RichText::new("PHYS")
                                        .monospace()
                                        .size(10.0)
                                        .strong()
                                        .color(theme.color(theme.accent)),
                                )
                                .on_hover_text("Rapier deterministic physics + cached scrubbing");
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new("Check Motion")
                                                .size(10.5)
                                                .color(theme.color(theme.text)),
                                        )
                                        .fill(theme.color(theme.control))
                                        .corner_radius(egui::CornerRadius::same(6)),
                                    )
                                    .on_hover_text("Run kinematic collision sweep")
                                    .clicked()
                                {
                                    sim.run_collision_sweep();
                                    next_witness = Some(sim.witness_points_mm.clone());
                                }
                                if let Some((ok, msg)) = &sim.goal_status {
                                    let color = if *ok {
                                        egui::Color32::from_rgb(74, 222, 128)
                                    } else {
                                        egui::Color32::from_rgb(248, 113, 113)
                                    };
                                    ui.label(egui::RichText::new(msg).size(10.5).color(color));
                                }
                                if let Some((ok, msg)) = &sim.sweep_status {
                                    let color = if *ok {
                                        egui::Color32::from_rgb(74, 222, 128)
                                    } else {
                                        egui::Color32::from_rgb(248, 113, 113)
                                    };
                                    ui.label(egui::RichText::new(msg).size(10.5).color(color));
                                }
                            });
                        });
                });
            if let Some(plans) = next_plans {
                self.viewport.set_plans(plans);
                if let Some(sim) = self.physics_sim.as_ref() {
                    let (trail, tgt) = sim.current_trail_and_target();
                    self.viewport.set_trail(trail, tgt);
                }
            }
            if let Some(pts) = next_witness {
                self.viewport.set_witness_points(pts);
            }
            return;
        }

        let frame = &self.anim_frame;
        let mut t = frame.time_sec as f32;
        let dur = frame.duration_sec.max(0.1) as f32;
        let frame_num = (frame.time_sec * frame.fps).floor() as i64;

        let mut do_reset = false;
        let mut do_toggle = false;
        let mut seek_to = None;
        let mut next_loop = None;
        let mut next_speed = None;

        egui::Area::new(egui::Id::new("animation-transport-bar"))
            .order(POPUP_MENU_LAYER_ORDER)
            .pivot(egui::Align2::CENTER_BOTTOM)
            .fixed_pos(egui::pos2(center_x, bar_y))
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(theme.with_alpha(theme.popup, 240))
                    .stroke(egui::Stroke::new(1.0, theme.color(theme.border_strong)))
                    .corner_radius(egui::CornerRadius::same(14))
                    .inner_margin(egui::Margin::symmetric(12, 7))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(8.0, 0.0);
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new("|<")
                                            .size(11.0)
                                            .color(theme.color(theme.text)),
                                    )
                                    .fill(theme.color(theme.control))
                                    .corner_radius(egui::CornerRadius::same(6)),
                                )
                                .on_hover_text("Reset timeline to 0.00s")
                                .clicked()
                            {
                                do_reset = true;
                            }
                            let play_label = if frame.playing { "Pause" } else { "Play" };
                            let play_fill = if frame.playing {
                                theme.color(theme.accent)
                            } else {
                                theme.color(theme.control)
                            };
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new(play_label)
                                            .size(11.0)
                                            .strong()
                                            .color(theme.color(theme.text)),
                                    )
                                    .fill(play_fill)
                                    .corner_radius(egui::CornerRadius::same(6)),
                                )
                                .on_hover_text("Play / Pause realtime scene-graph animation")
                                .clicked()
                            {
                                do_toggle = true;
                            }
                            let slider_w = (right_bound - left_bound - 340.0).clamp(110.0, 260.0);
                            ui.spacing_mut().slider_width = slider_w;
                            let slider = ui.add(
                                egui::Slider::new(&mut t, 0.0..=dur)
                                    .show_value(false)
                                    .trailing_fill(true),
                            );
                            if slider.changed() {
                                seek_to = Some(f64::from(t));
                            }
                            ui.label(
                                egui::RichText::new(format!(
                                    "{:.2}s / {:.1}s  F{}",
                                    frame.time_sec, frame.duration_sec, frame_num
                                ))
                                .monospace()
                                .size(11.0)
                                .color(theme.color(theme.text)),
                            );
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new(frame.loop_mode.label())
                                            .size(10.5)
                                            .color(theme.color(theme.muted)),
                                    )
                                    .fill(theme.color(theme.control))
                                    .corner_radius(egui::CornerRadius::same(6)),
                                )
                                .on_hover_text("Cycle playback loop mode")
                                .clicked()
                            {
                                next_loop = Some(frame.loop_mode.next());
                            }
                            let speed_label = format!("{:.1}x", frame.speed);
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new(speed_label)
                                            .size(10.5)
                                            .color(theme.color(theme.muted)),
                                    )
                                    .fill(theme.color(theme.control))
                                    .corner_radius(egui::CornerRadius::same(6)),
                                )
                                .on_hover_text("Cycle playback speed (0.5x / 1x / 2x)")
                                .clicked()
                            {
                                next_speed = Some(if (frame.speed - 0.5).abs() < 0.05 {
                                    1.0
                                } else if (frame.speed - 1.0).abs() < 0.05 {
                                    2.0
                                } else {
                                    0.5
                                });
                            }
                            let rt_badge = if frame.playing && frame.actual_hz > 1.0 {
                                format!("RT {:.0}Hz", frame.actual_hz)
                            } else {
                                "RT".to_owned()
                            };
                            ui.label(
                                egui::RichText::new(rt_badge)
                                    .monospace()
                                    .size(10.0)
                                    .color(theme.color(theme.accent)),
                            );
                        });
                    });
            });

        if do_reset {
            self.animation.reset();
        }
        if do_toggle {
            self.animation.toggle_play();
        }
        if let Some(target) = seek_to {
            self.animation.seek(target);
        }
        if let Some(mode) = next_loop {
            self.animation.set_loop_mode(mode);
        }
        if let Some(s) = next_speed {
            self.animation.set_speed(s);
        }
    }

    fn show_breadcrumb(&mut self, ctx: &egui::Context, panel: egui::Rect) {
        let entries = self.breadcrumb_entries();
        if entries.is_empty() {
            return;
        }
        let theme = crate::theme::get();
        let font = egui::FontId::proportional(12.0);
        let text = theme.color(theme.text);
        let muted = theme.color(theme.muted);
        let hover_fill = theme.with_alpha(theme.control, 225);
        let mut clicked = None;
        let clip_right = (panel.max.x - 16.0).max(panel.min.x + 16.0);
        let fade_start = clip_right - nodecraft_node_canvas::canvas::ELISION_FADE_WIDTH;
        let max_bar_width = (clip_right - (panel.min.x + 16.0)).max(0.0);
        let area = egui::Area::new(egui::Id::new("node-editor-breadcrumb"))
            .order(BREADCRUMB_LAYER_ORDER)
            .fixed_pos(panel.min + egui::vec2(16.0, 7.0))
            .interactable(true)
            .show(ctx, |ui| {
                ui.set_max_width(max_bar_width);
                ui.set_clip_rect(egui::Rect::from_min_max(
                    egui::pos2(panel.min.x + 16.0, panel.min.y),
                    egui::pos2(clip_right, panel.min.y + 36.0),
                ));
                ui.spacing_mut().item_spacing = egui::vec2(0.0, 0.0);
                ui.horizontal(|ui| {
                    let title_width = ui
                        .painter()
                        .layout_no_wrap("NODE EDITOR".to_owned(), font.clone(), text)
                        .size()
                        .x;
                    let (title_rect, _) =
                        ui.allocate_exact_size(egui::vec2(title_width, 22.0), egui::Sense::hover());
                    nodecraft_node_canvas::canvas::paint_elided_text(
                        ui.painter(),
                        title_rect.left_center(),
                        "NODE EDITOR",
                        font.clone(),
                        text,
                        clip_right,
                        nodecraft_node_canvas::canvas::ELISION_FADE_WIDTH,
                    );
                    for (index, entry) in entries.iter().enumerate() {
                        if ui.cursor().min.x >= clip_right {
                            break;
                        }
                        let (chevron_rect, _) =
                            ui.allocate_exact_size(egui::vec2(14.0, 22.0), egui::Sense::hover());
                        let centre = chevron_rect.center();
                        let chevron_alpha = nodecraft_node_canvas::canvas::elision_alpha(
                            centre.x, fade_start, clip_right,
                        );
                        if chevron_alpha > 0.01 {
                            let stroke =
                                egui::Stroke::new(1.4, muted.gamma_multiply(chevron_alpha));
                            ui.painter().line_segment(
                                [
                                    egui::pos2(centre.x - 3.0, centre.y - 4.0),
                                    egui::pos2(centre.x + 1.5, centre.y),
                                ],
                                stroke,
                            );
                            ui.painter().line_segment(
                                [
                                    egui::pos2(centre.x + 1.5, centre.y),
                                    egui::pos2(centre.x - 3.0, centre.y + 4.0),
                                ],
                                stroke,
                            );
                        }
                        if ui.cursor().min.x >= clip_right {
                            break;
                        }
                        let full_width = ui
                            .painter()
                            .layout_no_wrap(entry.label.clone(), font.clone(), text)
                            .size()
                            .x
                            + 14.0;
                        let avail = (clip_right - ui.cursor().min.x).max(0.0);
                        let visible_width = full_width.min(avail);
                        let (rect, response) = ui.allocate_exact_size(
                            egui::vec2(visible_width, 22.0),
                            egui::Sense::click(),
                        );
                        if response.hovered() {
                            ui.painter().add(nodecraft_node_canvas::squircle::shape(
                                rect,
                                8.0,
                                hover_fill,
                                egui::Stroke::NONE,
                            ));
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        let text_left = egui::pos2(rect.min.x + 7.0, rect.center().y);
                        nodecraft_node_canvas::canvas::paint_elided_text(
                            ui.painter(),
                            text_left,
                            &entry.label,
                            font.clone(),
                            text,
                            clip_right,
                            nodecraft_node_canvas::canvas::ELISION_FADE_WIDTH,
                        );
                        if response.clicked() {
                            clicked = Some(index);
                        }
                    }
                });
            });
        // Clicking the node canvas promotes `node-editor` within `Order::Foreground`;
        // keep the breadcrumb above the canvas while staying below `Order::Tooltip`
        // menus and popups.
        ctx.move_to_top(area.response.layer_id);
        if let Some(index) = clicked {
            self.navigate_breadcrumb(index);
        }
    }

    fn navigate_breadcrumb(&mut self, index: usize) {
        let Some(tab) = self.tabs.get(self.active_tab).cloned() else {
            return;
        };
        if self.drawing_editor.is_some()
            || self.bom_editor.is_some()
            || self.keyframe_editor.is_some()
            || self.motion_plan_editor.is_some()
        {
            let entries = self.breadcrumb_entries();
            if index + 1 >= entries.len() {
                return;
            }
            self.close_drawing_editor();
            self.close_bom_editor();
            self.close_keyframe_editor();
            self.close_motion_plan_editor();
            self.egui_ctx.request_repaint();
            // If we were inside a group tab and clicked an ancestor of that group,
            // fall through to navigate the group breadcrumb too.
            if self.group_tabs.get(&tab.id).is_none_or(|meta| index + 1 >= meta.breadcrumb.len()) {
                return;
            }
        }
        let Some(meta) = self.group_tabs.get(&tab.id).cloned() else {
            return;
        };
        if index + 1 >= meta.breadcrumb.len() {
            return;
        }
        let Some(entry) = meta.breadcrumb.get(index).cloned() else {
            return;
        };
        let source_document_id = meta.view.document_id.clone();
        if let Some(definition_id) = entry.definition_id {
            self.navigate_definition_view(
                &source_document_id,
                &definition_id,
                meta.breadcrumb[..=index].to_vec(),
            );
        } else {
            self.navigate_root_view(&source_document_id);
        }
    }

    fn navigate_root_view(&mut self, source_document_id: &str) {
        let Some(parent) = self.documents.session(source_document_id).cloned() else {
            return;
        };
        let Some(tab) = self.tabs.get(self.active_tab).cloned() else {
            return;
        };
        let path = self.documents.path(source_document_id).map(Path::to_path_buf);
        self.group_tabs.remove(&tab.id);
        self.documents.remove(&tab.document_id);
        self.install_session(Some(parent));
        self.active_session_revision = self.session.as_ref().map_or(0, Session::revision);
        if let Some(current) = self.tabs.get_mut(self.active_tab) {
            current.document_id = source_document_id.to_owned();
            current.session_generation = self.session_generation;
            current.path = path.clone();
            current.mesh = None;
            current.selected_nodes.clear();
            current.selected_notes.clear();
            current.selected_connections.clear();
            current.edit_target = None;
            current.viewer_breakpoint = None;
        }
        self.path = path;
        self.selected_nodes.clear();
        self.selected_notes.clear();
        self.selected_connections.clear();
        self.edit_target = None;
        self.viewer_breakpoint = None;
        self.mesh = None;
        self.node_editor.reset_view();
        self.publish_active_document();
        self.evaluate();
    }

    fn navigate_definition_view(
        &mut self,
        source_document_id: &str,
        definition_id: &str,
        breadcrumb: Vec<BreadcrumbEntry>,
    ) {
        let Some(parent) = self.documents.session(source_document_id) else {
            return;
        };
        let Some(definition) = parent.document().definition(definition_id).cloned() else {
            return;
        };
        let definitions = parent.document().definitions.clone();
        let Some(tab) = self.tabs.get(self.active_tab).cloned() else {
            return;
        };
        let projection = GraphDocument {
            schema_version: 1,
            id: format!("{definition_id}::graph"),
            root: nodecraft_graph_definition(&definition),
            definitions,
            ingested_sources: Vec::new(),
        };
        if let Some(meta) = self.group_tabs.get_mut(&tab.id) {
            meta.view =
                ViewKey::definition(source_document_id.to_owned(), definition_id.to_owned());
            meta.instance_path.truncate(breadcrumb.len().saturating_sub(1));
            meta.breadcrumb = breadcrumb;
            meta.group_id.clear();
        }
        self.documents.remove(&tab.document_id);
        self.install_session(Some(Session::new(projection)));
        self.active_session_revision = self.session.as_ref().map_or(0, Session::revision);
        if let Some(current) = self.tabs.get_mut(self.active_tab) {
            current.session_generation = self.session_generation;
            current.path = None;
            current.mesh = None;
            current.selected_nodes.clear();
            current.selected_notes.clear();
            current.selected_connections.clear();
            current.edit_target = None;
            current.viewer_breakpoint = None;
        }
        self.path = None;
        self.selected_nodes.clear();
        self.selected_notes.clear();
        self.selected_connections.clear();
        self.edit_target = None;
        self.viewer_breakpoint = None;
        self.mesh = None;
        self.node_editor.reset_view();
        self.evaluate();
    }

    fn add_definition_removals(
        &self,
        mut commands: Vec<Command>,
        removed_nodes: &HashSet<String>,
    ) -> (Vec<Command>, BTreeSet<String>) {
        if self.active_definition_view().is_some() {
            return (commands, BTreeSet::new());
        }
        let Some(document) = self.session.as_ref().map(Session::document) else {
            return (commands, BTreeSet::new());
        };
        let removed = cascade_removed_definitions(document, removed_nodes);
        for id in &removed {
            commands.push(Command::RemoveDefinition { id: id.clone() });
        }
        (commands, removed)
    }

    fn close_tabs_for_removed_definitions(&mut self, removed: &BTreeSet<String>) {
        if removed.is_empty() {
            return;
        }
        loop {
            let index = self.tabs.iter().position(|tab| {
                self.group_tabs.get(&tab.id).is_some_and(|meta| {
                    meta.view.definition_id.as_deref().is_some_and(|id| removed.contains(id))
                })
            });
            let Some(index) = index else { break };
            self.close_tab(index);
        }
    }

    /// Definition ids and names visible from the active view. Definition tabs
    /// render a projection with an empty table, so uniqueness must come from the
    /// parent document.
    fn definition_registry(&self) -> (BTreeSet<String>, BTreeSet<String>) {
        let document = if let Some((source_document_id, _)) = self.active_definition_view() {
            self.documents.session(&source_document_id).map(Session::document)
        } else {
            self.session.as_ref().map(Session::document)
        };
        let mut ids = BTreeSet::new();
        let mut names = BTreeSet::new();
        if let Some(document) = document {
            ids.insert(document.root.id.clone());
            for definition in &document.definitions {
                ids.insert(definition.id.clone());
                names.insert(definition.name.clone());
            }
        }
        (ids, names)
    }

    /// Initial vertical layout for a new graph's interface markers. The node
    /// canvas fits to content on first entry, so keeping the two markers in one
    /// column spans them across the available editor height.
    fn new_graph_port_positions(workspace: egui::Rect) -> ((f64, f64), (f64, f64)) {
        let panel_height = f64::from(workspace.height().max(480.0));
        let half_span = (panel_height * 0.22).clamp(160.0, 320.0);
        let x = 0.0;
        ((x, -half_span), (x, half_span))
    }

    fn auto_connect_position(
        source_x: f64,
        source_y: f64,
        source_width: f32,
        added_width: f32,
    ) -> (f64, f64) {
        const VERTICAL_GAP: f32 = 56.0;
        (
            source_x + f64::from(source_width - added_width) * 0.5,
            source_y + f64::from(NODE_HEIGHT + VERTICAL_GAP),
        )
    }

    fn cable_intersects_rect(path: &[egui::Pos2], rect: egui::Rect, padding: f32) -> bool {
        let rect = rect.expand(padding);
        path.windows(2).any(|pair| rect.intersects(egui::Rect::from_two_pos(pair[0], pair[1])))
    }

    /// A free node goes below every existing node, in the first free slot of
    /// that bottom band, so repeated additions do not pile up.
    fn free_node_placement(document: &GraphDocument, node: &GraphNode) -> (f64, f64) {
        if document.nodes.is_empty() {
            return (0.0, 0.0);
        }
        let extent = node_extent(node);
        let bounds = document.nodes.iter().map(|existing| {
            let extent = node_extent(existing);
            extent.padded_rect(existing.x, existing.y)
        });
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for rect in bounds {
            min_x = min_x.min(f64::from(rect.min.x));
            max_x = max_x.max(f64::from(rect.max.x));
            max_y = max_y.max(f64::from(rect.max.y));
        }
        let gap = 48.0;
        let step_x = f64::from(extent.width) + gap;
        let step_y = f64::from(extent.height) + gap;
        let center_x = (min_x + max_x) * 0.5 - f64::from(extent.width) * 0.5;
        let mut y = max_y + gap;
        for _ in 0..64 {
            // Start under the middle of the existing tree and fill outward left
            // and right before moving to the next row.
            for offset in 0..64 {
                let side = if offset == 0 {
                    0.0
                } else {
                    let magnitude = ((offset + 1) / 2) as f64;
                    if offset % 2 == 1 { magnitude } else { -magnitude }
                };
                let x = center_x + side * step_x;
                let candidate = extent.padded_rect(x, y);
                let clear = !document.nodes.iter().any(|existing| {
                    let rect = node_extent(existing).padded_rect(existing.x, existing.y);
                    candidate.intersects(rect)
                });
                if clear {
                    return (x, y);
                }
            }
            y += step_y;
        }
        (center_x, max_y + gap)
    }

    fn auto_connect_placement(
        document: &GraphDocument,
        added: &GraphNode,
        source: &str,
        initial: (f64, f64),
        _cable_routing: CableRouting,
    ) -> (f64, f64, Vec<(String, f64, f64)>) {
        const VERTICAL_GAP: f64 = 56.0;
        let added_extent = node_extent(added);
        let node_rect = |node: &GraphNode, positions: &HashMap<String, (f64, f64)>| {
            let (px, py) = positions.get(&node.id).copied().unwrap_or((node.x, node.y));
            node_extent(node).padded_rect(px, py)
        };
        let downstream_of = |roots: &[String]| -> HashSet<String> {
            let mut set = HashSet::new();
            let mut stack: Vec<String> = roots.to_vec();
            while let Some(current) = stack.pop() {
                if current == source || !set.insert(current.clone()) {
                    continue;
                }
                for link in document.connections.iter().filter(|link| link.from == current) {
                    stack.push(link.to.clone());
                }
            }
            set
        };

        let mut positions: HashMap<String, (f64, f64)> =
            document.nodes.iter().map(|node| (node.id.clone(), (node.x, node.y))).collect();
        let mut moved: std::collections::BTreeMap<String, (f64, f64)> =
            std::collections::BTreeMap::new();
        let (x, y) = initial;
        let added_bottom_with_gap = y + f64::from(NODE_HEIGHT) + VERTICAL_GAP;

        // 1. Push any existing downstream nodes of `source` straight down so the
        //    newly inserted node sits cleanly inline above them.
        let direct_children: Vec<String> = document
            .connections
            .iter()
            .filter(|link| link.from == source && link.to != source)
            .map(|link| link.to.clone())
            .collect();
        if !direct_children.is_empty() {
            let downstream = downstream_of(&direct_children);
            if let Some(min_y) = downstream
                .iter()
                .filter_map(|id| positions.get(id).map(|(_, py)| *py))
                .reduce(f64::min)
                && min_y < added_bottom_with_gap
            {
                let delta_y = added_bottom_with_gap - min_y;
                for id in &downstream {
                    if let Some((px, py)) = positions.get_mut(id) {
                        *py += delta_y;
                        moved.insert(id.clone(), (*px, *py));
                    }
                }
            }
        }

        // 2. Cascade downward for any close/overlapping nodes (either blocked by
        //    the newly inserted node or collided with by a node we just pushed down).
        let added_rect = added_extent.padded_rect(x, y);
        for _ in 0..32 {
            // Find the topmost un-cleared overlap against `added` or any moved node.
            let mut push: Option<(String, f64)> = None;
            for node in &document.nodes {
                if node.id == source || node.id == added.id {
                    continue;
                }
                let rect = node_rect(node, &positions);
                let mut required_delta = 0.0_f64;
                if rect.intersects(added_rect) {
                    let target_y = added_bottom_with_gap;
                    let cur_y = positions.get(&node.id).map_or(node.y, |(_, py)| *py);
                    required_delta = required_delta.max(target_y - cur_y);
                }
                for (moved_id, &(mx, my)) in &moved {
                    if moved_id == &node.id {
                        continue;
                    }
                    let Some(moved_node) = document.nodes.iter().find(|n| &n.id == moved_id) else {
                        continue;
                    };
                    let moved_rect = node_extent(moved_node).padded_rect(mx, my);
                    if rect.intersects(moved_rect) && node.y >= moved_node.y {
                        let cur_y = positions.get(&node.id).map_or(node.y, |(_, py)| *py);
                        let target_y = my + f64::from(NODE_HEIGHT) + VERTICAL_GAP;
                        required_delta = required_delta.max(target_y - cur_y);
                    }
                }
                if required_delta > 0.5 {
                    match &push {
                        Some((_, best_delta)) if required_delta <= *best_delta => {}
                        _ => push = Some((node.id.clone(), required_delta)),
                    }
                }
            }
            let Some((blocker_id, delta_y)) = push else {
                break;
            };
            let branch = downstream_of(std::slice::from_ref(&blocker_id));
            for id in &branch {
                if let Some((px, py)) = positions.get_mut(id) {
                    *py += delta_y;
                    moved.insert(id.clone(), (*px, *py));
                }
            }
        }

        (x, y, moved.into_iter().map(|(id, (px, py))| (id, px, py)).collect())
    }

    /// Apply edits made on a graph-owner inspector while viewing its body.
    /// Only value edits (not actions or port-count rewrites) are routed to the
    /// owning document; source ownership stays with the parent tab.
    /// Drain finished hash/ingest/watcher work. The UI thread never blocks on a
    /// source file; while a request is outstanding the frame loop keeps polling.
    fn poll_source_service(&mut self, ctx: &egui::Context) {
        while let Some(event) = self.source_service.try_recv() {
            if event.request_id() != 0 {
                self.source_pending = self.source_pending.saturating_sub(1);
            }
            match event {
                source_service::Event::Ingested { document_id, node_id, record, .. } => {
                    self.apply_ingested_record(&document_id, &node_id, record)
                }
                source_service::Event::Hashed {
                    document_id,
                    node_id,
                    content_hash,
                    purpose,
                    ..
                } => self.apply_source_hash(&document_id, &node_id, content_hash, purpose),
                source_service::Event::Watched { document_id, node_id, content_hash } => {
                    self.apply_watched_source(&document_id, &node_id, content_hash)
                }
                source_service::Event::CopySaved { document_id, node_id, path, .. } => {
                    self.apply_saved_import_copy(&document_id, &node_id, &path)
                }
                source_service::Event::Failed { document_id, node_id, action, error, .. } => {
                    self.source_checks.remove(&(document_id, node_id.clone()));
                    self.status = format!("Source {} failed for {node_id}", action.as_str());
                    self.error = Some(error);
                }
            }
        }
        if self.source_pending > 0 {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
    }

    fn active_document_id(&self) -> Option<String> {
        self.tabs
            .get(self.active_tab)
            .map(|tab| tab.document_id.clone())
            .or_else(|| Some(self.session.as_ref()?.document().id.clone()))
    }

    /// Store one ingested record and point the importer at it, on whichever
    /// session owns the document.
    fn apply_ingested_record(
        &mut self,
        document_id: &str,
        node_id: &str,
        record: nodecraft_protocol::IngestRecord,
    ) {
        let hash = record.content_hash.clone();
        let commands = [
            Command::SetValue {
                node: node_id.to_owned(),
                field: "ingestHash".to_owned(),
                value: serde_json::Value::String(hash.clone()),
            },
            Command::SetValue {
                node: node_id.to_owned(),
                field: "contentHash".to_owned(),
                value: serde_json::Value::String(hash.clone()),
            },
        ];
        let active =
            self.tabs.get(self.active_tab).is_some_and(|tab| tab.document_id == document_id);
        if active {
            let Some(mut session) = self.session.clone() else { return };
            set_session_source_hashes(&self.source_changes, &mut session);
            session.add_ingest_record(record);
            let _ = session.apply_commands(&commands);
            self.active_session_revision = session.revision();
            self.session = Some(session);
            self.publish_active_document();
        } else if let Some(mut session) = self.documents.session(document_id).cloned() {
            set_session_source_hashes(&self.source_changes, &mut session);
            session.add_ingest_record(record);
            let _ = session.apply_commands(&commands);
            let _ = self.documents.set_session(document_id, session);
        }
        let key = (document_id.to_owned(), node_id.to_owned());
        self.source_changes.reloaded(document_id, node_id, &hash);
        if self.reload_after_ingest.remove(&key) {
            self.evaluate_with_cache_policy(false, false);
        }
        self.sync_source_watches();
        self.egui_ctx.request_repaint();
    }

    fn node_ingest_enabled(&self, node_id: &str) -> bool {
        self.document_importer(node_id).is_some_and(|node| {
            nodecraft_node_contract::resolve_bool("stepimporter", &node.values, "ingest")
                .unwrap_or(false)
        })
    }

    fn node_watch_enabled(&self, node_id: &str) -> bool {
        self.document_importer(node_id).is_some_and(|node| {
            nodecraft_node_contract::resolve_bool("stepimporter", &node.values, "watch")
                .unwrap_or(false)
        })
    }

    /// Replace the app-wide watch set with the active document's watch-on
    /// importers. Replacing unregisters paths from a previously active tab.
    fn sync_source_watches(&mut self) {
        let Some(session) = &self.session else {
            self.source_service.set_watches(Vec::new());
            return;
        };
        let Some(document_id) = self.active_document_id() else {
            self.source_service.set_watches(Vec::new());
            return;
        };
        let directory = self.active_document_directory();
        let targets: Vec<source_service::WatchTarget> = session
            .document()
            .nodes
            .iter()
            .filter(|node| nodecraft_node_contract::import_source_node(&node.node_type))
            .filter(|node| {
                nodecraft_node_contract::resolve_bool("stepimporter", &node.values, "watch")
                    .unwrap_or(false)
            })
            .filter_map(|node| {
                let path =
                    nodecraft_engine::import_io::primary_path(&node.values, directory.as_deref())?;
                // A missing original with Auto-reload on still watches its
                // parent folder: the watcher registers directories, so the file
                // reappearing is enough to reload without a per-frame stat.
                if !path.is_file() && !path.parent().is_some_and(std::path::Path::is_dir) {
                    return None;
                }
                let content_hash =
                    self.source_changes.hash(&document_id, &node.id).map(str::to_owned).or_else(
                        || {
                            node.values
                                .get("ingestHash")
                                .and_then(serde_json::Value::as_str)
                                .map(str::to_owned)
                        },
                    );
                Some(source_service::WatchTarget {
                    document_id: document_id.clone(),
                    node_id: node.id.clone(),
                    path,
                    content_hash,
                })
            })
            .collect();
        self.source_service.set_watches(targets);
    }

    /// A watcher found stable new bytes. This is a normal edit: re-import on
    /// the normal evaluation path, never moving the camera.
    fn apply_watched_source(&mut self, document_id: &str, node_id: &str, content_hash: String) {
        if self.active_document_id().as_deref() != Some(document_id) {
            return;
        }
        self.source_changes.reloaded(document_id, node_id, &content_hash);
        if self.node_ingest_enabled(node_id) {
            self.reload_after_ingest.insert((document_id.to_owned(), node_id.to_owned()));
            self.request_ingest_for_node(node_id);
        } else {
            self.evaluate_with_cache_policy(false, false);
        }
        self.refresh_diagnostics();
        self.egui_ctx.request_repaint();
    }

    fn source_key(&self, node_id: &str) -> Option<(String, String)> {
        self.active_document_id().map(|document_id| (document_id, node_id.to_owned()))
    }

    /// Re-check every importer in the active document. Called on open, tab
    /// activation and window focus, never per frame.
    fn check_importer_sources(&mut self) {
        let Some(document_id) = self.active_document_id() else { return };
        let Some(session) = &self.session else { return };
        let directory = self.active_document_directory();
        let importers: Vec<GraphNode> = session
            .document()
            .nodes
            .iter()
            .filter(|node| nodecraft_node_contract::import_source_node(&node.node_type))
            .cloned()
            .collect();
        for node in importers {
            self.check_importer_source_in(&document_id, &node, directory.as_deref());
        }
    }

    fn check_importer_source(&mut self, node_id: &str) {
        let Some(document_id) = self.active_document_id() else { return };
        let Some(node) = self.document_importer(node_id) else { return };
        let directory = self.active_document_directory();
        self.check_importer_source_in(&document_id, &node, directory.as_deref());
    }

    fn check_importer_source_in(
        &mut self,
        document_id: &str,
        node: &GraphNode,
        directory: Option<&Path>,
    ) {
        let key = (document_id.to_owned(), node.id.clone());
        if self.source_checks.contains(&key) {
            return;
        }
        let Some(path) = nodecraft_engine::import_io::primary_path(&node.values, directory) else {
            return;
        };
        if !path.is_file() {
            return;
        }
        // A persisted ingestHash is the last content this document actually
        // imported, so the first check after opening does not report a change.
        if !self.source_changes.has_baseline(document_id, &node.id)
            && let Some(hash) = node
                .values
                .get("ingestHash")
                .and_then(serde_json::Value::as_str)
                .filter(|hash| !hash.is_empty())
        {
            self.source_changes.seed(document_id, &node.id, hash);
        }
        self.source_checks.insert(key);
        self.source_pending = self.source_pending.saturating_add(1);
        self.source_service.hash(document_id, &node.id, &path);
    }

    fn apply_source_hash(
        &mut self,
        document_id: &str,
        node_id: &str,
        content_hash: String,
        purpose: source_service::HashPurpose,
    ) {
        let key = (document_id.to_owned(), node_id.to_owned());
        self.source_checks.remove(&key);
        if purpose == source_service::HashPurpose::Check {
            let differs = self.source_changes.observe(document_id, node_id, &content_hash);
            if differs && self.node_watch_enabled(node_id) {
                self.apply_watched_source(document_id, node_id, content_hash);
                return;
            }
            self.refresh_diagnostics();
            self.sync_source_watches();
            self.egui_ctx.request_repaint();
            return;
        }
        self.source_changes.reloaded(document_id, node_id, &content_hash);
        if self.node_ingest_enabled(node_id) {
            self.reload_after_ingest.insert(key);
            self.request_ingest_for_node(node_id);
        } else {
            self.evaluate_with_cache_policy(false, false);
        }
        self.egui_ctx.request_repaint();
    }

    /// Explicit Reload: force a fresh hash even when size/mtime look unchanged.
    fn reload_importer_source(&mut self, node_id: &str) {
        let Some(node) = self.document_importer(node_id) else { return };
        let directory = self.active_document_directory();
        let Some(path) =
            nodecraft_engine::import_io::primary_path(&node.values, directory.as_deref())
        else {
            return;
        };
        if !path.is_file() {
            self.error = Some(format!("Source file is missing: {}", path.display()));
            return;
        }
        let Some(document_id) = self.active_document_id() else { return };
        self.source_pending = self.source_pending.saturating_add(1);
        self.source_service.hash_reload(&document_id, node_id, &path);
        self.egui_ctx.request_repaint_after(std::time::Duration::from_millis(50));
    }

    fn document_importer(&self, node_id: &str) -> Option<GraphNode> {
        self.session.as_ref()?.document().nodes.iter().find(|node| node.id == node_id).cloned()
    }

    fn request_ingest_for_node(&mut self, node_id: &str) {
        let Some(node) = self.document_importer(node_id) else { return };
        let Some(document_id) = self.active_document_id() else { return };
        let directory = self.active_document_directory();
        let Some(path) =
            nodecraft_engine::import_io::primary_path(&node.values, directory.as_deref())
        else {
            return;
        };
        if !path.is_file() {
            self.status = format!("Cannot embed {}: file is missing", path.display());
            return;
        }
        self.source_pending = self.source_pending.saturating_add(1);
        self.source_service.ingest(&document_id, node_id, &path);
        self.egui_ctx.request_repaint_after(std::time::Duration::from_millis(50));
    }

    fn request_ingest_if_enabled(&mut self, node_id: &str) {
        let Some(node) = self.document_importer(node_id) else { return };
        if nodecraft_node_contract::resolve_bool("stepimporter", &node.values, "ingest")
            .unwrap_or(false)
        {
            self.request_ingest_for_node(node_id);
        }
    }

    fn handle_ingest_toggle(&mut self, node_id: &str, enabled: bool) {
        if enabled {
            self.request_ingest_for_node(node_id);
        } else {
            let _ = self.apply_commands(
                &[Command::SetValue {
                    node: node_id.to_owned(),
                    field: "ingestHash".to_owned(),
                    value: serde_json::Value::String(String::new()),
                }],
                Some(&format!("value:{node_id}:ingestHash")),
            );
        }
    }

    /// Re-link an importer to a file chosen for a missing original. The path is
    /// stored in the node's path mode, then the shared background hasher decides
    /// whether it is the same content (silent) or a change (Reload badge, or an
    /// automatic reload when Auto-reload is on). Never ingests eagerly: Embed
    /// without Auto-reload is a snapshot until Reload.
    fn apply_located_import_path(&mut self, node_id: &str, path: &Path) {
        let Some(node) = self.document_importer(node_id) else { return };
        let directory = self.active_document_directory();
        let commands = import_path_commands(&node, path, directory.as_deref());
        // Choosing a file at the already-stored path is still a re-link: the
        // file may have just reappeared, so always re-check its content.
        self.apply_commands(&commands, Some("step-path"));
        if let Some(key) = self.source_key(node_id) {
            self.source_changes.forget(&key.0, &key.1);
            self.source_checks.remove(&key);
        }
        self.check_importer_source(node_id);
        self.sync_source_watches();
        self.evaluate();
    }

    /// Write the embedded copy to the chosen file on the source worker.
    fn request_save_import_copy(&mut self, node_id: &str, destination: &Path) {
        let Some(node) = self.document_importer(node_id) else { return };
        let ingest_enabled =
            nodecraft_node_contract::resolve_bool("stepimporter", &node.values, "ingest")
                .unwrap_or(false);
        let record = self
            .session
            .as_ref()
            .and_then(|session| {
                nodecraft_engine::import_io::ingest_record_for(
                    &node.values,
                    &session.document().ingested_sources,
                    ingest_enabled,
                )
            })
            .cloned();
        let Some(record) = record else {
            self.error = Some(format!("No embedded copy is available to save for {node_id}."));
            return;
        };
        let Some(document_id) = self.active_document_id() else { return };
        self.source_pending = self.source_pending.saturating_add(1);
        self.source_service.save_copy(&document_id, node_id, &record, destination);
        self.egui_ctx.request_repaint_after(std::time::Duration::from_millis(50));
    }

    /// The saved copy is on disk: point the importer at it. Its bytes are the
    /// embedded record's, so the normal hash check re-links silently.
    fn apply_saved_import_copy(&mut self, document_id: &str, node_id: &str, path: &Path) {
        if self.active_document_id().as_deref() == Some(document_id) {
            self.apply_located_import_path(node_id, path);
            return;
        }
        let Some(mut session) = self.documents.session(document_id).cloned() else { return };
        let Some(node) = session.document().nodes.iter().find(|node| node.id == node_id).cloned()
        else {
            return;
        };
        let directory =
            self.documents.path(document_id).and_then(Path::parent).map(Path::to_path_buf);
        let commands = import_path_commands(&node, path, directory.as_deref());
        set_session_source_hashes(&self.source_changes, &mut session);
        if session.apply_commands(&commands).is_ok() {
            let _ = self.documents.set_session(document_id, session);
        }
    }

    fn apply_background_inspector_output(
        &mut self,
        document_id: &str,
        node_id: &str,
        output: inspector::Output,
    ) {
        if output.changes.is_empty() {
            return;
        }
        let Some(mut session) = self.documents.session(document_id).cloned() else {
            return;
        };
        let target_node = session.document().nodes.iter().find(|n| n.id == node_id).cloned();
        let mut commands = Vec::new();
        for change in &output.changes {
            commands.push(Command::SetValue {
                node: node_id.to_owned(),
                field: change.field.clone(),
                value: change.value.clone(),
            });
            if let Some(target) = &target_node
                && nodecraft_node_contract::is_script_node(&target.node_type)
                && change.field == "code"
                && let Some(code_str) = change.value.as_str()
            {
                commands.extend(script_port_sync_commands(
                    session.document(),
                    node_id,
                    code_str,
                    &target.values,
                ));
            }
        }
        set_session_source_hashes(&self.source_changes, &mut session);
        if session.apply_commands(&commands).is_ok() {
            let _ = self.documents.set_session(document_id.to_owned(), session);
            self.egui_ctx.request_repaint();
        }
    }

    /// Replace an open definition tab's body with the resized definition.
    fn refresh_definition_tab(
        &mut self,
        tab_id: u64,
        definition: &nodecraft_session::GraphDefinition,
    ) {
        let Some(tab) = self.tabs.iter().find(|tab| tab.id == tab_id).cloned() else {
            return;
        };
        let command = Command::SetRootDefinition { definition: definition.clone() };
        if self.tabs.get(self.active_tab).is_some_and(|active| active.id == tab_id) {
            let mut derived = false;
            if let Some(session) = self.session.as_mut() {
                set_session_source_hashes(&self.source_changes, &mut *session);
                if session.apply_derived_commands(&[command]).is_ok() {
                    self.active_session_revision = session.revision();
                    derived = true;
                }
            }
            if derived {
                self.publish_active_document();
            }
            self.mesh = None;
        } else if let Some(mut child) = self.documents.session(&tab.document_id).cloned() {
            set_session_source_hashes(&self.source_changes, &mut child);
            if child.apply_derived_commands(&[command]).is_ok() {
                let _ = self.documents.set_session(tab.document_id.clone(), child);
                if let Some(tab) = self.tabs.iter_mut().find(|tab| tab.id == tab_id) {
                    tab.mesh = None;
                    tab.status = "Definition ports updated".to_owned();
                }
            }
        }
    }

    /// Refresh every open definition tab whose definition changed with the port
    /// resize, including definitions that merely contain nested instances.
    fn refresh_definition_tabs_for(
        &mut self,
        source_document_id: &str,
        definitions: &[nodecraft_session::GraphDefinition],
    ) {
        let tab_ids: Vec<(u64, nodecraft_session::GraphDefinition)> = definitions
            .iter()
            .flat_map(|definition| {
                self.tabs
                    .iter()
                    .filter(|tab| {
                        self.group_tabs.get(&tab.id).is_some_and(|meta| {
                            meta.view.document_id == source_document_id
                                && meta.view.definition_id.as_deref()
                                    == Some(definition.id.as_str())
                        })
                    })
                    .map(|tab| (tab.id, definition.clone()))
            })
            .collect();
        for (tab_id, definition) in tab_ids {
            self.refresh_definition_tab(tab_id, &definition);
        }
    }

    /// Resize the current document's root graph interface from a Graph
    /// Input/Output marker. Only shown outside definition tabs.
    fn resize_root_graph_interface(&mut self, inputs: Option<usize>, outputs: Option<usize>) {
        if let Some((source_document_id, definition_id)) = self.active_definition_view() {
            let Some(mut parent) = self.documents.session(&source_document_id).cloned() else {
                return;
            };
            let Some(definition) = parent.document().definition(&definition_id).cloned() else {
                return;
            };
            let input_count = inputs.unwrap_or(definition.interface.inputs.len());
            let output_count = outputs.unwrap_or(definition.interface.outputs.len());
            let Some((commands, refreshed)) = definition_port_commands(
                parent.document(),
                &definition_id,
                input_count,
                output_count,
            ) else {
                return;
            };
            set_session_source_hashes(&self.source_changes, &mut parent);
            if parent.apply_commands(&commands).is_err() {
                return;
            }
            let Some(target) =
                refreshed.iter().find(|definition| definition.id == definition_id).cloned()
            else {
                return;
            };
            if self.documents.set_session(source_document_id.clone(), parent).is_err() {
                return;
            }
            let mut derived = false;
            if let Some(session) = self.session.as_mut() {
                set_session_source_hashes(&self.source_changes, &mut *session);
                if session
                    .apply_derived_commands(&[Command::SetRootDefinition { definition: target }])
                    .is_ok()
                {
                    self.active_session_revision = session.revision();
                    derived = true;
                }
            }
            if derived {
                self.publish_active_document();
            }
            if let Some(tab) =
                self.tabs.iter_mut().find(|tab| tab.document_id == source_document_id)
            {
                tab.mesh = None;
            }
            self.evaluate();
            return;
        }
        let Some(session) = &self.session else { return };
        let Some(commands) = root_interface_commands(session.document(), inputs, outputs) else {
            return;
        };
        if self.apply_commands(&commands, Some("root-interface-ports")) {
            self.evaluate();
        }
    }

    /// Import an external graph definition (and its local definition closure)
    /// into the current document, then repoint this instance at the copy.
    fn make_graph_local(&mut self, graph_id: &str) {
        let Some(active_session) = &self.session else { return };
        let Some(node) = active_session
            .document()
            .nodes
            .iter()
            .find(|node| node.id == graph_id && node.node_type == "graph")
            .cloned()
        else {
            return;
        };
        let Some(GraphReference::External { path, definition }) = GraphReference::from_node(&node)
        else {
            return;
        };
        let Ok(external) = nodecraft_session::store::load(std::path::Path::new(&path)) else {
            self.status = format!("Could not load external graph {path}");
            return;
        };
        let Some(target) = external.definition(&definition).cloned() else {
            self.status = format!("External graph {path} has no definition {definition}");
            return;
        };
        let Some(active_document_id) =
            self.tabs.get(self.active_tab).map(|tab| tab.document_id.clone())
        else {
            return;
        };
        let source_document_id = self
            .tabs
            .iter()
            .find(|tab| tab.document_id == active_document_id)
            .and_then(|tab| self.group_tabs.get(&tab.id))
            .map(|meta| meta.view.document_id.clone())
            .unwrap_or_else(|| active_document_id.clone());
        let source = if source_document_id == active_document_id {
            self.session.clone()
        } else {
            self.documents.session(&source_document_id).cloned()
        };
        let Some(mut source) = source else { return };
        let mut used_ids: std::collections::BTreeSet<String> = source
            .document()
            .definitions
            .iter()
            .map(|definition| definition.id.clone())
            .chain(std::iter::once(source.document().root.id.clone()))
            .collect();
        let mut used_names: std::collections::BTreeSet<String> = source
            .document()
            .definitions
            .iter()
            .map(|definition| definition.name.clone())
            .collect();
        let mut imported = Vec::new();
        let mut mapping: std::collections::BTreeMap<String, (String, String)> = Default::default();
        let mut queue = vec![target.id.clone()];
        while let Some(old_id) = queue.pop() {
            if mapping.contains_key(&old_id) {
                continue;
            }
            let Some(original) = external.definition(&old_id) else { continue };
            let base_id =
                if old_id == target.id { old_id.clone() } else { format!("{old_id}_local") };
            let mut new_id = base_id.clone();
            let mut suffix = 2;
            while !used_ids.insert(new_id.clone()) {
                new_id = format!("{base_id}_{suffix}");
                suffix += 1;
            }
            let base_name = original.name.clone();
            let mut new_name = base_name.clone();
            suffix = 2;
            while !used_names.insert(new_name.clone()) {
                new_name = format!("{base_name} {suffix}");
                suffix += 1;
            }
            for child in &original.nodes {
                if child.node_type == "graph"
                    && let Some(GraphReference::Local(id)) = GraphReference::from_node(child)
                {
                    queue.push(id);
                }
            }
            mapping.insert(old_id, (new_id, new_name));
            imported.push(original.clone());
        }
        let mut definitions = Vec::new();
        for mut definition in imported {
            let Some((new_id, new_name)) = mapping.get(&definition.id).cloned() else {
                continue;
            };
            definition.id = new_id.clone();
            definition.name = new_name.clone();
            for node in &mut definition.nodes {
                if node.node_type == "graph"
                    && let Some(GraphReference::Local(id)) = GraphReference::from_node(node)
                    && let Some((mapped, _)) = mapping.get(&id)
                {
                    node.values["definition"] = serde_json::Value::String(mapped.clone());
                }
            }
            definitions.push(definition);
        }
        let Some((target_id, target_name)) = mapping.get(&target.id).cloned() else {
            return;
        };
        let mut commands: Vec<Command> = definitions
            .into_iter()
            .map(|definition| Command::AddDefinition { definition })
            .collect();
        commands.push(Command::SetValue {
            node: graph_id.to_owned(),
            field: "definition".to_owned(),
            value: serde_json::Value::String(target_id),
        });
        commands.push(Command::SetValue {
            node: graph_id.to_owned(),
            field: "name".to_owned(),
            value: serde_json::Value::String(target_name),
        });
        if source_document_id == active_document_id {
            if self.apply_commands(&commands, Some(&format!("graph-local:{graph_id}"))) {
                self.evaluate();
            }
            return;
        }
        let add_count = commands.len().saturating_sub(2);
        set_session_source_hashes(&self.source_changes, &mut source);
        if source.apply_commands(&commands[..add_count]).is_err() {
            return;
        }
        let _ = self.documents.set_session(source_document_id, source);
        let _ =
            self.apply_commands(&commands[add_count..], Some(&format!("graph-local:{graph_id}")));
        self.evaluate();
    }

    /// Clone this instance's local definition and point the instance at the
    /// copy, giving the definition a fresh id and name.
    fn make_graph_unique(&mut self, graph_id: &str) {
        let Some(active_session) = &self.session else { return };
        let Some(node) = active_session
            .document()
            .nodes
            .iter()
            .find(|node| node.id == graph_id && node.node_type == "graph")
            .cloned()
        else {
            return;
        };
        let Some(GraphReference::Local(definition_id)) = GraphReference::from_node(&node) else {
            self.status = "Make unique is only available for local definitions".to_owned();
            return;
        };
        let Some(active_document_id) =
            self.tabs.get(self.active_tab).map(|tab| tab.document_id.clone())
        else {
            return;
        };
        let source_document_id = self
            .tabs
            .iter()
            .find(|tab| tab.document_id == active_document_id)
            .and_then(|tab| self.group_tabs.get(&tab.id))
            .map(|meta| meta.view.document_id.clone())
            .unwrap_or_else(|| active_document_id.clone());
        let source = if source_document_id == active_document_id {
            self.session.clone()
        } else {
            self.documents.session(&source_document_id).cloned()
        };
        let Some(mut source) = source else { return };
        let Some(original) = source.document().definition(&definition_id).cloned() else {
            return;
        };
        let mut id = format!("{definition_id}_copy");
        let mut suffix = 2;
        while source.document().root.id == id
            || source.document().definitions.iter().any(|definition| definition.id == id)
        {
            id = format!("{definition_id}_copy{suffix}");
            suffix += 1;
        }
        let mut name = format!("{} Copy", original.name);
        suffix = 2;
        while source.document().definitions.iter().any(|definition| definition.name == name) {
            name = format!("{} Copy {suffix}", original.name);
            suffix += 1;
        }
        let mut definition = original;
        definition.id = id.clone();
        definition.name = name.clone();
        let mut commands = vec![Command::AddDefinition { definition }];
        if source_document_id == active_document_id {
            commands.push(Command::SetValue {
                node: graph_id.to_owned(),
                field: "definition".to_owned(),
                value: serde_json::Value::String(id),
            });
            commands.push(Command::SetValue {
                node: graph_id.to_owned(),
                field: "name".to_owned(),
                value: serde_json::Value::String(name),
            });
            if self.apply_commands(&commands, Some(&format!("graph-unique:{graph_id}"))) {
                self.evaluate();
            }
            return;
        }
        set_session_source_hashes(&self.source_changes, &mut source);
        if source.apply_commands(&commands[..1]).is_err() {
            return;
        }
        let _ = self.documents.set_session(source_document_id.clone(), source);
        let _ = self.apply_commands(
            &[
                Command::SetValue {
                    node: graph_id.to_owned(),
                    field: "definition".to_owned(),
                    value: serde_json::Value::String(id),
                },
                Command::SetValue {
                    node: graph_id.to_owned(),
                    field: "name".to_owned(),
                    value: serde_json::Value::String(name),
                },
            ],
            Some(&format!("graph-unique:{graph_id}")),
        );
        self.evaluate();
    }

    /// Resize a local graph definition from its graph-instance inspector.
    ///
    /// Editing a definition while one of its body tabs is open would leave that
    /// tab's marker nodes stale, so this path asks for the tab to be closed first.
    fn resize_graph_definition_ports(&mut self, graph_id: &str, inputs: usize, outputs: usize) {
        let Some(active_session) = &self.session else { return };
        let Some(node) = active_session
            .document()
            .nodes
            .iter()
            .find(|node| node.id == graph_id && node.node_type == "graph")
            .cloned()
        else {
            return;
        };
        let Some(active_document_id) =
            self.tabs.get(self.active_tab).map(|tab| tab.document_id.clone())
        else {
            return;
        };
        let Some(reference) = GraphReference::from_node(&node) else {
            return;
        };
        let (source_document_id, definition_id) = match reference {
            GraphReference::Local(definition_id) => {
                let source_document_id = self
                    .tabs
                    .iter()
                    .find(|tab| tab.document_id == active_document_id)
                    .and_then(|tab| self.group_tabs.get(&tab.id))
                    .map(|meta| meta.view.document_id.clone())
                    .unwrap_or_else(|| active_document_id.clone());
                (source_document_id, definition_id)
            }
            GraphReference::External { path, definition } => {
                let Some(source_document_id) =
                    self.documents.id_for_path(std::path::Path::new(&path)).map(str::to_owned)
                else {
                    self.status = "Open the external graph before editing its ports".to_owned();
                    return;
                };
                (source_document_id, definition)
            }
        };
        let open_definition_tabs: Vec<u64> = self
            .tabs
            .iter()
            .filter(|tab| {
                self.group_tabs.get(&tab.id).is_some_and(|meta| {
                    meta.view.document_id == source_document_id
                        && meta.view.definition_id.as_deref() == Some(definition_id.as_str())
                })
            })
            .map(|tab| tab.id)
            .collect();
        // Flush body edits before resizing the interface, then replace each open
        // body session with the resized definition so marker nodes cannot go stale.
        for tab_id in &open_definition_tabs {
            self.sync_group_tab(*tab_id);
        }
        let source_session = if source_document_id == active_document_id {
            self.session.clone()
        } else {
            self.documents.session(&source_document_id).cloned()
        };
        let Some(mut source_session) = source_session else { return };
        let Some((commands, refreshed_definitions)) =
            definition_port_commands(source_session.document(), &definition_id, inputs, outputs)
        else {
            return;
        };
        let target = refreshed_definitions
            .iter()
            .find(|definition| definition.id == definition_id)
            .cloned()
            .unwrap_or_else(|| source_session.document().root.clone());
        if source_document_id == active_document_id {
            if self.apply_commands(&commands, Some(&format!("graph-ports:{graph_id}"))) {
                self.refresh_definition_tabs_for(&source_document_id, &refreshed_definitions);
                self.evaluate();
            }
            return;
        }
        set_session_source_hashes(&self.source_changes, &mut source_session);
        if source_session.apply_commands(&commands).is_err() {
            return;
        }
        let _ = self.documents.set_session(source_document_id.clone(), source_session);
        if let Some(parent_tab) =
            self.tabs.iter_mut().find(|tab| tab.document_id == source_document_id)
        {
            parent_tab.mesh = None;
            parent_tab.status = "Definition ports updated".to_owned();
        }
        self.refresh_definition_tabs_for(&source_document_id, &refreshed_definitions);
        let _ = self.apply_commands(
            &[
                Command::SetValue {
                    node: graph_id.to_owned(),
                    field: "inputs".to_owned(),
                    value: serde_json::to_value(&target.interface.inputs)
                        .unwrap_or(serde_json::Value::Null),
                },
                Command::SetValue {
                    node: graph_id.to_owned(),
                    field: "outputs".to_owned(),
                    value: serde_json::to_value(&target.interface.outputs)
                        .unwrap_or(serde_json::Value::Null),
                },
            ],
            Some(&format!("graph-ports:{graph_id}")),
        );
        self.evaluate();
    }

    /// Rename a local graph definition from its graph-instance inspector.
    fn rename_graph_definition(&mut self, graph_id: &str, name: String) {
        let Some(active_session) = &self.session else { return };
        let Some(node) = active_session
            .document()
            .nodes
            .iter()
            .find(|node| node.id == graph_id && node.node_type == "graph")
            .cloned()
        else {
            return;
        };
        let Some(active_document_id) =
            self.tabs.get(self.active_tab).map(|tab| tab.document_id.clone())
        else {
            return;
        };
        let Some(reference) = GraphReference::from_node(&node) else {
            return;
        };
        let (source_document_id, definition_id) = match reference {
            GraphReference::Local(definition_id) => {
                let source_document_id = self
                    .tabs
                    .iter()
                    .find(|tab| tab.document_id == active_document_id)
                    .and_then(|tab| self.group_tabs.get(&tab.id))
                    .map(|meta| meta.view.document_id.clone())
                    .unwrap_or_else(|| active_document_id.clone());
                (source_document_id, definition_id)
            }
            GraphReference::External { path, definition } => {
                let Some(source_document_id) =
                    self.documents.id_for_path(std::path::Path::new(&path)).map(str::to_owned)
                else {
                    self.status = "Open the external graph before renaming it".to_owned();
                    return;
                };
                (source_document_id, definition)
            }
        };
        let mut source = if source_document_id == active_document_id {
            self.session.clone()
        } else {
            self.documents.session(&source_document_id).cloned()
        };
        let Some(source_session) = source.as_mut() else {
            return;
        };
        let Some(mut definition) = source_session.document().definition(&definition_id).cloned()
        else {
            return;
        };
        definition.name = name.clone();
        let mut commands = vec![Command::SetDefinition { definition }];
        let references = |node: &GraphNode| {
            node.node_type == "graph"
                && matches!(
                    GraphReference::from_node(node),
                    Some(GraphReference::Local(ref id)) if id == &definition_id
                )
        };
        for node in source_session.document().nodes.clone() {
            if references(&node) {
                commands.push(Command::SetValue {
                    node: node.id,
                    field: "name".to_owned(),
                    value: serde_json::Value::String(name.clone()),
                });
            }
        }
        for definition in source_session.document().definitions.clone() {
            if definition.id == definition_id {
                continue;
            }
            let mut updated = definition;
            let mut changed = false;
            for node in &mut updated.nodes {
                if references(node) {
                    node.values["name"] = serde_json::Value::String(name.clone());
                    changed = true;
                }
            }
            if changed {
                commands.push(Command::SetDefinition { definition: updated });
            }
        }
        if source_document_id == active_document_id {
            let _ = self.apply_commands(&commands, Some(&format!("graph-name:{graph_id}")));
        } else {
            set_session_source_hashes(&self.source_changes, &mut *source_session);
            if source_session.apply_commands(&commands).is_err() {
                return;
            }
            let updated_source = source_session.clone();
            let _ = self.documents.set_session(source_document_id.clone(), updated_source);
            let _ = self.apply_commands(
                &[Command::SetValue {
                    node: graph_id.to_owned(),
                    field: "name".to_owned(),
                    value: serde_json::Value::String(name),
                }],
                Some(&format!("graph-name:{graph_id}")),
            );
        }
        self.egui_ctx.request_repaint();
    }

    /// Apply a body-port count change to an inline graph. Port arrays, marker
    /// nodes, child wires and parent wires must move as one undoable edit.
    fn apply_graph_ports(&mut self, node_id: &str, inputs: usize, outputs: usize) {
        let Some(session) = &self.session else { return };
        let Some(node) = session.document().nodes.iter().find(|node| node.id == node_id).cloned()
        else {
            return;
        };
        let Some(commands) =
            graph_port_commands(node_id, &node, &session.document().connections, inputs, outputs)
        else {
            return;
        };
        if self.apply_commands(&commands, Some(&format!("graph-ports:{node_id}"))) {
            self.evaluate();
        }
    }

    fn add_node_group(&mut self, workspace: egui::Rect) {
        const PALETTE: &[&str] = &[
            "#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#a855f7", "#06b6d4", "#ec4899", "#64748b",
        ];
        let Some(session) = &self.session else {
            self.status = "No document".to_owned();
            return;
        };
        let mut idx = session.document().groups.len() + 1;
        let mut id = format!("frame-{idx}");
        while session.document().groups.iter().any(|g| g.id == id) {
            idx += 1;
            id = format!("frame-{idx}");
        }
        let color = PALETTE[(idx - 1) % PALETTE.len()].to_owned();
        let mut nodes: Vec<String> = session
            .document()
            .nodes
            .iter()
            .filter(|n| self.selected_nodes.contains(&n.id))
            .map(|n| n.id.clone())
            .collect();
        nodes.dedup();
        let notes = session.document().notes.iter().map(|note| &note.id);
        let notes = notes.filter(|id| self.selected_notes.contains(*id)).cloned().collect();
        let panel = self.node_editor.panel_rect(workspace);
        let center =
            self.node_editor.graph_pos(panel.center()).unwrap_or(egui::Pos2::new(120.0, 120.0));
        let group = nodecraft_session::NodeGroup {
            id: id.clone(),
            name: format!("Frame {idx}"),
            color,
            nodes,
            notes,
            x: (center.x - 130.0) as f64,
            y: (center.y - 90.0) as f64,
            width: 260.0,
            height: 180.0,
        };
        if self.apply_commands(&[Command::AddGroup { group }], Some("add-frame")) {
            self.selected_nodes.clear();
            self.selected_notes.clear();
            self.selected_group = Some(id.clone());
            self.editing_group = Some(id);
            self.status = format!("Created Frame {idx}");
        }
    }

    /// Add an empty note in the middle of the canvas and open it for typing.
    fn add_note(&mut self, workspace: egui::Rect) {
        let Some(session) = &self.session else {
            self.status = "No document".to_owned();
            return;
        };
        let notes = &session.document().notes;
        let id = (notes.len() + 1..)
            .map(|index| format!("note-{index}"))
            .find(|id| !notes.iter().any(|note| &note.id == id))
            .expect("some number is unused");
        let panel = self.node_editor.panel_rect(workspace);
        let center =
            self.node_editor.graph_pos(panel.center()).unwrap_or(egui::Pos2::new(120.0, 120.0));
        let note = nodecraft_session::CanvasNote::centred_at(
            id.clone(),
            f64::from(center.x),
            f64::from(center.y),
        );
        if self.apply_commands(&[Command::AddNote { note, index: None }], None) {
            self.clear_edit_target();
            self.selected_nodes.clear();
            self.selected_notes = HashSet::from([id.clone()]);
            self.selected_connections.clear();
            self.selected_group = None;
            self.node_editor.edit_note(&id);
            self.status = "Added a note".to_owned();
        }
    }

    fn frame(&self, id: &str) -> Option<&nodecraft_session::NodeGroup> {
        self.session.as_ref()?.document().groups.iter().find(|group| group.id == id)
    }

    /// Put dragged nodes and notes in a Frame and take them out of every other
    /// one, even one that is not being edited.
    fn add_to_frame(
        &mut self,
        frame_id: &str,
        mut nodes: Vec<String>,
        mut notes: Vec<String>,
        gesture: u64,
    ) {
        let (Some(session), Some(mut frame)) = (&self.session, self.frame(frame_id).cloned())
        else {
            return;
        };
        nodes.retain(|id| !frame.nodes.contains(id));
        notes.retain(|id| !frame.notes.contains(id));
        if nodes.is_empty() && notes.is_empty() {
            return;
        }
        let mut commands = Vec::new();
        for other in session.document().groups.iter().filter(|other| other.id != frame_id) {
            let mut group = other.clone();
            group.nodes.retain(|id| !nodes.contains(id));
            group.notes.retain(|id| !notes.contains(id));
            if group != *other {
                commands.push(Command::SetGroup { group });
            }
        }
        frame.nodes.extend(nodes);
        frame.notes.extend(notes);
        commands.push(Command::SetGroup { group: frame });
        self.apply_gesture(&commands, gesture);
    }

    fn delete_frame(&mut self, frame_id: &str) {
        self.apply_commands(
            &[Command::RemoveGroup { id: frame_id.to_owned() }],
            Some("remove-frame"),
        );
        if self.selected_group.as_deref() == Some(frame_id) {
            self.selected_group = None;
        }
        if self.editing_group.as_deref() == Some(frame_id) {
            self.editing_group = None;
        }
        self.status = "Deleted frame".to_owned();
    }

    fn convert_frame_to_graph(&mut self, frame_id: &str) {
        let (definition_ids, definition_names) = self.definition_registry();
        let Some(session) = &self.session else { return };
        let Some(frame) = session.document().groups.iter().find(|g| g.id == frame_id).cloned()
        else {
            return;
        };
        match convert_frame_to_graph_commands(
            session.document(),
            &frame,
            &definition_ids,
            &definition_names,
        ) {
            Ok((graph_id, commands)) => {
                if self.apply_commands(&commands, Some("convert-frame-to-graph")) {
                    self.selected_group = None;
                    self.editing_group = None;
                    self.selected_nodes.clear();
                    self.selected_notes.clear();
                    self.selected_nodes.insert(graph_id);
                    self.evaluate();
                    self.status = format!("Converted '{}' to Graph", frame.name);
                }
            }
            Err(err) => {
                self.status = err;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn show_group_inspector_body(
        ui: &mut egui::Ui,
        mut group: nodecraft_session::NodeGroup,
        note_titles: &[(String, String)],
        is_editing: bool,
        theme: &crate::theme::Theme,
        group_update: &mut Option<nodecraft_session::NodeGroup>,
        group_delete: &mut Option<String>,
        group_convert: &mut Option<String>,
        toggle_edit_mode: &mut Option<bool>,
    ) {
        const PALETTE: &[(&str, [u8; 3])] = &[
            ("#3b82f6", [59, 130, 246]),
            ("#10b981", [16, 185, 129]),
            ("#f59e0b", [245, 158, 11]),
            ("#ef4444", [239, 68, 68]),
            ("#a855f7", [168, 85, 247]),
            ("#06b6d4", [6, 182, 212]),
            ("#ec4899", [236, 72, 153]),
            ("#64748b", [100, 116, 139]),
        ];
        let original = group.clone();
        let muted = theme.with_alpha(theme.muted, 220);
        ui.horizontal(|ui| {
            let label = if is_editing { "Done Editing" } else { "Edit Frame" };
            if ui.button(label).clicked() {
                *toggle_edit_mode = Some(!is_editing);
            }
            if !group.nodes.is_empty()
                && ui
                    .button("Convert to Graph")
                    .on_hover_text("Encapsulate these nodes into a reusable Graph node")
                    .clicked()
            {
                *group_convert = Some(group.id.clone());
            }
        });
        ui.add_space(6.0);
        ui.label(egui::RichText::new("Name").size(11.5).color(muted));
        ui.add(egui::TextEdit::singleline(&mut group.name).desired_width(f32::INFINITY));
        ui.add_space(8.0);
        ui.label(egui::RichText::new("Colour").size(11.5).color(muted));
        ui.horizontal_wrapped(|ui| {
            for &(hex, [r, g, b]) in PALETTE {
                let active = group.color.eq_ignore_ascii_case(hex);
                let (rect, resp) =
                    ui.allocate_exact_size(egui::vec2(22.0, 22.0), egui::Sense::click());
                let c = egui::Color32::from_rgb(r, g, b);
                ui.painter().rect_filled(rect, 5.0, c);
                if active {
                    ui.painter().rect_stroke(
                        rect,
                        5.0,
                        egui::Stroke::new(2.0, egui::Color32::WHITE),
                        egui::StrokeKind::Inside,
                    );
                }
                if resp.clicked() {
                    group.color = hex.to_owned();
                }
            }
        });
        ui.add_space(8.0);
        // Each member as its id and the text to show for it.
        let member_list = |ui: &mut egui::Ui, name: &str, members: &[(String, String)]| {
            ui.label(
                egui::RichText::new(format!("{name} ({})", members.len())).size(11.5).color(muted),
            );
            let mut removed = None;
            egui::ScrollArea::vertical().id_salt(name).max_height(150.0).show(ui, |ui| {
                for (id, label) in members {
                    ui.horizontal(|ui| {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("×").on_hover_text("Remove from frame").clicked() {
                                removed = Some(id.clone());
                            }
                            ui.with_layout(
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.add(
                                        egui::Label::new(egui::RichText::new(label).size(11.5))
                                            .truncate(),
                                    )
                                },
                            );
                        });
                    });
                }
            });
            removed
        };
        let nodes: Vec<(String, String)> =
            group.nodes.iter().map(|id| (id.clone(), id.clone())).collect();
        if let Some(removed) = member_list(ui, "Nodes", &nodes) {
            group.nodes.retain(|id| *id != removed);
        }
        if !note_titles.is_empty()
            && let Some(removed) = member_list(ui, "Notes", note_titles)
        {
            group.notes.retain(|id| *id != removed);
        }
        if nodes.is_empty() && note_titles.is_empty() {
            ui.label(
                egui::RichText::new(
                    "Enable Edit Frame, then drag nodes or notes into this frame to add them.",
                )
                .size(11.0)
                .color(muted),
            );
        }
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(if is_editing {
                "Drag a node or note far enough away to leave this frame, or drag one into it to add it."
            } else {
                "Click Edit Frame (or the top-right pencil) to add or remove nodes and notes by dragging."
            })
            .size(10.5)
            .color(muted),
        );
        ui.add_space(8.0);
        if ui
            .button(
                egui::RichText::new("Delete Frame").color(egui::Color32::from_rgb(248, 113, 113)),
            )
            .clicked()
        {
            *group_delete = Some(group.id.clone());
        } else if group != original {
            *group_update = Some(group);
        }
    }

    fn add_tool_node(
        &mut self,
        tool: ToolItem,
        workspace: egui::Rect,
        connect_source: Option<String>,
    ) {
        if tool.node_type == "nodegroup" {
            self.add_node_group(workspace);
            return;
        }
        if tool.node_type == "note" {
            self.add_note(workspace);
            return;
        }
        let (definition_ids, definition_names) = self.definition_registry();
        let Some(session) = &self.session else {
            self.status = "No document".to_owned();
            return;
        };
        let mut used: HashSet<String> =
            session.document().nodes.iter().map(|node| node.id.clone()).collect();
        let id = unique_node_id(tool.node_type, &mut used);
        let mut graph_definition = None;
        let values = if tool.node_type == "graph" {
            let definition_id =
                unique_graph_definition_id(&format!("{id}_definition"), &definition_ids);
            let definition_name = unique_graph_definition_name(&definition_names);
            graph_definition = Some(nodecraft_session::GraphDefinition {
                id: definition_id.clone(),
                name: definition_name.clone(),
                kind: "graph".to_owned(),
                interface: nodecraft_session::GraphInterface {
                    inputs: vec!["shape".into()],
                    outputs: vec!["shape".into()],
                },
                nodes: {
                    let ((in_x, in_y), (out_x, out_y)) = Self::new_graph_port_positions(workspace);
                    vec![
                        GraphNode {
                            expressions: Default::default(),
                            id: "in".into(),
                            node_type: "groupinput".into(),
                            values: serde_json::json!({"ports":["shape"]}),
                            suppressed: false,
                            x: in_x,
                            y: in_y,
                        },
                        GraphNode {
                            expressions: Default::default(),
                            id: "out".into(),
                            node_type: "groupoutput".into(),
                            values: serde_json::json!({"ports":["shape"]}),
                            suppressed: false,
                            x: out_x,
                            y: out_y,
                        },
                    ]
                },
                connections: vec![GraphConnection {
                    from: "in".into(),
                    to: "out".into(),
                    input: "shape".into(),
                    out: "shape".into(),
                }],
                groups: Vec::new(),
                notes: Vec::new(),
            });
            serde_json::json!({
                "definition": definition_id,
                "name": definition_name,
                "inputs": ["shape"],
                "outputs": ["shape"],
            })
        } else {
            match tool.primitive {
                Some(primitive) => serde_json::json!({ "primitiveType": primitive }),
                None if tool.mode.is_some() => serde_json::json!({
                    "mode": tool.mode.unwrap_or_default(),
                }),
                None if tool.node_type == "stepimporter" => serde_json::json!({
                    "pathMode": "relative",
                    "ingest": false,
                    "watch": false,
                }),
                None if tool.node_type == "script" => {
                    let mut values = serde_json::json!({
                        "language": nodecraft_node_contract::DEFAULT_SCRIPT_LANGUAGE,
                        "code": nodecraft_node_contract::DEFAULT_SCRIPT_CODE,
                    });
                    seed_script_ports(&mut values);
                    values
                }
                None if tool.node_type == "group" => serde_json::json!({
                    "collapsed": false,
                    "nodes": [
                        {"id":"in","type":"groupinput","values":{"ports":["shape"]},"suppressed":false,"x":-120.0,"y":0.0},
                        {"id":"out","type":"groupoutput","values":{"ports":["shape"]},"suppressed":false,"x":120.0,"y":0.0}
                    ],
                    "connections": [{"from":"in","to":"out","in":"shape","out":"shape"}],
                    "inputs": [{"port":"shape","node":"in"}],
                    "outputs": [{"port":"shape","node":"out"}]
                }),
                None => serde_json::json!({}),
            }
        };
        self.insert_dock_node(
            id,
            tool.node_type,
            tool.label,
            values,
            graph_definition,
            workspace,
            connect_source,
        );
    }

    fn add_script_node(
        &mut self,
        script: tool_dock::DocumentScript,
        workspace: egui::Rect,
        connect_source: Option<String>,
    ) {
        let Some(session) = &self.session else {
            self.status = "No document".to_owned();
            return;
        };
        let mut used: HashSet<String> =
            session.document().nodes.iter().map(|node| node.id.clone()).collect();
        let id = unique_node_id("script", &mut used);
        let mut values = script.to_node_values();
        seed_script_ports(&mut values);
        self.insert_dock_node(id, "script", &script.label, values, None, workspace, connect_source);
    }

    fn insert_dock_node(
        &mut self,
        id: String,
        node_type: &str,
        status_label: &str,
        values: serde_json::Value,
        graph_definition: Option<nodecraft_session::GraphDefinition>,
        workspace: egui::Rect,
        connect_source: Option<String>,
    ) {
        let Some(session) = &self.session else {
            self.status = "No document".to_owned();
            return;
        };
        let mut node = GraphNode {
            expressions: Default::default(),
            id: id.clone(),
            node_type: node_type.to_owned(),
            values,
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let connect = connect_source.and_then(|selected| {
            let session = self.session.as_ref()?;
            let previous = session.document().nodes.iter().find(|node| node.id == selected)?;
            if nodecraft_node_contract::is_data_node(&previous.node_type)
                != nodecraft_node_contract::is_data_node(node_type)
            {
                return None;
            }
            let output = Self::node_primary_output(previous)?;
            let input = if nodecraft_node_contract::is_script_node(node_type) {
                nodecraft_engine::script_rhai::resolve_script_inputs(&node.values)
                    .into_iter()
                    .next()?
            } else {
                Self::primary_geometry_input(node_type)?.to_owned()
            };
            Some((selected, input, output, previous.x, previous.y, node_width(previous)))
        });
        let mut moved = Vec::new();
        if let Some((selected, _, _, x, y, source_width)) = connect.clone() {
            let (x, y) = Self::auto_connect_position(x, y, source_width, node_width(&node));
            let session = self.session.as_ref().expect("session checked above");
            let (x, y, branch_moves) = Self::auto_connect_placement(
                session.document(),
                &node,
                &selected,
                (x, y),
                self.cable_routing,
            );
            node.x = x;
            node.y = y;
            moved = branch_moves;
        } else {
            let (x, y) = Self::free_node_placement(session.document(), &node);
            node.x = x;
            node.y = y;
        }
        let added_rect = egui::Rect::from_min_size(
            egui::pos2(node.x as f32, node.y as f32),
            egui::vec2(node_width(&node), NODE_HEIGHT),
        );
        let selection_before = self.selected_nodes.clone();
        let connections_before = self.selected_connections.clone();
        let added_output = Self::node_primary_output(&node);
        let splice_commands = connect
            .as_ref()
            .and_then(|(selected, input, output, _, _, _)| {
                self.session.as_ref().map(|session| {
                    Self::auto_connect_splice_commands(
                        session.document(),
                        selected,
                        output,
                        &id,
                        input,
                        added_output.as_deref(),
                    )
                })
            })
            .unwrap_or_default();
        let mut commands = Vec::new();
        if let Some(definition) = graph_definition {
            commands.push(Command::AddDefinition { definition });
        }
        commands.push(Command::AddNode { node });
        commands.extend(splice_commands);
        for (moved_id, x, y) in moved {
            commands.push(Command::SetPosition { node: moved_id, x, y });
        }
        let connected = commands.iter().any(|command| matches!(command, Command::Connect { .. }));
        let before_positions =
            self.session.as_ref().map(|session| node_positions(session.document()));
        if self.apply_commands(&commands, Some("tool-dock-add-node")) {
            let after_positions =
                self.session.as_ref().map(|session| node_positions(session.document()));
            let pushed = match (before_positions, after_positions) {
                (Some(before), Some(after)) => {
                    let (start, end) = moved_positions(&before, &after);
                    if !start.is_empty() {
                        self.layout_animation = None;
                        self.node_position_animation = Some(NodePositionAnimation {
                            start,
                            end,
                            started: Instant::now(),
                            duration: INSERT_PUSH_ANIMATION,
                        });
                        true
                    } else {
                        false
                    }
                }
                _ => false,
            };
            if pushed {
                self.node_editor.begin_node_fade_after(&id, INSERT_PUSH_ANIMATION);
            } else {
                self.node_editor.begin_node_fade(&id);
            }
            self.node_editor.ensure_graph_rect_visible(workspace, added_rect, 24.0);
            self.egui_ctx.request_repaint();
            self.tool_add_source = None;
            if connected || selection_before.is_empty() {
                // A successful auto-connect hands selection to the new node;
                // a free node leaves the current selection alone.
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_nodes.insert(id.clone());
                self.selected_connections.clear();
            } else {
                self.selected_nodes = selection_before;
                self.selected_connections = connections_before;
            }
            self.status = if connected {
                format!("Added {status_label} and connected it downstream")
            } else {
                format!("Added {status_label}")
            };
            self.evaluate();
        }
    }

    fn application_command_enabled(&self, command: commands::AppCommand) -> bool {
        if !command.needs_document() {
            return true;
        }
        match command {
            commands::AppCommand::CloseTab => !self.tabs.is_empty(),
            _ => self.session.is_some(),
        }
    }

    fn execute_application_command(&mut self, ctx: &egui::Context, command: commands::AppCommand) {
        if !self.application_command_enabled(command) {
            return;
        }
        match command {
            commands::AppCommand::NewDocument => self.new_blank(),
            commands::AppCommand::OpenDocument => {
                self.start_dialog(ctx, DialogAction::OpenDocument, FileDialogKind::OpenDocument)
            }
            commands::AppCommand::SaveDocument => self.save_document(ctx, false),
            commands::AppCommand::SaveDocumentAs => self.save_document(ctx, true),
            commands::AppCommand::CloseTab => {
                let index = self.active_tab;
                self.close_tab(index);
            }
        }
    }

    fn poll_application_commands(&mut self, ctx: &egui::Context) -> bool {
        let commands = self.commands.poll(ctx);
        if commands.is_empty() {
            return false;
        }
        for command in commands {
            self.execute_application_command(ctx, command);
        }
        true
    }

    fn application_command_menu_item(
        &mut self,
        ui: &mut egui::Ui,
        command: commands::AppCommand,
    ) -> bool {
        let enabled = self.application_command_enabled(command);
        let clicked = self.commands.menu_item(ui, command, enabled);
        if clicked {
            self.execute_application_command(ui.ctx(), command);
        }
        clicked
    }

    fn new_blank(&mut self) {
        self.open_session(
            Session::new(GraphDocument::new("Untitled")),
            None,
            "New document".to_owned(),
        );
    }

    /// Re-evaluate all `Maths & List` (`f(x)`) dataflow nodes in pure Rust
    /// (microseconds, zero B-rep work) so live lists, math formulas, and
    /// inspector previews update on the exact same frame as any edit.
    fn sync_data_eval(&mut self) {
        let Some(session) = &self.session else {
            self.data_eval = nodecraft_engine::data_eval::DataEvalOutput::default();
            return;
        };
        let doc = session.document();
        let nodes: Vec<nodecraft_engine::data_eval::DataNodeRef<'_>> = doc
            .nodes
            .iter()
            .map(|n| nodecraft_engine::data_eval::DataNodeRef {
                id: &n.id,
                node_type: &n.node_type,
                values: &n.values,
                suppressed: n.suppressed,
            })
            .collect();
        let conns: Vec<nodecraft_engine::data_eval::DataConnectionRef<'_>> = doc
            .connections
            .iter()
            .map(|c| nodecraft_engine::data_eval::DataConnectionRef {
                from: &c.from,
                out: &c.out,
                to: &c.to,
                input: &c.input,
            })
            .collect();
        self.data_eval = nodecraft_engine::data_eval::evaluate_data_nodes_with_reports(
            &nodes,
            &conns,
            &self.node_reports,
        );
    }

    /// Take on the document an undo or redo produced. `layout_only` movements
    /// change nothing that is evaluated or displayed in the viewport.
    fn adopt_session_document(&mut self, layout_only: bool) {
        if layout_only {
            self.prune_selected_notes();
            return;
        }
        self.sync_data_eval();
        self.remap_selection();
        self.evaluate();
    }

    /// The selected nodes and notes in words, such as "2 nodes and 1 note".
    fn selected_items(&self) -> String {
        describe_counts(&[(self.selected_nodes.len(), "node"), (self.selected_notes.len(), "note")])
    }

    fn copy_selected_nodes(&mut self) -> bool {
        let Some(session) = &self.session else {
            self.status = "No document".to_owned();
            return false;
        };
        let selected: HashSet<&str> = self.selected_nodes.iter().map(String::as_str).collect();
        let Some(payload) = clipboard_payload(session.document(), &selected, &self.selected_notes)
        else {
            self.status = "Nothing selected".to_owned();
            return false;
        };
        let count =
            describe_counts(&[(payload.nodes.len(), "node"), (payload.notes.len(), "note")]);
        let text = match serde_json::to_string_pretty(&payload) {
            Ok(text) => text,
            Err(error) => {
                self.status = format!("Copy failed: {error}");
                return false;
            }
        };
        match arboard::Clipboard::new().and_then(|mut clipboard| clipboard.set_text(text)) {
            Ok(()) => {
                self.status = format!("Copied {count}");
                true
            }
            Err(error) => {
                self.status = format!("Copy failed: {error}");
                false
            }
        }
    }

    fn duplicate_selected_nodes(&mut self) {
        let Some(session) = &self.session else {
            self.status = "No document".to_owned();
            return;
        };
        let selected: HashSet<&str> = self.selected_nodes.iter().map(String::as_str).collect();
        let Some(payload) = clipboard_payload(session.document(), &selected, &self.selected_notes)
        else {
            self.status = "Nothing selected".to_owned();
            return;
        };
        let count =
            describe_counts(&[(payload.nodes.len(), "node"), (payload.notes.len(), "note")]);
        let (commands, selected_nodes, selected_notes) =
            paste_plan(session.document(), payload, None);
        self.selected_nodes = selected_nodes;
        self.selected_notes = selected_notes;
        self.selected_connections.clear();
        if self.apply_commands(&commands, Some("duplicate-nodes")) {
            self.evaluate_unless_layout_only(&commands);
            self.status = format!("Duplicated {count}");
        } else {
            self.selected_nodes.clear();
            self.selected_notes.clear();
        }
    }

    fn evaluate_unless_layout_only(&mut self, commands: &[Command]) {
        if !commands_are_layout_only(commands) {
            self.evaluate();
        }
    }

    fn cut_selected_nodes(&mut self) {
        if self.copy_selected_nodes() {
            self.remove_cut_selection();
        }
    }

    fn remove_cut_selection(&mut self) {
        let ids: Vec<String> = self
            .selected_nodes
            .iter()
            .filter(|id| {
                self.session
                    .as_ref()
                    .and_then(|session| {
                        session.document().nodes.iter().find(|node| &node.id == *id)
                    })
                    .is_none_or(|node| !is_graph_interface_node(node))
            })
            .cloned()
            .collect();
        let removed_nodes: HashSet<String> = ids.iter().cloned().collect();
        let commands: Vec<Command> = ids.into_iter().map(|id| Command::RemoveNode { id }).collect();
        let (mut commands, removed_definitions) =
            self.add_definition_removals(commands, &removed_nodes);
        let notes = self.delete_selected_note_commands();
        let count = describe_counts(&[(removed_nodes.len(), "node"), (notes.len(), "note")]);
        commands.extend(notes);
        if self.apply_commands(&commands, Some("cut-nodes")) {
            self.close_tabs_for_removed_definitions(&removed_definitions);
            self.selected_nodes.clear();
            self.selected_notes.clear();
            self.selected_connections.clear();
            if !commands_are_layout_only(&commands) {
                self.viewer_breakpoint = None;
                self.evaluate();
            }
            self.status = format!("Cut {count}");
        }
    }

    fn delete_selected_note_commands(&self) -> Vec<Command> {
        self.session.as_ref().map_or_else(Vec::new, |session| {
            delete_note_commands(session.document(), &self.selected_notes)
        })
    }

    fn paste_nodes(&mut self, text: String, origin: Option<egui::Pos2>) {
        let payload = match parse_node_clipboard(&text) {
            Ok(payload) => payload,
            Err(error) => {
                self.status = format!("Paste failed: clipboard is not node JSON ({error})");
                return;
            }
        };
        if payload.nodes.is_empty() && payload.notes.is_empty() {
            self.status = "Paste failed: clipboard has no nodes or notes".to_owned();
            return;
        }
        let Some(session) = &self.session else {
            self.status = "No document".to_owned();
            return;
        };
        let (commands, selected_nodes, selected_notes) =
            paste_plan(session.document(), payload, origin);
        self.selected_nodes = selected_nodes;
        self.selected_notes = selected_notes;
        self.selected_connections.clear();
        if self.apply_commands(&commands, Some("paste-nodes")) {
            self.evaluate_unless_layout_only(&commands);
            self.status = format!("Pasted {}", self.selected_items());
        } else {
            self.selected_nodes.clear();
            self.selected_notes.clear();
        }
    }

    /// Enter a node through a double-click.
    ///
    /// Selection is handled separately and always runs first; activation then
    /// decides what "enter" means. Keep this as the one place that policy lives.
    fn activate_node(&mut self, id: &str) {
        let Some(node_type) = self
            .session
            .as_ref()
            .and_then(|session| session.document().nodes.iter().find(|node| node.id == id))
            .map(|node| node.node_type.clone())
        else {
            return;
        };
        match node_activation(&node_type) {
            NodeActivation::EnterGroup => self.enter_group(id),
            NodeActivation::EnterGraph => self.enter_graph(id),
            NodeActivation::EditScript => {
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_nodes.insert(id.to_owned());
                self.selected_connections.clear();
                if self.open_script_editor(id) {
                    self.open_inspector();
                    self.sync_selection_preview();
                    self.status = format!("Editing script {id}");
                    self.egui_ctx.request_repaint();
                }
            }
            NodeActivation::EditDrawing => {
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_nodes.insert(id.to_owned());
                self.selected_connections.clear();
                if self.open_drawing_editor(id) {
                    self.open_inspector();
                    self.sync_selection_preview();
                    self.status = format!("Viewing 2D Drawing {id}");
                    self.egui_ctx.request_repaint();
                }
            }
            NodeActivation::EditBom => {
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_nodes.insert(id.to_owned());
                self.selected_connections.clear();
                if self.open_bom_editor(id) {
                    self.open_inspector();
                    self.sync_selection_preview();
                    self.status = format!("Viewing Bill of Materials {id}");
                    self.egui_ctx.request_repaint();
                }
            }
            NodeActivation::EditKeyframe => {
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_nodes.insert(id.to_owned());
                self.selected_connections.clear();
                if self.open_keyframe_editor(id) {
                    self.open_inspector();
                    self.sync_selection_preview();
                    self.status = format!("Editing Keyframes {id}");
                    self.egui_ctx.request_repaint();
                }
            }
            NodeActivation::EditMotionPlan => {
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_nodes.insert(id.to_owned());
                self.selected_connections.clear();
                if self.open_motion_plan_editor(id) {
                    self.open_inspector();
                    self.sync_selection_preview();
                    self.status = format!("Editing Motion Plan {id}");
                    self.egui_ctx.request_repaint();
                }
            }
            NodeActivation::EditForm => {
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_nodes.insert(id.to_owned());
                self.selected_connections.clear();
                self.editing_sketch = None;
                if let Some(node) = self
                    .session
                    .as_ref()
                    .and_then(|session| session.document().nodes.iter().find(|n| n.id == id))
                    .cloned()
                {
                    self.form_gui.sync(&node.id, &node.values);
                    self.editing_form = Some(node.id);
                    self.open_inspector();
                    self.sync_visible_datums();
                    self.status = format!("Editing Form {id}");
                    self.egui_ctx.request_repaint();
                }
            }
            NodeActivation::EditNode => {
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_nodes.insert(id.to_owned());
                self.selected_connections.clear();
                let expected = self
                    .session
                    .as_ref()
                    .and_then(|session| edit_preview_input(session.document(), id));
                if self.edit_preview_target != expected {
                    self.edit_preview = None;
                    self.edit_preview_target = None;
                    // The selection prefetch may have produced the same key but
                    // not the branch mesh; force the main pass to refresh.
                }
                self.edit_target = Some(id.to_owned());
                self.open_inspector();
                self.status = format!("Editing {id}");
                self.evaluate();
            }
        }
    }

    fn apply_form_edit_action(&mut self, node_id: &str, action: FormEditAction) {
        match action {
            FormEditAction::SetCage(value) => {
                if self.apply_commands(
                    &[Command::SetValue {
                        node: node_id.to_owned(),
                        field: "cage".to_owned(),
                        value,
                    }],
                    Some("form-edit"),
                ) {
                    self.preserve_view_for_next_mesh = true;
                    self.evaluate();
                }
            }
            FormEditAction::ResetCage => {
                if self.apply_commands(
                    &[Command::SetValue {
                        node: node_id.to_owned(),
                        field: "cage".to_owned(),
                        value: serde_json::Value::Null,
                    }],
                    Some("form-reset"),
                ) {
                    self.preserve_view_for_next_mesh = true;
                    self.evaluate();
                }
            }
            FormEditAction::Exit => {
                self.editing_form = None;
                self.egui_ctx.request_repaint();
            }
        }
    }

    fn script_node_fields(node: &GraphNode) -> (String, String, String) {
        let display_name = inspector::node_title(node);
        let language = node
            .values
            .get("language")
            .and_then(serde_json::Value::as_str)
            .filter(|lang| !lang.trim().is_empty())
            .unwrap_or(nodecraft_node_contract::DEFAULT_SCRIPT_LANGUAGE)
            .to_owned();
        let default_code = if language == "partdown" {
            nodecraft_engine::script_partdown::DEFAULT_PARTDOWN_CODE
        } else {
            nodecraft_node_contract::DEFAULT_SCRIPT_CODE
        };
        let code = node
            .values
            .get("code")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(default_code)
            .to_owned();
        (display_name, language, code)
    }

    fn script_diagnostics_for(
        &self,
        node_id: &str,
        language: &str,
        code: &str,
    ) -> Vec<ScriptDiagnostic> {
        let mut diagnostics: Vec<ScriptDiagnostic> =
            nodecraft_engine::script_rhai::lint_script(language, code)
                .into_iter()
                .map(|diag| ScriptDiagnostic {
                    line: diag.line,
                    column: diag.column,
                    end_column: diag.end_column,
                    severity: match diag.severity {
                        nodecraft_engine::script_rhai::ScriptLintSeverity::Error => {
                            DiagnosticSeverity::Error
                        }
                        nodecraft_engine::script_rhai::ScriptLintSeverity::Warning => {
                            DiagnosticSeverity::Warning
                        }
                    },
                    message: diag.message,
                })
                .collect();
        if let Some(runtime_error) = self.node_error_messages.get(node_id)
            && !diagnostics.iter().any(|diag| {
                diag.severity == DiagnosticSeverity::Error && diag.message == *runtime_error
            })
        {
            diagnostics.push(ScriptDiagnostic {
                line: 1,
                column: 1,
                end_column: None,
                severity: DiagnosticSeverity::Error,
                message: runtime_error.clone(),
            });
        }
        diagnostics
    }

    fn current_script_editor_scope(&self) -> Option<(u64, u64)> {
        self.tabs.get(self.active_tab).map(|tab| (tab.id, self.session_generation))
    }

    fn open_script_editor(&mut self, node_id: &str) -> bool {
        let Some((display_name, language, code)) = self
            .session
            .as_ref()
            .and_then(|session| session.document().nodes.iter().find(|node| node.id == node_id))
            .filter(|node| nodecraft_node_contract::is_script_node(&node.node_type))
            .map(Self::script_node_fields)
        else {
            return false;
        };
        self.close_tool_dock();
        self.close_drawing_editor();
        self.close_bom_editor();
        self.close_keyframe_editor();
        self.close_motion_plan_editor();
        self.tool_search_open = false;
        self.tool_menu_rect = None;
        self.script_editor =
            Some(ScriptEditorState::open(node_id.to_owned(), display_name, language, code));
        self.script_editor_scope = self.current_script_editor_scope();
        self.refresh_script_editor_diagnostics();
        true
    }

    fn close_script_editor(&mut self) {
        self.script_editor = None;
        self.script_editor_scope = None;
        self.script_editor_runtime_error = None;
    }

    fn drawing_node_display_name(node: &GraphNode) -> String {
        let title = node
            .values
            .get("title")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .unwrap_or_default();
        if !title.is_empty() && !title.eq_ignore_ascii_case("drawing") {
            format!("2D Drawing · {title}")
        } else {
            "2D Drawing".to_owned()
        }
    }

    fn open_drawing_editor(&mut self, node_id: &str) -> bool {
        let Some(display_name) = self
            .session
            .as_ref()
            .and_then(|session| session.document().nodes.iter().find(|node| node.id == node_id))
            .filter(|node| node.node_type == "drawing")
            .map(Self::drawing_node_display_name)
        else {
            return false;
        };
        self.close_tool_dock();
        self.close_script_editor();
        self.close_bom_editor();
        self.close_keyframe_editor();
        self.close_motion_plan_editor();
        self.tool_search_open = false;
        self.tool_menu_rect = None;
        self.drawing_editor =
            Some(crate::drawing_editor::DrawingEditorState::open(node_id.to_owned(), display_name));
        self.drawing_editor_scope = self.current_script_editor_scope();
        if self.active_drawing_sheet(node_id).is_none() {
            self.evaluate();
        }
        true
    }

    fn close_drawing_editor(&mut self) {
        self.drawing_editor = None;
        self.drawing_editor_scope = None;
    }

    fn sync_drawing_editor(&mut self) {
        let Some(node_id) = self.drawing_editor.as_ref().map(|e| e.node_id.clone()) else {
            return;
        };
        if self.drawing_editor_scope != self.current_script_editor_scope() {
            self.close_drawing_editor();
            return;
        }
        let Some(display_name) = self
            .session
            .as_ref()
            .and_then(|session| session.document().nodes.iter().find(|node| node.id == node_id))
            .filter(|node| node.node_type == "drawing")
            .map(Self::drawing_node_display_name)
        else {
            self.close_drawing_editor();
            return;
        };
        if let Some(editor) = self.drawing_editor.as_mut() {
            editor.display_name = display_name;
        }
    }

    fn active_drawing_sheet(&self, node_id: &str) -> Option<nodecraft_engine::DrawingSheet> {
        let report = self.node_reports.get(node_id)?;
        let raw = report.get("_drawing_sheet")?;
        serde_json::from_value(raw.clone()).ok()
    }

    fn active_drawing_svg(&self, node_id: &str) -> Option<String> {
        let report = self.node_reports.get(node_id)?;
        report.get("_drawing_svg").and_then(serde_json::Value::as_str).map(str::to_owned)
    }

    fn open_bom_editor(&mut self, node_id: &str) -> bool {
        let Some(display_name) = self
            .session
            .as_ref()
            .and_then(|session| session.document().nodes.iter().find(|node| node.id == node_id))
            .filter(|node| node.node_type == "bom")
            .map(inspector::node_title)
        else {
            return false;
        };
        self.close_tool_dock();
        self.close_script_editor();
        self.close_drawing_editor();
        self.close_keyframe_editor();
        self.close_motion_plan_editor();
        self.tool_search_open = false;
        self.tool_menu_rect = None;
        self.bom_editor =
            Some(crate::bom_editor::BomEditorState::open(node_id.to_owned(), display_name));
        self.bom_editor_scope = self.current_script_editor_scope();
        if self.active_bom_report(node_id).is_none() {
            self.evaluate();
        }
        true
    }

    fn close_bom_editor(&mut self) {
        self.bom_editor = None;
        self.bom_editor_scope = None;
        self.viewport.clear_selected_bodies();
    }

    fn open_keyframe_editor(&mut self, node_id: &str) -> bool {
        let Some(display_name) = self
            .session
            .as_ref()
            .and_then(|session| session.document().nodes.iter().find(|node| node.id == node_id))
            .filter(|node| node.node_type == "keyframe")
            .map(inspector::node_title)
        else {
            return false;
        };
        self.close_tool_dock();
        self.close_script_editor();
        self.close_drawing_editor();
        self.close_bom_editor();
        self.close_motion_plan_editor();
        self.tool_search_open = false;
        self.tool_menu_rect = None;
        self.keyframe_editor = Some(crate::keyframe_editor::KeyframeEditorState::open(
            node_id.to_owned(),
            display_name,
        ));
        self.keyframe_editor_scope = self.current_script_editor_scope();
        true
    }

    fn close_keyframe_editor(&mut self) {
        self.keyframe_editor = None;
        self.keyframe_editor_scope = None;
    }

    fn sync_keyframe_editor(&mut self) {
        let Some(node_id) = self.keyframe_editor.as_ref().map(|e| e.node_id.clone()) else {
            return;
        };
        if self.keyframe_editor_scope != self.current_script_editor_scope() {
            self.close_keyframe_editor();
            return;
        }
        let Some(display_name) = self
            .session
            .as_ref()
            .and_then(|session| session.document().nodes.iter().find(|node| node.id == node_id))
            .filter(|node| node.node_type == "keyframe")
            .map(inspector::node_title)
        else {
            self.close_keyframe_editor();
            return;
        };
        if let Some(editor) = self.keyframe_editor.as_mut() {
            editor.display_name = display_name;
        }
    }

    fn open_motion_plan_editor(&mut self, node_id: &str) -> bool {
        let Some(display_name) = self
            .session
            .as_ref()
            .and_then(|session| session.document().nodes.iter().find(|node| node.id == node_id))
            .filter(|node| node.node_type == "motionplan")
            .map(inspector::node_title)
        else {
            return false;
        };
        self.close_tool_dock();
        self.close_script_editor();
        self.close_drawing_editor();
        self.close_bom_editor();
        self.close_keyframe_editor();
        self.tool_search_open = false;
        self.tool_menu_rect = None;
        self.motion_plan_editor = Some(crate::motion_plan_editor::MotionPlanEditorState::open(
            node_id.to_owned(),
            display_name,
        ));
        self.motion_plan_editor_scope = self.current_script_editor_scope();
        true
    }

    fn close_motion_plan_editor(&mut self) {
        self.motion_plan_editor = None;
        self.motion_plan_editor_scope = None;
    }

    fn sync_motion_plan_editor(&mut self) {
        let Some(node_id) = self.motion_plan_editor.as_ref().map(|e| e.node_id.clone()) else {
            return;
        };
        if self.motion_plan_editor_scope != self.current_script_editor_scope() {
            self.close_motion_plan_editor();
            return;
        }
        let Some(display_name) = self
            .session
            .as_ref()
            .and_then(|session| session.document().nodes.iter().find(|node| node.id == node_id))
            .filter(|node| node.node_type == "motionplan")
            .map(inspector::node_title)
        else {
            self.close_motion_plan_editor();
            return;
        };
        if let Some(editor) = self.motion_plan_editor.as_mut() {
            editor.display_name = display_name;
        }
    }

    fn sync_bom_editor(&mut self) {
        let Some(node_id) = self.bom_editor.as_ref().map(|e| e.node_id.clone()) else {
            return;
        };
        if self.bom_editor_scope != self.current_script_editor_scope() {
            self.close_bom_editor();
            return;
        }
        let Some(display_name) = self
            .session
            .as_ref()
            .and_then(|session| session.document().nodes.iter().find(|node| node.id == node_id))
            .filter(|node| node.node_type == "bom")
            .map(inspector::node_title)
        else {
            self.close_bom_editor();
            return;
        };
        if let Some(editor) = self.bom_editor.as_mut() {
            editor.sync_title(&display_name);
        }
    }

    fn active_bom_report(&self, node_id: &str) -> Option<nodecraft_engine::BomReport> {
        let report = self.node_reports.get(node_id)?;
        let raw = report.get("_bom_report")?;
        serde_json::from_value(raw.clone()).ok()
    }

    pub(super) fn reset_drawing_layout(&mut self) {
        let Some(node_id) = self.drawing_editor.as_ref().map(|e| e.node_id.clone()) else {
            return;
        };
        let cmd = Command::SetValue {
            node: node_id.clone(),
            field: "viewOffsets".to_owned(),
            value: serde_json::json!({}),
        };
        if self.apply_commands(&[cmd], Some(&format!("drawing-reset:{node_id}"))) {
            if let Some(editor) = self.drawing_editor.as_mut() {
                editor.request_fit();
            }
            self.evaluate();
        }
    }

    pub(super) fn export_active_drawing_svg(&mut self, ctx: &egui::Context) {
        let Some(node_id) = self.drawing_editor.as_ref().map(|e| e.node_id.clone()) else {
            return;
        };
        let Some(svg) = self.active_drawing_svg(&node_id) else {
            self.status = "No 2D Drawing SVG available yet.".to_owned();
            return;
        };
        let suggested_name = self
            .session
            .as_ref()
            .and_then(|s| s.document().nodes.iter().find(|n| n.id == node_id))
            .and_then(|n| n.values.get("outputFile"))
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .unwrap_or("drawing.svg")
            .to_owned();
        self.start_dialog(
            ctx,
            DialogAction::SaveDrawingSvg { svg },
            FileDialogKind::SaveSvg { suggested_name },
        );
    }

    fn refresh_script_editor_diagnostics(&mut self) {
        let Some((node_id, language, code)) = self
            .script_editor
            .as_ref()
            .map(|editor| (editor.node_id.clone(), editor.language.clone(), editor.code.clone()))
        else {
            self.script_editor_runtime_error = None;
            return;
        };
        let diagnostics = self.script_diagnostics_for(&node_id, &language, &code);
        let runtime_error = self.node_error_messages.get(&node_id).cloned();
        if let Some(editor) = self.script_editor.as_mut() {
            editor.diagnostics = diagnostics;
        }
        self.script_editor_runtime_error = runtime_error;
    }

    fn sync_script_editor(&mut self) {
        let Some(node_id) = self.script_editor.as_ref().map(|editor| editor.node_id.clone()) else {
            return;
        };
        if self.script_editor_scope != self.current_script_editor_scope() {
            self.close_script_editor();
            return;
        }
        let Some((display_name, language, committed_code)) = self
            .session
            .as_ref()
            .and_then(|session| session.document().nodes.iter().find(|node| node.id == node_id))
            .filter(|node| nodecraft_node_contract::is_script_node(&node.node_type))
            .map(Self::script_node_fields)
        else {
            self.close_script_editor();
            return;
        };
        let mut needs_diag_refresh =
            self.node_error_messages.get(&node_id) != self.script_editor_runtime_error.as_ref();
        if let Some(editor) = self.script_editor.as_mut() {
            let previous_code = editor.code.clone();
            let previous_lang = editor.language.clone();
            editor.set_language(&language);
            editor.sync_committed(&display_name, &committed_code);
            if editor.code != previous_code || editor.language != previous_lang {
                needs_diag_refresh = true;
            }
        }
        if needs_diag_refresh {
            self.refresh_script_editor_diagnostics();
        }
    }

    /// Branch ghost overlay shown while a transform edit target is active.
    ///
    /// Only used when the breakpoint result has consumed the edited branch
    /// (no per-body provenance). The raw input mesh is placed through the same
    /// downstream chain the gizmo uses, then drawn over a dimmed breakpoint mesh.
    fn transform_ghost(&self) -> Option<TransformGhost> {
        if self.gizmo_drag.is_some() {
            return None;
        }
        let session = self.session.as_ref()?;
        transform_ghost_for(
            session.document(),
            self.edit_target.as_deref()?,
            self.eval_target.as_deref()?,
            self.edit_preview.as_ref(),
            self.mesh.as_ref(),
            ghost_alpha(&self.viewport.view()),
        )
    }

    fn refresh_edit_overlay(&mut self) {
        let Some(ghost) = self.transform_ghost() else {
            return;
        };
        self.viewport.set_edit_ghost(
            &ghost.base,
            &ghost.branch,
            ghost.base_transform.to_column_major_f32(),
            ghost.alpha,
        );
    }

    fn selected_transform_gizmo(&self) -> Option<Gizmo> {
        if !selection_is_edit_target(&self.selected_nodes, self.edit_target.as_deref()) {
            return None;
        }
        let selected_id = self.selected_nodes.iter().next()?.clone();
        let session = self.session.as_ref()?;
        let document = session.document();
        let node = document.nodes.iter().find(|node| node.id == selected_id)?;
        if node.node_type != "translate" {
            return None;
        }
        // Use the target that the viewport is actually displaying, not the
        // separate viewer-breakpoint state.
        let target = self.eval_target.as_deref()?;
        let frame = transform_frame(document, &selected_id, target)?;
        let axes = [
            frame.axes_basis.apply_vector([1.0, 0.0, 0.0]),
            frame.axes_basis.apply_vector([0.0, 1.0, 0.0]),
            frame.axes_basis.apply_vector([0.0, 0.0, 1.0]),
        ];
        let local_axes =
            node.values.get("space").and_then(serde_json::Value::as_str) == Some("local");
        // If this Transform moves a datum (plane/axis) or a sketch attached to
        // a construction plane, anchor the gizmo pivot at that datum's origin
        // plus the translate offset so it sits right on the geometry.
        let base_origin = self.upstream_datum_origin(document, &selected_id).unwrap_or([0.0; 3]);
        let pivot = frame.chain.apply_point([
            base_origin[0] + frame.translate.x,
            base_origin[1] + frame.translate.y,
            base_origin[2] + frame.translate.z,
        ]);
        Some(Gizmo {
            node_id: selected_id,
            pivot,
            x: frame.translate.x,
            y: frame.translate.y,
            z: frame.translate.z,
            rx: frame.translate.rx,
            ry: frame.translate.ry,
            rz: frame.translate.rz,
            world_to_local: frame.chain.inverse_linear(),
            axes,
            local_axes,
        })
    }

    fn selected_datum_handle(&self) -> Option<crate::viewer_gizmo::DatumHandle> {
        use crate::viewer_gizmo::{DatumHandle, DatumHandleKind};
        if !selection_is_edit_target(&self.selected_nodes, self.edit_target.as_deref()) {
            return None;
        }
        let selected_id = self.selected_nodes.iter().next()?.clone();
        let session = self.session.as_ref()?;
        let document = session.document();
        let node = document.nodes.iter().find(|node| node.id == selected_id)?;
        if node.node_type != "plane" {
            return None;
        }
        let mode = nodecraft_node_contract::resolve_text("plane", &node.values, "mode")
            .as_deref()
            .unwrap_or("face")
            .to_ascii_lowercase();
        if mode != "along-path" {
            return None;
        }
        let (_, evaluation) = self.last_exact.as_ref()?;
        let plane =
            evaluation.exact_parts.get(&selected_id)?.datums.iter().find_map(|d| match d {
                nodecraft_exact::Datum::Plane(plane) => Some(*plane),
                _ => None,
            })?;
        let flip =
            nodecraft_node_contract::resolve_bool("plane", &node.values, "flip").unwrap_or(false);
        let distance = nodecraft_node_contract::resolve_number("plane", &node.values, "distance")
            .unwrap_or(0.5);
        let sign = if flip { -1.0 } else { 1.0 };
        let dir = [plane.normal[0] * sign, plane.normal[1] * sign, plane.normal[2] * sign];
        let span = self.viewport.display_radius().unwrap_or(80.0).max(20.0);
        Some(DatumHandle {
            node_id: selected_id,
            field: "distance".into(),
            origin: plane.origin,
            value: distance,
            kind: DatumHandleKind::Linear {
                dir,
                unit: "",
                snap_step: 0.05,
                scale: 1.0 / span,
                clamp: Some((0.0, 1.0)),
            },
        })
    }

    fn upstream_datum_origin(&self, document: &GraphDocument, node_id: &str) -> Option<[f64; 3]> {
        let (_, evaluation) = self.last_exact.as_ref()?;
        let source = document
            .connections
            .iter()
            .find(|link| link.to == node_id && (link.input == "shape" || link.input == "profile"))
            .map(|link| link.from.as_str())?;
        if let Some(part) = evaluation.exact_parts.get(source)
            && let Some(datum) = part.datums.first()
        {
            return Some(match datum {
                nodecraft_exact::Datum::Axis(axis) => axis.origin,
                nodecraft_exact::Datum::Plane(plane) => plane.origin,
            });
        }
        // Sketch attached to a construction plane: walk one hop to its plane input.
        let plane = self.sketch_datum_plane(source)?;
        Some(plane.origin)
    }

    /// Resolve the immutable parts of a drag preview — the downstream placement
    /// chain and the display bodies it feeds — once, when the drag starts.
    /// True when `node` directly transforms a raw sketch/spline/curve/plane
    /// (rather than a 3D solid generated from one). Stops at 3D solid
    /// generators and features (`extrude`, `revolve`, `loft`, `sweep`, `pipe`,
    /// `fillet`, `chamfer`, etc.) so sketch-based solids still get their 3D
    /// edit ghost and pickable edges.
    fn transform_input_contains_sketch(document: &GraphDocument, node: &str) -> bool {
        let mut seen = HashSet::new();
        let mut stack = vec![node.to_owned()];
        while let Some(id) = stack.pop() {
            if !seen.insert(id.clone()) {
                continue;
            }
            let Some(current) = document.nodes.iter().find(|node| node.id == id) else {
                continue;
            };
            if matches!(current.node_type.as_str(), "sketch" | "spline" | "helix" | "plane") {
                return true;
            }
            if !matches!(
                current.node_type.as_str(),
                "translate"
                    | "mirror"
                    | "scale"
                    | "linearpattern"
                    | "circularpattern"
                    | "combine"
                    | "look"
                    | "groupinput"
                    | "groupoutput"
            ) {
                continue;
            }
            for link in document.connections.iter().filter(|link| link.to == id) {
                stack.push(link.from.clone());
            }
        }
        false
    }

    fn begin_gizmo_preview(&self, node: &GraphNode) -> Option<GizmoDragPreview> {
        use nodecraft_session::placement::Affine3;
        if node.node_type != "translate" {
            return None;
        }
        let session = self.session.as_ref()?;
        let document = session.document();
        let target = self.eval_target.as_deref()?;
        if target == node.id {
            // Editing the displayed transform itself: the merged breakpoint body
            // is the thing being moved, so its own placement is the whole delta.
            return Some(GizmoDragPreview {
                node_id: node.id.clone(),
                start_values: node.values.clone(),
                chain: Affine3::identity(),
                base_transform: Affine3::identity(),
                preview_mesh: None,
                branch_preview: false,
            });
        }
        // Any upstream edit point uses the single transform-ghost path. If the
        // branch mesh is not ready, show no preview rather than falling back to
        // the breakpoint mesh.
        let frame = transform_frame(document, &node.id, target)?;
        Some(GizmoDragPreview {
            node_id: node.id.clone(),
            start_values: node.values.clone(),
            chain: frame.chain,
            base_transform: frame.placement,
            // The branch mesh and its GPU plans may still be in flight. The drag
            // values can start immediately; `attach_pending_edit_ghost` adds the
            // GPU ghost when the preview evaluation returns.
            preview_mesh: None,
            branch_preview: true,
        })
    }

    /// Per-frame preview update: only the values change now. The chain and base
    /// placement are cached.
    fn refresh_gizmo_preview(&mut self) {
        let resolved = match self.gizmo_drag.as_ref() {
            Some(drag) => {
                let current = self.session.as_ref().and_then(|session| {
                    session
                        .document()
                        .nodes
                        .iter()
                        .find(|node| node.id == drag.node_id)
                        .map(|node| node.values.clone())
                });
                current.map(|current| {
                    let delta = nodecraft_session::placement::preview_transform(
                        drag.chain,
                        &drag.start_values,
                        &current,
                    );
                    if drag.branch_preview {
                        delta.compose(drag.base_transform).to_column_major_f32()
                    } else {
                        delta.to_column_major_f32()
                    }
                })
            }
            None => None,
        };
        let matrix = resolved;
        let alpha = self
            .gizmo_drag
            .as_ref()
            .is_some_and(|drag| drag.branch_preview)
            .then(|| ghost_alpha(&self.viewport.view()))
            .unwrap_or(1.0);
        if self.gizmo_drag.as_ref().is_some_and(|drag| drag.branch_preview) {
            self.viewport.update_ghost_transform(matrix, alpha);
        } else {
            self.viewport.set_preview_transform(matrix, alpha);
        }
    }

    /// If an upstream drag started before the branch preview mesh arrived,
    /// attach the ghost as soon as the evaluation delivers it.
    fn attach_pending_edit_ghost(&mut self) {
        let Some(edit_preview) = self.edit_preview.clone() else { return };
        let Some(drag) = self.gizmo_drag.as_ref() else { return };
        if !drag.branch_preview || drag.preview_mesh.is_some() {
            return;
        }
        if !self.viewport.has_edit_ghost_plans() {
            return;
        }
        let (Some(edit_target), Some(target)) =
            (self.edit_target.clone(), self.eval_target.clone())
        else {
            return;
        };
        let Some(session) = self.session.as_ref() else { return };
        let document = session.document();
        let ghost = transform_ghost_for(
            document,
            &edit_target,
            &target,
            Some(&edit_preview),
            self.mesh.as_ref(),
            ghost_alpha(&self.viewport.view()),
        );
        let Some(ghost) = ghost else { return };
        let current = document
            .nodes
            .iter()
            .find(|node| node.id == drag.node_id)
            .map(|node| node.values.clone());
        let Some(current) = current else { return };
        let delta = nodecraft_session::placement::preview_transform(
            drag.chain,
            &drag.start_values,
            &current,
        );
        let matrix = delta.compose(drag.base_transform).to_column_major_f32();
        let alpha = ghost_alpha(&self.viewport.view());
        let branch = ghost.branch.clone();
        self.viewport.set_edit_ghost(&ghost.base, &branch, matrix, alpha);
        if let Some(drag) = self.gizmo_drag.as_mut() {
            drag.preview_mesh = Some(branch);
        }
    }

    /// Consume one frame of transform-triad state: write the live values to the
    /// document, move the display mesh with a preview transform, and re-evaluate
    /// exactly once when the drag is released.
    fn handle_gizmo_update(&mut self, selected_node: Option<&GraphNode>) {
        let Some(update) = self.viewport.take_gizmo_update() else {
            // Without a triad frame a drag cannot continue (selection changed,
            // chrome hidden, or the document was replaced); retire its preview
            // rather than leaving the display geometry displaced.
            if self.gizmo_dragging || self.gizmo_drag.is_some() {
                self.gizmo_dragging = false;
                self.gizmo_drag = None;
                self.gizmo_edited = false;
                if self.gizmo_publish_pending {
                    self.gizmo_publish_pending = false;
                    let started = Instant::now();
                    self.publish_active_document();
                    if std::env::var_os("NODECRAFT_TIMELINE").is_some() {
                        eprintln!("[gizmo] publish {}ms", started.elapsed().as_millis());
                    }
                }
                self.viewport.set_preview_transform(None, 1.0);
            }
            return;
        };
        // A click on an arrow or ring selects the field it drives in the
        // inspector, without moving it. The update carries the field; the
        // inspector consumes it below.
        if let Some(field) = update.focus.clone()
            && let Some(node) = selected_node
                .filter(|node| matches!(node.node_type.as_str(), "translate" | "plane"))
        {
            self.gizmo_focus = Some((node.id.clone(), field));
        }
        let is_translate = selected_node.is_some_and(|node| node.node_type == "translate");
        let is_plane = selected_node.is_some_and(|node| node.node_type == "plane");
        self.gizmo_dragging = update.dragging;
        if update.started {
            self.gizmo_drag = if is_translate {
                selected_node.and_then(|node| self.begin_gizmo_preview(node))
            } else {
                None
            };
            self.gizmo_edited = false;
            self.gizmo_publish_pending = false;
            if let Some(mesh) = self.gizmo_drag.as_ref().and_then(|drag| drag.preview_mesh.clone())
                && !self.gizmo_drag.as_ref().is_some_and(|drag| drag.branch_preview)
            {
                self.viewport.set_mesh_preserving_camera(Some(&mesh));
            }
            // The service-published edit ghost may already have arrived before
            // the drag began; attach it now instead of waiting for another
            // preview result.
            if is_translate {
                self.attach_pending_edit_ghost();
            }
        }
        if let Some(node) = selected_node
            && (is_translate || is_plane)
            && !update.changes.is_empty()
        {
            // One command batch per frame: each separate apply would clone and
            // dirty-walk the document again. For `translate` nodes, fold scalar
            // gizmo deltas into the composite `pos` (Vec3) and `rot` (Quat)
            // contract fields so the gizmo and inspector share one source of truth.
            let commands: Vec<Command> = if is_translate {
                let mut pos =
                    nodecraft_node_contract::resolve_vec3("translate", &node.values, "pos")
                        .unwrap_or([0.0; 3]);
                let mut rot_euler = nodecraft_node_contract::quat_to_euler_deg(
                    nodecraft_node_contract::resolve_quat("translate", &node.values, "rot")
                        .unwrap_or([0.0, 0.0, 0.0, 1.0]),
                );
                let mut pos_changed = false;
                let mut rot_changed = false;
                let mut extra = Vec::new();
                for (field, value) in update.changes {
                    match field.as_str() {
                        "x" => {
                            pos[0] = value;
                            pos_changed = true;
                        }
                        "y" => {
                            pos[1] = value;
                            pos_changed = true;
                        }
                        "z" => {
                            pos[2] = value;
                            pos_changed = true;
                        }
                        "rx" => {
                            rot_euler[0] = value;
                            rot_changed = true;
                        }
                        "ry" => {
                            rot_euler[1] = value;
                            rot_changed = true;
                        }
                        "rz" => {
                            rot_euler[2] = value;
                            rot_changed = true;
                        }
                        _ => extra.push(Command::SetValue {
                            node: node.id.clone(),
                            field,
                            value: serde_json::Value::from(value),
                        }),
                    }
                }
                if pos_changed {
                    extra.push(Command::SetValue {
                        node: node.id.clone(),
                        field: "pos".to_owned(),
                        value: serde_json::json!(pos),
                    });
                }
                if rot_changed {
                    extra.push(Command::SetValue {
                        node: node.id.clone(),
                        field: "rot".to_owned(),
                        value: serde_json::json!(nodecraft_node_contract::euler_deg_to_quat(
                            rot_euler
                        )),
                    });
                }
                extra
            } else {
                update
                    .changes
                    .into_iter()
                    .map(|(field, value)| Command::SetValue {
                        node: node.id.clone(),
                        field,
                        value: serde_json::Value::from(value),
                    })
                    .collect()
            };
            let started = Instant::now();
            let changed = self.apply_commands(&commands, Some(&format!("gizmo:{}", node.id)));
            if std::env::var_os("NODECRAFT_TIMELINE").is_some() {
                eprintln!("[gizmo] apply_commands {}ms", started.elapsed().as_millis());
            }
            self.gizmo_edited |= changed;
            if is_plane && changed {
                self.preserve_view_for_next_mesh = true;
                self.evaluate();
            }
        }
        if is_translate && (update.dragging || update.started || update.ended) {
            // The session now holds this frame's values, so the delta maps the
            // last evaluated geometry onto the dragged placement.
            self.refresh_gizmo_preview();
        }
        if update.ended {
            let had_preview_mesh =
                self.gizmo_drag.as_ref().is_some_and(|drag| drag.preview_mesh.is_some());
            self.gizmo_dragging = false;
            self.gizmo_drag = None;
            if self.gizmo_edited {
                self.gizmo_edited = false;
                if self.gizmo_publish_pending {
                    self.gizmo_publish_pending = false;
                    self.publish_active_document();
                }
                // Keep the preview on screen while the kernel catches up; the
                // authoritative mesh retires it when it arrives.
                self.preserve_view_for_next_mesh = true;
                let started = Instant::now();
                self.evaluate();
                if std::env::var_os("NODECRAFT_TIMELINE").is_some() {
                    eprintln!("[gizmo] release evaluate {}ms", started.elapsed().as_millis());
                }
                if self.eval_pending.is_none() {
                    // Nothing started (the viewed target is unaffected), so no
                    // new mesh will replace the preview.
                    self.viewport.set_preview_transform(None, 1.0);
                    if had_preview_mesh {
                        self.viewport.set_mesh_preserving_camera(self.mesh.as_ref());
                    }
                }
            } else {
                self.viewport.set_preview_transform(None, 1.0);
                if had_preview_mesh {
                    self.viewport.set_mesh_preserving_camera(self.mesh.as_ref());
                }
            }
        }
    }

    /// Make the active editor revision the canonical document that linked roots
    /// flatten from. Tabs remain views; the document store is the shared source.
    fn publish_active_document(&mut self) {
        if self.active_definition_view().is_some() {
            return;
        }
        let Some(session) = &self.session else { return };
        let Some(tab) = self.tabs.get(self.active_tab) else { return };
        self.documents.publish_document(&tab.document_id, session.document());
    }

    fn active_definition_view(&self) -> Option<(String, String)> {
        let tab = self.tabs.get(self.active_tab)?;
        let meta = self.group_tabs.get(&tab.id)?;
        Some((meta.view.document_id.clone(), meta.view.definition_id.clone()?))
    }

    /// Definition-backed tabs edit the parent document session directly. The
    /// visible child session is a projection and is refreshed without its own
    /// history; the parent session owns the undo entry.
    fn apply_definition_view_commands(
        &mut self,
        source_document_id: &str,
        definition_id: &str,
        commands: &[Command],
        coalesce: Option<&str>,
        window: Duration,
    ) -> bool {
        let Some(mut parent) = self.documents.session(source_document_id).cloned() else {
            return false;
        };
        let scope = self.history_scope();
        set_session_source_hashes(&self.source_changes, &mut parent);
        match parent.apply_definition_commands_scoped(
            definition_id,
            &scope,
            commands,
            coalesce,
            window,
        ) {
            Ok(change) if change.changed => {
                let updated = parent.document().definition(definition_id).cloned();
                let projection_definitions = parent.document().definitions.clone();
                if self.documents.set_session(source_document_id.to_owned(), parent).is_err() {
                    return false;
                }
                if let Some(updated) = updated {
                    let layout_only = commands_are_layout_only(commands);
                    let structural = commands.iter().any(|command| {
                        matches!(
                            command,
                            Command::AddNode { .. }
                                | Command::RemoveNode { .. }
                                | Command::AddDefinition { .. }
                                | Command::RemoveDefinition { .. }
                        )
                    });
                    if structural {
                        // Structural graph-view edits rebuild the projection so a
                        // newly added node/definition is present immediately rather
                        // than only after re-entering the tab.
                        let projection = GraphDocument {
                            schema_version: 1,
                            id: format!("{}::graph", updated.id),
                            root: updated,
                            definitions: projection_definitions,
                            ingested_sources: Vec::new(),
                        };
                        self.install_session(Some(Session::new(projection)));
                        self.active_session_revision =
                            self.session.as_ref().map_or(0, Session::revision);
                        if let Some(tab) = self.tabs.get_mut(self.active_tab) {
                            tab.session_generation = self.session_generation;
                        }
                        self.node_editor.request_fit();
                    } else {
                        let mut derived = false;
                        if let Some(session) = self.session.as_mut() {
                            set_session_source_hashes(&self.source_changes, &mut *session);
                            if session
                                .apply_derived_commands(&[Command::SetRootDefinition {
                                    definition: updated,
                                }])
                                .is_ok()
                            {
                                self.active_session_revision = session.revision();
                                derived = true;
                            }
                        }
                        if derived && !layout_only {}
                    }
                    if !layout_only {
                        self.auto_eval_due = Some(Instant::now());
                    }
                }
                if let Some(tab) =
                    self.tabs.iter_mut().find(|tab| tab.document_id == source_document_id)
                {
                    if !commands_are_layout_only(commands) {
                        tab.mesh = None;
                    }
                    tab.status = "Definition updated".to_owned();
                }
                true
            }
            Ok(_) => false,
            Err(error) => {
                self.error = Some(format!("Graph edit failed: {error}"));
                false
            }
        }
    }

    /// Apply an edit. Edits with the same `coalesce` key in quick succession are
    /// one undo step.
    fn apply_commands(&mut self, commands: &[Command], coalesce: Option<&str>) -> bool {
        self.apply_commands_within(commands, coalesce, Duration::from_millis(700))
    }

    fn move_nodes_and_notes(
        &mut self,
        nodes: Vec<(String, f64, f64)>,
        notes: Vec<(String, f64, f64)>,
        gesture: u64,
    ) {
        let mut commands: Vec<Command> =
            nodes.into_iter().map(|(node, x, y)| Command::SetPosition { node, x, y }).collect();
        if let Some(session) = &self.session {
            let existing = &session.document().notes;
            commands.extend(notes.into_iter().filter_map(|(id, x, y)| {
                let note = existing.iter().find(|note| note.id == id)?.clone();
                Some(Command::SetNote { note: nodecraft_session::CanvasNote { x, y, ..note } })
            }));
        }
        self.apply_gesture(&commands, gesture);
    }

    /// Apply part of one drag or typing session. However long it lasts and
    /// however often it pauses, it is one undo step.
    fn apply_gesture(&mut self, commands: &[Command], gesture: u64) -> bool {
        self.apply_commands_within(commands, Some(&format!("gesture:{gesture}")), Duration::MAX)
    }

    fn apply_commands_within(
        &mut self,
        commands: &[Command],
        coalesce: Option<&str>,
        window: Duration,
    ) -> bool {
        if let Some((source_document_id, definition_id)) = self.active_definition_view() {
            return self.apply_definition_view_commands(
                &source_document_id,
                &definition_id,
                commands,
                coalesce,
                window,
            );
        }
        let scope = self.history_scope();
        let Some(session) = self.session.as_mut() else { return false };
        set_session_source_hashes(&self.source_changes, &mut *session);
        match session.apply_commands_scoped(commands, &scope, coalesce, window) {
            Ok(change) => {
                if change.changed && !change.dirty_nodes.is_empty() {
                    self.pending_dirty.extend(change.dirty_nodes);
                    self.auto_eval_due = Some(Instant::now());
                }
                let changed = change.changed;
                if changed {
                    if !change.layout_only {
                        self.sync_data_eval();
                    }
                    if self.gizmo_dragging {
                        // A drag writes values every frame; publishing clones the
                        // whole document, so defer it until the drag releases.
                        self.gizmo_publish_pending = true;
                    } else {
                        self.publish_active_document();
                    }
                }
                changed
            }
            Err(error) => {
                self.error = Some(format!("Graph edit failed: {error}"));
                false
            }
        }
    }

    fn history_scope(&self) -> String {
        let tab_id = self.tabs.get(self.active_tab).map_or(0, |tab| tab.id);
        if let Some((_, definition_id)) = self.active_definition_view() {
            return format!("definition:{definition_id}:view:{tab_id}");
        }
        format!("view:{tab_id}")
    }

    fn can_undo(&self) -> bool {
        let scope = self.history_scope();
        if let Some((source_document_id, _)) = self.active_definition_view() {
            return self
                .documents
                .session(&source_document_id)
                .is_some_and(|session| session.has_scope_undo(&scope));
        }
        self.session.as_ref().is_some_and(|session| session.has_scope_undo(&scope))
    }

    fn can_redo(&self) -> bool {
        let scope = self.history_scope();
        if let Some((source_document_id, _)) = self.active_definition_view() {
            return self
                .documents
                .session(&source_document_id)
                .is_some_and(|session| session.has_scope_redo(&scope));
        }
        self.session.as_ref().is_some_and(|session| session.has_scope_redo(&scope))
    }

    fn definition_view_history(&mut self, redo: bool) -> bool {
        let Some((source_document_id, definition_id)) = self.active_definition_view() else {
            return false;
        };
        let Some(mut parent) = self.documents.session(&source_document_id).cloned() else {
            return false;
        };
        let scope = self.history_scope();
        set_session_source_hashes(&self.source_changes, &mut parent);
        let change = if redo { parent.redo_scope(&scope) } else { parent.undo_scope(&scope) };
        let Ok(Some(change)) = change else {
            self.status = if redo {
                "Nothing to redo in this graph".to_owned()
            } else {
                "Nothing to undo in this graph".to_owned()
            };
            return false;
        };
        let Some(updated) = parent.document().definition(&definition_id).cloned() else {
            return false;
        };
        if self.documents.set_session(source_document_id.clone(), parent).is_err() {
            return false;
        }
        let mut derived = false;
        if let Some(session) = self.session.as_mut() {
            set_session_source_hashes(&self.source_changes, &mut *session);
            if session
                .apply_derived_commands(&[Command::SetRootDefinition { definition: updated }])
                .is_ok()
            {
                self.active_session_revision = session.revision();
                derived = true;
            }
        }
        if derived {
            self.publish_active_document();
        }
        self.prune_selected_notes();
        if let Some(tab) = self.tabs.iter_mut().find(|tab| tab.document_id == source_document_id) {
            if !change.layout_only {
                tab.mesh = None;
            }
            tab.status = "Definition history".to_owned();
        }
        if !change.layout_only {
            self.evaluate();
        }
        true
    }

    fn undo(&mut self) {
        if self.active_definition_view().is_some() {
            self.definition_view_history(false);
            return;
        }
        let scope = self.history_scope();
        if self
            .session
            .as_ref()
            .is_some_and(|session| session.has_undo() && !session.has_scope_undo(&scope))
        {
            self.status = "Next undo belongs to another view".to_owned();
            return;
        }
        let before = self.session.as_ref().map(|session| node_positions(session.document()));
        let change = self.session.as_mut().and_then(|session| {
            set_session_source_hashes(&self.source_changes, &mut *session);
            session.undo_scope(&scope).ok().flatten()
        });
        if let Some(change) = change {
            self.layout_animation = None;
            let after = self.session.as_ref().map(|session| node_positions(session.document()));
            self.adopt_session_document(change.layout_only);
            self.publish_active_document();
            if let (Some(before), Some(after)) = (before, after) {
                let (start, end) = moved_positions(&before, &after);
                if !start.is_empty() {
                    self.node_position_animation = Some(NodePositionAnimation {
                        start,
                        end,
                        started: Instant::now(),
                        duration: UNDO_POSITION_ANIMATION,
                    });
                }
            }
        }
    }

    fn redo(&mut self) {
        if self.active_definition_view().is_some() {
            self.definition_view_history(true);
            return;
        }
        let scope = self.history_scope();
        if self
            .session
            .as_ref()
            .is_some_and(|session| session.has_redo() && !session.has_scope_redo(&scope))
        {
            self.status = "Next redo belongs to another view".to_owned();
            return;
        }
        let before = self.session.as_ref().map(|session| node_positions(session.document()));
        let change = self.session.as_mut().and_then(|session| {
            set_session_source_hashes(&self.source_changes, &mut *session);
            session.redo_scope(&scope).ok().flatten()
        });
        if let Some(change) = change {
            self.layout_animation = None;
            let after = self.session.as_ref().map(|session| node_positions(session.document()));
            self.adopt_session_document(change.layout_only);
            self.publish_active_document();
            if let (Some(before), Some(after)) = (before, after) {
                let (start, end) = moved_positions(&before, &after);
                if !start.is_empty() {
                    self.node_position_animation = Some(NodePositionAnimation {
                        start,
                        end,
                        started: Instant::now(),
                        duration: UNDO_POSITION_ANIMATION,
                    });
                }
            }
        }
    }

    fn begin_selection_session(&mut self, node_id: &str, field: &str) -> bool {
        let Some(session) = &self.session else { return false };
        let Some(node) = session.document().nodes.iter().find(|node| node.id == node_id) else {
            return false;
        };
        let Some((spec_field, mode)) = Self::selection_spec_for_node(node) else {
            return false;
        };
        if spec_field != field {
            return false;
        }
        let active = self.viewport.selection_mode() == mode;
        if active {
            self.viewport.set_selection_mode(crate::viewport::SelectionMode::Object);
            self.face_pick_target = None;
            self.selection_view_target = None;
            self.selection_node = None;
            self.viewport.set_edge_picking_enabled(false);
            self.sync_selection_preview();
            self.preserve_view_for_next_mesh = true;
            self.evaluate();
            return true;
        }
        let source = Self::single_geometry_input(session.document(), node).or_else(|| {
            session
                .document()
                .connections
                .iter()
                .find(|link| link.to == node.id && (link.input == "shape" || link.input == "a"))
                .map(|link| link.from.clone())
        });
        self.viewport.set_selection_mode(mode);
        self.viewport.set_edge_picking_enabled(false);
        self.selection_node = Some(node_id.to_owned());
        self.face_pick_target = source;
        self.selection_view_target = None;
        if mode == crate::viewport::SelectionMode::Edge {
            // Keep the breakpoint solid displayed. The feature's input body is
            // previewed as the transform-edit ghost and is the pickable layer.
            self.edit_target = Some(node_id.to_owned());
            if self.edit_preview_target != self.face_pick_target {
                self.edit_preview = None;
                self.edit_preview_target = None;
            }
        }
        self.viewport.clear_edge_selection();
        self.refresh_topology_picking();
        // Keep the camera where the user left it instead of refitting to the
        // feature input only.
        self.preserve_view_for_next_mesh = true;
        self.evaluate();
        true
    }

    fn end_selection_session(&mut self) {
        self.viewport.set_selection_mode(crate::viewport::SelectionMode::Object);
        self.viewport.set_edge_picking_enabled(false);
        self.viewport.clear_edge_selection();
        self.face_pick_target = None;
        self.selection_view_target = None;
        self.selection_node = None;
        if self.edit_target.is_some() && self.edge_selection_on_preview() {
            self.clear_edit_target();
        }
        self.sync_selection_preview();
        self.preserve_view_for_next_mesh = true;
        self.evaluate();
        self.egui_ctx.request_repaint();
    }

    /// Transform nodes between the edited feature and the viewed breakpoint. The
    /// engine graph stays canonical; this only re-frames display data.
    /// Selected-feature frame → displayed downstream frame, for picks and
    /// highlights while a downstream selection target is active.
    fn selection_view_affine(
        &self,
        selected: &str,
    ) -> Option<nodecraft_session::placement::Affine3> {
        let target = self.selection_view_target.as_deref()?;
        let document = self.session.as_ref()?.document();
        nodecraft_session::placement::transform_chain(document, selected, target)
    }

    /// Frame for the selected feature's result placed in
    /// the downstream view. Uses the one affine path helper, not a second
    /// graph walk.
    fn selection_result_view_affine(
        &self,
        selected: &str,
    ) -> Option<nodecraft_session::placement::Affine3> {
        let document = self.session.as_ref()?.document();
        if let Some(target) = self.selection_view_target.as_deref() {
            return nodecraft_session::placement::transform_chain(document, selected, target);
        }
        let target = engine_bridge::target_for(document, self.viewer_breakpoint.as_deref())?;
        if target == selected {
            return Some(nodecraft_session::placement::Affine3::identity());
        }
        nodecraft_session::placement::transform_chain(document, selected, &target)
    }

    fn reframe_selection_result(&self, selected: &str, mesh: &Mesh) -> Mesh {
        let Some(frame) = self.selection_result_view_affine(selected) else {
            return mesh.clone();
        };
        let mut transformed = mesh.clone();
        for vertex in &mut transformed.vertices {
            let point = frame.apply_point([
                f64::from(vertex[0]),
                f64::from(vertex[1]),
                f64::from(vertex[2]),
            ]);
            *vertex = [point[0] as f32, point[1] as f32, point[2] as f32];
        }
        for normal in &mut transformed.normals {
            let vector = frame.apply_vector([
                f64::from(normal[0]),
                f64::from(normal[1]),
                f64::from(normal[2]),
            ]);
            let length =
                (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
            if length > 0.0 {
                *normal = [
                    (vector[0] / length) as f32,
                    (vector[1] / length) as f32,
                    (vector[2] / length) as f32,
                ];
            }
        }
        transformed
    }

    fn active_selection_field(&self) -> Option<&'static str> {
        let mode = self.viewport.selection_mode();
        if mode == crate::viewport::SelectionMode::Object || self.selected_nodes.len() != 1 {
            return None;
        }
        let selected = self.selected_nodes.iter().next()?;
        let session = self.session.as_ref()?;
        let node = session.document().nodes.iter().find(|node| &node.id == selected)?;
        Self::selection_spec_for_node(node)
            .filter(|(_, required)| *required == mode)
            .map(|(field, _)| field)
    }

    fn selection_spec(node_type: &str) -> Option<(&'static str, crate::viewport::SelectionMode)> {
        Self::selection_spec_from_contract(nodecraft_node_contract::selection_spec(node_type)?)
    }

    fn selection_spec_for_node(
        node: &GraphNode,
    ) -> Option<(&'static str, crate::viewport::SelectionMode)> {
        Self::selection_spec_from_contract(nodecraft_node_contract::selection_spec_for(
            &node.node_type,
            &node.values,
        )?)
    }

    fn selection_spec_from_contract(
        spec: nodecraft_node_contract::SelectionSpec,
    ) -> Option<(&'static str, crate::viewport::SelectionMode)> {
        let mode = match spec.kind {
            nodecraft_node_contract::SelectionKind::Edge => crate::viewport::SelectionMode::Edge,
            nodecraft_node_contract::SelectionKind::Face => crate::viewport::SelectionMode::Face,
        };
        Some((spec.field, mode))
    }

    /// The body the viewport is showing while a topology session is active.
    fn topology_target(&self) -> Option<String> {
        self.selection_view_target.clone().or_else(|| self.face_pick_target.clone())
    }

    /// The target whose exact result the viewport shows in the current selection
    /// mode. Evaluation and validation both ask this one question, so a
    /// topology session cannot validate against a different closure than the
    /// one it displays (which otherwise re-evaluates every frame).
    fn evaluation_selection_target(&self) -> Option<String> {
        if self.viewport.selection_mode() == crate::viewport::SelectionMode::Edge {
            // Edge editing keeps the displayed breakpoint as the base and
            // picks from the transform-edit ghost.
            self.selection_view_target
                .clone()
                .or_else(|| self.viewer_breakpoint.clone())
                .or_else(|| self.eval_target.clone())
                .or_else(|| self.face_pick_target.clone())
        } else {
            // Other selection modes use the downstream view target when one is
            // set, then the feature's own input body.
            self.selection_view_target
                .clone()
                .or_else(|| self.face_pick_target.clone())
                .or_else(|| self.viewer_breakpoint.clone())
        }
    }

    /// True once the edit preview has delivered the feature's input body. Edge
    /// picks then come from the ghost branch while the breakpoint stays the
    /// displayed solid.
    fn edge_selection_on_preview(&self) -> bool {
        self.viewport.selection_mode() == crate::viewport::SelectionMode::Edge
            && self
                .selected_nodes
                .iter()
                .next()
                .is_some_and(|selected| self.edit_target.as_deref() == Some(selected.as_str()))
            && self.face_pick_target.is_some()
            && self.face_pick_target == self.edit_preview_target
    }

    /// Whether the viewport's current display is the target the active
    /// topology session may pick from. Face and edge picking share this one
    /// session/target decision.
    fn topology_pick_ready(&self) -> bool {
        let topology = self.topology_target();
        topology_pick_gate_open(
            self.eval_target.as_deref(),
            topology.as_deref().unwrap_or(""),
            self.face_pick_target.as_deref(),
            self.edit_preview_target.as_deref(),
            self.viewport.selection_mode(),
        )
    }

    fn refresh_topology_picking(&mut self) {
        let mode = self.viewport.selection_mode();
        let matching_target =
            mode != crate::viewport::SelectionMode::Object && self.topology_pick_ready();
        self.viewport.set_edge_picking_enabled(matching_target);
    }

    fn sync_face_pick_target(&mut self) {
        let mode = self.viewport.selection_mode();
        if mode != crate::viewport::SelectionMode::Object {
            let selected = self.selected_nodes.iter().next().cloned();
            if selected.as_deref() != self.selection_node.as_deref() {
                // A topology session belongs to one node. Clearing or changing
                // the canvas selection ends it; otherwise the next selected
                // node reuses a target from the previous session and the
                // viewport can collapse a Part back to one upstream body.
                self.end_selection_session();
                return;
            }
        }
        let desired = if self.selected_nodes.len() == 1 {
            let selected = self.selected_nodes.iter().next().cloned();
            self.session.as_ref().and_then(|session| {
                let document = session.document();
                let node =
                    document.nodes.iter().find(|node| Some(&node.id) == selected.as_ref())?;
                let pickable = Self::selection_spec_for_node(node)
                    .is_some_and(|(_, required)| required == mode);
                pickable.then(|| {
                    document
                        .connections
                        .iter()
                        .find(|link| {
                            link.to == node.id && (link.input == "shape" || link.input == "a")
                        })
                        .map(|link| link.from.clone())
                })?
            })
        } else {
            None
        };
        if desired != self.face_pick_target {
            if desired.is_none() {
                self.selection_view_target = None;
            }
            self.face_pick_target = desired;
            self.viewport.clear_edge_selection();
            self.viewport.set_edge_picking_enabled(false);
            self.evaluate();
        }
        self.refresh_topology_picking();
        self.sync_selected_faces();
    }

    /// The active feature node's committed face references, in document order.
    /// The inspector list, the viewport highlight and the next pick toggle all
    /// read this same `faces` value.
    fn selected_face_references(&self) -> Vec<String> {
        let Some(selected) = self.selected_nodes.iter().next() else {
            return Vec::new();
        };
        let Some(node) = self
            .session
            .as_ref()
            .and_then(|session| session.document().nodes.iter().find(|node| &node.id == selected))
        else {
            return Vec::new();
        };
        let Some((field, mode)) = Self::selection_spec_for_node(node) else {
            return Vec::new();
        };
        if mode != crate::viewport::SelectionMode::Face {
            return Vec::new();
        }
        node.values
            .get(field)
            .and_then(serde_json::Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.get("id").and_then(serde_json::Value::as_str))
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Build the exact provenance highlight set for a picked 3D feature:
    /// every node in `trail` (up to `up_to` if provided) plus the upstream
    /// generator chain of the earliest creator node in `trail` (e.g. the
    /// `Spline` / `Sketch` feeding a `Pipe` or `Extrude`), without pulling in
    /// unrelated sibling branches merged by downstream `Combine`/`Mirror` nodes.
    fn provenance_lineage(
        doc: &GraphDocument,
        trail: &[String],
        up_to: Option<&str>,
    ) -> HashSet<String> {
        if let Some(target) = up_to
            && let Some(node) = doc.nodes.iter().find(|n| n.id == target)
            && nodecraft_engine::data_eval::is_data_node(&node.node_type)
        {
            return nodecraft_node_canvas::canvas::upstream_lineage(doc, target);
        }
        let mut lineage = HashSet::new();
        let existing: HashSet<&str> = doc.nodes.iter().map(|n| n.id.as_str()).collect();
        let mut earliest: Option<&str> = None;
        for id in trail {
            if existing.contains(id.as_str()) {
                if earliest.is_none() {
                    earliest = Some(id.as_str());
                }
                lineage.insert(id.clone());
            }
            if up_to.is_some_and(|target| target == id.as_str()) {
                break;
            }
        }
        if let Some(root) = earliest {
            lineage.extend(nodecraft_node_canvas::canvas::upstream_lineage(doc, root));
        } else if let Some(target) = up_to
            && existing.contains(target)
        {
            lineage.insert(target.to_owned());
        }
        lineage
    }

    /// Apply any 3D viewport provenance click, miss, or right-click menu state
    /// to the node editor selection and traced lineage before the node editor
    /// paints, so both panels update on the exact same frame with zero blank frames.
    fn sync_viewport_provenance(&mut self) {
        let quick_actions = self.viewport.take_provenance_quick_actions();
        if !quick_actions.is_empty() {
            let mut needs_eval = false;
            let mut edited_node: Option<String> = None;
            for action in quick_actions {
                match action {
                    crate::viewport::ProvenanceQuickAction::SetValue { node_id, field, value } => {
                        let coalesce = format!("provenance-quick:{node_id}:{field}");
                        if self.apply_commands(
                            &[Command::SetValue { node: node_id.clone(), field, value }],
                            Some(&coalesce),
                        ) {
                            needs_eval = true;
                            edited_node = Some(node_id);
                        }
                    }
                    crate::viewport::ProvenanceQuickAction::ToggleSuppressed { node_id } => {
                        if self.toggle_node_suppressed(&node_id) {
                            edited_node = Some(node_id);
                        }
                    }
                }
            }
            if let Some(node_id) = edited_node
                && let Some(session) = &self.session
            {
                let doc = session.document();
                let lineage =
                    Self::provenance_lineage(doc, &self.provenance_menu_trail, Some(&node_id));
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_nodes.insert(node_id.clone());
                self.selected_connections.clear();
                self.selected_group = None;
                self.node_editor.set_traced_lineage(Some(node_id), lineage);
                // Commit the quick edit so closing the menu afterwards does not
                // revert selection or canvas view back to the pre-menu state.
                self.provenance_menu_saved_view = None;
                self.provenance_menu_saved_trace = None;
                self.provenance_menu_saved_selection = None;
            }
            if needs_eval {
                self.evaluate();
            }
            self.egui_ctx.request_repaint();
        }
        if let Some(pick) = self.viewport.take_provenance_pick()
            && let Some(session) = &self.session
        {
            let doc = session.document();
            let target = if doc.nodes.iter().any(|n| n.id == pick.primary_node) {
                Some(pick.primary_node.clone())
            } else {
                pick.trail.iter().rev().find(|id| doc.nodes.iter().any(|n| n.id == **id)).cloned()
            };
            if let Some(node_id) = target {
                let lineage = Self::provenance_lineage(doc, &pick.trail, None);
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_nodes.insert(node_id.clone());
                self.selected_connections.clear();
                self.selected_group = None;
                self.node_editor.set_traced_lineage(Some(node_id), lineage);
                self.egui_ctx.request_repaint();
            }
        }
        if self.viewport.take_provenance_miss() {
            self.selected_nodes.clear();
            self.selected_notes.clear();
            self.selected_connections.clear();
            self.selected_group = None;
            self.node_editor.clear_traced_lineage();
            self.egui_ctx.request_repaint();
        }
        if let Some(node_id) = self.viewport.take_provenance_menu_action()
            && let Some(session) = &self.session
        {
            let trail = std::mem::take(&mut self.provenance_menu_trail);
            self.provenance_menu_saved_view = None;
            self.provenance_menu_saved_trace = None;
            self.provenance_menu_saved_selection = None;
            self.provenance_menu_last_hovered = None;
            let doc = session.document();
            if doc.nodes.iter().any(|n| n.id == node_id) {
                let lineage = Self::provenance_lineage(doc, &trail, Some(&node_id));
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_nodes.insert(node_id.clone());
                self.selected_connections.clear();
                self.selected_group = None;
                self.node_editor.set_traced_lineage(Some(node_id.clone()), lineage);
                if let Some(roi) = NodeEditor::node_roi(doc, &node_id) {
                    self.node_editor.animate_to_roi_with_max_zoom(
                        roi,
                        Some(0.30),
                        Duration::from_millis(240),
                    );
                } else {
                    self.node_editor.focus_node(&node_id, doc);
                }
                self.egui_ctx.request_repaint();
            }
        } else if self.viewport.provenance_menu_open() {
            if self.provenance_menu_saved_view.is_none() {
                self.provenance_menu_saved_view = Some(self.node_editor.view_state());
                self.provenance_menu_saved_trace = Some(self.node_editor.traced_state());
                self.provenance_menu_saved_selection = Some((
                    self.selected_nodes.clone(),
                    self.selected_notes.clone(),
                    self.selected_connections.clone(),
                ));
                if let Some(pick) = self.viewport.provenance_menu_pick()
                    && let Some(session) = &self.session
                {
                    self.provenance_menu_trail = pick.trail.clone();
                    let doc = session.document();
                    let target = if doc.nodes.iter().any(|n| n.id == pick.primary_node) {
                        Some(pick.primary_node.clone())
                    } else {
                        pick.trail
                            .iter()
                            .rev()
                            .find(|id| doc.nodes.iter().any(|n| n.id == **id))
                            .cloned()
                    };
                    if let Some(node_id) = target {
                        let lineage = Self::provenance_lineage(doc, &pick.trail, None);
                        self.selected_nodes.clear();
                        self.selected_notes.clear();
                        self.selected_connections.clear();
                        self.selected_group = None;
                        self.node_editor.set_traced_lineage(Some(node_id), lineage);
                        self.egui_ctx.request_repaint();
                    }
                }
            }
            let hovered = self.viewport.hovered_provenance_menu_node().map(str::to_owned);
            if hovered != self.provenance_menu_last_hovered {
                self.provenance_menu_last_hovered = hovered.clone();
                if let Some(node_id) = hovered
                    && let Some(session) = &self.session
                {
                    let doc = session.document();
                    let lineage =
                        Self::provenance_lineage(doc, &self.provenance_menu_trail, Some(&node_id));
                    self.selected_nodes.clear();
                    self.selected_notes.clear();
                    self.selected_connections.clear();
                    self.selected_group = None;
                    self.node_editor.set_traced_lineage(Some(node_id.clone()), lineage);
                    if let Some(roi) = NodeEditor::node_roi(doc, &node_id) {
                        self.node_editor.animate_to_roi_with_max_zoom(
                            roi,
                            Some(0.30),
                            Duration::from_millis(240),
                        );
                    }
                    self.egui_ctx.request_repaint();
                }
            }
        } else if let Some((saved_pan, saved_zoom)) = self.provenance_menu_saved_view.take() {
            self.provenance_menu_last_hovered = None;
            self.provenance_menu_trail.clear();
            if let Some((saved_primary, saved_lineage)) = self.provenance_menu_saved_trace.take() {
                self.node_editor.set_traced_lineage(saved_primary, saved_lineage);
            }
            if let Some((saved_nodes, saved_notes, saved_conns)) =
                self.provenance_menu_saved_selection.take()
            {
                self.selected_nodes = saved_nodes;
                self.selected_notes = saved_notes;
                self.selected_connections = saved_conns;
            }
            self.node_editor.animate_to_view(saved_pan, saved_zoom, Duration::from_millis(280));
            self.egui_ctx.request_repaint();
        }
    }

    fn sync_selected_faces(&mut self) {
        // In `SelectionMode::Object`, `selected_faces` holds the persistent
        // provenance face highlight from 3D viewport clicks; only overwrite it
        // while a feature's face-pick session is active.
        if self.viewport.selection_mode() == crate::viewport::SelectionMode::Face {
            let ids = self.selected_face_references();
            self.viewport.set_selected_faces(ids);
        }
    }

    /// Resolve the evaluated 3D construction plane wired into a `sketch` node's
    /// `plane` input, if any.
    fn sketch_datum_plane(&self, sketch_id: &str) -> Option<nodecraft_exact::DatumPlane> {
        let session = self.session.as_ref()?;
        let source = session
            .document()
            .connections
            .iter()
            .find(|link| link.to == sketch_id && link.input == "plane")
            .map(|link| link.from.as_str())?;
        let (_, evaluation) = self.last_exact.as_ref()?;
        let part = evaluation.exact_parts.get(source)?;
        part.datums.iter().find_map(|datum| match datum {
            nodecraft_exact::Datum::Plane(plane) => Some(*plane),
            nodecraft_exact::Datum::Axis(_) => None,
        })
    }

    /// Resolve the 3D plane where `sketch_id` should be previewed and edited:
    /// starts from its upstream construction plane (or world XY) and maps it
    /// through `selection_result_view_affine(sketch_id)` so the sketch overlay
    /// and interactive editor sit directly on the downstream placed solid.
    fn sketch_view_plane(&self, sketch_id: &str) -> Option<nodecraft_exact::DatumPlane> {
        let base = self.sketch_datum_plane(sketch_id);
        let affine = self.selection_result_view_affine(sketch_id);
        match (base, affine) {
            (None, None) => None,
            (Some(plane), None) => Some(plane),
            (base, Some(affine)) => {
                if affine == nodecraft_session::placement::Affine3::identity() {
                    return base;
                }
                let plane = base.unwrap_or_else(|| {
                    nodecraft_exact::DatumPlane::world("xy", 0.0).expect("xy plane")
                });
                Some(transform_datum_plane(plane, affine))
            }
        }
    }

    fn single_geometry_input(document: &GraphDocument, node: &GraphNode) -> Option<String> {
        let geometry_inputs = ["shape", "a", "b", "profile", "bottom", "top", "sections"];
        let mut links = document
            .connections
            .iter()
            .filter(|link| link.to == node.id && geometry_inputs.contains(&link.input.as_str()));
        let link = links.next()?;
        links.next().is_none().then(|| link.from.clone())
    }

    fn sync_visible_datums(&mut self) {
        let (datums, curves) = match (self.session.as_ref(), self.last_exact.as_ref()) {
            (Some(session), Some((_, evaluation))) => (
                visible_datums_for_selection(
                    session.document(),
                    &evaluation.exact_parts,
                    &self.selected_nodes,
                    self.viewer_breakpoint.as_deref(),
                ),
                visible_curves_for_selection(
                    &evaluation.node_curves,
                    &self.selected_nodes,
                    self.viewer_breakpoint.as_deref(),
                    self.editing_sketch.as_deref(),
                ),
            ),
            _ => (Vec::new(), Vec::new()),
        };
        let datum_widget_active = self.session.as_ref().is_some_and(|session| {
            self.edit_target.as_deref().is_some_and(|id| {
                session
                    .document()
                    .nodes
                    .iter()
                    .any(|n| n.id == id && matches!(n.node_type.as_str(), "plane" | "axis"))
            })
        });
        self.viewport.set_datums(datums, datum_widget_active);
        self.viewport.set_selected_curves(curves);
    }

    /// Body-space node IDs eligible for out-of-closure validation evaluation.
    ///
    /// Shared by `sync_selection_preview` and `evaluate_with_cache_policy` so
    /// selecting an on-demand viewer node (`bom` / `drawing`) never disagrees
    /// between the two and re-triggers evaluation every frame.
    pub(super) fn desired_validation_nodes(&self, document: &GraphDocument) -> Vec<String> {
        let active_viewer_id: Option<&str> = self
            .bom_editor
            .as_ref()
            .map(|e| e.node_id.as_str())
            .or_else(|| self.drawing_editor.as_ref().map(|e| e.node_id.as_str()));
        let mut nodes: Vec<String> = self
            .selected_nodes
            .iter()
            .filter(|id| {
                let is_on_demand_viewer = document
                    .nodes
                    .iter()
                    .find(|n| n.id == **id)
                    .is_some_and(|n| matches!(n.node_type.as_str(), "bom" | "drawing"));
                !is_on_demand_viewer || active_viewer_id == Some(id.as_str())
            })
            .cloned()
            .collect();
        if let Some(viewer_id) = active_viewer_id
            && !nodes.iter().any(|id| id == viewer_id)
        {
            nodes.push(viewer_id.to_owned());
        }
        nodes.sort();
        nodes
    }

    fn sync_selection_preview(&mut self) {
        self.sync_visible_datums();
        let mut changed = false;
        let preview_ghost = if self.selected_nodes.len() == 1
            && self.face_pick_target.is_none()
            && self.feature_overlay
        {
            self.selected_nodes.iter().next().and_then(|selected| {
                self.session
                    .as_ref()
                    .and_then(|session| feature_ghost_input(session.document(), selected))
            })
        } else {
            None
        };
        if preview_ghost != self.preview_ghost {
            self.preview_ghost = preview_ghost;
            changed = true;
        }
        let evaluation_target = self.evaluation_selection_target();
        let validation_selection = self.session.as_ref().map(|session| {
            let document = session.document();
            let closure = engine_bridge::target_for(document, evaluation_target.as_deref())
                .map(|target| target_closure(document, &target))
                .unwrap_or_default();
            let mut selected: Vec<String> = self
                .desired_validation_nodes(document)
                .into_iter()
                .filter(|id| !closure.contains(id))
                .collect();
            selected.sort();
            selected
        });
        if validation_selection != self.validation_selection {
            self.validation_selection = validation_selection;
            changed = true;
        }
        if changed {
            self.viewport.set_mesh_preserving_camera(self.mesh.as_ref());
            self.evaluate();
        }
    }

    fn consume_edge_picks(&mut self, node: &GraphNode, picks: Vec<crate::viewport::EdgePick>) {
        let Some((field, mode)) = Self::selection_spec_for_node(node) else { return };
        if mode != crate::viewport::SelectionMode::Edge {
            return;
        }
        let mut references: Vec<serde_json::Value> = node
            .values
            .get(field)
            .and_then(serde_json::Value::as_array)
            .cloned()
            .unwrap_or_default();
        let pick_node = node.id.clone();
        let inverse = if self.selection_view_target.is_some() {
            self.selection_view_affine(&pick_node)
                .map(nodecraft_session::placement::Affine3::inverse)
        } else {
            None
        };
        for pick in picks {
            merge_edge_reference(&mut references, &pick, inverse);
        }
        if self.apply_commands(
            &[Command::SetValue {
                node: node.id.clone(),
                field: field.to_owned(),
                value: serde_json::Value::Array(references),
            }],
            Some("edge-pick"),
        ) {
            // Stay in the edge-selection session so existing selections remain
            // visible and can be toggled off.
            self.evaluate();
        }
    }

    fn toggle_reference_picks(
        &mut self,
        node: &nodecraft_session::GraphNode,
        field: &'static str,
        picks: Vec<String>,
        tag: &str,
    ) -> bool {
        let mut references: Vec<String> = node
            .values
            .get(field)
            .and_then(serde_json::Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.get("id").and_then(serde_json::Value::as_str))
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        for pick in picks {
            if let Some(index) = references.iter().position(|reference| reference == &pick) {
                references.remove(index);
            } else {
                references.push(pick);
            }
        }
        let changed = self.apply_commands(
            &[Command::SetValue {
                node: node.id.clone(),
                field: field.to_owned(),
                value: serde_json::Value::Array(
                    references.into_iter().map(|id| serde_json::json!({ "id": id })).collect(),
                ),
            }],
            Some(tag),
        );
        if changed {
            // Keep the topology selection session active so a user can click
            // several faces without re-entering edit mode after each one.
            self.evaluate();
        }
        changed
    }

    fn advance_inspector_animation(&mut self, ctx: &egui::Context) {
        let Some(animation) = &self.inspector_animation else { return };
        let progress = (animation.started.elapsed().as_secs_f32() / 0.24).clamp(0.0, 1.0);
        let eased = progress * progress * (3.0 - 2.0 * progress);
        self.inspector_reveal = animation.from + (animation.to - animation.from) * eased;
        if progress >= 1.0 {
            self.inspector_reveal = animation.to;
            self.inspector_animation = None;
        } else {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }

    fn toggle_inspector(&mut self) {
        self.inspector_open = !self.inspector_open;
        self.inspector_reflow = true;
        self.inspector_animation = Some(InspectorAnimation {
            started: Instant::now(),
            from: self.inspector_reveal,
            to: if self.inspector_open { 1.0 } else { 0.0 },
        });
        self.egui_ctx.request_repaint();
    }

    /// Leave node editing and restore the authoritative breakpoint display.
    fn clear_edit_target(&mut self) {
        if self.edit_target.take().is_some() {
            self.edit_preview = None;
            self.edit_preview_target = None;
            self.viewport.clear_edit_ghost();
            self.viewport.set_mesh_preserving_camera(self.mesh.as_ref());
        }
    }

    fn reset_inspector_node(&mut self, node: &GraphNode) {
        let mut changed = false;
        for change in inspector::reset_values(node) {
            let command = Command::SetValue {
                node: node.id.clone(),
                field: change.field,
                value: change.value,
            };
            changed |= self.apply_commands(&[command], Some(&format!("reset:{}", node.id)));
        }
        if !node.expressions.is_empty() {
            let command =
                Command::SetExpressions { node: node.id.clone(), values: Default::default() };
            changed |=
                self.apply_commands(&[command], Some(&format!("reset-expressions:{}", node.id)));
        }
        if changed {
            self.evaluate();
        }
    }

    /// Open the inspector without closing it. Double-clicking a node enters its
    /// editor, so the node panel must be visible even if the user collapsed it.
    fn open_inspector(&mut self) {
        if self.inspector_open {
            return;
        }
        self.inspector_open = true;
        self.inspector_reflow = true;
        self.inspector_animation = Some(InspectorAnimation {
            started: Instant::now(),
            from: self.inspector_reveal,
            to: 1.0,
        });
        self.egui_ctx.request_repaint();
    }

    fn advance_layout_animation(&mut self, ctx: &egui::Context) {
        let Some(animation) = &self.layout_animation else { return };
        let progress = (animation.started.elapsed().as_secs_f32()
            / LAYOUT_ANIMATION.as_secs_f32().max(0.001))
        .clamp(0.0, 1.0);
        let eased = f64::from(progress * progress * (3.0 - 2.0 * progress));
        let at = |slides: &[Slide]| slides.iter().map(|slide| slide.at(eased)).collect();
        self.move_nodes_and_notes(at(&animation.nodes), at(&animation.notes), animation.gesture);
        if progress >= 1.0 {
            self.layout_animation = None;
        } else {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }

    fn advance_node_position_animation(&mut self, ctx: &egui::Context) {
        let Some(animation) = &self.node_position_animation else { return };
        if animation.started.elapsed() >= animation.duration {
            self.node_position_animation = None;
        } else {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }

    fn add_dropped_step(&mut self, path: PathBuf, pointer: Option<egui::Pos2>) {
        if self.session.is_none() {
            self.new_blank();
        }
        let Some(session) = &self.session else { return };
        let graph = pointer.and_then(|point| self.node_editor.graph_pos(point));
        let mut used: HashSet<String> =
            session.document().nodes.iter().map(|node| node.id.clone()).collect();
        let id = unique_node_id("step", &mut used);
        let mut node = GraphNode {
            expressions: Default::default(),
            id: id.clone(),
            node_type: "stepimporter".to_owned(),
            values: serde_json::json!({
                "path": path.display().to_string(),
                "heal": true,
                "pathMode": "relative",
                "ingest": false,
                "watch": false,
            }),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        if let Some(graph) = graph {
            node.x = f64::from(graph.x) - f64::from(node_width(&node)) * 0.5;
            node.y = f64::from(graph.y) - f64::from(NODE_HEIGHT) * 0.5;
        } else {
            let (x, y) = Self::free_node_placement(session.document(), &node);
            node.x = x;
            node.y = y;
        }
        let added_rect = egui::Rect::from_min_size(
            egui::pos2(node.x as f32, node.y as f32),
            egui::vec2(node_width(&node), NODE_HEIGHT),
        );
        if self.apply_commands(&[Command::AddNode { node }], Some("drop-step-import")) {
            let _ = added_rect;
            self.selected_nodes.clear();
            self.selected_notes.clear();
            self.selected_nodes.insert(id.clone());
            self.selected_connections.clear();
            self.status = format!("Added STEP import: {}", path.display());
            self.evaluate();
        }
    }

    fn accept_dropped_files(&mut self, ctx: &egui::Context) {
        if let Some(pointer) = ctx.input(|input| input.pointer.latest_pos()) {
            self.last_pointer = Some(pointer);
        }
        let (document, step) = ctx.input(|input| {
            let mut document = None;
            let mut step = None;
            for file in &input.raw.dropped_files {
                let path = file.path().to_path_buf();
                if document.is_none() && is_nodecraft_path(&path) {
                    document = Some(path);
                } else if step.is_none() && is_step_path(&path) {
                    step = Some(path);
                }
            }
            (document, step)
        });
        if let Some(path) = step {
            self.add_dropped_step(path, self.last_pointer);
        } else if let Some(path) = document {
            self.status = format!("Opening {}", path.display());
            self.open(path);
        }
    }

    #[cfg(target_os = "macos")]
    fn poll_open_documents(&mut self) {
        for path in nodecraft_macos::take_pending() {
            if path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("nodecraft"))
            {
                self.open(path);
            }
        }
    }

    /// Flip a node's suppression through the shared edit + evaluate path.
    /// Returns whether the session actually changed.
    pub(super) fn toggle_node_suppressed(&mut self, id: &str) -> bool {
        let Some(node) = self
            .session
            .as_ref()
            .and_then(|session| session.document().nodes.iter().find(|node| node.id == id))
            .cloned()
        else {
            return false;
        };
        if !nodecraft_node_contract::supports_suppress(&node.node_type) {
            return false;
        }
        let changed =
            self.apply_commands(&[suppression_toggle_command(&node)], Some("suppress-node"));
        if changed {
            self.evaluate();
        }
        changed
    }

    /// Record an explicit request to view a node. The next display applied for
    /// this target frames it, even when it is already the displayed target:
    /// the user asked to see this geometry now, not to keep the old camera.
    pub(super) fn request_view(&mut self, target: String) {
        let tab_id = self.tabs.get(self.active_tab).map(|tab| tab.id).unwrap_or(0);
        self.view_request =
            Some(ViewRequest { tab_id, target, minimum_revision: self.display_next });
    }

    fn poll_control(&mut self) {
        'requests: while let Ok(request) = self.control_requests.try_recv() {
            // A timed-out HTTP client withdrew its reply slot. Never execute a
            // command whose caller has already gone.
            let Some(reply) = request.claim() else { continue };
            let changes_state = request.command.changes_state();
            if let control_server::Command::Capture {
                path,
                model_only,
                view,
                grid,
                width,
                height,
                zoom,
                overrides,
            } = request.command
            {
                if model_only {
                    // Render 100% offscreen on a scratch GPU target so the user's
                    // live viewport, camera, and UI panels are never touched or flickered.
                    let out_path = PathBuf::from(&path);
                    let w = width.unwrap_or(1440).clamp(64, 4096);
                    let h = height.unwrap_or(960).clamp(64, 4096);
                    let show_grid = grid.unwrap_or(false);
                    let zoom_factor = zoom.unwrap_or(1.0);
                    let text = match self.viewport.capture_offscreen(
                        &out_path,
                        view.as_deref(),
                        w,
                        h,
                        show_grid,
                        zoom_factor,
                        &overrides,
                    ) {
                        Ok((rw, rh)) => serde_json::json!({
                            "ok": true,
                            "path": out_path.to_string_lossy(),
                            "width": rw,
                            "height": rh,
                        })
                        .to_string(),
                        Err(error) => serde_json::json!({
                            "ok": false,
                            "error": error,
                        })
                        .to_string(),
                    };
                    let _ = reply.send(text);
                    continue 'requests;
                }
                // Full-UI screenshot (`model_only: false`): answer only when the
                // painted frame is captured.
                let id = self.next_capture_id;
                self.next_capture_id = self.next_capture_id.wrapping_add(1);
                self.screenshot = Some(CaptureRequest {
                    path: PathBuf::from(path),
                    id,
                    reply: Some(reply),
                    exit_after: false,
                    model_only: false,
                    saved_chrome: None,
                    saved_grid: None,
                    saved_camera: None,
                    started: Instant::now(),
                    frames: 0,
                    requests: 0,
                });
                self.egui_ctx.request_repaint();
                continue 'requests;
            }
            let text = self.execute_control_command(request.command);
            let _ = reply.send(text);
            // State-changing commands must produce a frame even when the event
            // was drained while the window was hidden.
            if changes_state {
                self.egui_ctx.request_repaint();
            }
        }
    }

    fn execute_control_command(&mut self, command: control_server::Command) -> String {
        match command {
            control_server::Command::ReplaceProject(value) => {
                match serde_json::from_value::<GraphDocument>(value) {
                    Ok(mut document) => {
                        let mut positions: HashMap<String, (f64, f64)> = document
                            .nodes
                            .iter()
                            .map(|node| (node.id.clone(), (node.x, node.y)))
                            .collect();
                        let notes = nodecraft_node_canvas::canvas::separate_overlapping_frames(
                            &document,
                            &mut positions,
                        );
                        for node in &mut document.nodes {
                            if let Some(&(x, y)) = positions.get(&node.id) {
                                node.x = x;
                                node.y = y;
                            }
                        }
                        for note in &mut document.notes {
                            if let Some(&(x, y)) = notes.get(&note.id) {
                                note.x = x;
                                note.y = y;
                            }
                        }
                        self.replace_active_session(
                            Session::new(document),
                            "MCP project".to_owned(),
                        );
                        self.close_script_editor();
                        self.close_drawing_editor();
                        self.node_editor.request_fit();
                        self.node_editor.reset_view();
                        "{\"ok\":true}".to_owned()
                    }
                    Err(error) => format!(
                        "{{\"ok\":false,\"error\":{}}}",
                        serde_json::to_string(&error.to_string())
                            .unwrap_or_else(|_| "\"invalid project\"".to_owned())
                    ),
                }
            }
            control_server::Command::Project(value) => {
                match serde_json::from_value::<GraphDocument>(value) {
                    Ok(document) => {
                        self.open_session(Session::new(document), None, "MCP project".to_owned());
                        self.close_script_editor();
                        self.close_drawing_editor();
                        self.node_editor.request_fit();
                        self.node_editor.reset_view();
                        "{\"ok\":true}".to_owned()
                    }
                    Err(error) => format!(
                        "{{\"ok\":false,\"error\":{}}}",
                        serde_json::to_string(&error.to_string())
                            .unwrap_or_else(|_| "\"invalid project\"".to_owned())
                    ),
                }
            }
            control_server::Command::OpenStep(path) => {
                let mut document = GraphDocument::new("MCP");
                document.nodes.push(GraphNode {
                    expressions: Default::default(),
                    id: "step".to_owned(),
                    node_type: "stepimporter".to_owned(),
                    values: serde_json::json!({
                        "path": path,
                        "heal": true,
                        "pathMode": "relative",
                        "ingest": false,
                        "watch": false,
                    }),
                    suppressed: false,
                    x: 0.0,
                    y: 0.0,
                });
                self.open_session(Session::new(document), None, format!("MCP STEP: {path}"));
                self.close_script_editor();
                self.close_drawing_editor();
                self.node_editor.request_fit();
                self.node_editor.reset_view();
                "{\"ok\":true}".to_owned()
            }
            control_server::Command::FitGraph => {
                self.node_editor.request_fit();
                "{\"ok\":true}".to_owned()
            }
            control_server::Command::ZoomOut => {
                self.node_editor.zoom_out();
                "{\"ok\":true}".to_owned()
            }
            control_server::Command::EnsureVisible => {
                self.node_editor.request_fit();
                self.viewport.fit();
                "{\"ok\":true}".to_owned()
            }
            control_server::Command::SelectNode(id) => {
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_nodes.insert(id);
                self.selected_connections.clear();
                self.sync_selection_preview();
                "{\"ok\":true}".to_owned()
            }
            control_server::Command::EditNode(id) => {
                self.activate_node(&id);
                self.egui_ctx.request_repaint();
                "{\"ok\":true}".to_owned()
            }
            control_server::Command::SetValue { node, field, value } => {
                let mut commands = vec![nodecraft_session::Command::SetValue {
                    node: node.clone(),
                    field: field.clone(),
                    value: value.clone(),
                }];
                if field == "code"
                    && let Some(code_str) = value.as_str()
                    && let Some(session) = &self.session
                    && let Some(target) = session.document().nodes.iter().find(|n| n.id == node)
                    && nodecraft_node_contract::is_script_node(&target.node_type)
                {
                    commands.extend(script_port_sync_commands(
                        session.document(),
                        &node,
                        code_str,
                        &target.values,
                    ));
                }
                let changed = self.apply_commands(&commands, Some("control:set"));
                if changed {
                    self.evaluate();
                }
                serde_json::json!({ "ok": true, "changed": changed }).to_string()
            }
            control_server::Command::AddNode { id, node_type, values, x, y } => {
                let Some(session) = &self.session else {
                    return serde_json::json!({ "ok": false, "error": "no active session" })
                        .to_string();
                };
                let existing: HashSet<String> =
                    session.document().nodes.iter().map(|n| n.id.clone()).collect();
                let node_id = match id {
                    Some(requested) if !requested.trim().is_empty() => {
                        if existing.contains(&requested) {
                            return serde_json::json!({
                                "ok": false,
                                "error": format!("node {requested:?} already exists"),
                            })
                            .to_string();
                        }
                        requested
                    }
                    _ => {
                        let mut used = existing;
                        unique_node_id(&node_type, &mut used)
                    }
                };
                let seed = values.unwrap_or_else(|| serde_json::json!({}));
                let mut defaults = nodecraft_node_contract::default_values(&node_type, &seed);
                if let Some(overrides) = seed.as_object() {
                    for (k, v) in overrides {
                        defaults.insert(k.clone(), v.clone());
                    }
                }
                let (nx, ny) = (x.unwrap_or(0.0), y.unwrap_or(0.0));
                let node = nodecraft_session::GraphNode {
                    id: node_id.clone(),
                    node_type,
                    values: serde_json::Value::Object(defaults),
                    expressions: Default::default(),
                    suppressed: false,
                    x: nx,
                    y: ny,
                };
                let changed = self.apply_commands(
                    &[nodecraft_session::Command::AddNode { node }],
                    Some("control:add-node"),
                );
                if changed {
                    self.evaluate();
                }
                serde_json::json!({ "ok": changed, "id": node_id }).to_string()
            }
            control_server::Command::RemoveNode(id) => {
                let changed = self.apply_commands(
                    &[nodecraft_session::Command::RemoveNode { id: id.clone() }],
                    Some("control:remove-node"),
                );
                if changed {
                    self.selected_nodes.remove(&id);
                    self.evaluate();
                }
                serde_json::json!({ "ok": changed, "id": id }).to_string()
            }
            control_server::Command::Connect { from, to, input, out } => {
                let changed = self.apply_commands(
                    &[nodecraft_session::Command::Connect { from, to, input, out }],
                    Some("control:connect"),
                );
                if changed {
                    self.evaluate();
                }
                serde_json::json!({ "ok": changed }).to_string()
            }
            control_server::Command::Disconnect { from, to, input, out: _ } => {
                let changed = self.apply_commands(
                    &[nodecraft_session::Command::Disconnect { from, to, input }],
                    Some("control:disconnect"),
                );
                if changed {
                    self.evaluate();
                }
                serde_json::json!({ "ok": changed }).to_string()
            }
            control_server::Command::UpsertFrame { id, name, color, nodes } => {
                let Some(session) = &self.session else {
                    return serde_json::json!({ "ok": false, "error": "no active session" })
                        .to_string();
                };
                let doc = session.document();
                let existing =
                    id.as_deref().and_then(|fid| doc.groups.iter().find(|g| g.id == fid));
                let (frame_id, command) = if let Some(prev) = existing {
                    let mut updated = prev.clone();
                    if let Some(n) = name {
                        updated.name = n;
                    }
                    if let Some(c) = color {
                        updated.color = c;
                    }
                    updated.nodes = nodes;
                    (prev.id.clone(), nodecraft_session::Command::SetGroup { group: updated })
                } else {
                    let mut idx = doc.groups.len() + 1;
                    let frame_id = id.filter(|s| !s.trim().is_empty()).unwrap_or_else(|| {
                        while doc.groups.iter().any(|g| g.id == format!("frame-{idx}")) {
                            idx += 1;
                        }
                        format!("frame-{idx}")
                    });
                    let group = nodecraft_session::NodeGroup {
                        id: frame_id.clone(),
                        name: name.unwrap_or_else(|| format!("Frame {idx}")),
                        color: color.unwrap_or_else(|| "#3b82f6".to_owned()),
                        nodes,
                        notes: Vec::new(),
                        x: 0.0,
                        y: 0.0,
                        width: 260.0,
                        height: 180.0,
                    };
                    (frame_id, nodecraft_session::Command::AddGroup { group })
                };
                let changed = self.apply_commands(&[command], Some("control:frame"));
                self.egui_ctx.request_repaint();
                serde_json::json!({ "ok": changed, "id": frame_id }).to_string()
            }
            control_server::Command::Inspect(target_id) => {
                let mut parts_json = serde_json::Map::new();
                let mut errors_json = serde_json::Map::new();
                if let Some((_, exact)) = &self.last_exact {
                    for (node_id, msg) in &exact.node_errors {
                        errors_json.insert(node_id.clone(), serde_json::Value::String(msg.clone()));
                    }
                    let keys: Vec<String> = match target_id {
                        Some(id) => vec![id],
                        None => {
                            let mut all: Vec<String> = exact.exact_parts.keys().cloned().collect();
                            all.sort();
                            all
                        }
                    };
                    for id in keys {
                        if let Some(part) = exact.exact_parts.get(&id) {
                            let mut faces = 0usize;
                            let mut edges = 0usize;
                            let mut min = [f64::INFINITY; 3];
                            let mut max = [f64::NEG_INFINITY; 3];
                            let mut body_entries = Vec::new();
                            if let Ok(realized) = part.realized_breps() {
                                for brep in &realized {
                                    let f = brep.faces().count();
                                    let e = brep.edges().len();
                                    faces += f;
                                    edges += e;
                                    let b = brep.bounds().map(|(lo, hi)| {
                                        for ax in 0..3 {
                                            min[ax] = min[ax].min(lo[ax]);
                                            max[ax] = max[ax].max(hi[ax]);
                                        }
                                        serde_json::json!({
                                            "min": lo,
                                            "max": hi,
                                            "size": [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]],
                                        })
                                    });
                                    body_entries.push(serde_json::json!({
                                        "faces": f,
                                        "edges": e,
                                        "bounds": b,
                                    }));
                                }
                            }
                            let bounds = if min[0].is_finite() && max[0].is_finite() {
                                Some(serde_json::json!({
                                    "min": min,
                                    "max": max,
                                    "size": [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
                                    "center": [
                                        (min[0] + max[0]) * 0.5,
                                        (min[1] + max[1]) * 0.5,
                                        (min[2] + max[2]) * 0.5,
                                    ],
                                }))
                            } else {
                                None
                            };
                            let datums: Vec<serde_json::Value> = part
                                .datums
                                .iter()
                                .map(|d| match d {
                                    nodecraft_exact::Datum::Axis(a) => serde_json::json!({
                                        "kind": "axis",
                                        "origin": a.origin,
                                        "dir": a.dir,
                                    }),
                                    nodecraft_exact::Datum::Plane(p) => serde_json::json!({
                                        "kind": "plane",
                                        "origin": p.origin,
                                        "normal": p.normal,
                                    }),
                                })
                                .collect();
                            parts_json.insert(
                                id,
                                serde_json::json!({
                                    "bodyCount": body_entries.len(),
                                    "faces": faces,
                                    "edges": edges,
                                    "bounds": bounds,
                                    "bodies": body_entries,
                                    "datums": datums,
                                }),
                            );
                        }
                    }
                }
                serde_json::json!({
                    "ok": true,
                    "parts": parts_json,
                    "errors": errors_json,
                })
                .to_string()
            }
            control_server::Command::CameraView(view) => {
                if self.viewport.set_named_view(&view) {
                    self.egui_ctx.request_repaint();
                    serde_json::json!({ "ok": true, "view": view }).to_string()
                } else {
                    serde_json::json!({
                        "ok": false,
                        "error": format!("unknown camera view {view:?}; expected iso|top|bottom|front|back|left|right"),
                    })
                    .to_string()
                }
            }
            control_server::Command::SketchOps { node, ops } => {
                let Some(session) = &self.session else {
                    return serde_json::json!({ "ok": false, "error": "no active session" })
                        .to_string();
                };
                let Some(target) = session.document().nodes.iter().find(|n| n.id == node) else {
                    return serde_json::json!({
                        "ok": false,
                        "error": format!("node {node:?} not found"),
                    })
                    .to_string();
                };
                let mut sketch: nodecraft_engine::sketch::Sketch = target
                    .values
                    .get("sketch")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_else(nodecraft_engine::sketch::Sketch::new);
                if let Err(error) = nodecraft_engine::sketch::apply_json_ops(&mut sketch, &ops) {
                    return serde_json::json!({ "ok": false, "error": error }).to_string();
                }
                let value = match serde_json::to_value(&sketch) {
                    Ok(v) => v,
                    Err(e) => {
                        return serde_json::json!({ "ok": false, "error": e.to_string() })
                            .to_string();
                    }
                };
                let changed = self.apply_commands(
                    &[nodecraft_session::Command::SetValue {
                        node: node.clone(),
                        field: "sketch".to_owned(),
                        value,
                    }],
                    Some("control:sketch-ops"),
                );
                if changed {
                    self.evaluate();
                }
                let profiles = nodecraft_engine::sketch::find_profiles(&sketch).len();
                serde_json::json!({
                    "ok": true,
                    "changed": changed,
                    "points": sketch.points.len(),
                    "curves": sketch.curves.len(),
                    "profiles": profiles,
                })
                .to_string()
            }
            control_server::Command::Batch(ops) => {
                let Some(session) = &self.session else {
                    return serde_json::json!({ "ok": false, "error": "no active session" })
                        .to_string();
                };
                let doc = session.document();
                let mut used_ids: HashSet<String> =
                    doc.nodes.iter().map(|n| n.id.clone()).collect();
                let mut pending_sketches: HashMap<String, nodecraft_engine::sketch::Sketch> =
                    HashMap::new();
                let mut commands = Vec::with_capacity(ops.len());
                let mut created_ids = Vec::new();
                for (index, item) in ops.iter().enumerate() {
                    let Some(kind) = item.get("op").and_then(serde_json::Value::as_str) else {
                        return serde_json::json!({
                            "ok": false,
                            "error": format!("batch op #{index} missing \"op\""),
                        })
                        .to_string();
                    };
                    match kind {
                        "add_node" => {
                            let Some(node_type) =
                                item.get("type").and_then(serde_json::Value::as_str)
                            else {
                                return serde_json::json!({
                                    "ok": false,
                                    "error": format!("batch op #{index} add_node missing type"),
                                })
                                .to_string();
                            };
                            let node_id = match item
                                .get("id")
                                .and_then(serde_json::Value::as_str)
                                .filter(|s| !s.trim().is_empty())
                            {
                                Some(req) => {
                                    used_ids.insert(req.to_owned());
                                    req.to_owned()
                                }
                                None => unique_node_id(node_type, &mut used_ids),
                            };
                            let seed = item
                                .get("values")
                                .cloned()
                                .unwrap_or_else(|| serde_json::json!({}));
                            let mut defaults =
                                nodecraft_node_contract::default_values(node_type, &seed);
                            if let Some(overrides) = seed.as_object() {
                                for (k, v) in overrides {
                                    defaults.insert(k.clone(), v.clone());
                                }
                            }
                            let node = nodecraft_session::GraphNode {
                                id: node_id.clone(),
                                node_type: node_type.to_owned(),
                                values: serde_json::Value::Object(defaults),
                                expressions: Default::default(),
                                suppressed: false,
                                x: item.get("x").and_then(serde_json::Value::as_f64).unwrap_or(0.0),
                                y: item.get("y").and_then(serde_json::Value::as_f64).unwrap_or(0.0),
                            };
                            created_ids.push(node_id);
                            commands.push(nodecraft_session::Command::AddNode { node });
                        }
                        "remove_node" => {
                            let Some(id) = item.get("id").and_then(serde_json::Value::as_str)
                            else {
                                return serde_json::json!({
                                    "ok": false,
                                    "error": format!("batch op #{index} remove_node missing id"),
                                })
                                .to_string();
                            };
                            commands
                                .push(nodecraft_session::Command::RemoveNode { id: id.to_owned() });
                        }
                        "move_node" => {
                            let (Some(id), Some(x), Some(y)) = (
                                item.get("id").and_then(serde_json::Value::as_str),
                                item.get("x").and_then(serde_json::Value::as_f64),
                                item.get("y").and_then(serde_json::Value::as_f64),
                            ) else {
                                return serde_json::json!({
                                    "ok": false,
                                    "error": format!("batch op #{index} move_node expects id/x/y"),
                                })
                                .to_string();
                            };
                            commands.push(nodecraft_session::Command::SetPosition {
                                node: id.to_owned(),
                                x,
                                y,
                            });
                        }
                        "set" | "set_value" => {
                            let (Some(node), Some(field), Some(value)) = (
                                item.get("node").and_then(serde_json::Value::as_str),
                                item.get("field").and_then(serde_json::Value::as_str),
                                item.get("value"),
                            ) else {
                                return serde_json::json!({
                                    "ok": false,
                                    "error": format!("batch op #{index} set/set_value expects node/field/value"),
                                })
                                .to_string();
                            };
                            commands.push(nodecraft_session::Command::SetValue {
                                node: node.to_owned(),
                                field: field.to_owned(),
                                value: value.clone(),
                            });
                        }
                        "connect" => {
                            let (Some(from), Some(to), Some(input)) = (
                                item.get("from").and_then(serde_json::Value::as_str),
                                item.get("to").and_then(serde_json::Value::as_str),
                                item.get("in")
                                    .or_else(|| item.get("input"))
                                    .and_then(serde_json::Value::as_str),
                            ) else {
                                return serde_json::json!({
                                    "ok": false,
                                    "error": format!("batch op #{index} connect expects from/to/in"),
                                })
                                .to_string();
                            };
                            let out = item
                                .get("out")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("shape")
                                .to_owned();
                            commands.push(nodecraft_session::Command::Connect {
                                from: from.to_owned(),
                                to: to.to_owned(),
                                input: input.to_owned(),
                                out,
                            });
                        }
                        "disconnect" => {
                            let (Some(from), Some(to), Some(input)) = (
                                item.get("from").and_then(serde_json::Value::as_str),
                                item.get("to").and_then(serde_json::Value::as_str),
                                item.get("in")
                                    .or_else(|| item.get("input"))
                                    .and_then(serde_json::Value::as_str),
                            ) else {
                                return serde_json::json!({
                                    "ok": false,
                                    "error": format!("batch op #{index} disconnect expects from/to/in"),
                                })
                                .to_string();
                            };
                            commands.push(nodecraft_session::Command::Disconnect {
                                from: from.to_owned(),
                                to: to.to_owned(),
                                input: input.to_owned(),
                            });
                        }
                        "frame" => {
                            let Some(nodes) =
                                item.get("nodes").and_then(serde_json::Value::as_array).map(|a| {
                                    a.iter()
                                        .filter_map(|v| v.as_str().map(str::to_owned))
                                        .collect::<Vec<_>>()
                                })
                            else {
                                return serde_json::json!({
                                    "ok": false,
                                    "error": format!("batch op #{index} frame missing nodes"),
                                })
                                .to_string();
                            };
                            let req_id = item
                                .get("id")
                                .and_then(serde_json::Value::as_str)
                                .filter(|s| !s.trim().is_empty())
                                .map(str::to_owned);
                            let name = item
                                .get("name")
                                .and_then(serde_json::Value::as_str)
                                .map(str::to_owned);
                            let color = item
                                .get("color")
                                .and_then(serde_json::Value::as_str)
                                .map(str::to_owned);
                            if let Some(prev) = req_id
                                .as_deref()
                                .and_then(|fid| doc.groups.iter().find(|g| g.id == fid))
                            {
                                let mut updated = prev.clone();
                                if let Some(n) = name {
                                    updated.name = n;
                                }
                                if let Some(c) = color {
                                    updated.color = c;
                                }
                                updated.nodes = nodes;
                                commands
                                    .push(nodecraft_session::Command::SetGroup { group: updated });
                            } else {
                                let idx = doc.groups.len() + index + 1;
                                let frame_id = req_id.unwrap_or_else(|| format!("frame-{idx}"));
                                commands.push(nodecraft_session::Command::AddGroup {
                                    group: nodecraft_session::NodeGroup {
                                        id: frame_id,
                                        name: name.unwrap_or_else(|| format!("Frame {idx}")),
                                        color: color.unwrap_or_else(|| "#3b82f6".to_owned()),
                                        nodes,
                                        notes: Vec::new(),
                                        x: 0.0,
                                        y: 0.0,
                                        width: 260.0,
                                        height: 180.0,
                                    },
                                });
                            }
                        }
                        "remove_frame" => {
                            let Some(id) = item.get("id").and_then(serde_json::Value::as_str)
                            else {
                                return serde_json::json!({
                                    "ok": false,
                                    "error": format!("batch op #{index} remove_frame missing id"),
                                })
                                .to_string();
                            };
                            commands.push(nodecraft_session::Command::RemoveGroup {
                                id: id.to_owned(),
                            });
                        }
                        "sketch_ops" => {
                            let (Some(node), Some(sops)) = (
                                item.get("node").and_then(serde_json::Value::as_str),
                                item.get("ops").and_then(serde_json::Value::as_array),
                            ) else {
                                return serde_json::json!({
                                    "ok": false,
                                    "error": format!("batch op #{index} sketch_ops expects node and ops"),
                                })
                                .to_string();
                            };
                            let sketch =
                                pending_sketches.entry(node.to_owned()).or_insert_with(|| {
                                    doc.nodes
                                        .iter()
                                        .find(|n| n.id == node)
                                        .and_then(|n| n.values.get("sketch"))
                                        .and_then(|v| serde_json::from_value(v.clone()).ok())
                                        .unwrap_or_else(nodecraft_engine::sketch::Sketch::new)
                                });
                            if let Err(error) =
                                nodecraft_engine::sketch::apply_json_ops(sketch, sops)
                            {
                                return serde_json::json!({ "ok": false, "error": error })
                                    .to_string();
                            }
                            let value = match serde_json::to_value(&*sketch) {
                                Ok(v) => v,
                                Err(e) => {
                                    return serde_json::json!({
                                        "ok": false,
                                        "error": e.to_string(),
                                    })
                                    .to_string();
                                }
                            };
                            commands.push(nodecraft_session::Command::SetValue {
                                node: node.to_owned(),
                                field: "sketch".to_owned(),
                                value,
                            });
                        }
                        other => {
                            return serde_json::json!({
                                "ok": false,
                                "error": format!("unknown batch op {other:?}"),
                            })
                            .to_string();
                        }
                    }
                }
                let changed = self.apply_commands(&commands, Some("control:batch"));
                if changed {
                    self.evaluate();
                }
                serde_json::json!({
                    "ok": true,
                    "changed": changed,
                    "applied": commands.len(),
                    "created": created_ids,
                })
                .to_string()
            }
            control_server::Command::BeginSelection { node, field } => {
                if self.begin_selection_session(&node, &field) {
                    self.egui_ctx.request_repaint();
                    "{\"ok\":true}".to_owned()
                } else {
                    "{\"ok\":false}".to_owned()
                }
            }
            control_server::Command::ViewNode(id) => {
                self.viewer_breakpoint = Some(id.clone());
                self.request_view(id);
                self.evaluate();
                "{\"ok\":true}".to_owned()
            }
            control_server::Command::ToggleSuppressed(id) => {
                if self.toggle_node_suppressed(&id) {
                    serde_json::json!({ "ok": true, "changed": true }).to_string()
                } else {
                    serde_json::json!({ "ok": false, "changed": false }).to_string()
                }
            }
            control_server::Command::Home => {
                self.viewport.home();
                self.egui_ctx.request_repaint();
                "{\"ok\":true}".to_owned()
            }
            control_server::Command::Orbit { dx, dy } => {
                self.viewport.camera.orbit(dx, dy);
                self.viewport.mark_dirty();
                self.egui_ctx.request_repaint();
                "{\"ok\":true}".to_owned()
            }
            control_server::Command::Zoom(factor) => {
                self.viewport.camera.zoom_at(factor.max(0.01), None);
                self.viewport.mark_dirty();
                self.egui_ctx.request_repaint();
                "{\"ok\":true}".to_owned()
            }
            control_server::Command::Translucent(enabled) => {
                let mut view = self.viewport.view();
                view.translucent = enabled;
                self.viewport.set_view(view);
                self.viewport.mark_dirty();
                self.egui_ctx.request_repaint();
                "{\"ok\":true}".to_owned()
            }
            control_server::Command::Triangles(enabled) => {
                let mut view = self.viewport.view();
                view.triangles = enabled;
                self.viewport.set_view(view);
                self.viewport.mark_dirty();
                self.egui_ctx.request_repaint();
                "{\"ok\":true}".to_owned()
            }
            control_server::Command::Shadows(enabled) => {
                let mut view = self.viewport.view();
                view.shadows = enabled;
                self.viewport.set_view(view);
                self.viewport.mark_dirty();
                self.egui_ctx.request_repaint();
                "{\"ok\":true}".to_owned()
            }
            control_server::Command::ActivateTab(index) => {
                if index < self.tabs.len() {
                    self.activate_tab(index);
                    self.close_script_editor();
                    self.close_drawing_editor();
                    "{\"ok\":true}".to_owned()
                } else {
                    "{\"ok\":false,\"error\":\"tab index out of range\"}".to_owned()
                }
            }
            control_server::Command::CreateScriptNode {
                name,
                code,
                params,
                connect_from,
                open_editor,
            } => self.control_create_script_node(name, code, params, connect_from, open_editor),
            control_server::Command::EditScriptNode {
                node,
                code,
                replace_range,
                name,
                params,
                open_editor,
            } => {
                self.control_edit_script_node(node, code, replace_range, name, params, open_editor)
            }
            control_server::Command::ScriptEditorState => self.control_script_editor_state(),
            control_server::Command::Save(path) => {
                if self.session.is_none() {
                    return serde_json::json!({ "ok": false, "error": "no active session" })
                        .to_string();
                }
                let Some(target) = path.map(PathBuf::from).or_else(|| self.path.clone()) else {
                    return serde_json::json!({
                        "ok": false,
                        "error": "active tab has no path; provide {\"path\": ...}",
                    })
                    .to_string();
                };
                self.finish_save_document(target);
                if let Some(error) = &self.error {
                    serde_json::json!({ "ok": false, "error": error }).to_string()
                } else {
                    let saved = self.path.as_ref().map(|p| p.display().to_string());
                    serde_json::json!({ "ok": true, "path": saved }).to_string()
                }
            }
            control_server::Command::Capture { .. } => {
                "{\"ok\":false,\"error\":\"capture must be handled asynchronously\"}".to_owned()
            }
            control_server::Command::PhysicsRun { body, target, tolerance_mm } => {
                if let Some(sim) = self.physics_sim.as_mut() {
                    let report = sim.run_trajectory_report(body.as_deref(), target, tolerance_mm);
                    let plans = sim.current_plans();
                    let (trail, tgt) = sim.current_trail_and_target();
                    let witness = sim.witness_points_mm.clone();
                    self.viewport.set_plans(plans);
                    self.viewport.set_trail(trail, tgt);
                    self.viewport.set_witness_points(witness);
                    self.egui_ctx.request_repaint();
                    report.to_string()
                } else {
                    "{\"ok\":false,\"error\":\"no active physics session (view a physics or simcheck node)\"}".to_owned()
                }
            }
            control_server::Command::State => {
                if let Some(session) = &self.session {
                    self.viewport.refresh_display_mirror();
                    let display_plan_count = self.viewport.plans.len();
                    let unique_plan_count = self
                        .viewport
                        .plans
                        .iter()
                        .map(|plan| std::sync::Arc::as_ptr(&plan.plan) as usize)
                        .collect::<std::collections::HashSet<_>>()
                        .len();
                    let body_keys = self.last_exact.as_ref().map(|(_, exact)| {
                        let keys: std::collections::HashSet<_> = exact
                            .exact_parts
                            .values()
                            .flat_map(|part| part.bodies.iter().map(|body| body.key))
                            .collect();
                        let first: Vec<_> = exact
                            .exact_parts
                            .values()
                            .flat_map(|part| {
                                part.bodies.iter().map(|body| (body.key.source, body.key.body))
                            })
                            .take(5)
                            .collect();
                        (keys.len(), first)
                    });
                    serde_json::json!({
                    "nodes": session.document().nodes,
                    "connections": session.document().connections,
                    "groups": session.document().groups,
                    "viewed": self.viewer_breakpoint,
                    "selection": self.selected_nodes,
                    "evalTarget": self.eval_target,
                    "pickTarget": self.face_pick_target,
                    "selectionMode": format!("{:?}", self.viewport.selection_mode()),
                    "edgePicking": self.viewport.edge_picking_enabled(),
                    "visibleEdges": self.viewport.edge_ids().len(),
                    "displayPlans": display_plan_count,
                    "planDebug": self.viewport.plan_debug(),
                    "displayTiming": self.last_display_us,
                    "displayedTarget": self.viewport.displayed_target(),
                    "displayedSnapshot": self.viewport.displayed_snapshot(),
                    "viewPlansHash": self.viewport.view_plans_hash(),
                    "uniquePlans": unique_plan_count,
                    "bodyKeys": body_keys,
                    "evalPending": self.eval_pending,
                    "qualityDisplay": self.quality_display.as_ref().map(|(revision, _, _, _, _)| *revision),
                    "displaySnapshot": self.display_snapshot.as_ref().map(|snapshot| snapshot.id),
                    "pendingDisplay": self.pending_display.as_ref().map(|(id, _, _, _)| *id),
                    "nodeActivity": self.activity_active.len(),
                    "previewDetail": self.preview_detail,
                    "editTarget": self.edit_target,
                    "editPreview": self.edit_preview.is_some(),
                    "editPreviewTarget": self.edit_preview_target,
                    "gizmoDragging": self.gizmo_dragging,
                    "gizmoEdit": self.gizmo_edited,
                    "gizmoDrag": self.gizmo_drag.as_ref().map(|drag| drag.node_id.clone()),
                    "beginSelectionActive": self.active_selection_field(),
                    "errors": self.error,
                    "nodeErrors": self.node_errors,
                    "nodeErrorMessages": self.node_error_messages,
                    "nodeWarnings": self.node_warnings,
                    "tessellationDiagnostics": self.tessellation_diagnostics.iter().take(64).collect::<Vec<_>>(),
                    "tessellationDiagnosticCount": self.tessellation_diagnostics.len(),
                    "status": self.status,
                    "meshVertices": self.mesh.as_ref().map_or(0, |mesh| mesh.vertices.len()),
                    "meshFaces": self.mesh.as_ref().map_or(0, |mesh| mesh.faces.len()),
                    }).to_string()
                } else {
                    "{\"ok\":false,\"error\":\"no document\"}".to_owned()
                }
            }
        }
    }

    fn control_create_script_node(
        &mut self,
        name: Option<String>,
        code: Option<String>,
        params: Option<serde_json::Map<String, serde_json::Value>>,
        connect_from: Option<String>,
        open_editor: bool,
    ) -> String {
        let Some(session) = &self.session else {
            return "{\"ok\":false,\"error\":\"no document\"}".to_owned();
        };
        let document = session.document();
        let previous_source = if let Some(ref source_id) = connect_from {
            let Some(previous) = document.nodes.iter().find(|node| node.id == *source_id) else {
                return serde_json::json!({
                    "ok": false,
                    "error": format!("unknown connectFrom node: {source_id}"),
                })
                .to_string();
            };
            Some((source_id.clone(), previous))
        } else {
            None
        };

        let mut used: HashSet<String> = document.nodes.iter().map(|node| node.id.clone()).collect();
        let node_id = unique_node_id("script", &mut used);
        let initial_code =
            code.unwrap_or_else(|| nodecraft_node_contract::DEFAULT_SCRIPT_CODE.to_owned());
        let mut values_map = serde_json::Map::new();
        values_map.insert(
            "language".to_owned(),
            serde_json::Value::String(nodecraft_node_contract::DEFAULT_SCRIPT_LANGUAGE.to_owned()),
        );
        values_map.insert("code".to_owned(), serde_json::Value::String(initial_code.clone()));
        if let Some(name) = name {
            values_map.insert("name".to_owned(), serde_json::Value::String(name));
        }
        if let Some(params) = params {
            for (key, value) in params {
                if !nodecraft_node_contract::is_reserved_script_field(&key) {
                    values_map.insert(key, value);
                }
            }
        }
        let mut values = serde_json::Value::Object(values_map);
        let (seeded_inputs, seeded_outputs) = seed_script_ports(&mut values);

        let connect = previous_source.and_then(|(source_id, previous)| {
            let input_port = seeded_inputs.first()?.clone();
            let output_port =
                Self::node_primary_output(previous).unwrap_or_else(|| "shape".to_owned());
            Some((source_id, input_port, output_port, previous.x, previous.y, node_width(previous)))
        });

        let mut node = GraphNode {
            expressions: Default::default(),
            id: node_id.clone(),
            node_type: "script".to_owned(),
            values,
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let mut moved = Vec::new();
        if let Some((source_id, _, _, source_x, source_y, source_width)) = connect.clone() {
            let (x, y) =
                Self::auto_connect_position(source_x, source_y, source_width, node_width(&node));
            let (x, y, branch_moves) = Self::auto_connect_placement(
                document,
                &node,
                &source_id,
                (x, y),
                self.cable_routing,
            );
            node.x = x;
            node.y = y;
            moved = branch_moves;
        } else {
            let (x, y) = Self::free_node_placement(document, &node);
            node.x = x;
            node.y = y;
        }

        let mut commands = vec![Command::AddNode { node }];
        if let Some((source_id, input_port, output_port, _, _, _)) = connect {
            if let Some(group_cmd) =
                Self::inherit_parent_frame_command(document, &source_id, &node_id)
            {
                commands.push(group_cmd);
            }
            commands.push(Command::Connect {
                from: source_id,
                to: node_id.clone(),
                input: input_port,
                out: output_port,
            });
        }
        for (moved_id, x, y) in moved {
            commands.push(Command::SetPosition { node: moved_id, x, y });
        }

        if !self.apply_commands(&commands, Some("control:script-create")) {
            return "{\"ok\":false,\"error\":\"failed to create script node\"}".to_owned();
        }
        self.selected_nodes.clear();
        self.selected_notes.clear();
        self.selected_nodes.insert(node_id.clone());
        self.selected_connections.clear();
        if open_editor {
            self.open_script_editor(&node_id);
            self.open_inspector();
        }
        self.evaluate();

        let created_node =
            self.session.as_ref().and_then(|s| s.document().nodes.iter().find(|n| n.id == node_id));
        let controls = created_node
            .map(|n| nodecraft_engine::script_rhai::resolve_script_controls(&n.values))
            .unwrap_or_default();
        let inputs = created_node
            .map(|n| nodecraft_engine::script_rhai::resolve_script_inputs(&n.values))
            .unwrap_or(seeded_inputs);
        let outputs = created_node
            .map(|n| nodecraft_engine::script_rhai::resolve_script_outputs(&n.values))
            .unwrap_or(seeded_outputs);
        let diagnostics = self.script_diagnostics_for(
            &node_id,
            nodecraft_node_contract::DEFAULT_SCRIPT_LANGUAGE,
            &initial_code,
        );

        serde_json::json!({
            "ok": true,
            "node_id": node_id,
            "controls": controls,
            "inputs": inputs,
            "outputs": outputs,
            "diagnostics": diagnostics,
        })
        .to_string()
    }

    fn control_edit_script_node(
        &mut self,
        node: Option<String>,
        code: Option<String>,
        replace_range: Option<(usize, usize, String)>,
        name: Option<String>,
        params: Option<serde_json::Map<String, serde_json::Value>>,
        open_editor: Option<bool>,
    ) -> String {
        self.sync_script_editor();
        let Some(session) = &self.session else {
            return "{\"ok\":false,\"error\":\"no document\"}".to_owned();
        };
        let document = session.document();
        let resolved_id = if let Some(id) = node {
            id
        } else if let Some(editor) = &self.script_editor {
            editor.node_id.clone()
        } else if self.selected_nodes.len() == 1 {
            let Some(selected) = self.selected_nodes.iter().next() else {
                return "{\"ok\":false,\"error\":\"no target script node\"}".to_owned();
            };
            let Some(found) = document.nodes.iter().find(|n| n.id == *selected) else {
                return "{\"ok\":false,\"error\":\"selected node not found\"}".to_owned();
            };
            if !nodecraft_node_contract::is_script_node(&found.node_type) {
                return serde_json::json!({
                    "ok": false,
                    "error": format!("selected node {} is not a script node", found.id),
                })
                .to_string();
            }
            found.id.clone()
        } else {
            return "{\"ok\":false,\"error\":\"no target script node\"}".to_owned();
        };

        let Some(target_node) = document.nodes.iter().find(|n| n.id == resolved_id).cloned() else {
            return serde_json::json!({
                "ok": false,
                "error": format!("unknown node: {resolved_id}"),
            })
            .to_string();
        };
        if !nodecraft_node_contract::is_script_node(&target_node.node_type) {
            return serde_json::json!({
                "ok": false,
                "error": format!("node {resolved_id} is not a script node"),
            })
            .to_string();
        }

        let (display_name, language, committed_code) = Self::script_node_fields(&target_node);
        let editor_is_open_on_node =
            self.script_editor.as_ref().is_some_and(|editor| editor.node_id == resolved_id);

        let mut updated_code: Option<String> = None;
        let mut fallback_caret: Option<EditorCaret> = None;

        if let Some((start_char, end_char, replacement)) = replace_range {
            if editor_is_open_on_node {
                let editor = self.script_editor.as_mut().expect("checked above");
                if let Err(error) = editor.apply_range_edit(start_char, end_char, &replacement) {
                    return serde_json::json!({ "ok": false, "error": error }).to_string();
                }
                updated_code = Some(editor.code.clone());
            } else {
                let mut temp = ScriptEditorState::open(
                    &resolved_id,
                    &display_name,
                    &language,
                    &committed_code,
                );
                if let Err(error) = temp.apply_range_edit(start_char, end_char, &replacement) {
                    return serde_json::json!({ "ok": false, "error": error }).to_string();
                }
                updated_code = Some(temp.code);
                fallback_caret = Some(temp.caret);
            }
        } else if let Some(new_code) = code {
            if editor_is_open_on_node {
                let editor = self.script_editor.as_mut().expect("checked above");
                editor.code = new_code.clone();
                editor.caret =
                    EditorCaret::from_char_offset(&editor.code, editor.caret.char_offset);
                editor.selection = None;
            }
            updated_code = Some(new_code);
        }

        let mut commands = Vec::new();
        if let Some(ref code_value) = updated_code {
            commands.push(Command::SetValue {
                node: resolved_id.clone(),
                field: "code".to_owned(),
                value: serde_json::Value::String(code_value.clone()),
            });
            commands.extend(script_port_sync_commands(
                document,
                &resolved_id,
                code_value,
                &target_node.values,
            ));
        }
        if let Some(ref new_name) = name {
            commands.push(Command::SetValue {
                node: resolved_id.clone(),
                field: "name".to_owned(),
                value: serde_json::Value::String(new_name.clone()),
            });
        }
        if let Some(params) = params {
            for (key, value) in params {
                if !nodecraft_node_contract::is_reserved_script_field(&key) {
                    commands.push(Command::SetValue {
                        node: resolved_id.clone(),
                        field: key,
                        value,
                    });
                }
            }
        }

        if !commands.is_empty() {
            self.apply_commands(&commands, Some("control:script-edit"));
            if self.script_editor.as_mut().is_some_and(|editor| editor.node_id == resolved_id) {
                if let Some(updated_node) = self
                    .session
                    .as_ref()
                    .and_then(|s| s.document().nodes.iter().find(|n| n.id == resolved_id))
                {
                    let (new_title, _, _) = Self::script_node_fields(updated_node);
                    if let Some(editor) = self.script_editor.as_mut() {
                        editor.name = new_title;
                        editor.mark_committed();
                    }
                }
            }
            self.evaluate();
        }

        match open_editor {
            Some(true) => {
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_nodes.insert(resolved_id.clone());
                self.selected_connections.clear();
                if self.script_editor.as_ref().is_none_or(|editor| editor.node_id != resolved_id) {
                    self.open_script_editor(&resolved_id);
                }
                self.open_inspector();
            }
            Some(false) => {
                if self.script_editor.as_ref().is_some_and(|editor| editor.node_id == resolved_id) {
                    self.close_script_editor();
                }
            }
            None => {}
        }

        if self.script_editor.as_ref().is_some_and(|editor| editor.node_id == resolved_id) {
            self.refresh_script_editor_diagnostics();
        }

        let updated_node = self
            .session
            .as_ref()
            .and_then(|s| s.document().nodes.iter().find(|n| n.id == resolved_id));
        let controls = updated_node
            .map(|n| nodecraft_engine::script_rhai::resolve_script_controls(&n.values))
            .unwrap_or_default();
        let inputs = updated_node
            .map(|n| nodecraft_engine::script_rhai::resolve_script_inputs(&n.values))
            .unwrap_or_default();
        let outputs = updated_node
            .map(|n| nodecraft_engine::script_rhai::resolve_script_outputs(&n.values))
            .unwrap_or_default();
        let active_code = self
            .script_editor
            .as_ref()
            .filter(|editor| editor.node_id == resolved_id)
            .map(|editor| editor.code.clone())
            .or_else(|| updated_node.map(|n| Self::script_node_fields(n).2))
            .unwrap_or(committed_code);
        let active_language = updated_node
            .map(|n| Self::script_node_fields(n).1)
            .unwrap_or_else(|| nodecraft_node_contract::DEFAULT_SCRIPT_LANGUAGE.to_owned());
        let diagnostics = self
            .script_editor
            .as_ref()
            .filter(|editor| editor.node_id == resolved_id)
            .map(|editor| editor.diagnostics.clone())
            .unwrap_or_else(|| {
                self.script_diagnostics_for(&resolved_id, &active_language, &active_code)
            });
        let (caret, selection) = if let Some(editor) =
            self.script_editor.as_ref().filter(|editor| editor.node_id == resolved_id)
        {
            (Some(editor.caret), editor.selection.clone())
        } else {
            (fallback_caret, None)
        };

        serde_json::json!({
            "ok": true,
            "node_id": resolved_id,
            "controls": controls,
            "inputs": inputs,
            "outputs": outputs,
            "diagnostics": diagnostics,
            "caret": caret,
            "selection": selection,
        })
        .to_string()
    }

    fn control_script_editor_state(&mut self) -> String {
        self.sync_script_editor();
        let selected_script_node_id = if self.selected_nodes.len() == 1 {
            self.selected_nodes.iter().next().and_then(|id| {
                self.session.as_ref().and_then(|session| {
                    session
                        .document()
                        .nodes
                        .iter()
                        .find(|node| {
                            node.id == *id
                                && nodecraft_node_contract::is_script_node(&node.node_type)
                        })
                        .map(|node| node.id.clone())
                })
            })
        } else {
            None
        };

        if self.script_editor.is_some() {
            self.refresh_script_editor_diagnostics();
        }

        if let Some(editor) = &self.script_editor {
            let (controls, inputs, outputs) = self
                .session
                .as_ref()
                .and_then(|s| s.document().nodes.iter().find(|n| n.id == editor.node_id))
                .map(|node| {
                    let mut values = node.values.clone();
                    if let Some(obj) = values.as_object_mut() {
                        obj.insert(
                            "code".to_owned(),
                            serde_json::Value::String(editor.code.clone()),
                        );
                    }
                    (
                        nodecraft_engine::script_rhai::resolve_script_controls(&values),
                        nodecraft_engine::script_rhai::resolve_script_inputs(&values),
                        nodecraft_engine::script_rhai::resolve_script_outputs(&values),
                    )
                })
                .unwrap_or_default();
            serde_json::json!({
                "open": true,
                "node_id": editor.node_id,
                "name": editor.name,
                "language": editor.language,
                "code": editor.code,
                "dirty": editor.is_dirty(),
                "caret": editor.caret,
                "selection": editor.selection,
                "diagnostics": editor.diagnostics,
                "controls": controls,
                "inputs": inputs,
                "outputs": outputs,
                "selected_script_node_id": selected_script_node_id,
            })
            .to_string()
        } else {
            serde_json::json!({
                "open": false,
                "node_id": serde_json::Value::Null,
                "name": serde_json::Value::Null,
                "language": serde_json::Value::Null,
                "code": serde_json::Value::Null,
                "dirty": false,
                "caret": serde_json::Value::Null,
                "selection": serde_json::Value::Null,
                "diagnostics": [],
                "controls": [],
                "inputs": [],
                "outputs": [],
                "selected_script_node_id": selected_script_node_id,
            })
            .to_string()
        }
    }
}

impl eframe::App for NodeCraftApp {
    fn logic(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        crate::crash_report::begin_event();
        let started = Instant::now();
        let guarded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.logic_inner(ctx, frame);
        }));
        if std::env::var_os("NODECRAFT_TIMELINE").is_some() {
            let elapsed = started.elapsed();
            if elapsed.as_millis() >= 50 {
                eprintln!("[ui] logic {}ms", elapsed.as_millis());
            }
        }
        if let Err(payload) = guarded {
            let _ =
                crate::crash_report::handle_payload(payload, crate::crash_report::Origin::Event);
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        crate::crash_report::begin_event();
        let started = Instant::now();
        let guarded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.ui_inner(ui, frame);
        }));
        self.profiler_record(
            crate::gpu_profiler::Series::UiUpdate,
            started.elapsed().as_secs_f64() * 1000.0,
        );
        if std::env::var_os("NODECRAFT_TIMELINE").is_some() {
            let elapsed = started.elapsed();
            if elapsed.as_millis() >= 50 {
                eprintln!("[ui] ui {}ms", elapsed.as_millis());
            }
        }
        if let Err(payload) = guarded {
            let _ =
                crate::crash_report::handle_payload(payload, crate::crash_report::Origin::Event);
        }
    }
}

impl NodeCraftApp {
    fn poll_motion_plan_worker(&mut self) {
        let finished = if let Some((node_id, rx)) = self.motion_plan_pending.as_ref() {
            match rx.try_recv() {
                Ok(res) => Some((node_id.clone(), Ok(res))),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    Some((node_id.clone(), Err(())))
                }
            }
        } else {
            None
        };
        let Some((mp_node_id, outcome)) = finished else {
            return;
        };
        self.motion_plan_pending = None;
        let Ok(res) = outcome else {
            return;
        };
        let planned_layers = crate::motion_plan_editor::result_to_keyframe_layers(&res);
        let output_names: Vec<String> = planned_layers.iter().map(|l| l.name.clone()).collect();
        let mut run_cmds = Vec::new();
        if !planned_layers.is_empty()
            && let Ok(layers_json) = serde_json::to_value(&planned_layers)
        {
            run_cmds.push(Command::SetValue {
                node: mp_node_id.clone(),
                field: "layers".to_owned(),
                value: layers_json,
            });
            run_cmds.push(Command::SetValue {
                node: mp_node_id.clone(),
                field: "outputs".to_owned(),
                value: serde_json::json!(output_names),
            });
        }
        if let Ok(result_json) = serde_json::to_value(&res) {
            run_cmds.push(Command::SetValue {
                node: mp_node_id.clone(),
                field: "lastResult".to_owned(),
                value: result_json,
            });
        }
        if !run_cmds.is_empty() {
            self.apply_commands(&run_cmds, None);
        }
        self.status = res.summary;
        self.egui_ctx.request_repaint();
    }

    fn sync_and_step_physics(&mut self, ctx: &egui::Context) {
        self.poll_motion_plan_worker();

        // Poll any background PhysicsSession build (tessellation + VHACD) without blocking UI.
        if let Some((pending_key, rx)) = self.physics_build_pending.as_ref() {
            match rx.try_recv() {
                Ok(result) => {
                    let key = pending_key.clone();
                    self.physics_build_pending = None;
                    let target_matches = self.eval_target.as_deref() == Some(key.1.as_str())
                        && self.last_exact.as_ref().map(|(r, _)| *r).unwrap_or(0) == key.0;
                    if target_matches {
                        match result {
                            Ok(session) => {
                                if let Some(s) = session.as_ref() {
                                    self.viewport.set_plans(s.current_plans());
                                }
                                self.physics_sim = session;
                                self.physics_sim_key = Some(key);
                                self.physics_anim_rev = self.active_session_revision;
                                self.viewport.set_witness_points(Vec::new());
                                self.viewport.set_trail(Vec::new(), None);
                            }
                            Err(_) => {
                                self.physics_sim = None;
                                self.physics_sim_key = Some(key);
                                self.physics_anim_rev = self.active_session_revision;
                            }
                        }
                        ctx.request_repaint();
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.physics_build_pending = None;
                }
            }
        }

        let target = self.eval_target.clone();
        let exact_rev = self.last_exact.as_ref().map(|(rev, _)| *rev).unwrap_or(0);
        let desired_key = target.as_ref().map(|t| (exact_rev, t.clone()));
        let has_physics = target.as_ref().is_some_and(|t| {
            self.last_exact
                .as_ref()
                .and_then(|(_, eval)| eval.exact_parts.get(t))
                .is_some_and(|part| part.physics.as_ref().is_some_and(|p| p.world.is_some()))
        });
        if !has_physics {
            if self.physics_sim.is_some() || self.physics_build_pending.is_some() {
                self.physics_sim = None;
                self.physics_sim_key = None;
                self.physics_build_pending = None;
                self.physics_anim_rev = 0;
                self.viewport.set_witness_points(Vec::new());
                self.viewport.set_trail(Vec::new(), None);
            }
            return;
        }
        if self.physics_sim_key != desired_key {
            let already_building = self
                .physics_build_pending
                .as_ref()
                .is_some_and(|(k, _)| desired_key.as_ref() == Some(k));
            if !already_building {
                let plans = self.viewport.plans().to_vec();
                if let Some(key) = desired_key.clone()
                    && let Some(t) = target.as_ref()
                    && let Some((_, eval)) = self.last_exact.as_ref()
                    && let Some(part) = eval.exact_parts.get(t)
                    && plans.len() == part.bodies.len()
                    && plans.iter().all(|p| p.target == *t)
                {
                    let anim_scene = self
                        .session
                        .as_ref()
                        .map(|s| crate::animation::AnimScene::compile(s.document(), &plans));
                    let (duration_sec, fps, loop_mode) = if self.anim_frame.has_animation {
                        (
                            self.anim_frame.duration_sec,
                            self.anim_frame.fps,
                            self.anim_frame.loop_mode,
                        )
                    } else if let Some(scene) = anim_scene.as_ref().filter(|s| s.has_animation) {
                        (scene.default_duration, scene.default_fps, scene.default_loop_mode)
                    } else {
                        (8.0, 60.0, crate::animation::AnimLoopMode::Loop)
                    };
                    let part_owned = part.clone();
                    let repaint_ctx = ctx.clone();
                    let (tx, rx) = std::sync::mpsc::channel();
                    self.physics_build_pending = Some((key, rx));
                    std::thread::Builder::new()
                        .name("nodecraft-physics-build".into())
                        .spawn(move || {
                            let built = crate::physics_sim::PhysicsSession::from_exact_part(
                                &part_owned,
                                plans,
                                anim_scene,
                                duration_sec,
                                fps,
                                loop_mode,
                            );
                            let _ = tx.send(built);
                            repaint_ctx.request_repaint();
                        })
                        .ok();
                }
            }
        } else if self.physics_anim_rev != self.active_session_revision
            && let Some(sim) = self.physics_sim.as_mut()
        {
            // Fast path (< 1 ms): geometry didn't change, only animation curves/layers did.
            // Recompile lightweight AnimScene without re-tessellating B-reps or VHACD.
            let anim_scene = self
                .session
                .as_ref()
                .map(|s| crate::animation::AnimScene::compile(s.document(), &sim.base_plans));
            let (duration_sec, fps, loop_mode) =
                if let Some(scene) = anim_scene.as_ref().filter(|s| s.has_animation) {
                    (scene.default_duration, scene.default_fps, scene.default_loop_mode)
                } else {
                    (sim.duration_sec, sim.fps, sim.loop_mode)
                };
            let plans = sim.update_animation(anim_scene, duration_sec, fps, loop_mode);
            self.viewport.set_plans(plans);
            self.physics_anim_rev = self.active_session_revision;
        }
        if let Some(sim) = self.physics_sim.as_mut()
            && sim.playing
        {
            let plans = sim.advance_playback(1.0 / 60.0);
            let (trail, tgt) = sim.current_trail_and_target();
            self.viewport.set_plans(plans);
            self.viewport.set_trail(trail, tgt);
            ctx.request_repaint();
        }
    }

    fn sync_optics(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        if let Some((pending_key, rx)) = self.optics_pending.as_ref() {
            match rx.try_recv() {
                Ok(result) => {
                    let key = pending_key.clone();
                    self.optics_pending = None;
                    let target_matches = self.eval_target.as_deref() == Some(key.1.as_str())
                        && self.last_exact.as_ref().map(|(r, _)| *r).unwrap_or(0) == key.0;
                    if target_matches {
                        self.optics_key = Some(key);
                        if let Some(out) = result {
                            let rays =
                                if out.show_rays { out.result.rays.clone() } else { Vec::new() };
                            self.viewport.set_optics_overlay(rays, out.screen_frames.clone());
                            if let Some(sc) = out.result.screens.first() {
                                let img = egui::ColorImage::from_rgba_unmultiplied(
                                    [sc.width as usize, sc.height as usize],
                                    &sc.rgba,
                                );
                                let tex = ctx.load_texture(
                                    format!("optics-screen-{}", sc.screen_id),
                                    img,
                                    egui::TextureOptions::LINEAR,
                                );
                                self.optics_screen_tex = Some((sc.screen_id.clone(), tex));
                            } else {
                                self.optics_screen_tex = None;
                            }
                            self.optics_output = Some(out);
                        } else {
                            self.optics_output = None;
                            self.optics_screen_tex = None;
                            self.viewport.set_optics_overlay(Vec::new(), Vec::new());
                        }
                        ctx.request_repaint();
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint();
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.optics_pending = None;
                }
            }
        }

        let Some(target) = self.eval_target.clone() else {
            return;
        };
        let exact_rev = self.last_exact.as_ref().map(|(r, _)| *r).unwrap_or(0);
        let key = (exact_rev, target.clone());
        let part =
            self.last_exact.as_ref().and_then(|(_, parts)| parts.exact_parts.get(&target)).cloned();
        let has_optics =
            part.as_ref().and_then(|p| p.optics.as_ref()).and_then(|o| o.sim.as_ref()).is_some();

        if !has_optics {
            if self.optics_output.is_some() || self.optics_pending.is_some() {
                self.optics_output = None;
                self.optics_key = None;
                self.optics_pending = None;
                self.optics_screen_tex = None;
                self.viewport.set_optics_overlay(Vec::new(), Vec::new());
            }
            return;
        }

        if self.optics_key.as_ref() == Some(&key)
            || self.optics_pending.as_ref().is_some_and(|(k, _)| k == &key)
        {
            return;
        }
        let Some(part) = part else {
            return;
        };
        let plans = self.viewport.plans().to_vec();
        if plans.len() < part.bodies.len() || !plans.iter().all(|p| p.target == target) {
            return;
        }
        let use_gpu = part.optics.as_ref().and_then(|o| o.sim.as_ref()).is_some_and(|s| s.use_gpu);
        let gpu_handles = frame.wgpu_render_state().map(|rs| (rs.device.clone(), rs.queue.clone()));
        let (tx, rx) = std::sync::mpsc::channel();
        let egui_ctx = ctx.clone();
        self.optics_pending = Some((key, rx));
        std::thread::Builder::new()
            .name("nodecraft-optics-solve".into())
            .spawn(move || {
                let output = crate::optics_sim::build_optics_scene(&part, &plans).map(
                    |(scene, show_rays, screen_frames)| {
                        let gpu_ref = gpu_handles.as_ref().map(|(d, q)| (d, q));
                        crate::optics_sim::run_optics_solve(
                            &scene,
                            use_gpu,
                            show_rays,
                            screen_frames,
                            gpu_ref,
                        )
                    },
                );
                let _ = tx.send(output);
                egui_ctx.request_repaint();
            })
            .ok();
    }

    fn show_optics_hud(&self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        let Some(out) = self.optics_output.as_ref() else {
            return;
        };
        let r = &out.result;
        let card_w = 236.0;
        let anchor = egui::pos2(viewport_rect.right() - card_w - 14.0, viewport_rect.top() + 56.0);
        egui::Area::new(egui::Id::new("optics-lumia-hud"))
            .order(POPUP_MENU_LAYER_ORDER)
            .fixed_pos(anchor)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgba_unmultiplied(18, 22, 30, 232))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(56, 70, 92)))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_width(card_w - 20.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("OPTICAL ANALYSIS")
                                    .size(10.5)
                                    .strong()
                                    .color(egui::Color32::from_rgb(125, 211, 252)),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        egui::RichText::new(r.backend)
                                            .size(9.5)
                                            .color(egui::Color32::from_rgb(148, 163, 184)),
                                    );
                                },
                            );
                        });
                        if let Some((_, tex)) = self.optics_screen_tex.as_ref() {
                            ui.add_space(6.0);
                            let side = (card_w - 22.0).max(120.0);
                            ui.image(egui::load::SizedTexture::new(
                                tex.id(),
                                egui::vec2(side, side),
                            ));
                        }
                        ui.add_space(6.0);
                        egui::Grid::new("optics-metrics-grid")
                            .num_columns(2)
                            .spacing([8.0, 2.0])
                            .show(ui, |ui| {
                                let row = |ui: &mut egui::Ui, k: &str, v: String| {
                                    ui.label(
                                        egui::RichText::new(k)
                                            .size(10.5)
                                            .color(egui::Color32::from_rgb(148, 163, 184)),
                                    );
                                    ui.label(
                                        egui::RichText::new(v)
                                            .size(10.5)
                                            .monospace()
                                            .color(egui::Color32::from_rgb(241, 245, 249)),
                                    );
                                    ui.end_row();
                                };
                                row(ui, "Rays", format!("{}", r.total_rays_traced));
                                row(ui, "Screen Hits", format!("{}", r.total_screen_hits));
                                row(ui, "Transmission", format!("{:.1}%", r.transmission_pct));
                                row(ui, "RMS Spot", format!("{:.1} um", r.rms_spot_um));
                                if let Some(fl) = r.estimated_focal_length_mm {
                                    row(ui, "Est. Focus", format!("{:.2} mm", fl));
                                }
                                row(ui, "Solve Time", format!("{:.1} ms", r.solve_ms));
                            });
                    });
            });
    }

    fn logic_inner(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        // Finish a trace-save picker without ever blocking the event thread.
        self.poll_profiler_trace();
        // Off is one bool check; on harvests the previous frame's GPU results
        // and opens a new fixed ring slot before the UI runs.
        self.profiler_tick(ctx);
        let tess_ready = self.viewport.plan_ready();
        let tess_was_ready = nodecraft_display::service::gpu_tess_ready();
        nodecraft_display::service::set_gpu_tess_ready(tess_ready);
        if tess_ready && !tess_was_ready {
            // The pending plan swap was waiting on the tessellation pipeline.
            ctx.request_repaint();
        }
        if self.crash_test {
            self.crash_test = false;
            panic!("NodeCraft crash-handler test");
        }
        if self.tool_search_clear_due.is_some_and(|due| Instant::now() >= due) {
            self.tool_search_query.clear();
            self.tool_search_result_index = None;
            self.tool_search_clear_due = None;
            ctx.request_repaint();
        }
        self.poll_dialog(ctx);
        self.sync_and_step_physics(ctx);
        self.sync_optics(ctx, frame);
        // Drain here, not in ui(): eframe calls logic once per frame and also
        // when the window is hidden or occluded, so commands still run without
        // a paint. This is the single drain point.
        self.poll_control();
        self.poll_source_service(ctx);
        let focused = ctx.input(|input| input.viewport().focused.unwrap_or(true));
        if focused && !self.window_focused {
            self.check_importer_sources();
        }
        self.window_focused = focused;
        self.node_editor.set_cable_routing(self.cable_routing);
        let view = self.viewport.view();
        let theme_id = Some(crate::theme::active_preset().id);
        if view != self.last_saved_view
            || theme_id != self.last_saved_theme
            || self.recent_files != self.last_saved_recent
        {
            self.last_saved_view = view;
            self.last_saved_theme = theme_id.clone();
            self.last_saved_recent = self.recent_files.clone();
            self.view_save_due = Some(Instant::now() + std::time::Duration::from_millis(500));
            ctx.request_repaint_after(std::time::Duration::from_millis(500));
        }
        if self.view_save_due.is_some_and(|due| Instant::now() >= due) {
            if save_app_settings(
                self.last_saved_view,
                self.last_saved_theme.clone(),
                self.activity,
                self.feature_overlay,
                self.engine_threads,
                self.tessellation_threads,
                self.workload_profiler,
                self.kernel_fixes,
                self.debug_window,
                self.debug_tab,
                self.cable_routing,
                self.tool_dock_offset_y,
                self.tool_dock_mode,
                &self.tool_dock_shortcut,
                &self.tool_search_shortcut,
                &self.canvas_pan_shortcut,
                &self.last_saved_recent,
            )
            .is_ok()
            {
                self.view_save_due = None;
            } else {
                self.view_save_due = Some(Instant::now() + std::time::Duration::from_millis(2000));
            }
        }
        self.poll_evaluation();
        self.sync_script_editor();
        if self.eval_pending.is_none()
            // A drag previews the placement on the GPU; evaluating mid-drag would
            // replace that geometry and double-apply the transform.
            && self.gizmo_drag.is_none()
            && self
                .auto_eval_due
                .is_some_and(|due| due.elapsed() >= std::time::Duration::from_millis(32))
        {
            self.evaluate();
        }
        if self.eval_pending.is_none()
            && self.quality_display.is_none()
            // The display worker has a single latest-frame slot. A quality
            // request submitted while an exact frame is in flight overwrites
            // that frame before the app can poll it.
            && self.pending_display.is_none()
            && self.display_snapshot.is_some()
            && self.gizmo_drag.is_none()
            && self.session.is_some()
        {
            // Per-body screen-space LOD. This is display work, not graph work:
            // reuse the installed exact snapshot and submit straight to the
            // display worker; never enter evaluate(), which would reset node
            // activity and run the legacy planner. The request is event-driven:
            // once the camera/viewport produce a level set, an unchanged view
            // submits nothing.
            if let Some(view) = self.viewport.lod_view(ctx.pixels_per_point())
                && self.lod.view != Some(view)
                && let Some(snapshot) = self.display_snapshot.clone()
            {
                // A camera/viewport change is the only reason to choose levels
                // again here; an edit already reconciled them against its own
                // snapshot and submitted once. Bounds are cached per body key
                // and placement, so this pass samples no geometry.
                let previous = self.lod.levels.clone();
                let lod = self.lod.levels_for_view(view);
                if lod.body_quality != previous {
                    self.display_next = self.display_next.wrapping_add(1);
                    // One monotonically increasing submission sequence shared
                    // by exact and quality requests. The exact snapshot id is
                    // the display order that matters; this revision only breaks
                    // ties between re-plans of the same snapshot.
                    let revision = self.display_next;
                    self.display_worker.submit(nodecraft_display::service::DisplayRequest {
                        revision,
                        snapshot_id: snapshot.id,
                        quality: lod.quality,
                        body_quality: lod.body_quality,
                        body_priority: lod.body_priority,
                        feature_ghost: snapshot.feature_ghost,
                        snapshot: snapshot.snapshot,
                    });
                    self.quality_display = Some((
                        revision,
                        snapshot.id,
                        snapshot.target,
                        snapshot.feature_ghost,
                        Instant::now(),
                    ));
                    self.egui_ctx.request_repaint();
                }
            }
        }
        if self.auto_eval_due.is_some() || self.eval_pending.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        }
        if self.eval_pending.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        }
        if Instant::now() < self.warmup_until {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        }

        crate::widgets::sync_locked_number_drag(ctx);
        self.poll_capture(ctx);
    }

    /// Drive one outstanding screenshot to an answer.
    ///
    /// A screenshot is produced by the paint pass, and the event announcing it
    /// arrives in the next frame's raw input. A minimized or fully occluded
    /// window runs `logic` only and never paints, so capture first asks the
    /// compositor to show the window. Every request carries its own id and only
    /// an event with that id can complete it, so a late image from an earlier
    /// request can never answer a newer one. The app never closes here: a
    /// control-server capture always replies with an image or an error.
    fn poll_capture(&mut self, ctx: &egui::Context) {
        const CAPTURE_TIMEOUT: Duration = Duration::from_secs(6);
        let mut completed = false;
        if let Some(capture) = self.screenshot.as_mut() {
            capture.frames += 1;
            // Keep the event loop awake while the image is in flight.
            ctx.request_repaint();
            if capture.frames == 1 {
                // `logic` still runs with no paint when the window is
                // minimized/occluded. Make it paintable before asking for the
                // image; otherwise the request can never be answered.
                ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
                ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
            }
            let image = ctx.input(|input| {
                input.raw.events.iter().rev().find_map(|event| match event {
                    egui::Event::Screenshot { image, user_data, .. } => {
                        (screenshot_event_id(user_data) == Some(capture.id)).then(|| image.clone())
                    }
                    _ => None,
                })
            });
            if let Some(image) = image {
                let width = image.size[0] as u32;
                let height = image.size[1] as u32;
                let text = match save_screenshot(&capture.path, &image) {
                    Ok(()) => {
                        eprintln!("screenshot saved: {}", capture.path.display());
                        capture.finish(Ok((width, height)))
                    }
                    Err(error) => {
                        eprintln!("screenshot save failed: {error}");
                        capture.finish(Err(error))
                    }
                };
                if let Some(reply) = capture.reply.take() {
                    let _ = reply.send(text);
                }
                if capture.exit_after {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                completed = true;
            } else if capture.started.elapsed() >= CAPTURE_TIMEOUT {
                eprintln!("screenshot timed out after {} frames", capture.frames);
                let text = capture.finish(Err("screenshot timed out".to_owned()));
                if let Some(reply) = capture.reply.take() {
                    let _ = reply.send(text);
                }
                if capture.exit_after {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                completed = true;
            } else {
                // Wait for the evaluated display to settle, then ask again
                // until an answer arrives. A request can race the first show
                // or a mapping callback; re-asking is cheaper than one long
                // timeout and keeps the UI responsive.
                let settled = self.eval_pending.is_none() && !self.viewport.plan_pending();
                let next_request = 3 + capture.requests * 20;
                if settled && capture.frames >= next_request {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::new(
                        capture.id,
                    )));
                    capture.requests = capture.requests.saturating_add(1);
                }
            }
        }
        if completed {
            if let Some(capture) = self.screenshot.take() {
                if let Some(chrome) = capture.saved_chrome {
                    self.viewport.set_chrome_visible(chrome);
                }
                if let Some(grid) = capture.saved_grid {
                    let mut v = self.viewport.view();
                    v.grid = grid;
                    self.viewport.set_view(v);
                }
                if let Some(camera) = capture.saved_camera {
                    self.viewport.restore_camera(camera);
                }
                ctx.request_repaint();
            }
        }
    }

    fn ui_inner(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // A triad click's focus request lives for the frame it was made in;
        // if the inspector did not draw then, it must not focus a later field.
        self.gizmo_focus = None;
        if self.render_model || self.screenshot.as_ref().is_some_and(|c| c.model_only) {
            egui::CentralPanel::no_frame().show(ui, |ui| {
                let rect = ui.max_rect();
                self.viewport.show_with_backdrop_blockers(ui, rect, &[], rect);
            });
            return;
        }
        crate::window_chrome::prepare_main_window();
        self.accept_dropped_files(ui.ctx());
        #[cfg(target_os = "macos")]
        self.poll_open_documents();
        // The native macOS titlebar must not start a window move when the
        // press begins on the document tab strip. The tab strip rect comes
        // from the previous frame, which is enough because the pointer must
        // already be over it before pressing.
        let pointer = ui.ctx().pointer_latest_pos();
        let over_tabs = pointer
            .is_some_and(|pointer| self.tab_strip.is_some_and(|strip| strip.contains(pointer)));
        crate::window_chrome::set_main_window_draggable(!over_tabs && self.tab_drag.is_none());
        if let Some(direction) = titlebar::resize_direction(ui.ctx()) {
            ui.ctx().set_cursor_icon(titlebar::resize_cursor(direction));
            if ui.ctx().input(|input| input.pointer.primary_pressed()) {
                ui.ctx().send_viewport_cmd(egui::ViewportCommand::BeginResize(direction));
            }
        }
        self.advance_inspector_animation(ui.ctx());
        self.advance_layout_animation(ui.ctx());
        self.advance_node_position_animation(ui.ctx());
        // Shortcuts and menus both route through the application command
        // manager. Keep this ahead of the tab bar so it also works while an
        // inspector field has focus. Never return early from `ui_inner`: an
        // early return submits a blank frame and flickers every panel.
        if self.poll_application_commands(ui.ctx()) {
            ui.ctx().request_repaint();
        }
        // egui takes the focus from a text field on Escape before the app runs,
        // but the key was still meant for that field.
        let typing = ui.ctx().egui_wants_keyboard_input() || self.keyboard_was_wanted;
        // Command-A selects the whole graph only while the pointer is over the
        // node panel. Text fields retain their normal select-all behavior.
        let pointer_over_node_canvas = ui.ctx().pointer_latest_pos().is_some_and(|pointer| {
            self.node_editor.panel_screen_rect().is_some_and(|rect| rect.contains(pointer))
        });
        if !typing && ui.ctx().input(|input| input.key_pressed(egui::Key::Escape)) {
            self.editing_group = None;
            self.clear_edit_target();
        }
        if !typing
            && self.script_editor.is_none()
            && pointer_over_node_canvas
            && ui.ctx().input(|input| input.modifiers.command && input.key_pressed(egui::Key::A))
            && let Some(session) = &self.session
        {
            self.selected_nodes =
                session.document().nodes.iter().map(|node| node.id.clone()).collect();
            self.selected_notes =
                session.document().notes.iter().map(|note| note.id.clone()).collect();
            self.selected_connections.clear();
            self.status = format!("Selected {}", self.selected_items());
            ui.ctx().request_repaint();
        }
        let clipboard_action = ui.ctx().input(|input| clipboard_action(&input.events));
        if !typing {
            let paste_origin = ui
                .ctx()
                .pointer_latest_pos()
                .and_then(|pointer| self.node_editor.graph_pos(pointer));
            match clipboard_action {
                Some(ClipboardAction::Paste(text)) => self.paste_nodes(text, paste_origin),
                Some(ClipboardAction::Cut) => self.cut_selected_nodes(),
                Some(ClipboardAction::Copy) => {
                    self.copy_selected_nodes();
                }
                None => {}
            }
        }
        let undo_pressed = !typing
            && ui.input(|i| {
                i.modifiers.command && !i.modifiers.shift && i.key_pressed(egui::Key::Z)
            });
        let redo_pressed = !typing
            && ui
                .input(|i| i.modifiers.command && i.modifiers.shift && i.key_pressed(egui::Key::Z));
        if redo_pressed {
            self.redo();
        } else if undo_pressed {
            self.undo();
        }
        let duplicate_pressed = !typing
            && !(self.selected_nodes.is_empty() && self.selected_notes.is_empty())
            && ui.input(|i| {
                i.modifiers.command
                    && !i.modifiers.shift
                    && !i.modifiers.alt
                    && i.key_pressed(egui::Key::D)
            });
        if duplicate_pressed {
            self.duplicate_selected_nodes();
        }
        if !typing
            && self.editing_sketch.is_none()
            && self.editing_form.is_none()
            && self.script_editor.is_none()
            && ui.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace))
        {
            if !self.selected_nodes.is_empty()
                || !self.selected_notes.is_empty()
                || !self.selected_connections.is_empty()
            {
                let removed_nodes = self.selected_nodes.clone();
                let commands = delete_selection_commands(
                    self.session.as_ref().map(Session::document),
                    &self.selected_nodes,
                    &self.selected_connections,
                );
                let (mut commands, removed_definitions) =
                    self.add_definition_removals(commands, &removed_nodes);
                let notes = self.delete_selected_note_commands();
                let count = describe_counts(&[
                    (self.selected_nodes.len(), "node"),
                    (self.selected_connections.len(), "cable"),
                    (notes.len(), "note"),
                ]);
                commands.extend(notes);
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_connections.clear();
                if !commands_are_layout_only(&commands) {
                    self.viewer_breakpoint = None;
                }
                if self.apply_commands(&commands, Some("delete-selection")) {
                    self.close_tabs_for_removed_definitions(&removed_definitions);
                    self.evaluate_unless_layout_only(&commands);
                    self.status = format!("Deleted {count}");
                }
            } else if let Some(gid) = self.selected_group.clone() {
                self.delete_frame(&gid);
            }
        }
        let theme = crate::theme::get();
        let mut requested_tab: Option<usize> = None;
        let mut requested_close: Option<usize> = None;
        let mut requested_move: Option<(usize, usize)> = None;
        egui::Panel::top("app-bar")
            .exact_size(50.0)
            .frame(
                egui::Frame::new()
                    .fill(theme.color(theme.window))
                    .inner_margin(egui::Margin::symmetric(8, 0)),
            )
            .show(ui, |ui| {
                ui.style_mut().interaction.selectable_labels = false;
                ui.horizontal_centered(|ui| {
                    // The 40 px bar is the window title bar. Buttons/widgets added
                    // below take precedence; dragging empty bar space starts a
                    // native window drag. The tab strip is excluded from the
                    // drag rects entirely so a tab press can never reach this
                    // layer, regardless of egui's interaction resolution.
                    let bar_rect = ui.max_rect();
                    let reorderable_tabs = self.tabs.len() > 1;
                    let (bar_drag, bar_drag_right) = match self
                        .tab_strip
                        .filter(|strip| reorderable_tabs && strip.intersects(bar_rect))
                    {
                        Some(strip) => {
                            let left = egui::Rect::from_min_max(
                                bar_rect.min,
                                egui::pos2(strip.min.x, bar_rect.max.y),
                            );
                            let right = egui::Rect::from_min_max(
                                egui::pos2(strip.max.x, bar_rect.min.y),
                                bar_rect.max,
                            );
                            (
                                ui.interact(
                                    left,
                                    egui::Id::new("app-bar-drag-left"),
                                    egui::Sense::drag(),
                                ),
                                Some(ui.interact(
                                    right,
                                    egui::Id::new("app-bar-drag-right"),
                                    egui::Sense::drag(),
                                )),
                            )
                        }
                        None => (
                            ui.interact(
                                bar_rect,
                                egui::Id::new("app-bar-drag"),
                                egui::Sense::drag(),
                            ),
                            None,
                        ),
                    };
                    // The custom title bar owns dragging on macOS. Other
                    // platforms keep their native title bar, so empty space in
                    // this toolbar must not start a second window drag.
                    let bar_drag_started = cfg!(target_os = "macos")
                        && (bar_drag.drag_started()
                            || bar_drag_right.is_some_and(|response| response.drag_started()))
                        && titlebar::resize_direction(ui.ctx()).is_none();

                    ui.add_space(crate::window_chrome::main_bar_controls_width());
                    ui.add_space(4.0);
                    ui.strong("NodeCraft");
                    ui.add_space(8.0);
                    let file_button = ui.add(
                        egui::Button::new(egui::RichText::new("File   ").size(13.0)).frame(false),
                    );
                    egui::Popup::menu(&file_button)
                        .kind(egui::PopupKind::Tooltip)
                        .style(crate::theme::menu_style)
                        .show(|ui| {
                            ui.set_min_width(230.0);
                            self.application_command_menu_item(
                                ui,
                                commands::AppCommand::NewDocument,
                            );
                            self.application_command_menu_item(
                                ui,
                                commands::AppCommand::OpenDocument,
                            );
                            ui.menu_button("Open Recent", |ui| {
                                ui.set_min_width(230.0);
                                if self.recent_files.is_empty() {
                                    ui.add_enabled(false, egui::Button::new("No recent documents"));
                                } else {
                                    for path in self.recent_files.clone() {
                                        let label = path
                                            .file_name()
                                            .and_then(|name| name.to_str())
                                            .unwrap_or("Recent document");
                                        if ui
                                            .button(label)
                                            .on_hover_text(path.display().to_string())
                                            .clicked()
                                        {
                                            ui.close();
                                            self.open(path);
                                        }
                                    }
                                }
                                ui.separator();
                                if ui
                                    .add_enabled(
                                        !self.recent_files.is_empty(),
                                        egui::Button::new("Clear Recent"),
                                    )
                                    .clicked()
                                {
                                    ui.close();
                                    self.clear_recent_documents();
                                }
                            });
                            ui.separator();
                            let has_document = self.session.is_some();
                            self.application_command_menu_item(
                                ui,
                                commands::AppCommand::SaveDocument,
                            );
                            self.application_command_menu_item(
                                ui,
                                commands::AppCommand::SaveDocumentAs,
                            );
                            self.application_command_menu_item(ui, commands::AppCommand::CloseTab);
                            if ui
                                .add_enabled(has_document, egui::Button::new("Export STEP…"))
                                .clicked()
                            {
                                ui.close();
                                self.export_document();
                            }
                            let view_mode = self
                                .tabs
                                .get(self.active_tab)
                                .map_or(TabViewMode::Split, |tab| tab.view_mode);
                            for (mode, label) in [
                                (TabViewMode::Split, "Split view"),
                                (TabViewMode::NodesOnly, "Nodes only view"),
                                (TabViewMode::ViewportOnly, "3D only view"),
                            ] {
                                if ui
                                    .add_enabled(
                                        has_document,
                                        egui::Button::new(if view_mode == mode {
                                            format!("✓ {label}")
                                        } else {
                                            label.to_owned()
                                        }),
                                    )
                                    .clicked()
                                {
                                    if let Some(tab) = self.tabs.get_mut(self.active_tab) {
                                        tab.view_mode = mode;
                                    }
                                    ui.close();
                                }
                            }
                            ui.separator();
                            if ui
                                .add_enabled(!self.tabs.is_empty(), egui::Button::new("Close Tab"))
                                .clicked()
                            {
                                ui.close();
                                let index = self.active_tab;
                                self.close_tab(index);
                            }
                            if ui
                                .add_enabled(has_document, egui::Button::new("Duplicate Tab"))
                                .clicked()
                            {
                                ui.close();
                                self.duplicate_active_tab();
                            }
                            ui.separator();
                            if ui.button("Quit").clicked() {
                                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                            }
                        });
                    let chevron = egui::Pos2::new(
                        file_button.rect.right() - 2.0,
                        file_button.rect.center().y + 4.0,
                    );
                    let chevron_colour = theme.color(if file_button.hovered() {
                        theme.icon_hover
                    } else {
                        theme.icon
                    });
                    let stroke = egui::Stroke::new(1.4, chevron_colour);
                    ui.painter().line_segment(
                        [chevron + egui::vec2(-4.0, -2.0), chevron + egui::vec2(0.0, 2.0)],
                        stroke,
                    );
                    ui.painter().line_segment(
                        [chevron + egui::vec2(0.0, 2.0), chevron + egui::vec2(4.0, -2.0)],
                        stroke,
                    );
                    let can_undo = self.can_undo();
                    let can_redo = self.can_redo();
                    let spacing = ui.spacing().item_spacing.x;
                    // The File chevron sits 2 px inside the menu's right edge;
                    // 4 px here plus the 8 px arrow spacing puts the arrow 10 px
                    // from it.
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(4.0);
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let undo = ui
                        .add_enabled(
                            can_undo,
                            egui::Button::new(egui::RichText::new("←").size(16.0)).frame(false),
                        )
                        .on_hover_text("Undo (⌘Z)");
                    if undo.clicked() {
                        self.undo();
                    }
                    let redo = ui
                        .add_enabled(
                            can_redo,
                            egui::Button::new(egui::RichText::new("→").size(16.0)).frame(false),
                        )
                        .on_hover_text("Redo (⇧⌘Z)");
                    if redo.clicked() {
                        self.redo();
                    }
                    ui.spacing_mut().item_spacing.x = spacing;
                    ui.add_space(14.0);

                    // Document tabs are laid out manually so dragging can lift a
                    // tab and animate the others into their new slots.
                    let (tab_click, tab_close, tab_move) = self.document_tabs(ui, &theme);
                    if tab_click.is_some() {
                        requested_tab = tab_click;
                    }
                    if tab_close.is_some() {
                        requested_close = tab_close;
                    }
                    if tab_move.is_some() {
                        requested_move = tab_move;
                    }
                    // Tabs own drags inside their strip; only empty title-bar
                    // space starts a native window drag. Use the press origin:
                    // egui reports drag_started after the pointer has already
                    // moved, which may be outside the strip by then.
                    let press = ui.ctx().input(|input| input.pointer.press_origin());
                    let started_on_tabs = press.is_some_and(|press| {
                        self.tab_strip.is_some_and(|tab_strip| tab_strip.contains(press))
                    });
                    if bar_drag_started && !started_on_tabs && self.tab_drag.is_none() {
                        titlebar::start_drag(ui);
                    }
                    let new_tab = ui
                        .add(
                            egui::Button::new(egui::RichText::new("+").size(17.0))
                                .frame(false)
                                .min_size(egui::vec2(30.0, 30.0)),
                        )
                        .on_hover_text("New blank document");
                    if new_tab.clicked() {
                        self.new_blank();
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let export = ui_shape::button(
                            ui,
                            "Export",
                            78.0,
                            28.0,
                            theme.color(theme.control),
                            egui::Stroke::new(1.0, theme.with_alpha(theme.border_strong, 210)),
                            theme.color(theme.text),
                        )
                        .on_hover_text("Export through the connected Export STEP node");
                        if export.clicked() {
                            self.export_document();
                        }
                        ui.add_space(6.0);
                        let (runner_rect, _) =
                            ui.allocate_exact_size(egui::Vec2::splat(28.0), egui::Sense::hover());
                        let runner = if self.eval_pending.is_some() {
                            let response = ui.interact(
                                runner_rect,
                                ui.id().with("reevaluate-progress"),
                                egui::Sense::click(),
                            );
                            let painter = ui.painter();
                            let centre = runner_rect.center();
                            let radius = 7.0;
                            painter.circle_stroke(
                                centre,
                                radius,
                                egui::Stroke::new(1.4, theme.with_alpha(theme.icon, 90)),
                            );
                            let colour = theme.color(theme.node_activity);
                            let fraction =
                                self.eval_progress.as_ref().map(progress_fraction).unwrap_or(0.0);
                            let start = -std::f32::consts::FRAC_PI_2;
                            let sweep = fraction * std::f32::consts::TAU;
                            if sweep > 0.0 {
                                let steps = ((sweep.abs() / std::f32::consts::TAU) * 96.0)
                                    .ceil()
                                    .max(2.0) as usize;
                                let points: Vec<egui::Pos2> = (0..=steps)
                                    .map(|index| {
                                        let angle = start + sweep * index as f32 / steps as f32;
                                        centre + egui::vec2(angle.cos(), angle.sin()) * radius
                                    })
                                    .collect();
                                painter
                                    .add(egui::Shape::line(points, egui::Stroke::new(1.8, colour)));
                            }
                            response
                        } else {
                            let tint = crate::theme::Theme::hex(
                                if ui.rect_contains_pointer(runner_rect) {
                                    theme.icon_hover
                                } else {
                                    theme.icon
                                },
                            );
                            let svg = std::str::from_utf8(include_bytes!(
                                "../../../../vendor/fluent/arrow_clockwise.svg"
                            ))
                            .unwrap_or_default()
                            .replace("#212121", &tint);
                            let image = egui::Image::from_bytes(
                                "bytes://nodecraft-reevaluate.svg",
                                svg.into_bytes(),
                            )
                            .fit_to_exact_size(egui::Vec2::splat(16.0))
                            .sense(egui::Sense::click());
                            ui.put(runner_rect, image)
                        };
                        let runner =
                            runner.on_hover_text("Re-evaluate graph without running exporters");
                        if runner.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        if runner.clicked() {
                            self.reevaluate_non_export();
                        }
                        ui.add_space(8.0);
                        ui.label(
                            egui::RichText::new(format!("GIT: {BUILD_GIT_HASH}"))
                                .size(11.0)
                                .color(theme.with_alpha(theme.muted, 220)),
                        );
                        ui.add_space(6.0);
                        let (settings_rect, settings) =
                            ui.allocate_exact_size(egui::Vec2::splat(28.0), egui::Sense::click());
                        let tint = crate::theme::Theme::hex(if settings.hovered() {
                            theme.icon_hover
                        } else {
                            theme.icon
                        });
                        let svg = std::str::from_utf8(include_bytes!(
                            "../../../../vendor/fluent/settings.svg"
                        ))
                        .unwrap_or_default()
                        .replace("#d8d8dc", &tint);
                        let image = egui::Image::from_bytes(
                            "bytes://nodecraft-topbar-settings.svg",
                            svg.into_bytes(),
                        )
                        .fit_to_exact_size(egui::Vec2::splat(16.0));
                        ui.put(settings_rect.shrink(6.0), image);
                        if settings.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        let settings = settings.on_hover_text(if self.settings_open {
                            "Close settings"
                        } else {
                            "Open settings"
                        });
                        if settings.clicked() {
                            self.settings_open = !self.settings_open;
                            if !self.settings_open {
                                self.settings_open_last = false;
                            }
                        }
                    });
                });
            });

        if let Some((from, to)) = requested_move {
            self.move_tab(from, to);
        } else if let Some(index) = requested_close {
            self.close_tab(index);
        } else if let Some(index) = requested_tab {
            self.activate_tab(index);
        }

        if self.settings_open {
            self.show_app_settings(ui.ctx());
        }
        if self.theme_dirty {
            let now = Instant::now();
            if self.theme_save_due.is_none_or(|due| now >= due) {
                if let Err(error) = crate::theme::save(&crate::theme::get()) {
                    eprintln!("theme: cannot save live edit: {error}");
                }
                self.theme_dirty = false;
                self.theme_save_due = None;
            } else if let Some(due) = self.theme_save_due {
                ui.ctx().request_repaint_after(due.saturating_duration_since(now));
            }
        }

        egui::Panel::bottom("app-status").show(ui, |ui| {
            let row_height = ui.spacing().interact_size.y.max(18.0);
            let spacing = ui.spacing().item_spacing.x;
            ui.horizontal(|ui| {
                let progress_reserved =
                    if self.eval_progress.is_some() { 150.0 + 70.0 + spacing * 4.0 } else { 0.0 };
                let status_width = (ui.available_width() - progress_reserved).max(120.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(status_width, row_height),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.add(egui::Label::new(&self.status).truncate());
                    },
                );
                if let Some(progress) = &self.eval_progress {
                    ui.separator();
                    let fraction = progress_fraction(progress);
                    let percent = (fraction * 100.0).round() as u32;
                    // Fixed cells keep the bar anchored while the node name and
                    // completed count change every frame.
                    ui.add_sized(
                        [150.0, row_height],
                        egui::ProgressBar::new(fraction)
                            .desired_width(150.0)
                            .text(format!("{percent}%")),
                    );
                    ui.add_sized(
                        [70.0, row_height],
                        egui::Label::new(format!("{}/{}", progress.done(), progress.total)),
                    );
                }
                if let Some(error) = &self.error {
                    ui.separator();
                    let error_color = ui.visuals().error_fg_color;
                    let response = ui.add(
                        egui::Label::new(egui::RichText::new(error).color(error_color))
                            .selectable(true),
                    );
                    response.context_menu(|ui| {
                        if ui.button("Copy error").clicked() {
                            ui.ctx().copy_text(error.clone());
                            ui.close();
                        }
                    });
                    if ui.small_button("Copy").on_hover_text("Copy error message").clicked() {
                        ui.ctx().copy_text(error.clone());
                    }
                }
            });
        });

        let active_document_id = self.tabs.get(self.active_tab).map(|tab| tab.document_id.clone());
        let selected = if self.selected_nodes.len() == 1 {
            self.session.as_ref().and_then(|session| {
                let id = self.selected_nodes.iter().next()?.as_str();
                session.document().nodes.iter().find(|node| node.id == id).cloned()
            })
        } else {
            None
        };
        let no_selection = self.selected_nodes.is_empty()
            && self.selected_notes.is_empty()
            && self.selected_connections.is_empty();
        let fallback_owner = if selected.is_none() && no_selection {
            self.tabs.get(self.active_tab).and_then(|tab| self.group_owner_node(tab.id))
        } else {
            None
        };
        let inspector_is_fallback = fallback_owner.is_some();
        let (selected_node, inspector_document_id) = match (selected, fallback_owner) {
            (Some(node), _) => (Some(node), active_document_id),
            (None, Some((document_id, node))) => (Some(node), Some(document_id)),
            (None, None) => (None, active_document_id),
        };
        if let Some(editing) = &self.editing_sketch
            && selected_node.as_ref().is_none_or(|node| node.id != *editing)
        {
            self.editing_sketch = None;
            self.sync_visible_datums();
        }
        if let Some(editing) = &self.editing_form
            && selected_node.as_ref().is_none_or(|node| node.id != *editing)
        {
            self.editing_form = None;
        }
        let loft_wires = selected_node
            .as_ref()
            .filter(|node| node.node_type == "loft")
            .zip(self.session.as_ref())
            .map(|(node, session)| loft_section_wires(session.document(), &node.id))
            .unwrap_or_default();
        let loft_sections: Vec<String> = loft_wires.iter().map(|link| link.from.clone()).collect();
        self.viewport.set_transform_gizmo(self.selected_transform_gizmo());
        self.viewport.set_datum_handle(self.selected_datum_handle());
        let sketch_node = selected_node.as_ref().filter(|node| node.node_type == "sketch").cloned();
        let sketch_editing = sketch_node
            .as_ref()
            .is_some_and(|node| self.editing_sketch.as_deref() == Some(node.id.as_str()));
        if let Some(node) = &sketch_node {
            self.sketch_gui.sync(&node.id, &node.values);
            let plane = self.sketch_view_plane(&node.id);
            self.sketch_gui.set_plane(plane);
        }
        let form_node = selected_node.as_ref().filter(|node| node.node_type == "form").cloned();
        let form_editing = form_node
            .as_ref()
            .is_some_and(|node| self.editing_form.as_deref() == Some(node.id.as_str()));
        if let Some(node) = &form_node {
            self.form_gui.sync(&node.id, &node.values);
        }
        let inspected_group_id = self.editing_group.as_deref().or(self.selected_group.as_deref());
        let inspected_group = inspected_group_id.and_then(|gid| {
            self.session
                .as_ref()
                .and_then(|s| s.document().groups.iter().find(|g| g.id == gid).cloned())
        });
        let frame_note_titles = match (&inspected_group, &self.session) {
            (Some(group), Some(session)) => note_titles(session.document(), &group.notes),
            _ => Vec::new(),
        };
        let inspected_note = self
            .session
            .as_ref()
            .filter(|_| self.selected_nodes.is_empty() && self.selected_notes.len() == 1)
            .and_then(|session| {
                let notes = &session.document().notes;
                notes.iter().find(|note| self.selected_notes.contains(&note.id)).cloned()
            });
        let mut note_update: Option<nodecraft_session::CanvasNote> = None;
        let mut note_delete: Option<String> = None;
        let mut group_update: Option<nodecraft_session::NodeGroup> = None;
        let mut group_delete: Option<String> = None;
        let mut group_convert: Option<String> = None;
        let mut group_toggle_edit: Option<bool> = None;
        let mut inspector_output: Option<inspector::Output> = None;
        let mut form_palette_action: Option<FormEditAction> = None;
        let inspector_title = if let Some(group) = &inspected_group {
            if group.name.trim().is_empty() { "Frame".to_owned() } else { group.name.clone() }
        } else if inspected_note.is_some() {
            "Note".to_owned()
        } else {
            selected_node.as_ref().map(inspector::node_title).unwrap_or_else(|| {
                if self.selected_nodes.len() + self.selected_notes.len() > 1 {
                    format!("{} selected", self.selected_items())
                } else if self.session.is_some() {
                    "No selection".to_owned()
                } else {
                    "No document".to_owned()
                }
            })
        };
        let inspector_badge = if inspected_group.is_some() {
            "Frame".to_owned()
        } else {
            selected_node
                .as_ref()
                .map(inspector::node_badge)
                .filter(|badge| !inspector_title.to_lowercase().contains(&badge.to_lowercase()))
                .unwrap_or_default()
        };
        let workspace_rect = ui.available_rect_before_wrap();
        let inspector_margin = 12.0;
        let max_inspector_width = (workspace_rect.width() * 0.45).clamp(240.0, 480.0);
        let inspector_width = self.inspector_width.clamp(220.0, max_inspector_width);
        let min_inspector_height = 220.0;
        let max_inspector_height =
            (workspace_rect.height() - 2.0 * inspector_margin).max(min_inspector_height);
        let default_inspector_height =
            (workspace_rect.height() * 0.5).max(340.0).min(max_inspector_height);
        let inspector_open_height = if self.inspector_height > 0.0 {
            self.inspector_height.clamp(min_inspector_height, max_inspector_height)
        } else {
            default_inspector_height
        };
        let inspector_closed_height = 68.0;
        let inspector_height = inspector_closed_height
            + (inspector_open_height - inspector_closed_height) * self.inspector_reveal;
        let inspector_rect = egui::Rect::from_min_max(
            egui::Pos2::new(
                workspace_rect.right() - inspector_width - inspector_margin,
                workspace_rect.bottom() - inspector_margin - inspector_height,
            ),
            egui::Pos2::new(
                workspace_rect.right() - inspector_margin,
                workspace_rect.bottom() - inspector_margin,
            ),
        );
        let view_mode =
            self.tabs.get(self.active_tab).map_or(TabViewMode::Split, |tab| tab.view_mode);
        let node_only = view_mode == TabViewMode::NodesOnly;
        let viewport_only = view_mode == TabViewMode::ViewportOnly;
        self.node_editor.set_maximized(node_only);
        self.node_editor.set_right_inset(if node_only {
            inspector_width + inspector_margin + 12.0
        } else {
            0.0
        });
        self.node_editor.set_view_label(None);
        self.node_editor.set_header_visible(false);
        let node_panel_rect = self.node_editor.panel_rect(workspace_rect);
        let backdrop_rect = node_panel_rect.union(inspector_rect);
        let node_backdrop = self.viewport.backdrop_view_for(node_panel_rect, backdrop_rect);
        let inspector_backdrop = self.viewport.backdrop_view_for(inspector_rect, backdrop_rect);
        // The inspector now sits in the bottom-right corner, so the axis chrome
        // can reclaim the top-right corner of the window.
        self.viewport.chrome_right_inset = 0.0;
        self.viewport.inspector_rect = Some(inspector_rect);

        if self.selected_nodes.len() == 1 {
            self.tool_add_source = self.selected_nodes.iter().next().cloned();
        } else if self.active_tool_menu().is_none() {
            self.tool_add_source = None;
        }
        let tool_connect_source = self.tool_add_source.clone();
        self.sync_script_editor();
        self.sync_drawing_editor();
        self.sync_bom_editor();
        self.sync_keyframe_editor();
        self.sync_motion_plan_editor();
        self.sync_animation_runtime();
        let script_editor_open = self.script_editor.is_some();
        let drawing_editor_open = self.drawing_editor.is_some();
        let bom_editor_open = self.bom_editor.is_some();
        let keyframe_editor_open = self.keyframe_editor.is_some();
        let motion_plan_editor_open = self.motion_plan_editor.is_some();
        let mut editor_actions = Vec::new();
        let mut viewport_rect = workspace_rect;
        let mut editor_panel_rect = node_panel_rect;
        // No central-panel frame/margin: the wgpu viewport paint callback must start
        // at the available workspace edge.
        egui::CentralPanel::no_frame().show(ui, |ui| {
            let central_rect = ui.available_rect_before_wrap();
            viewport_rect = central_rect;
            let panel_rect = self.node_editor.panel_rect(central_rect);
            editor_panel_rect = panel_rect;
            let mut blockers = vec![tool_dock_rect(
                panel_rect,
                self.tool_dock_offset_y,
                self.tool_dock_measured_height.max(tool_dock_height(self.tool_dock_mode)),
            )];
            if let Some(menu) = self.tool_menu_rect {
                blockers.push(menu);
            }
            self.node_editor.set_pointer_blockers(blockers);
            if !viewport_only {
                if let Some(session) = &self.session
                    && (self.viewport.provenance_menu_open()
                        || ui.input(|i| i.pointer.secondary_released()))
                {
                    let mut labels = HashMap::new();
                    let mut nodes = HashMap::new();
                    let mut outgoing_by_node: HashMap<&str, Vec<(String, String)>> = HashMap::new();
                    for conn in &session.document().connections {
                        outgoing_by_node
                            .entry(conn.from.as_str())
                            .or_default()
                            .push((conn.out.clone(), conn.to.clone()));
                    }
                    for n in &session.document().nodes {
                        let label = inspector::node_title(n);
                        labels.insert(n.id.clone(), label.clone());
                        nodes.insert(
                            n.id.clone(),
                            crate::viewport::ProvenanceNodeInfo {
                                label,
                                node_type: n.node_type.clone(),
                                suppressed: n.suppressed,
                                values: n.values.clone(),
                                outgoing_ports: outgoing_by_node
                                    .remove(n.id.as_str())
                                    .unwrap_or_default(),
                            },
                        );
                    }
                    self.viewport.set_node_labels(labels);
                    self.viewport.set_provenance_nodes(nodes);
                }
                let hide_sketch_wires = sketch_editing
                    && sketch_node.as_ref().is_some_and(|node| {
                        self.viewport.displayed_target() == Some(node.id.as_str())
                            || self.mesh.is_none()
                    });
                self.viewport.set_sketch_editing(sketch_editing || form_editing, hide_sketch_wires);
                self.viewport.show_with_backdrop_blockers(
                    ui,
                    panel_rect,
                    &[panel_rect, inspector_rect],
                    backdrop_rect,
                );
                if !sketch_editing && !form_editing {
                    self.sync_viewport_provenance();
                }
            }
            if !viewport_only
                && !script_editor_open
                && !drawing_editor_open
                && !bom_editor_open
                && !keyframe_editor_open
                && !motion_plan_editor_open
                && let Some(session) = &self.session
            {
                let hover_preview = self
                    .viewport
                    .hovered_provenance_menu_node()
                    .or_else(|| self.viewport.hovered_provenance_node())
                    .map(str::to_owned);
                self.node_editor.set_hover_preview_node(hover_preview);
                let animated = self.node_position_animation.as_ref().map(|animation| {
                    let duration = animation.duration.as_secs_f32().max(0.001);
                    let progress =
                        (animation.started.elapsed().as_secs_f32() / duration).clamp(0.0, 1.0);
                    animation.document_at(session.document(), progress)
                });
                let document = animated.as_ref().unwrap_or_else(|| session.document());
                self.node_editor.set_selected_group(self.selected_group.as_deref());
                self.node_editor.set_selected_notes(self.selected_notes.clone());
                self.node_editor.set_editing_group(self.editing_group.as_deref());
                editor_actions = self.node_editor.show(
                    ui.ctx(),
                    central_rect,
                    document,
                    &self.selected_nodes,
                    &self.selected_connections,
                    self.viewer_breakpoint.as_deref(),
                    if node_only { None } else { node_backdrop },
                );
            }
        });
        if !viewport_only && script_editor_open {
            let theme = crate::theme::get();
            let editor_theme = script_editor_theme(&theme);
            let panel_rect = editor_panel_rect;
            let backdrop = if node_only { None } else { node_backdrop };
            let mut script_output = None;
            egui::Area::new(egui::Id::new("script-editor-panel"))
                .order(egui::Order::Foreground)
                .fixed_pos(panel_rect.min)
                .pivot(egui::Align2::LEFT_TOP)
                .constrain(false)
                .interactable(true)
                .show(ui.ctx(), |ui| {
                    ui.set_width(panel_rect.width());
                    ui.set_height(panel_rect.height());
                    if let Some((texture, uv)) = backdrop {
                        ui_shape::image(&ui.painter(), texture, panel_rect, uv);
                    } else {
                        ui_shape::fill(&ui.painter(), panel_rect, theme.color(theme.blur_tint));
                    }
                    ui_shape::outline(
                        &ui.painter(),
                        panel_rect,
                        egui::Stroke::new(1.0, theme.color(theme.border)),
                    );
                    let inner_rect = panel_rect.shrink(6.0);
                    if let Some(editor) = self.script_editor.as_mut() {
                        script_output =
                            Some(ScriptEditor::show(ui, inner_rect, &editor_theme, editor));
                    }
                    self.node_editor.interact_panel_resize(ui, viewport_rect, editor_panel_rect);
                });
            if let Some(output) = script_output {
                if let Some(next_lang) = output.language_changed
                    && let Some((node_id, current_code)) = self
                        .script_editor
                        .as_ref()
                        .map(|editor| (editor.node_id.clone(), editor.code.clone()))
                {
                    let is_default_or_empty = current_code.trim().is_empty()
                        || current_code == nodecraft_node_contract::DEFAULT_SCRIPT_CODE
                        || current_code == nodecraft_engine::script_partdown::DEFAULT_PARTDOWN_CODE;
                    let next_code = if is_default_or_empty {
                        if next_lang == "partdown" {
                            nodecraft_engine::script_partdown::DEFAULT_PARTDOWN_CODE.to_owned()
                        } else {
                            nodecraft_node_contract::DEFAULT_SCRIPT_CODE.to_owned()
                        }
                    } else {
                        current_code
                    };
                    let mut commands = vec![
                        Command::SetValue {
                            node: node_id.clone(),
                            field: "language".to_owned(),
                            value: serde_json::Value::String(next_lang.clone()),
                        },
                        Command::SetValue {
                            node: node_id.clone(),
                            field: "code".to_owned(),
                            value: serde_json::Value::String(next_code.clone()),
                        },
                    ];
                    if let Some(session) = &self.session
                        && let Some(node) =
                            session.document().nodes.iter().find(|n| n.id == node_id)
                    {
                        let mut updated_values = node.values.clone();
                        if let Some(obj) = updated_values.as_object_mut() {
                            obj.insert(
                                "language".to_owned(),
                                serde_json::Value::String(next_lang.clone()),
                            );
                        }
                        commands.extend(script_port_sync_commands(
                            session.document(),
                            &node_id,
                            &next_code,
                            &updated_values,
                        ));
                    }
                    if self.apply_commands(&commands, Some(&format!("script-lang:{node_id}"))) {
                        if let Some(editor) = self.script_editor.as_mut()
                            && editor.node_id == node_id
                        {
                            editor.set_language(&next_lang);
                            editor.code = next_code;
                            editor.mark_committed();
                        }
                        self.evaluate();
                    }
                    self.refresh_script_editor_diagnostics();
                }
                if output.code_changed {
                    self.refresh_script_editor_diagnostics();
                }
                if output.apply_requested
                    && let Some((node_id, code)) = self
                        .script_editor
                        .as_ref()
                        .map(|editor| (editor.node_id.clone(), editor.code.clone()))
                {
                    let mut commands = vec![Command::SetValue {
                        node: node_id.clone(),
                        field: "code".to_owned(),
                        value: serde_json::Value::String(code.clone()),
                    }];
                    if let Some(session) = &self.session
                        && let Some(node) =
                            session.document().nodes.iter().find(|n| n.id == node_id)
                    {
                        commands.extend(script_port_sync_commands(
                            session.document(),
                            &node_id,
                            &code,
                            &node.values,
                        ));
                    }
                    if self.apply_commands(&commands, Some(&format!("script-code:{node_id}"))) {
                        if let Some(editor) = self.script_editor.as_mut()
                            && editor.node_id == node_id
                        {
                            editor.mark_committed();
                        }
                        self.evaluate();
                    }
                    self.refresh_script_editor_diagnostics();
                }
                if output.close_requested {
                    self.close_script_editor();
                    self.egui_ctx.request_repaint();
                }
            }
        } else if !viewport_only && drawing_editor_open {
            let theme = crate::theme::get();
            let panel_rect = editor_panel_rect;
            let backdrop = if node_only { None } else { node_backdrop };
            let drawing_node_id =
                self.drawing_editor.as_ref().map(|e| e.node_id.clone()).unwrap_or_default();
            let sheet = self.active_drawing_sheet(&drawing_node_id);
            let mut drawing_output = None;
            egui::Area::new(egui::Id::new("drawing-editor-panel"))
                .order(egui::Order::Foreground)
                .fixed_pos(panel_rect.min)
                .pivot(egui::Align2::LEFT_TOP)
                .constrain(false)
                .interactable(true)
                .show(ui.ctx(), |ui| {
                    ui.set_width(panel_rect.width());
                    ui.set_height(panel_rect.height());
                    if let Some((texture, uv)) = backdrop {
                        ui_shape::image(&ui.painter(), texture, panel_rect, uv);
                    } else {
                        ui_shape::fill(&ui.painter(), panel_rect, theme.color(theme.blur_tint));
                    }
                    ui_shape::outline(
                        &ui.painter(),
                        panel_rect,
                        egui::Stroke::new(1.0, theme.color(theme.border)),
                    );
                    if let Some(editor) = self.drawing_editor.as_mut() {
                        drawing_output = Some(crate::drawing_editor::show(
                            ui,
                            panel_rect,
                            editor,
                            sheet.as_ref(),
                        ));
                    }
                    self.node_editor.interact_panel_resize(ui, viewport_rect, editor_panel_rect);
                });
            self.show_breadcrumb(ui.ctx(), editor_panel_rect);
            if let Some(output) = drawing_output {
                let mut commands = Vec::new();
                if let Some(offsets) = output.view_offsets_changed {
                    commands.push(Command::SetValue {
                        node: drawing_node_id.clone(),
                        field: "viewOffsets".to_owned(),
                        value: serde_json::json!(offsets),
                    });
                }
                if let Some(dims) = output.user_dimensions_changed {
                    commands.push(Command::SetValue {
                        node: drawing_node_id.clone(),
                        field: "dimensions".to_owned(),
                        value: serde_json::json!(dims),
                    });
                }
                if let Some(notes) = output.user_notes_changed {
                    commands.push(Command::SetValue {
                        node: drawing_node_id.clone(),
                        field: "notes".to_owned(),
                        value: serde_json::json!(notes),
                    });
                }
                if !commands.is_empty()
                    && self
                        .apply_commands(&commands, Some(&format!("drawing-edit:{drawing_node_id}")))
                {
                    self.evaluate();
                }
                if output.export_svg_requested {
                    self.export_active_drawing_svg(ui.ctx());
                }
                if output.close_requested {
                    self.close_drawing_editor();
                    self.egui_ctx.request_repaint();
                }
            }
        } else if !viewport_only && bom_editor_open {
            let theme = crate::theme::get();
            let panel_rect = editor_panel_rect;
            let backdrop = if node_only { None } else { node_backdrop };
            let bom_node_id =
                self.bom_editor.as_ref().map(|e| e.node_id.clone()).unwrap_or_default();
            let bom_report = self.active_bom_report(&bom_node_id);
            let mut bom_output = None;
            egui::Area::new(egui::Id::new("bom-editor-panel"))
                .order(egui::Order::Foreground)
                .fixed_pos(panel_rect.min)
                .pivot(egui::Align2::LEFT_TOP)
                .constrain(false)
                .interactable(true)
                .show(ui.ctx(), |ui| {
                    ui.set_width(panel_rect.width());
                    ui.set_height(panel_rect.height());
                    if let Some((texture, uv)) = backdrop {
                        ui_shape::image(&ui.painter(), texture, panel_rect, uv);
                    } else {
                        ui_shape::fill(&ui.painter(), panel_rect, theme.color(theme.blur_tint));
                    }
                    ui_shape::outline(
                        &ui.painter(),
                        panel_rect,
                        egui::Stroke::new(1.0, theme.color(theme.border)),
                    );
                    let plans = self.viewport.plans();
                    if let Some(editor) = self.bom_editor.as_mut() {
                        bom_output = Some(crate::bom_editor::show_bom_editor(
                            ui,
                            panel_rect,
                            editor,
                            bom_report.as_ref(),
                            plans,
                        ));
                    }
                    self.node_editor.interact_panel_resize(ui, viewport_rect, editor_panel_rect);
                });
            self.show_breadcrumb(ui.ctx(), editor_panel_rect);
            if let Some(output) = bom_output {
                let now = ui.ctx().input(|i| i.time);
                if output.selection_changed {
                    self.viewport.set_selected_bodies(output.selected_body_indices);
                    self.egui_ctx.request_repaint();
                }
                if let Some(report) = bom_report.as_ref() {
                    if output.copy_csv {
                        let csv = crate::bom_editor::format_bom_csv(report);
                        ui.ctx().copy_text(csv);
                        if let Some(editor) = self.bom_editor.as_mut() {
                            editor.status_toast =
                                Some(("Copied CSV to clipboard".to_owned(), now + 2.5));
                        }
                    }
                    if output.copy_markdown {
                        let md = crate::bom_editor::format_bom_markdown(report);
                        ui.ctx().copy_text(md);
                        if let Some(editor) = self.bom_editor.as_mut() {
                            editor.status_toast =
                                Some(("Copied Markdown to clipboard".to_owned(), now + 2.5));
                        }
                    }
                    if output.export_csv {
                        let csv = crate::bom_editor::format_bom_csv(report);
                        self.start_dialog(
                            ui.ctx(),
                            DialogAction::SaveTextFile { content: csv, label: "BOM CSV" },
                            FileDialogKind::SaveText {
                                suggested_name: "bom.csv".to_owned(),
                                filter_label: "CSV Bill of Materials",
                                extension: "csv",
                            },
                        );
                    }
                    if output.export_json {
                        let json = crate::bom_editor::format_bom_json(report);
                        self.start_dialog(
                            ui.ctx(),
                            DialogAction::SaveTextFile { content: json, label: "BOM JSON" },
                            FileDialogKind::SaveText {
                                suggested_name: "bom.json".to_owned(),
                                filter_label: "JSON Bill of Materials",
                                extension: "json",
                            },
                        );
                    }
                }
                if output.close_requested {
                    self.close_bom_editor();
                    self.egui_ctx.request_repaint();
                }
            }
        } else if !viewport_only && keyframe_editor_open {
            let theme = crate::theme::get();
            let panel_rect = editor_panel_rect;
            let backdrop = if node_only { None } else { node_backdrop };
            let kf_node_id =
                self.keyframe_editor.as_ref().map(|e| e.node_id.clone()).unwrap_or_default();
            let (kf_layers, channels) = self
                .session
                .as_ref()
                .map(|s| {
                    let doc = s.document();
                    let channels: Vec<crate::keyframe_editor::KeyframeChannelItem> = doc
                        .nodes
                        .iter()
                        .filter(|n| n.node_type == "keyframe" && !n.suppressed)
                        .map(|n| {
                            let title = inspector::node_title(n);
                            let label = if title == "Keyframe" { n.id.clone() } else { title };
                            crate::keyframe_editor::KeyframeChannelItem {
                                node_id: n.id.clone(),
                                label,
                            }
                        })
                        .collect();
                    let layers = doc
                        .nodes
                        .iter()
                        .find(|n| n.id == kf_node_id)
                        .map(|n| crate::animation::resolve_keyframe_layers(&n.values))
                        .unwrap_or_default();
                    (layers, channels)
                })
                .unwrap_or_default();
            let (current_time, duration_sec) = if let Some(sim) = self.physics_sim.as_ref() {
                (sim.current_time, sim.duration_sec)
            } else {
                (self.anim_frame.time_sec, self.anim_frame.duration_sec.max(1.0))
            };
            let mut kf_output = None;
            egui::Area::new(egui::Id::new("keyframe-editor-panel"))
                .order(egui::Order::Foreground)
                .fixed_pos(panel_rect.min)
                .pivot(egui::Align2::LEFT_TOP)
                .constrain(false)
                .interactable(true)
                .show(ui.ctx(), |ui| {
                    ui.set_width(panel_rect.width());
                    ui.set_height(panel_rect.height());
                    if let Some((texture, uv)) = backdrop {
                        ui_shape::image(&ui.painter(), texture, panel_rect, uv);
                    } else {
                        ui_shape::fill(&ui.painter(), panel_rect, theme.color(theme.blur_tint));
                    }
                    ui_shape::outline(
                        &ui.painter(),
                        panel_rect,
                        egui::Stroke::new(1.0, theme.color(theme.border)),
                    );
                    if let Some(editor) = self.keyframe_editor.as_mut() {
                        kf_output = Some(crate::keyframe_editor::show_keyframe_editor(
                            ui,
                            panel_rect,
                            editor,
                            crate::keyframe_editor::KeyframeEditorInput {
                                layers: &kf_layers,
                                current_time,
                                duration_sec,
                                channels: &channels,
                            },
                        ));
                    }
                    self.node_editor.interact_panel_resize(ui, viewport_rect, editor_panel_rect);
                });
            self.show_breadcrumb(ui.ctx(), editor_panel_rect);
            if let Some(output) = kf_output {
                let mut cmds = Vec::new();
                if let Some(updated_layers) = output.updated_layers {
                    let output_names: Vec<String> =
                        updated_layers.iter().map(|l| l.name.clone()).collect();
                    if let Ok(layers_json) = serde_json::to_value(&updated_layers) {
                        cmds.push(Command::SetValue {
                            node: kf_node_id.clone(),
                            field: "layers".to_owned(),
                            value: layers_json,
                        });
                    }
                    cmds.push(Command::SetValue {
                        node: kf_node_id.clone(),
                        field: "outputs".to_owned(),
                        value: serde_json::json!(output_names),
                    });
                    if let Some(first) = updated_layers.first() {
                        cmds.push(Command::SetValue {
                            node: kf_node_id.clone(),
                            field: "keyframes".to_owned(),
                            value: serde_json::Value::String(first.keyframes.clone()),
                        });
                        cmds.push(Command::SetValue {
                            node: kf_node_id.clone(),
                            field: "easing".to_owned(),
                            value: serde_json::Value::String(first.easing.clone()),
                        });
                        cmds.push(Command::SetValue {
                            node: kf_node_id.clone(),
                            field: "loopMode".to_owned(),
                            value: serde_json::Value::String(first.loop_mode.clone()),
                        });
                    }
                    // Safely rewire renamed layer cables and disconnect removed layer cables
                    // in the same undoable transaction.
                    if let Some(session) = self.session.as_ref() {
                        for link in &session.document().connections {
                            if link.from != kf_node_id {
                                continue;
                            }
                            if let Some((_, new_port)) = output
                                .renamed_layers
                                .iter()
                                .find(|(old_port, _)| old_port == &link.out)
                            {
                                cmds.push(Command::Disconnect {
                                    from: link.from.clone(),
                                    to: link.to.clone(),
                                    input: link.input.clone(),
                                });
                                cmds.push(Command::Connect {
                                    from: link.from.clone(),
                                    to: link.to.clone(),
                                    input: link.input.clone(),
                                    out: new_port.clone(),
                                });
                            } else if output.removed_layers.iter().any(|r| r == &link.out)
                                || !output_names.iter().any(|p| p == &link.out)
                            {
                                cmds.push(Command::Disconnect {
                                    from: link.from.clone(),
                                    to: link.to.clone(),
                                    input: link.input.clone(),
                                });
                            }
                        }
                    }
                }
                if !cmds.is_empty() {
                    let coalesce =
                        if output.removed_layers.is_empty() && output.renamed_layers.is_empty() {
                            Some("keyframe-edit")
                        } else {
                            None
                        };
                    self.apply_commands(&cmds, coalesce);
                    self.egui_ctx.request_repaint();
                }
                if let Some(t) = output.seek_time {
                    if let Some(sim) = self.physics_sim.as_mut() {
                        sim.playing = false;
                        let plans = sim.seek_to_time(t);
                        let (trail, tgt) = sim.current_trail_and_target();
                        self.viewport.set_plans(plans);
                        self.viewport.set_trail(trail, tgt);
                    } else {
                        self.animation.seek(t);
                    }
                    self.egui_ctx.request_repaint();
                }
                if let Some(next_id) = output.switch_channel {
                    self.selected_nodes.clear();
                    self.selected_nodes.insert(next_id.clone());
                    self.open_keyframe_editor(&next_id);
                    self.egui_ctx.request_repaint();
                }
                if output.close_requested {
                    self.close_keyframe_editor();
                    self.egui_ctx.request_repaint();
                }
            }
        } else if !viewport_only && motion_plan_editor_open {
            let theme = crate::theme::get();
            let panel_rect = editor_panel_rect;
            let backdrop = if node_only { None } else { node_backdrop };
            let mp_node_id =
                self.motion_plan_editor.as_ref().map(|e| e.node_id.clone()).unwrap_or_default();
            let (mp_values, mp_joints, mp_layers, mp_last_result, mp_pos) = self
                .session
                .as_ref()
                .and_then(|s| {
                    let doc = s.document();
                    let node = doc.nodes.iter().find(|n| n.id == mp_node_id)?;
                    let outgoing_ports: Vec<String> = doc
                        .connections
                        .iter()
                        .filter(|c| c.from == mp_node_id)
                        .map(|c| c.out.clone())
                        .collect();
                    let joints = crate::motion_plan_editor::resolve_motion_plan_joints(
                        &node.values,
                        &outgoing_ports,
                    );
                    let layers = crate::animation::resolve_motion_plan_layers(&node.values);
                    let last_result: Option<nodecraft_physics::MotionPlanResult> = node
                        .values
                        .get("lastResult")
                        .and_then(|v| serde_json::from_value(v.clone()).ok());
                    Some((node.values.clone(), joints, layers, last_result, (node.x, node.y)))
                })
                .unwrap_or_else(|| {
                    (serde_json::Value::Null, Vec::new(), Vec::new(), None, (0.0, 0.0))
                });
            let current_time = if let Some(sim) = self.physics_sim.as_ref() {
                sim.current_time
            } else {
                self.anim_frame.time_sec
            };
            let has_physics_scene =
                self.physics_sim.as_ref().is_some_and(|s| s.anim_scene.is_some());
            let mut mp_output = None;
            egui::Area::new(egui::Id::new("motion-plan-editor-panel"))
                .order(egui::Order::Foreground)
                .fixed_pos(panel_rect.min)
                .pivot(egui::Align2::LEFT_TOP)
                .constrain(false)
                .interactable(true)
                .show(ui.ctx(), |ui| {
                    ui.set_width(panel_rect.width());
                    ui.set_height(panel_rect.height());
                    if let Some((texture, uv)) = backdrop {
                        ui_shape::image(&ui.painter(), texture, panel_rect, uv);
                    } else {
                        ui_shape::fill(&ui.painter(), panel_rect, theme.color(theme.blur_tint));
                    }
                    ui_shape::outline(
                        &ui.painter(),
                        panel_rect,
                        egui::Stroke::new(1.0, theme.color(theme.border)),
                    );
                    if let Some(editor) = self.motion_plan_editor.as_mut() {
                        mp_output = Some(crate::motion_plan_editor::show_motion_plan_editor(
                            ui,
                            panel_rect,
                            editor,
                            crate::motion_plan_editor::MotionPlanEditorInput {
                                values: &mp_values,
                                joints: &mp_joints,
                                layers: &mp_layers,
                                last_result: mp_last_result.as_ref(),
                                current_time,
                                has_physics_scene,
                                planning_in_progress: self.motion_plan_pending.is_some(),
                            },
                        ));
                    }
                    self.node_editor.interact_panel_resize(ui, viewport_rect, editor_panel_rect);
                });
            self.show_breadcrumb(ui.ctx(), editor_panel_rect);
            if let Some(output) = mp_output {
                let mut cmds = Vec::new();
                for (field, value) in output.updated_fields {
                    cmds.push(Command::SetValue { node: mp_node_id.clone(), field, value });
                }
                if let Some(updated_joints) = output.updated_joints {
                    let output_names: Vec<String> =
                        updated_joints.iter().map(|j| j.name.clone()).collect();
                    if let Ok(joints_json) = serde_json::to_value(&updated_joints) {
                        cmds.push(Command::SetValue {
                            node: mp_node_id.clone(),
                            field: "joints".to_owned(),
                            value: joints_json,
                        });
                    }
                    cmds.push(Command::SetValue {
                        node: mp_node_id.clone(),
                        field: "outputs".to_owned(),
                        value: serde_json::json!(output_names),
                    });
                    // Safely rewire renamed joint cables and disconnect removed joint cables.
                    if let Some(session) = self.session.as_ref() {
                        for link in &session.document().connections {
                            if link.from != mp_node_id {
                                continue;
                            }
                            if let Some((_, new_port)) = output
                                .renamed_joints
                                .iter()
                                .find(|(old_port, _)| old_port == &link.out)
                            {
                                cmds.push(Command::Disconnect {
                                    from: link.from.clone(),
                                    to: link.to.clone(),
                                    input: link.input.clone(),
                                });
                                cmds.push(Command::Connect {
                                    from: link.from.clone(),
                                    to: link.to.clone(),
                                    input: link.input.clone(),
                                    out: new_port.clone(),
                                });
                            } else if output.removed_joints.iter().any(|r| r == &link.out)
                                || !output_names.iter().any(|p| p == &link.out)
                            {
                                cmds.push(Command::Disconnect {
                                    from: link.from.clone(),
                                    to: link.to.clone(),
                                    input: link.input.clone(),
                                });
                            }
                        }
                    }
                }
                if !cmds.is_empty() {
                    let coalesce =
                        if output.removed_joints.is_empty() && output.renamed_joints.is_empty() {
                            Some("motionplan-edit")
                        } else {
                            None
                        };
                    self.apply_commands(&cmds, coalesce);
                    self.egui_ctx.request_repaint();
                }
                if output.run_requested && self.motion_plan_pending.is_none() {
                    let req = crate::motion_plan_editor::build_motion_plan_request(
                        &mp_values,
                        mp_joints.clone(),
                    );
                    let mp_ctx = self.physics_sim.as_ref().and_then(
                        crate::motion_plan_editor::MotionPlanContext::from_physics_session,
                    );
                    let node_id_owned = mp_node_id.clone();
                    let repaint_ctx = self.egui_ctx.clone();
                    let (tx, rx) = std::sync::mpsc::channel();
                    self.motion_plan_pending = Some((mp_node_id.clone(), rx));
                    self.status = format!("Running motion planner for {mp_node_id}...");
                    std::thread::Builder::new()
                        .name("nodecraft-motion-plan".into())
                        .spawn(move || {
                            let res = crate::motion_plan_editor::execute_motion_plan_with_context(
                                &node_id_owned,
                                &req,
                                mp_ctx.as_ref(),
                            );
                            let _ = tx.send(res);
                            repaint_ctx.request_repaint();
                        })
                        .ok();
                    self.egui_ctx.request_repaint();
                }
                if output.bake_to_keyframes && !mp_layers.is_empty() {
                    let existing_ids: std::collections::HashSet<String> = self
                        .session
                        .as_ref()
                        .map(|s| s.document().nodes.iter().map(|n| n.id.clone()).collect())
                        .unwrap_or_default();
                    let mut kf_id = format!("{mp_node_id}_kf");
                    let mut suffix = 2usize;
                    while existing_ids.contains(&kf_id) {
                        kf_id = format!("{mp_node_id}_kf_{suffix}");
                        suffix += 1;
                    }
                    let output_names: Vec<String> =
                        mp_layers.iter().map(|l| l.name.clone()).collect();
                    let mut kf_vals = serde_json::Map::new();
                    if let Ok(layers_json) = serde_json::to_value(&mp_layers) {
                        kf_vals.insert("layers".to_owned(), layers_json);
                    }
                    kf_vals.insert("outputs".to_owned(), serde_json::json!(output_names));
                    if let Some(first) = mp_layers.first() {
                        kf_vals.insert(
                            "keyframes".to_owned(),
                            serde_json::Value::String(first.keyframes.clone()),
                        );
                        kf_vals.insert(
                            "easing".to_owned(),
                            serde_json::Value::String(first.easing.clone()),
                        );
                        kf_vals.insert(
                            "loopMode".to_owned(),
                            serde_json::Value::String(first.loop_mode.clone()),
                        );
                    }
                    let kf_node = GraphNode {
                        expressions: Default::default(),
                        id: kf_id.clone(),
                        node_type: "keyframe".to_owned(),
                        values: serde_json::Value::Object(kf_vals),
                        suppressed: false,
                        x: mp_pos.0 + 220.0,
                        y: mp_pos.1 + 40.0,
                    };
                    if self.apply_commands(&[Command::AddNode { node: kf_node }], None) {
                        self.selected_nodes.clear();
                        self.selected_nodes.insert(kf_id.clone());
                        self.open_keyframe_editor(&kf_id);
                        self.status = format!("Baked motion plan to keyframe node {kf_id}");
                        self.egui_ctx.request_repaint();
                    }
                }
                if output.close_requested {
                    self.close_motion_plan_editor();
                    self.egui_ctx.request_repaint();
                }
            }
        } else if !viewport_only {
            self.show_breadcrumb(ui.ctx(), editor_panel_rect);
        }
        if !node_only {
            let panel = if viewport_only { None } else { Some(editor_panel_rect) };
            self.show_animation_transport(ui.ctx(), viewport_rect, panel, inspector_rect);
            self.show_optics_hud(ui.ctx(), viewport_rect);
        }
        self.sync_selection_preview();
        self.handle_gizmo_update(selected_node.as_ref());

        self.sync_face_pick_target();
        let face_picks = self.viewport.take_face_picks();
        if !face_picks.is_empty()
            && self.topology_pick_ready()
            && let Some(node) = selected_node.as_ref()
            && let Some((field, mode)) = Self::selection_spec_for_node(node)
            && mode == crate::viewport::SelectionMode::Face
        {
            self.toggle_reference_picks(node, field, face_picks, "face-pick");
        }
        if self.viewport.take_selection_miss()
            && self.viewport.selection_mode() != crate::viewport::SelectionMode::Object
        {
            self.end_selection_session();
        }
        let edge_picks = self.viewport.take_edge_picks();
        if !edge_picks.is_empty() {
            if self.topology_pick_ready()
                && let Some(node) = selected_node.as_ref()
                && Self::selection_spec_for_node(node)
                    .is_some_and(|(_, mode)| mode == crate::viewport::SelectionMode::Edge)
            {
                self.consume_edge_picks(node, edge_picks);
            } else {
                if std::env::var_os("NODECRAFT_TIMELINE").is_some() {
                    eprintln!(
                        "[edge-pick] dropped eval_target={:?} topology={:?} face_pick={:?} preview={:?} edit_target={:?} selected={:?}",
                        self.eval_target,
                        self.topology_target(),
                        self.face_pick_target,
                        self.edit_preview_target,
                        self.edit_target,
                        self.selected_nodes,
                    );
                }
                self.status = "Edge pick ignored: preview not ready".to_owned();
            }
        }

        let theme = crate::theme::get();
        let mut toggle_inspector = false;
        let mut reset_inspector = false;
        egui::Area::new(egui::Id::new("inspector-panel"))
            .order(egui::Order::Foreground)
            .fixed_pos(inspector_rect.min)
            .pivot(egui::Align2::LEFT_TOP)
            .constrain(false)
            .interactable(true)
            .show(ui.ctx(), |ui| {
                let panel_rect =
                    egui::Rect::from_min_size(inspector_rect.min, inspector_rect.size());
                // An Area can retain its previous content height across animation
                // frames. Pin the interaction/content area to the animated panel so
                // reopening reflows the list instead of keeping the minimized height.
                ui.set_height(panel_rect.height());
                ui.set_width(panel_rect.width());
                if let Some((texture, uv)) = inspector_backdrop {
                    ui_shape::image(&ui.painter(), texture, panel_rect, uv);
                } else {
                    ui_shape::fill(
                        &ui.painter(),
                        panel_rect,
                        theme.color(theme.blur_tint),
                    );
                }
                ui_shape::outline(
                    &ui.painter(),
                    panel_rect,
                    egui::Stroke::new(1.0, theme.with_alpha(theme.border, 180)),
                );
                let resize_rect = egui::Rect::from_min_max(
                    egui::Pos2::new(panel_rect.left() - 4.0, panel_rect.top() + 12.0),
                    egui::Pos2::new(panel_rect.left() + 4.0, panel_rect.bottom() - 12.0),
                );
                let resize = ui.interact(
                    resize_rect,
                    egui::Id::new("inspector-resize"),
                    egui::Sense::drag(),
                );
                if resize.hovered() || resize.dragged() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                }
                if resize.dragged() {
                    self.inspector_width = (self.inspector_width - resize.drag_delta().x)
                        .clamp(220.0, max_inspector_width);
                }
                let grip_colour = if resize.hovered() || resize.dragged() {
                    theme.color(theme.highlight)
                } else {
                    theme.with_alpha(theme.muted, 70)
                };
                ui.painter().rect_filled(
                    egui::Rect::from_min_max(
                        egui::Pos2::new(panel_rect.left() - 1.0, panel_rect.center().y - 26.0),
                        egui::Pos2::new(panel_rect.left() + 1.0, panel_rect.center().y + 26.0),
                    ),
                    egui::CornerRadius::same(1),
                    grip_colour,
                );
                if self.inspector_reveal > 0.5 {
                    let top_resize_rect = egui::Rect::from_min_max(
                        egui::Pos2::new(panel_rect.left() + 12.0, panel_rect.top() - 4.0),
                        egui::Pos2::new(panel_rect.right() - 12.0, panel_rect.top() + 4.0),
                    );
                    let top_resize = ui.interact(
                        top_resize_rect,
                        egui::Id::new("inspector-resize-top"),
                        egui::Sense::drag(),
                    );
                    if top_resize.hovered() || top_resize.dragged() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
                    }
                    if top_resize.dragged() {
                        let base = if self.inspector_height > 0.0 {
                            self.inspector_height
                        } else {
                            inspector_open_height
                        };
                        self.inspector_height = (base - top_resize.drag_delta().y)
                            .clamp(min_inspector_height, max_inspector_height);
                    }
                    let top_grip_colour = if top_resize.hovered() || top_resize.dragged() {
                        theme.color(theme.highlight)
                    } else {
                        theme.with_alpha(theme.muted, 70)
                    };
                    ui.painter().rect_filled(
                        egui::Rect::from_min_max(
                            egui::Pos2::new(panel_rect.center().x - 26.0, panel_rect.top() - 1.0),
                            egui::Pos2::new(panel_rect.center().x + 26.0, panel_rect.top() + 1.0),
                        ),
                        egui::CornerRadius::same(1),
                        top_grip_colour,
                    );
                }
                // Keep collapsing body content inside the glass bounds without
                // clipping the first glyph of labels at the left inset.
                ui.set_clip_rect(panel_rect.shrink(2.0));
                let (top_margin, bottom_margin) = if self.inspector_reveal < 0.5 {
                    // The collapsed pill carries both the INSPECTOR kicker and the
                    // node name; give the two lines breathing room at the bottom.
                    (12, 12)
                } else {
                    (16, 16)
                };
                egui::Frame::new()
                    .inner_margin(egui::Margin {
                        left: INSPECTOR_INSET as i8,
                        right: INSPECTOR_INSET as i8,
                        top: top_margin,
                        bottom: bottom_margin,
                    })
                    .show(ui, |ui| {
                        ui.set_width(
                            (panel_rect.width() - 2.0 * INSPECTOR_INSET).max(100.0),
                        );
                        // The title and disclosure control stay fully opaque; only the
                        // body below fades with the collapse animation.
                        ui.set_opacity(1.0);
                        let header_top = ui.cursor().min.y;
                        ui.label(
                            egui::RichText::new("INSPECTOR")
                                .size(9.0)
                                .strong()
                                .color(theme.with_alpha(theme.muted, 220)),
                        );
                        ui.horizontal(|ui| {
                            ui.heading(inspector_title.clone());
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    // Reserve room for the absolutely centred reset
                                    // control placed against the full header below.
                                    ui.add_space(30.0);
                                    if !inspector_badge.is_empty() {
                                        ui.label(
                                            egui::RichText::new(&inspector_badge)
                                                .size(11.0)
                                                .color(theme.with_alpha(theme.muted, 220)),
                                        );
                                    }
                                },
                            );
                        });
                        // Double-clicking the header still toggles the inspector;
                        // the visible disclosure chevron has been replaced by the
                        // reset action.
                        let header_bottom = ui.cursor().min.y;
                        let header_rect = egui::Rect::from_min_max(
                            egui::pos2(panel_rect.left(), header_top),
                            egui::pos2(panel_rect.right(), header_bottom),
                        );
                        let reset_rect = egui::Rect::from_center_size(
                            // Use the frame's inner content edge, not the panel
                            // border, so the icon keeps the 16px header inset.
                            egui::pos2(ui.max_rect().right() - 13.0, header_rect.center().y),
                            egui::vec2(26.0, 26.0),
                        );
                        if !inspector_is_fallback
                            && inspector::reset_icon_button_at(ui, reset_rect).clicked()
                        {
                            reset_inspector = true;
                        }
                        let header_double_clicked = ui.ctx().input(|input| {
                            if !input.pointer.button_double_clicked(egui::PointerButton::Primary) {
                                return false;
                            }
                            let Some(pointer) = input
                                .pointer
                                .interact_pos()
                                .or_else(|| input.pointer.latest_pos())
                            else {
                                return false;
                            };
                            header_rect.contains(pointer)
                        });
                        if header_double_clicked {
                            toggle_inspector = true;
                        }
                        if self.inspector_reveal > 0.001 {
                            ui.scope(|ui| {
                                ui.set_opacity(self.inspector_reveal.clamp(0.0, 1.0));
                        ui.separator();
                        if self.selected_nodes.len() + self.selected_notes.len() > 1 {
                            ui.label(format!("{} selected", self.selected_items()));
                            ui.separator();
                        }
                        if let Some(group) = inspected_group.clone() {
                            let is_editing =
                                self.editing_group.as_deref() == Some(group.id.as_str());
                            Self::show_group_inspector_body(
                                ui,
                                group,
                                &frame_note_titles,
                                is_editing,
                                &theme,
                                &mut group_update,
                                &mut group_delete,
                                &mut group_convert,
                                &mut group_toggle_edit,
                            );
                        } else if let Some(note) = &inspected_note {
                            let mut edited = note.clone();
                            if inspector::canvas_note(ui, &mut edited) {
                                note_delete = Some(note.id.clone());
                            } else if edited != *note {
                                note_update = Some(edited);
                            }
                        } else if let Some(node) = &selected_node {
                            // Derive the scroll viewport height directly from the
                            // panel's live bottom margin and the current cursor Y so
                            // the ScrollArea never overflows past `panel_rect.bottom()`.
                            let list_height =
                                (panel_rect.bottom() - f32::from(bottom_margin) - ui.cursor().top())
                                    .max(80.0);
                            let scroll_bar_rect = egui::Rect::from_min_max(
                                egui::Pos2::new(panel_rect.right() - 11.0, ui.cursor().top()),
                                egui::Pos2::new(panel_rect.right() - 1.0, panel_rect.bottom() - 6.0),
                            );
                            ui.scope(|ui| {
                            ui.style_mut().spacing.scroll.floating = true;
                            ui.style_mut().spacing.scroll.foreground_color = false;
                            ui.style_mut().spacing.scroll.bar_width = 5.0;
                            ui.style_mut().spacing.scroll.floating_width = 3.0;
                            ui.style_mut().spacing.scroll.floating_allocated_width = 0.0;
                            ui.style_mut().spacing.scroll.dormant_handle_opacity = 1.0;
                            ui.style_mut().spacing.scroll.active_handle_opacity = 1.0;
                            ui.style_mut().spacing.scroll.interact_handle_opacity = 1.0;
                            let bar_corner = egui::CornerRadius::same(2);
                            let bar_inactive = theme.with_alpha(theme.muted, 110);
                            let bar_hovered = theme.with_alpha(theme.muted, 205);
                            let bar_active = theme.with_alpha(theme.muted, 230);
                            ui.style_mut().visuals.widgets.inactive.bg_fill = bar_inactive;
                            ui.style_mut().visuals.widgets.hovered.bg_fill = bar_hovered;
                            ui.style_mut().visuals.widgets.active.bg_fill = bar_active;
                            ui.style_mut().visuals.widgets.inactive.corner_radius = bar_corner;
                            ui.style_mut().visuals.widgets.hovered.corner_radius = bar_corner;
                            ui.style_mut().visuals.widgets.active.corner_radius = bar_corner;
                            // egui places a vertical bar from the ScrollArea's
                            // outer rect. Widen only that rect so the bar moves
                            // right; the content below keeps its normal width.
                            let content_width = ui.available_width();
                            ui.set_width(content_width + INSPECTOR_SCROLL_BAR_OFFSET);
                            let active_selection =
                                self.active_selection_field().map(str::to_owned);
                            let reflow = self.inspector_reflow;
                            let inspector_source_changed = inspector_document_id
                                .as_deref()
                                .is_some_and(|id| self.source_changes.is_changed(id, &node.id));
                            let document_directory = self
                                .path
                                .as_deref()
                                .and_then(std::path::Path::parent)
                                .map(std::path::Path::to_path_buf);
                            let import_status = if node.node_type == "stepimporter" {
                                let ingest_enabled = nodecraft_node_contract::resolve_bool(
                                    "stepimporter",
                                    &node.values,
                                    "ingest",
                                )
                                .unwrap_or(false);
                                let ingested_sources = self
                                    .session
                                    .as_ref()
                                    .map(|session| {
                                        session.document().ingested_sources.as_slice()
                                    })
                                    .unwrap_or(&[]);
                                nodecraft_engine::import_io::import_status(
                                    &node.values,
                                    document_directory.as_deref(),
                                    ingested_sources,
                                    ingest_enabled,
                                )
                            } else {
                                None
                            };
                            let mut scroll = egui::ScrollArea::vertical()
                                .max_height(list_height)
                                .auto_shrink([false, false])
                                .scroll_bar_visibility(
                                    egui::containers::scroll_area::ScrollBarVisibility::VisibleWhenNeeded,
                                )
                                .scroll_bar_rect(scroll_bar_rect);
                            if reflow {
                                scroll = scroll.vertical_scroll_offset(0.0);
                            }
                            let inspector_focus = self
                                .gizmo_focus
                                .as_ref()
                                .filter(|(id, _)| id == &node.id)
                                .map(|(_, field)| field.clone());
                            scroll.show(ui, |ui| {
                                    ui.set_width(content_width);
                                    let wired_inputs: HashMap<String, String> = self
                                        .session
                                        .as_ref()
                                        .map(|s| {
                                            let doc = s.document();
                                            doc.connections
                                                .iter()
                                                .filter(|link| link.to == node.id)
                                                .map(|link| {
                                                    let src_title = doc
                                                        .nodes
                                                        .iter()
                                                        .find(|n| n.id == link.from)
                                                        .map(inspector::node_title)
                                                        .unwrap_or_else(|| link.from.clone());
                                                    (
                                                        link.input.clone(),
                                                        format!("{src_title}.{}", link.out),
                                                    )
                                                })
                                                .collect()
                                        })
                                        .unwrap_or_default();
                                    let mut output = inspector::show(
                                        ui,
                                        node,
                                        &loft_sections,
                                        active_selection.as_deref(),
                                        self.editing_sketch.as_deref() == Some(node.id.as_str()),
                                        self.editing_form.as_deref() == Some(node.id.as_str()),
                                        !inspector_is_fallback,
                                        !inspector_is_fallback
                                            && self.tabs.get(self.active_tab).is_some_and(|tab| {
                                                self.group_tabs.get(&tab.id).map_or(true, |meta| {
                                                    meta.view.definition_id.is_some()
                                                })
                                            }),
                                        document_directory.as_deref(),
                                        inspector_source_changed,
                                        import_status.as_ref(),
                                        inspector_focus.as_deref(),
                                        &wired_inputs,
                                    );
                                    if nodecraft_node_contract::is_data_node(&node.node_type) {
                                        let list_wired = self.session.as_ref().is_some_and(|s| {
                                            s.document().connections.iter().any(|link| {
                                                link.to == node.id && link.input == "list"
                                            })
                                        });
                                        inspector::show_data_output(
                                            ui,
                                            node,
                                            list_wired,
                                            self.data_eval.values.get(&node.id),
                                            self.data_eval.errors.get(&node.id).map(String::as_str),
                                        );
                                    }
                                    if let Some(report) = self.node_reports.get(&node.id) {
                                        inspector::show_node_report(ui, report);
                                    }
                                    if inspector_focus.is_some() {
                                        self.gizmo_focus = None;
                                    }
                                    if sketch_editing {
                                        self.sketch_gui.show_palette(ui);
                                        ui.add_space(8.0);
                                    }
                                    if form_editing {
                                        if let Some(action) = self.form_gui.show_palette(ui) {
                                            form_palette_action = Some(action);
                                        }
                                        ui.add_space(8.0);
                                    }
                                    inspector::note(ui, node);
                                    ui.add_space(8.0);
                                    if !inspector_is_fallback {
                                        inspector::actions(ui, node, &mut output);
                                    }
                                    inspector_output = Some(output);
                                });
                            if reflow {
                                self.inspector_reflow = false;
                            }
                            });
                        } else if self.selected_nodes.is_empty() && self.selected_notes.is_empty() {
                            let message = if self.session.is_some() {
                                "No node selected. Select a node to inspect its values."
                            } else {
                                "No document loaded. Open a NodeCraft graph to begin."
                            };
                            ui.label(egui::RichText::new(message).color(theme.color(theme.muted)));
                        }
                            });
                        }
                        ui.set_opacity(1.0);
                    });
            });
        if toggle_inspector {
            self.toggle_inspector();
        }
        if !inspector_is_fallback
            && let Some(node) = &selected_node
            && let Some(error) = self.node_error_messages.get(&node.id)
        {
            show_viewer_error(ui.ctx(), viewport_rect, node_panel_rect, inspector_rect, error);
        } else if !inspector_is_fallback
            && let Some(node) = &selected_node
            && let Some(warnings) = self.node_warnings.get(&node.id)
            && !warnings.is_empty()
        {
            show_viewer_warning(
                ui.ctx(),
                viewport_rect,
                node_panel_rect,
                inspector_rect,
                &format!("Warning: {}", warnings.join("; ")),
            );
        }
        if inspector_is_fallback {
            if let (Some(output), Some(node), Some(document_id)) =
                (inspector_output, &selected_node, inspector_document_id.as_deref())
            {
                self.apply_background_inspector_output(document_id, &node.id, output);
            }
        } else if let (Some(output), Some(node)) = (inspector_output, &selected_node) {
            if output.delete {
                let mut nodes = HashSet::new();
                nodes.insert(node.id.clone());
                let commands = delete_selection_commands(
                    self.session.as_ref().map(Session::document),
                    &nodes,
                    &HashSet::new(),
                );
                let (commands, removed_definitions) =
                    self.add_definition_removals(commands, &nodes);
                self.selected_nodes.clear();
                self.selected_notes.clear();
                self.selected_connections.clear();
                if self.viewer_breakpoint.as_deref() == Some(node.id.as_str()) {
                    self.viewer_breakpoint = None;
                }
                if self.apply_commands(&commands, Some("inspector-delete")) {
                    self.close_tabs_for_removed_definitions(&removed_definitions);
                    self.evaluate();
                }
            } else {
                if output.open_definition {
                    self.enter_graph(&node.id);
                }
                if let Some(name) = output.graph_name.clone() {
                    self.rename_graph_definition(&node.id, name);
                }
                if let Some((inputs, outputs)) = output.definition_ports {
                    self.resize_graph_definition_ports(&node.id, inputs, outputs);
                }
                if let Some((inputs, outputs)) = output.root_interface_ports {
                    self.resize_root_graph_interface(inputs, outputs);
                }
                if output.make_unique {
                    self.make_graph_unique(&node.id);
                }
                if output.make_local {
                    self.make_graph_local(&node.id);
                }
                if output.toggle_sketch_edit {
                    if self.editing_sketch.as_deref() == Some(node.id.as_str()) {
                        self.editing_sketch = None;
                    } else {
                        self.editing_form = None;
                        self.sketch_gui.sync(&node.id, &node.values);
                        let plane = self.sketch_view_plane(&node.id);
                        self.sketch_gui.set_plane(plane);
                        self.editing_sketch = Some(node.id.clone());
                    }
                    self.sync_visible_datums();
                    self.egui_ctx.request_repaint();
                }
                if output.toggle_form_edit {
                    if self.editing_form.as_deref() == Some(node.id.as_str()) {
                        self.editing_form = None;
                    } else {
                        self.editing_sketch = None;
                        self.form_gui.sync(&node.id, &node.values);
                        self.editing_form = Some(node.id.clone());
                    }
                    self.sync_visible_datums();
                    self.egui_ctx.request_repaint();
                }
                if let Some(action) = form_palette_action.take() {
                    self.apply_form_edit_action(&node.id, action);
                }
                if let Some(field) = output.begin_selection.clone()
                    && self.begin_selection_session(&node.id, &field)
                {
                    self.egui_ctx.request_repaint();
                }
                if let Some(order) = &output.section_order {
                    let commands = reorder_loft_commands(&loft_wires, order);
                    if self.apply_commands(&commands, Some("loft-sections")) {
                        self.evaluate();
                    }
                }
                if let Some((inputs, outputs)) = output.graph_ports {
                    self.apply_graph_ports(&node.id, inputs, outputs);
                }
                // Apply the whole frame's inspector edits before asking the engine
                // to evaluate the resulting document. Each field keeps its own
                // undo coalescing key, but the worker sees one consistent update.
                let ingest_toggle = output
                    .changes
                    .iter()
                    .find(|change| change.field == "ingest")
                    .and_then(|change| change.value.as_bool());
                let path_changed = output.changes.iter().any(|change| change.field == "path");
                let is_script = nodecraft_node_contract::is_script_node(&node.node_type);
                let mut changed = false;
                for change in output.changes {
                    let coalesce = format!("value:{}:{}", node.id, change.field);
                    let mut commands = vec![Command::SetValue {
                        node: node.id.clone(),
                        field: change.field.clone(),
                        value: change.value.clone(),
                    }];
                    if node.node_type == "math"
                        && change.field == "expression"
                        && let Some(session) = &self.session
                    {
                        let next_values = serde_json::json!({ "expression": change.value });
                        let next_ports =
                            nodecraft_engine::data_eval::math_input_ports(&next_values);
                        commands.push(Command::SetValue {
                            node: node.id.clone(),
                            field: "inputs".to_owned(),
                            value: serde_json::json!(next_ports),
                        });
                        for link in &session.document().connections {
                            if link.to == node.id && !next_ports.iter().any(|p| p == &link.input) {
                                commands.push(Command::Disconnect {
                                    from: link.from.clone(),
                                    to: link.to.clone(),
                                    input: link.input.clone(),
                                });
                            }
                        }
                    }
                    if is_script
                        && matches!(change.field.as_str(), "code" | "language")
                        && let Some(session) = &self.session
                    {
                        let current_values = session
                            .document()
                            .nodes
                            .iter()
                            .find(|n| n.id == node.id)
                            .map(|n| &n.values)
                            .unwrap_or(&node.values);
                        let mut updated_values = current_values.clone();
                        if let Some(obj) = updated_values.as_object_mut() {
                            obj.insert(change.field.clone(), change.value.clone());
                        }
                        let code_str = updated_values
                            .get("code")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("");
                        commands.extend(script_port_sync_commands(
                            session.document(),
                            &node.id,
                            code_str,
                            &updated_values,
                        ));
                    }
                    if node.node_type == "look"
                        && matches!(change.field.as_str(), "material" | "roughness" | "metallic")
                        && self.viewport.view().override_material
                    {
                        let mut view = self.viewport.view();
                        view.override_material = false;
                        self.viewport.set_view(view);
                    }
                    changed |= self.apply_commands(&commands, Some(&coalesce));
                }
                if !output.expressions.is_empty() {
                    let mut expressions = node.expressions.clone();
                    for (field, expression) in output.expressions {
                        match expression {
                            Some(expression) => {
                                expressions.insert(field, expression);
                            }
                            None => {
                                expressions.remove(&field);
                            }
                        }
                    }
                    let command =
                        Command::SetExpressions { node: node.id.clone(), values: expressions };
                    changed |=
                        self.apply_commands(&[command], Some(&format!("expressions:{}", node.id)));
                }
                if path_changed || ingest_toggle.is_some() {
                    if let Some(key) = self.source_key(&node.id) {
                        self.source_changes.forget(&key.0, &key.1);
                        self.source_checks.remove(&key);
                    }
                }
                if let Some(enabled) = ingest_toggle {
                    self.handle_ingest_toggle(&node.id, enabled);
                } else if path_changed {
                    self.request_ingest_if_enabled(&node.id);
                    self.check_importer_source(&node.id);
                }
                if output.reload_source {
                    self.reload_importer_source(&node.id);
                }
                if changed || ingest_toggle.is_some() || path_changed {
                    self.sync_source_watches();
                }
                if output.choose_linked_part {
                    self.start_dialog(
                        ui.ctx(),
                        DialogAction::SetNodePath {
                            node: node.id.clone(),
                            field: "path",
                            open_linked_part: true,
                        },
                        FileDialogKind::OpenDocument,
                    );
                }
                if output.open_linked_part {
                    self.open_linked_part_document(&node.id);
                }
                if output.choose_file {
                    self.start_dialog(
                        ui.ctx(),
                        DialogAction::SetNodePath {
                            node: node.id.clone(),
                            field: "path",
                            open_linked_part: false,
                        },
                        FileDialogKind::OpenStepFile,
                    );
                }
                if output.choose_directory {
                    self.start_dialog(
                        ui.ctx(),
                        DialogAction::SetNodePath {
                            node: node.id.clone(),
                            field: "directory",
                            open_linked_part: false,
                        },
                        FileDialogKind::ChooseDirectory,
                    );
                }
                if output.locate_import {
                    self.start_dialog(
                        ui.ctx(),
                        DialogAction::LocateImportSource { node: node.id.clone() },
                        FileDialogKind::OpenStepFile,
                    );
                }
                if output.save_import_copy {
                    let ingest_enabled = nodecraft_node_contract::resolve_bool(
                        "stepimporter",
                        &node.values,
                        "ingest",
                    )
                    .unwrap_or(false);
                    let suggested_name = self
                        .session
                        .as_ref()
                        .and_then(|session| {
                            nodecraft_engine::import_io::ingest_record_for(
                                &node.values,
                                &session.document().ingested_sources,
                                ingest_enabled,
                            )
                        })
                        .map(|record| record.file_name.clone())
                        .unwrap_or_else(|| "source.step".to_owned());
                    self.start_dialog(
                        ui.ctx(),
                        DialogAction::SaveImportCopy { node: node.id.clone() },
                        FileDialogKind::SaveImportCopy { suggested_name },
                    );
                }
                if output.toggle_suppressed {
                    changed |= self.apply_commands(
                        &[suppression_toggle_command(&node)],
                        Some("suppress-node"),
                    );
                }
                if changed {
                    self.evaluate();
                }
            }
        }
        if let Some(id) = note_delete {
            self.selected_notes.remove(&id);
            if self.apply_commands(&[Command::RemoveNote { id }], None) {
                self.status = "Deleted 1 note".to_owned();
            }
        } else if let Some(note) = note_update {
            let note = nodecraft_node_canvas::canvas::note_fitted_to_text(ui.ctx(), note);
            self.apply_commands(&[Command::SetNote { note }], None);
        }
        if let Some(gid) = group_convert {
            self.convert_frame_to_graph(&gid);
        } else if let Some(gid) = group_delete {
            self.delete_frame(&gid);
        } else if let Some(group) = group_update {
            let coalesce = format!("frame:{}", group.id);
            self.apply_commands(&[Command::SetGroup { group }], Some(&coalesce));
        }
        if let Some(enable) = group_toggle_edit {
            if enable {
                self.editing_group = inspected_group.as_ref().map(|g| g.id.clone());
            } else {
                self.editing_group = None;
            }
        }

        if reset_inspector && let Some(node) = selected_node.clone() {
            self.reset_inspector_node(&node);
        }

        for action in editor_actions {
            match action {
                NodeEditorAction::SelectNode { id, additive } => {
                    self.selected_group = None;
                    // Keep `editing_group` active while selecting/dragging nodes so
                    // moving member nodes disconnects them from the edited group.
                    // Selection is independent of the viewer breakpoint. Only the
                    // eye control changes what the engine/viewport evaluates.
                    self.clear_edit_target();
                    self.node_editor.clear_traced_lineage();
                    self.viewport.clear_provenance_selection();
                    if !additive {
                        self.selected_nodes.clear();
                        self.selected_notes.clear();
                        self.selected_nodes.insert(id);
                    } else if !self.selected_nodes.remove(&id) {
                        self.selected_nodes.insert(id);
                    }
                    self.selected_connections.clear();
                }
                NodeEditorAction::SelectNote { id, additive } => {
                    self.selected_group = None;
                    self.clear_edit_target();
                    self.node_editor.clear_traced_lineage();
                    self.viewport.clear_provenance_selection();
                    if !additive {
                        self.selected_nodes.clear();
                        self.selected_notes.clear();
                        self.selected_notes.insert(id);
                    } else if !self.selected_notes.remove(&id) {
                        self.selected_notes.insert(id);
                    }
                    self.selected_connections.clear();
                }
                NodeEditorAction::SetLassoSelection { nodes, notes, .. } => {
                    self.selected_nodes = nodes;
                    self.selected_notes = notes;
                    self.selected_connections.clear();
                    self.clear_edit_target();
                }
                NodeEditorAction::SelectCable { key, additive } => {
                    self.selected_nodes.clear();
                    self.clear_edit_target();
                    if !additive {
                        self.selected_connections.clear();
                        self.selected_notes.clear();
                    }
                    if additive && self.selected_connections.contains(&key) {
                        self.selected_connections.remove(&key);
                    } else {
                        self.selected_connections.insert(key);
                    }
                }
                NodeEditorAction::Connect { from, to, input, out } => {
                    let command = Command::Connect { from, to, input, out };
                    let changed = self.apply_commands(&[command], Some("connect-nodes"));
                    if changed {
                        self.status = "Connected nodes".to_owned();
                    } else if self.error.is_none() {
                        // A duplicate connection is a session no-op, but the UI
                        // still asked to view the connected target. Refresh so a
                        // stale/empty viewport cannot survive the reconnect.
                        self.status = "Connection unchanged".to_owned();
                        self.evaluate();
                        continue;
                    }
                    self.evaluate();
                }
                NodeEditorAction::ConnectWithConvert {
                    from,
                    to,
                    input,
                    out,
                    target_type,
                    swizzle,
                } => {
                    if let Some(session) = &self.session {
                        let document = session.document();
                        let from_node = document.nodes.iter().find(|n| n.id == from);
                        let to_node = document.nodes.iter().find(|n| n.id == to);
                        let (cx, cy) = match (from_node, to_node) {
                            (Some(a), Some(b)) => ((a.x + b.x) * 0.5, (a.y + b.y) * 0.5),
                            (Some(a), None) => (a.x, a.y + 160.0),
                            (None, Some(b)) => (b.x, b.y - 160.0),
                            (None, None) => (0.0, 0.0),
                        };
                        let mut convert_id = "convert".to_owned();
                        let mut suffix = 2usize;
                        while document.nodes.iter().any(|n| n.id == convert_id) {
                            convert_id = format!("convert_{suffix}");
                            suffix += 1;
                        }
                        let convert_node = nodecraft_session::GraphNode {
                            id: convert_id.clone(),
                            node_type: "convert".to_owned(),
                            values: serde_json::json!({
                                "targetType": target_type,
                                "swizzle": swizzle,
                            }),
                            expressions: std::collections::BTreeMap::new(),
                            suppressed: false,
                            x: cx,
                            y: cy,
                        };
                        let commands = vec![
                            Command::AddNode { node: convert_node },
                            Command::Connect {
                                from,
                                to: convert_id.clone(),
                                input: "value".to_owned(),
                                out,
                            },
                            Command::Connect {
                                from: convert_id.clone(),
                                to,
                                input,
                                out: "value".to_owned(),
                            },
                        ];
                        if self.apply_commands(&commands, Some("connect-with-convert")) {
                            self.selected_nodes.clear();
                            self.selected_notes.clear();
                            self.selected_nodes.insert(convert_id);
                            self.status = format!(
                                "Inserted Convert ({} -> {})",
                                swizzle.to_ascii_uppercase(),
                                target_type.to_ascii_uppercase()
                            );
                            self.evaluate();
                        }
                    }
                }
                NodeEditorAction::ConnectWithFrame { from, to, input, out } => {
                    if let Some(session) = &self.session {
                        let document = session.document();
                        let from_node = document.nodes.iter().find(|n| n.id == from);
                        let to_node = document.nodes.iter().find(|n| n.id == to);
                        let (cx, cy) = match (from_node, to_node) {
                            (Some(a), Some(b)) => ((a.x + b.x) * 0.5, (a.y + b.y) * 0.5),
                            (Some(a), None) => (a.x, a.y + 160.0),
                            (None, Some(b)) => (b.x, b.y - 160.0),
                            (None, None) => (0.0, 0.0),
                        };
                        let mut frame_id = "frame".to_owned();
                        let mut suffix = 2usize;
                        while document.nodes.iter().any(|n| n.id == frame_id) {
                            frame_id = format!("frame_{suffix}");
                            suffix += 1;
                        }
                        let frame_node = nodecraft_session::GraphNode {
                            id: frame_id.clone(),
                            node_type: "frame".to_owned(),
                            values: serde_json::json!({ "mode": "top" }),
                            expressions: std::collections::BTreeMap::new(),
                            suppressed: false,
                            x: cx,
                            y: cy,
                        };
                        let commands = vec![
                            Command::AddNode { node: frame_node },
                            Command::Connect {
                                from,
                                to: frame_id.clone(),
                                input: "shape".to_owned(),
                                out,
                            },
                            Command::Connect {
                                from: frame_id.clone(),
                                to,
                                input,
                                out: "plane".to_owned(),
                            },
                        ];
                        if self.apply_commands(&commands, Some("connect-with-frame")) {
                            self.selected_nodes.clear();
                            self.selected_notes.clear();
                            self.selected_nodes.insert(frame_id);
                            self.status = "Inserted Coordinate Frame".to_owned();
                            self.evaluate();
                        }
                    }
                }
                NodeEditorAction::InsertNodeOnCable { node, connection, input, out } => {
                    if let Some(session) = &self.session {
                        let document = session.document();
                        let descendants = downstream_nodes(document, &connection.to);
                        let mut commands = vec![Command::Disconnect {
                            from: connection.from.clone(),
                            to: connection.to.clone(),
                            input: connection.input.clone(),
                        }];
                        commands.push(Command::Connect {
                            from: connection.from.clone(),
                            to: node.clone(),
                            input,
                            out: connection.out.clone(),
                        });
                        commands.push(Command::Connect {
                            from: node.clone(),
                            to: connection.to.clone(),
                            input: connection.input.clone(),
                            out,
                        });
                        // Move the target and its whole downstream graph down by a
                        // full card plus padding so the inserted node and its cables
                        // have room.
                        let shift = f64::from(NODE_HEIGHT) + 80.0;
                        let positions: Vec<(String, f64, f64)> = document
                            .nodes
                            .iter()
                            .filter(|candidate| {
                                candidate.id != node && descendants.contains(&candidate.id)
                            })
                            .map(|candidate| {
                                (candidate.id.clone(), candidate.x, candidate.y + shift)
                            })
                            .collect();
                        commands.extend(
                            positions.into_iter().map(|(node, x, y)| Command::SetPosition {
                                node,
                                x,
                                y,
                            }),
                        );
                        if self.apply_commands(&commands, Some("insert-node-on-cable")) {
                            self.evaluate();
                            self.status = "Inserted node into cable".to_owned();
                        }
                    }
                }
                NodeEditorAction::ToggleSuppressed { id } => {
                    self.toggle_node_suppressed(&id);
                }
                NodeEditorAction::EnterGroup { id } => {
                    self.enter_group(&id);
                }
                NodeEditorAction::ActivateNode { id } => {
                    self.activate_node(&id);
                }
                NodeEditorAction::SetViewerBreakpoint { id } => {
                    // The eye controls which node is displayed only; it never
                    // mutates selection or moves the 3D viewport camera.
                    self.viewer_breakpoint = Some(id);
                    self.evaluate();
                }
                NodeEditorAction::CleanupLayout { mode } => {
                    let mut planned: Option<Vec<(String, f64, f64)>> = None;
                    if let Some(session) = &self.session {
                        let document = session.document();
                        let nodes: Vec<serde_json::Value> = document
                            .nodes
                            .iter()
                            .map(|node| {
                                serde_json::json!({
                                    "id": node.id,
                                    "width": node_width(node) + NODE_LEFT_PADDING + NODE_RIGHT_PADDING + 24.0,
                                    "height": NODE_HEIGHT + 24.0,
                                })
                            })
                            .collect();
                        let connections: Vec<serde_json::Value> = document
                            .connections
                            .iter()
                            .map(|link| serde_json::json!({ "from": link.from, "to": link.to }))
                            .collect();
                        let mode = match mode {
                            LayoutMode::Timeline => "timeline",
                            LayoutMode::Centered => "centered",
                        };
                        let group_members: Vec<Vec<String>> =
                            document.groups.iter().map(|g| g.nodes.clone()).collect();
                        if let Ok(result) = nodecraft_worker::layout::compute_grouped(
                            mode,
                            &nodes,
                            &connections,
                            &group_members,
                        ) {
                            if let Some(positions) =
                                result.get("positions").and_then(serde_json::Value::as_array)
                            {
                                planned = Some(
                                    positions
                                        .iter()
                                        .filter_map(|position| {
                                            Some((
                                                position.get("id")?.as_str()?.to_owned(),
                                                position.get("x")?.as_f64()?,
                                                position.get("y")?.as_f64()?,
                                            ))
                                        })
                                        .collect(),
                                );
                            }
                        }
                    }
                    if let (Some(positions), Some(session)) = (planned, &self.session) {
                        let document = session.document();
                        let mut end: HashMap<String, (f64, f64)> =
                            positions.into_iter().map(|(id, x, y)| (id, (x, y))).collect();
                        let note_end = nodecraft_node_canvas::canvas::separate_overlapping_frames(
                            document, &mut end,
                        );
                        if let Some(roi) = layout_roi(document, &end) {
                            let slide = |id: &str, from, end: &HashMap<String, (f64, f64)>| {
                                let to = *end.get(id)?;
                                Some(Slide { id: id.to_owned(), from, to })
                            };
                            let nodes = document.nodes.iter();
                            let notes = document.notes.iter();
                            self.layout_animation = Some(LayoutAnimation {
                                nodes: nodes
                                    .filter_map(|node| slide(&node.id, (node.x, node.y), &end))
                                    .collect(),
                                notes: notes
                                    .filter_map(|note| slide(&note.id, (note.x, note.y), &note_end))
                                    .collect(),
                                gesture: self.node_editor.next_gesture(),
                                started: Instant::now(),
                            });
                            self.node_position_animation = None;
                            self.node_editor.animate_to_roi(roi, LAYOUT_ANIMATION);
                        }
                    }
                }
                NodeEditorAction::ShakeSelection { nodes } => {
                    let Some(session) = &self.session else { continue };
                    let commands = disconnection_commands_for_selection(session.document(), &nodes);
                    let count = commands.len();
                    if count > 0 && self.apply_commands(&commands, Some("shake-disconnect")) {
                        self.evaluate();
                        self.status = format!(
                            "Detached {} cable{}",
                            count,
                            if count == 1 { "" } else { "s" }
                        );
                    }
                }
                NodeEditorAction::MoveNodes { positions, notes, gesture } => {
                    self.move_nodes_and_notes(positions, notes, gesture);
                }
                NodeEditorAction::SetNote { note, gesture } => {
                    self.apply_gesture(&[Command::SetNote { note }], gesture);
                }
                NodeEditorAction::SelectGroup { id } => {
                    self.selected_nodes.clear();
                    self.selected_notes.clear();
                    self.selected_connections.clear();
                    if self.editing_group.as_deref() != Some(id.as_str()) {
                        self.editing_group = None;
                    }
                    self.selected_group = Some(id);
                }
                NodeEditorAction::EditGroup { id } => {
                    self.selected_nodes.clear();
                    self.selected_notes.clear();
                    self.selected_connections.clear();
                    self.selected_group = Some(id.clone());
                    if self.editing_group.as_deref() == Some(id.as_str()) {
                        self.editing_group = None;
                    } else {
                        self.editing_group = Some(id);
                    }
                }
                NodeEditorAction::MoveGroup { id, x, y, gesture } => {
                    if let Some(group) = self.frame(&id).cloned() {
                        let group = nodecraft_session::NodeGroup { x, y, ..group };
                        self.apply_gesture(&[Command::SetGroup { group }], gesture);
                    }
                }
                NodeEditorAction::AddNodesToGroup { group_id, nodes, notes, gesture } => {
                    self.add_to_frame(&group_id, nodes, notes, gesture);
                }
                NodeEditorAction::RemoveNodesFromGroup { group_id, nodes, notes, gesture } => {
                    if let Some(mut group) = self.frame(&group_id).cloned() {
                        group.nodes.retain(|id| !nodes.contains(id));
                        group.notes.retain(|id| !notes.contains(id));
                        self.apply_gesture(&[Command::SetGroup { group }], gesture);
                    }
                }
                NodeEditorAction::Deselect => {
                    self.selected_group = None;
                    self.editing_group = None;
                    self.clear_edit_target();
                    // The floating tool dock sits over the canvas; clicking it is
                    // not a click-away from the current selection.
                    let pointer = ui.ctx().input(|input| input.pointer.interact_pos());
                    let node_panel = self.node_editor.panel_rect(workspace_rect);
                    let over_tool_dock = pointer.is_some_and(|pointer| {
                        tool_dock_rect(
                            node_panel,
                            self.tool_dock_offset_y,
                            self.tool_dock_measured_height
                                .max(tool_dock_height(self.tool_dock_mode)),
                        )
                        .contains(pointer)
                            || self.tool_menu_rect.is_some_and(|menu| menu.contains(pointer))
                    });
                    let over_divider = pointer.is_some_and(|pointer| {
                        pointer.x >= node_panel.right() - 8.0
                            && pointer.x <= node_panel.right() + 8.0
                            && pointer.y >= node_panel.top() + 12.0
                            && pointer.y <= node_panel.bottom() - 12.0
                    });
                    if !over_tool_dock && !over_divider && !self.node_editor.is_resizing() {
                        self.selected_nodes.clear();
                        self.selected_notes.clear();
                        self.selected_connections.clear();
                        self.node_editor.clear_traced_lineage();
                        self.viewport.clear_provenance_selection();
                    }
                }
                NodeEditorAction::SetPositions(positions) => {
                    let commands: Vec<Command> = positions
                        .into_iter()
                        .map(|(node, x, y)| Command::SetPosition { node, x, y })
                        .collect();
                    if self.apply_commands(&commands, Some("cleanup-layout")) {
                        self.node_editor.request_fit();
                    }
                }
            }
        }
        let sketch_viewport = egui::Rect::from_min_max(
            egui::Pos2::new(node_panel_rect.right() + 12.0, workspace_rect.top() + 12.0),
            egui::Pos2::new(workspace_rect.right() - 12.0, workspace_rect.bottom() - 12.0),
        );
        if sketch_editing {
            let blockers = self.viewport.interaction_blockers().to_vec();
            if let Some(value) = self.sketch_gui.show(
                ui.ctx(),
                viewport_rect,
                sketch_viewport,
                &self.viewport.camera,
                self.viewport.lens_shift(),
                &blockers,
            ) {
                if let Some(node) = &sketch_node {
                    if self.apply_commands(
                        &[Command::SetValue {
                            node: node.id.clone(),
                            field: "sketch".to_owned(),
                            value,
                        }],
                        Some("sketch-edit"),
                    ) {
                        self.preserve_view_for_next_mesh = true;
                        self.evaluate();
                    }
                }
            }
        } else if sketch_node.is_some() {
            self.sketch_gui.show_selection_preview(
                ui.ctx(),
                viewport_rect,
                sketch_viewport,
                &self.viewport.camera,
                self.viewport.lens_shift(),
            );
        }
        if form_editing {
            let blockers = self.viewport.interaction_blockers().to_vec();
            if let Some(action) = self.form_gui.show(
                ui.ctx(),
                viewport_rect,
                sketch_viewport,
                &self.viewport.camera,
                self.viewport.lens_shift(),
                &blockers,
            ) && let Some(node) = &form_node
            {
                self.apply_form_edit_action(&node.id, action);
            }
        } else if form_node.is_some() {
            self.form_gui.show_selection_preview(
                ui.ctx(),
                viewport_rect,
                sketch_viewport,
                &self.viewport.camera,
                self.viewport.lens_shift(),
            );
        }
        if self.drawing_editor.is_some() {
            self.show_drawing_tool_dock(ui.ctx(), workspace_rect);
        } else if self.script_editor.is_none()
            && self.bom_editor.is_none()
            && self.keyframe_editor.is_none()
            && self.motion_plan_editor.is_none()
        {
            self.show_tool_dock(ui.ctx(), workspace_rect, tool_connect_source);
        }
        self.show_debug_window(ui.ctx());
        self.keyboard_was_wanted = ui.ctx().egui_wants_keyboard_input();
    }
}

fn script_editor_theme(theme: &crate::theme::Theme) -> EditorTheme {
    let mut editor = EditorTheme::dark();
    editor.background = theme.color(theme.panel);
    editor.gutter_bg = theme.color(theme.window);
    editor.gutter_text = theme.color(theme.muted);
    editor.active_line_bg = theme.color(theme.control);
    editor.border = theme.color(theme.border);
    editor.text = theme.color(theme.text);
    editor.muted = theme.color(theme.muted);
    editor.accent = theme.color(theme.accent);
    editor.error = theme.color(theme.node_error);
    editor.warning = theme.color(theme.node_warning);
    editor
}

fn canvas_theme(theme: &crate::theme::Theme) -> CanvasTheme {
    CanvasTheme {
        window: theme.window,
        blur_tint: theme.blur_tint,
        control: theme.control,
        border: theme.border,
        text: theme.text,
        muted: theme.muted,
        accent: theme.accent,
        highlight: theme.highlight,
        node_activity: theme.node_activity,
        node_error: theme.node_error,
        node_warning: theme.node_warning,
        port_input: theme.port_input,
        card: theme.card,
        card_border: theme.card_border,
        cable: theme.cable,
        cable_selected: theme.cable_selected,
        cable_outline: theme.cable_outline,
        cable_selected_outline: theme.cable_selected_outline,
        data_cable: theme.data_cable,
        data_cable_selected: theme.data_cable_selected,
        cable_width: theme.cable_width,
        cable_outline_width: theme.cable_outline_width,
        minimap_bg: theme.minimap_bg,
        minimap_border: theme.minimap_border,
        minimap_node: theme.minimap_node,
        icon: theme.icon,
        icon_hover: theme.icon_hover,
        popup: theme.popup,
    }
}

fn configure_style(ctx: &egui::Context) {
    // Use the embedded Inter family as the leading egui proportional font on
    // every platform.
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "inter".to_owned(),
        egui::FontData::from_static(include_bytes!("../assets/InterVariable.ttf")).into(),
    );
    fonts.families.entry(egui::FontFamily::Proportional).or_default().insert(0, "inter".to_owned());
    ctx.set_fonts(fonts);

    let theme = crate::theme::get();
    let bg = theme.color(theme.window);
    let panel = theme.color(theme.panel);
    let control = theme.color(theme.control);
    let border = theme.color(theme.border);
    let border_hi = theme.color(theme.border_strong);
    let text = theme.color(theme.text);
    let muted = theme.color(theme.muted);
    let accent = theme.color(theme.accent);

    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = panel;
    visuals.window_fill = bg;
    visuals.extreme_bg_color = bg;
    visuals.faint_bg_color = control;
    visuals.window_stroke = egui::Stroke::new(1.0, border);
    visuals.window_corner_radius = egui::CornerRadius::same(12);
    visuals.menu_corner_radius = egui::CornerRadius::same(12);
    visuals.window_shadow = egui::epaint::Shadow {
        offset: [0, 8],
        blur: 24,
        spread: 0,
        color: egui::Color32::from_black_alpha(130),
    };
    visuals.popup_shadow = egui::epaint::Shadow {
        offset: [0, 8],
        blur: 24,
        spread: 0,
        color: egui::Color32::from_black_alpha(150),
    };
    visuals.handle_shape = egui::style::HandleShape::Circle;
    visuals.override_text_color = Some(text);
    visuals.widgets.noninteractive.bg_fill = panel;
    visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, border);
    visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, muted);
    visuals.widgets.inactive.bg_fill = control;
    visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, border_hi);
    // The slider rail uses this same radius. At the default 8 px rail height,
    // 4 px makes the rail's end caps circular instead of rounded rectangles.
    visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(4);
    visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, text);
    visuals.widgets.hovered.bg_fill = border;
    visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, border_hi);
    visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.0, text);
    visuals.widgets.active.bg_fill = accent;
    visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0, accent);
    visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0, text);
    visuals.selection.bg_fill = accent;
    visuals.selection.stroke = egui::Stroke::new(1.0, text);
    visuals.hyperlink_color = accent;
    ctx.set_visuals(visuals);
    ctx.all_styles_mut(|style| {
        // Twelve points is the smallest UI text size we use. Dense technical
        // panels still need readable labels at default display scaling.
        const MIN_UI_TEXT_SIZE: f32 = 12.0;
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.button_padding = egui::vec2(8.0, 4.0);
        // Round slider handles with a slightly smaller track/handle than egui's
        // default. Menus can override this locally, so the picker does too.
        style.spacing.interact_size.y = 16.0;
        // Labels are UI chrome, not data. TextEdit/DragValue remain selectable.
        style.interaction.selectable_labels = false;
        style
            .text_styles
            .insert(egui::TextStyle::Body, egui::FontId::new(13.0, egui::FontFamily::Proportional));
        style.text_styles.insert(
            egui::TextStyle::Button,
            egui::FontId::new(13.0, egui::FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Small,
            egui::FontId::new(MIN_UI_TEXT_SIZE, egui::FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Heading,
            egui::FontId::new(16.0, egui::FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Monospace,
            egui::FontId::new(MIN_UI_TEXT_SIZE, egui::FontFamily::Monospace),
        );
    });
}

/// Encapsulate a visual Frame's member nodes and notes into a reusable `GraphDefinition`
/// and `graph` node, auto-wiring boundary cables through `groupinput`/`groupoutput`
/// in one atomic undoable transaction.
fn convert_frame_to_graph_commands(
    document: &GraphDocument,
    frame: &nodecraft_session::NodeGroup,
    definition_ids: &BTreeSet<String>,
    definition_names: &BTreeSet<String>,
) -> Result<(String, Vec<Command>), String> {
    let member_set: HashSet<&str> = frame.nodes.iter().map(String::as_str).collect();
    let members: Vec<&GraphNode> =
        document.nodes.iter().filter(|n| member_set.contains(n.id.as_str())).collect();
    if members.is_empty() {
        return Err("Frame has no nodes to convert.".to_owned());
    }
    let mut used_node_ids: HashSet<String> = document.nodes.iter().map(|n| n.id.clone()).collect();
    let graph_id = unique_node_id("graph", &mut used_node_ids);
    let def_id = unique_graph_definition_id(&format!("{graph_id}_definition"), definition_ids);
    let desired_name = frame.name.trim();
    let def_name = if !desired_name.is_empty() && !definition_names.contains(desired_name) {
        desired_name.to_owned()
    } else {
        unique_graph_definition_name(definition_names)
    };

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let (mut sum_x, mut sum_y) = (0.0, 0.0);
    for m in &members {
        min_x = min_x.min(m.x);
        min_y = min_y.min(m.y);
        max_y = max_y.max(m.y);
        sum_x += m.x;
        sum_y += m.y;
    }
    // The ports go above and below the notes as well, which would hide them.
    let notes: Vec<nodecraft_session::CanvasNote> =
        document.notes.iter().filter(|note| frame.notes.contains(&note.id)).cloned().collect();
    for note in &notes {
        let card = nodecraft_node_canvas::canvas::note_bounds(note);
        min_y = min_y.min(f64::from(card.min.y));
        max_y = max_y.max(f64::from(card.max.y - NODE_HEIGHT));
    }
    let avg_x = sum_x / members.len() as f64;
    let avg_y = sum_y / members.len() as f64;

    let mut internal_connections = Vec::new();
    let mut inputs: Vec<String> = Vec::new();
    let mut outputs: Vec<String> = Vec::new();
    let mut input_map: HashMap<(String, String), String> = HashMap::new();
    let mut output_map: HashMap<(String, String), String> = HashMap::new();
    let mut external_connects: Vec<Command> = Vec::new();

    let alloc_port = |ports: &mut Vec<String>, hint: &str| -> String {
        let base = if hint.trim().is_empty() { "shape" } else { hint.trim() };
        if !ports.iter().any(|p| p == base) {
            ports.push(base.to_owned());
            return base.to_owned();
        }
        let mut n = 2usize;
        loop {
            let candidate = format!("{base}{n}");
            if !ports.iter().any(|p| p == &candidate) {
                ports.push(candidate.clone());
                return candidate;
            }
            n += 1;
        }
    };

    for link in &document.connections {
        let from_in = member_set.contains(link.from.as_str());
        let to_in = member_set.contains(link.to.as_str());
        match (from_in, to_in) {
            (true, true) => internal_connections.push(link.clone()),
            (false, true) => {
                let key = (link.from.clone(), link.out.clone());
                let port = match input_map.get(&key) {
                    Some(existing) => existing.clone(),
                    None => {
                        if inputs.len() >= nodecraft_session::groups::MAX_GRAPH_PORTS {
                            return Err(format!(
                                "Frame has more than {} incoming boundary connections.",
                                nodecraft_session::groups::MAX_GRAPH_PORTS
                            ));
                        }
                        let name = alloc_port(&mut inputs, &link.input);
                        input_map.insert(key, name.clone());
                        external_connects.push(Command::Connect {
                            from: link.from.clone(),
                            to: graph_id.clone(),
                            input: name.clone(),
                            out: link.out.clone(),
                        });
                        name
                    }
                };
                internal_connections.push(GraphConnection {
                    from: "in".into(),
                    to: link.to.clone(),
                    input: link.input.clone(),
                    out: port,
                });
            }
            (true, false) => {
                let key = (link.from.clone(), link.out.clone());
                let port = match output_map.get(&key) {
                    Some(existing) => existing.clone(),
                    None => {
                        if outputs.len() >= nodecraft_session::groups::MAX_GRAPH_PORTS {
                            return Err(format!(
                                "Frame has more than {} outgoing boundary connections.",
                                nodecraft_session::groups::MAX_GRAPH_PORTS
                            ));
                        }
                        let name = alloc_port(&mut outputs, &link.out);
                        output_map.insert(key, name.clone());
                        internal_connections.push(GraphConnection {
                            from: link.from.clone(),
                            to: "out".into(),
                            input: name.clone(),
                            out: link.out.clone(),
                        });
                        name
                    }
                };
                external_connects.push(Command::Connect {
                    from: graph_id.clone(),
                    to: link.to.clone(),
                    input: link.input.clone(),
                    out: port,
                });
            }
            (false, false) => {}
        }
    }

    // If no outgoing boundary cables exist, expose a leaf member's output so the Graph has an output port.
    if outputs.is_empty() {
        let internal_sources: HashSet<&str> =
            internal_connections.iter().map(|c| c.from.as_str()).collect();
        let leaf = members
            .iter()
            .rev()
            .find(|m| !internal_sources.contains(m.id.as_str()))
            .or_else(|| members.last())
            .copied();
        if let Some(leaf) = leaf {
            let port = alloc_port(&mut outputs, "shape");
            internal_connections.push(GraphConnection {
                from: leaf.id.clone(),
                to: "out".into(),
                input: port,
                out: "shape".into(),
            });
        }
    }

    let mut def_nodes: Vec<GraphNode> = members.iter().map(|m| (*m).clone()).collect();
    def_nodes.push(GraphNode {
        expressions: Default::default(),
        id: "in".into(),
        node_type: "groupinput".into(),
        values: serde_json::json!({ "ports": inputs }),
        suppressed: false,
        x: min_x,
        y: min_y - 140.0,
    });
    def_nodes.push(GraphNode {
        expressions: Default::default(),
        id: "out".into(),
        node_type: "groupoutput".into(),
        values: serde_json::json!({ "ports": outputs }),
        suppressed: false,
        x: min_x,
        y: max_y + 140.0,
    });

    let remove_notes = notes.iter().map(|note| Command::RemoveNote { id: note.id.clone() });
    let remove_notes: Vec<Command> = remove_notes.collect();
    let definition = nodecraft_session::GraphDefinition {
        id: def_id.clone(),
        name: def_name.clone(),
        kind: "graph".to_owned(),
        interface: nodecraft_session::GraphInterface {
            inputs: inputs.clone(),
            outputs: outputs.clone(),
        },
        nodes: def_nodes,
        connections: internal_connections,
        groups: Vec::new(),
        notes,
    };
    let graph_node = GraphNode {
        expressions: Default::default(),
        id: graph_id.clone(),
        node_type: "graph".into(),
        values: serde_json::json!({
            "definition": def_id,
            "name": def_name,
            "inputs": inputs,
            "outputs": outputs,
        }),
        suppressed: false,
        x: avg_x,
        y: avg_y,
    };

    let mut commands = Vec::new();
    commands.push(Command::AddDefinition { definition });
    commands.push(Command::AddNode { node: graph_node });
    for m in &members {
        commands.push(Command::RemoveNode { id: m.id.clone() });
    }
    commands.extend(remove_notes);
    commands.extend(external_connects);
    commands.push(Command::RemoveGroup { id: frame.id.clone() });
    Ok((graph_id, commands))
}

#[cfg(test)]
mod tests {
    use super::settings::{AppSettings, ConfigPlatform, config_dir_for};
    use super::*;
    use serde_json::{Value, json};

    mod measured_values;
    mod notes;

    #[test]
    fn convert_frame_to_graph_rewires_boundaries_and_is_undoable() {
        let mut doc = GraphDocument::new("frame-to-graph");
        for (id, node_type, x, y) in [
            ("src", "solid", 0.0, 0.0),
            ("a", "translate", 100.0, 100.0),
            ("b", "scale", 100.0, 220.0),
            ("dst", "combine", 100.0, 360.0),
        ] {
            doc.nodes.push(GraphNode {
                expressions: Default::default(),
                id: id.into(),
                node_type: node_type.into(),
                values: json!({}),
                suppressed: false,
                x,
                y,
            });
        }
        doc.connections.push(GraphConnection {
            from: "src".into(),
            to: "a".into(),
            input: "shape".into(),
            out: "shape".into(),
        });
        doc.connections.push(GraphConnection {
            from: "a".into(),
            to: "b".into(),
            input: "shape".into(),
            out: "shape".into(),
        });
        doc.connections.push(GraphConnection {
            from: "b".into(),
            to: "dst".into(),
            input: "shape".into(),
            out: "shape".into(),
        });
        let frame = nodecraft_session::NodeGroup {
            id: "frame-1".into(),
            name: "Transform Stage".into(),
            color: "#3b82f6".into(),
            nodes: vec!["a".into(), "b".into()],
            notes: Vec::new(),
            x: 0.0,
            y: 0.0,
            width: 260.0,
            height: 180.0,
        };
        doc.groups.push(frame.clone());

        let mut session = Session::new(doc);
        let (graph_id, commands) = convert_frame_to_graph_commands(
            session.document(),
            &frame,
            &BTreeSet::new(),
            &BTreeSet::new(),
        )
        .expect("convert frame");
        session.apply_commands(&commands).expect("apply convert");

        // Member nodes and frame replaced by one Graph node + one GraphDefinition.
        assert!(session.document().groups.is_empty());
        assert_eq!(session.document().definitions.len(), 1);
        assert_eq!(session.document().definitions[0].name, "Transform Stage");
        assert!(
            session.document().nodes.iter().any(|n| n.id == graph_id && n.node_type == "graph")
        );
        assert!(!session.document().nodes.iter().any(|n| n.id == "a" || n.id == "b"));
        // External boundary wires reconnected through the new Graph node.
        assert!(session.document().connections.iter().any(|c| c.from == "src" && c.to == graph_id));
        assert!(session.document().connections.iter().any(|c| c.from == graph_id && c.to == "dst"));

        // Undo restores the exact Frame and original nodes/cables.
        session.undo().expect("undo convert");
        assert_eq!(session.document().groups.len(), 1);
        assert!(session.document().definitions.is_empty());
        assert!(session.document().nodes.iter().any(|n| n.id == "a"));
        assert!(session.document().nodes.iter().any(|n| n.id == "b"));
    }

    #[test]
    fn visible_datums_show_only_for_selected_or_downstream_nodes() {
        let mut document = GraphDocument::new("test");
        for (id, node_type) in
            [("p1", "plane"), ("p2", "plane"), ("s1", "sketch"), ("e1", "extrude")]
        {
            document.nodes.push(GraphNode {
                expressions: Default::default(),
                id: id.to_owned(),
                node_type: node_type.to_owned(),
                values: json!({}),
                suppressed: false,
                x: 0.0,
                y: 0.0,
            });
        }
        document.connections.push(nodecraft_session::GraphConnection {
            from: "p1".into(),
            out: "plane".into(),
            to: "s1".into(),
            input: "plane".into(),
        });
        document.connections.push(nodecraft_session::GraphConnection {
            from: "s1".into(),
            out: "sketch".into(),
            to: "e1".into(),
            input: "profile".into(),
        });

        let datum1 =
            nodecraft_exact::Datum::Plane(nodecraft_exact::DatumPlane::world("xy", 10.0).unwrap());
        let datum2 =
            nodecraft_exact::Datum::Plane(nodecraft_exact::DatumPlane::world("xy", 20.0).unwrap());
        let mut parts = std::collections::BTreeMap::new();
        parts.insert(
            "p1".to_owned(),
            nodecraft_exact::ExactPart {
                bodies: Vec::new(),
                datums: vec![datum1],
                physics: None,
                optics: None,
            },
        );
        parts.insert(
            "p2".to_owned(),
            nodecraft_exact::ExactPart {
                bodies: Vec::new(),
                datums: vec![datum2],
                physics: None,
                optics: None,
            },
        );

        // Nothing selected, unrelated breakpoint -> no datums shown.
        let none = HashSet::new();
        assert!(visible_datums_for_selection(&document, &parts, &none, Some("e1")).is_empty());

        // Selecting p1 shows only p1.
        let sel_p1 = HashSet::from(["p1".to_owned()]);
        assert_eq!(
            visible_datums_for_selection(&document, &parts, &sel_p1, Some("e1")),
            vec![datum1]
        );

        // Selecting direct downstream consumer s1 shows p1, not p2.
        let sel_s1 = HashSet::from(["s1".to_owned()]);
        assert_eq!(
            visible_datums_for_selection(&document, &parts, &sel_s1, Some("e1")),
            vec![datum1]
        );

        // Breakpointing p2 directly shows p2.
        assert_eq!(
            visible_datums_for_selection(&document, &parts, &none, Some("p2")),
            vec![datum2]
        );
    }

    #[test]
    fn visible_curves_for_selection_shows_selected_spline_and_breakpoint() {
        let mut node_curves = std::collections::BTreeMap::new();
        let c1 = vec![[0.0, 0.0, 0.0], [10.0, 5.0, 2.0]];
        let c2 = vec![[0.0, 10.0, 0.0], [10.0, 15.0, 4.0]];
        node_curves.insert("spline1".to_owned(), vec![c1.clone()]);
        node_curves.insert("spline2".to_owned(), vec![c2.clone()]);

        let none = HashSet::new();
        assert!(
            visible_curves_for_selection(&node_curves, &none, Some("combine"), None).is_empty()
        );

        let sel_1 = HashSet::from(["spline1".to_owned()]);
        assert_eq!(
            visible_curves_for_selection(&node_curves, &sel_1, Some("combine"), None),
            vec![c1.clone()]
        );

        let sel_both = HashSet::from(["spline1".to_owned(), "spline2".to_owned()]);
        assert_eq!(
            visible_curves_for_selection(&node_curves, &sel_both, Some("combine"), None),
            vec![c1, c2.clone()]
        );

        assert_eq!(
            visible_curves_for_selection(&node_curves, &sel_both, Some("combine"), Some("spline1")),
            vec![c2.clone()]
        );

        assert_eq!(
            visible_curves_for_selection(&node_curves, &none, Some("spline2"), None),
            vec![c2]
        );
    }

    #[test]
    fn tab_drag_reorders_and_preserves_active_tab() {
        assert_eq!(reorder_tab_index(4, 0, 3, 0), Some((2, 2)));
        assert_eq!(reorder_tab_index(4, 3, 0, 1), Some((0, 2)));
        assert_eq!(reorder_tab_index(4, 1, 4, 1), Some((3, 3)));
        assert_eq!(reorder_tab_index(4, 1, 3, 0), Some((2, 0)));
        assert_eq!(reorder_tab_index(4, 2, 2, 2), None);
        assert_eq!(reorder_tab_index(4, 9, 0, 0), None);
    }

    #[test]
    fn saving_a_copy_writes_the_recorded_bytes_and_stores_its_path() {
        use nodecraft_engine::import_io;
        let directory =
            std::env::temp_dir().join(format!("sn-nodecraft-save-copy-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("temp dir");
        let record =
            import_io::ingest_record("bracket.step", b"embedded bracket bytes").expect("record");
        let destination = directory.join("bracket copy.step");
        import_io::save_ingest_copy(&record, &destination).expect("save copy");
        let saved = std::fs::read(&destination).expect("read saved copy");
        assert_eq!(import_io::content_hash(&saved), record.content_hash);

        let node = GraphNode {
            expressions: Default::default(),
            id: "import".into(),
            node_type: "stepimporter".into(),
            values: json!({ "path": "missing/bracket.step", "pathMode": "relative" }),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let mut values = node.values.clone();
        for command in import_path_commands(&node, &destination, Some(&directory)) {
            if let Command::SetValue { field, value, .. } = command {
                values.as_object_mut().expect("node values are an object").insert(field, value);
            }
        }
        assert_eq!(values["path"], json!("bracket copy.step"));
        assert_eq!(values["pathWarning"], json!(""));
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn removing_a_graph_instance_cascades_unreferenced_definitions() {
        let node = |id: &str, node_type: &str, definition: Option<&str>| GraphNode {
            expressions: Default::default(),
            id: id.into(),
            node_type: node_type.into(),
            values: definition.map_or_else(|| json!({}), |id| json!({"definition": id})),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let def = |id: &str, body: Vec<GraphNode>| nodecraft_session::GraphDefinition {
            id: id.into(),
            name: id.into(),
            kind: "graph".into(),
            interface: nodecraft_session::GraphInterface::default(),
            nodes: body,
            connections: Vec::new(),
            groups: Vec::new(),
            notes: Vec::new(),
        };
        let mut document = GraphDocument::new("cascade");
        document.nodes.push(node("g1", "graph", Some("g1")));
        document.definitions.push(def("g1", vec![node("g2", "graph", Some("g2"))]));
        document.definitions.push(def("g2", vec![node("g3", "graph", Some("g3"))]));
        document.definitions.push(def("g3", Vec::new()));
        let removed: HashSet<String> = ["g1".to_owned()].into_iter().collect();
        let cascade = cascade_removed_definitions(&document, &removed);
        assert_eq!(cascade.into_iter().collect::<Vec<_>>(), vec!["g1", "g2", "g3"]);

        let mut shared = document.clone();
        shared.definitions.push(def("g2_shared", vec![node("shared_g3", "graph", Some("g3"))]));
        let cascade = cascade_removed_definitions(&shared, &removed);
        assert!(cascade.contains("g1"));
        assert!(cascade.contains("g2"));
        assert!(!cascade.contains("g3"), "g3 still has another reference");
    }

    #[test]
    fn body_targets_map_to_the_instance_flat_path() {
        let node = |id: &str, node_type: &str| GraphNode {
            expressions: Default::default(),
            id: id.into(),
            node_type: node_type.into(),
            values: json!({}),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let body = GraphDocument {
            schema_version: 1,
            id: "g1::graph".into(),
            root: nodecraft_session::GraphDefinition {
                id: "g1".into(),
                name: "G1".into(),
                kind: "graph".into(),
                interface: nodecraft_session::GraphInterface::default(),
                nodes: vec![
                    node("in", "groupinput"),
                    node("solid", "solid"),
                    node("out", "groupoutput"),
                ],
                connections: Vec::new(),
                groups: Vec::new(),
                notes: Vec::new(),
            },
            definitions: Vec::new(),
            ingested_sources: Vec::new(),
        };
        let binding = EvalBinding {
            source_document_id: "root".into(),
            instance_path: vec!["g1".into(), "g2".into()],
            prefix: "g1::g2".into(),
            document: GraphDocument::new("root"),
            body: body.clone(),
        };
        assert_eq!(map_body_id_to_eval(&binding, "solid").as_deref(), Some("g1::g2::solid"));
        assert_eq!(map_body_id_to_eval(&binding, "out").as_deref(), Some("g1::g2"));
        assert_eq!(map_body_id_to_eval(&binding, "in"), None);
        assert_eq!(map_eval_id_to_body(&binding, "g1::g2::solid").as_deref(), Some("solid"));
        assert_eq!(map_eval_id_to_body(&binding, "g1::g2").as_deref(), Some("out"));

        let mut root = GraphDocument::new("root");
        root.nodes.push(node("solid", "solid"));
        root.nodes.push(node("graph", "graph"));
        root.connections.push(GraphConnection {
            from: "solid".into(),
            to: "graph".into(),
            input: "shape".into(),
            out: "shape".into(),
        });
        let input_binding = EvalBinding {
            source_document_id: "root".into(),
            instance_path: vec!["graph".into()],
            prefix: "graph".into(),
            document: root,
            body,
        };
        assert_eq!(map_body_id_to_eval(&input_binding, "in").as_deref(), Some("solid"));
        assert_eq!(map_eval_id_to_body(&input_binding, "solid").as_deref(), Some("in"));
    }

    #[test]
    fn target_closure_handles_large_chains_linearly() {
        let mut document = GraphDocument::new("chain");
        for index in 0..5_000 {
            document.nodes.push(GraphNode {
                expressions: Default::default(),
                id: format!("n{index}"),
                node_type: "boolean".into(),
                values: json!({}),
                suppressed: false,
                x: 0.0,
                y: 0.0,
            });
            if index > 0 {
                document.connections.push(GraphConnection {
                    from: format!("n{}", index - 1),
                    to: format!("n{index}"),
                    input: "shape".into(),
                    out: "shape".into(),
                });
            }
        }
        let closure = target_closure(&document, "n4999");
        assert_eq!(closure.len(), 5_000);
        assert!(closure.contains("n0"));
    }

    #[test]
    fn layout_only_commands_do_not_trigger_engine_updates() {
        assert!(commands_are_layout_only(&[Command::SetPosition {
            node: "a".into(),
            x: 1.0,
            y: 2.0
        }]));
        assert!(!commands_are_layout_only(&[
            Command::SetPosition { node: "a".into(), x: 1.0, y: 2.0 },
            Command::SetValue {
                node: "a".into(),
                field: "length".into(),
                value: serde_json::json!(2.0)
            },
        ]));
        assert!(commands_are_layout_only(&[Command::RemoveGroup { id: "frame-1".into() }]));
        assert!(!commands_are_layout_only(&[]));
    }

    #[test]
    fn graph_port_counts_commit_and_survive_the_session() {
        let graph = GraphNode {
            expressions: Default::default(),
            id: "g".into(),
            node_type: "group".into(),
            values: json!({
                "name": "Rounded Box",
                "nodes": [
                    {"id":"in","type":"groupinput","values":{"port":"shape"},"suppressed":false,"x":-120.0,"y":0.0},
                    {"id":"out","type":"groupoutput","values":{"port":"shape"},"suppressed":false,"x":120.0,"y":0.0}
                ],
                "connections": [{"from":"in","to":"out","in":"shape","out":"shape"}],
                "inputs": [{"port":"shape","node":"in"}],
                "outputs": [{"port":"shape","node":"out"}]
            }),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let mut document = GraphDocument::new("graph-ports");
        document.nodes.push(graph.clone());
        let mut session = Session::new(document);
        let commands = graph_port_commands("g", &graph, &session.document().connections, 3, 2)
            .expect("port commands");
        session.apply_commands(&commands).expect("apply");
        let node = session.document().nodes.iter().find(|node| node.id == "g").expect("graph");
        let payload = read_group(node).expect("graph payload");
        assert_eq!(payload.inputs.len(), 3);
        assert_eq!(payload.outputs.len(), 2);
        assert_eq!(payload.name, "Rounded Box");
        assert_eq!(payload.inputs[2].port, "shape3");
        assert_eq!(payload.outputs[1].port, "shape2");
        assert_eq!(
            payload
                .nodes
                .iter()
                .find(|node| node.node_type == "groupinput")
                .unwrap()
                .values["ports"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
    }

    #[test]
    fn nested_graph_identity_skips_definitions_in_the_parent_document() {
        let ids: BTreeSet<String> =
            ["graph_definition", "graph_definition2"].into_iter().map(str::to_owned).collect();
        assert_eq!(unique_graph_definition_id("graph_definition", &ids), "graph_definition3");
        let names: BTreeSet<String> = ["Graph", "Graph 2"].into_iter().map(str::to_owned).collect();
        assert_eq!(unique_graph_definition_name(&names), "Graph 3");
    }

    #[test]
    fn new_graph_interface_starts_in_a_vertical_column() {
        let workspace = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1000.0, 900.0));
        let ((in_x, in_y), (out_x, out_y)) = NodeCraftApp::new_graph_port_positions(workspace);
        assert_eq!(in_x, 0.0);
        assert_eq!(out_x, 0.0);
        assert_eq!(in_x, out_x, "no horizontal offset between the markers");
        assert!(in_y < 0.0);
        assert!(out_y > 0.0);
        assert!(out_y - in_y >= 380.0, "markers span the available height");
    }

    #[test]
    fn definition_port_commands_update_nested_instances_and_drop_removed_wires() {
        let node = |id: &str, node_type: &str, values: Value| GraphNode {
            expressions: Default::default(),
            id: id.into(),
            node_type: node_type.into(),
            values,
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let definition = nodecraft_session::GraphDefinition {
            id: "feature".into(),
            name: "Feature".into(),
            kind: "graph".into(),
            interface: nodecraft_session::GraphInterface {
                inputs: vec!["shape".into(), "shape2".into()],
                outputs: vec!["shape".into()],
            },
            nodes: vec![
                node("in", "groupinput", json!({"ports":["shape", "shape2"]})),
                node("out", "groupoutput", json!({"ports":["shape"]})),
            ],
            connections: vec![GraphConnection {
                from: "in".into(),
                to: "out".into(),
                input: "shape".into(),
                out: "shape".into(),
            }],
            groups: Vec::new(),
            notes: Vec::new(),
        };
        let mut document = GraphDocument::new("definition-ports");
        document.definitions.push(definition.clone());
        document.nodes.push(node(
            "g",
            "graph",
            json!({"definition":"feature","inputs":["shape","shape2"],"outputs":["shape"]}),
        ));
        document.nodes.push(node("src", "solid", json!({"primitiveType":"box"})));
        document.connections.push(GraphConnection {
            from: "src".into(),
            to: "g".into(),
            input: "shape2".into(),
            out: "shape".into(),
        });
        document.definitions.push(nodecraft_session::GraphDefinition {
            id: "outer".into(),
            name: "Outer".into(),
            kind: "graph".into(),
            interface: nodecraft_session::GraphInterface::default(),
            nodes: vec![
                node(
                    "nested",
                    "graph",
                    json!({"definition":"feature","inputs":["shape","shape2"],"outputs":["shape"]}),
                ),
                node("inner_src", "solid", json!({"primitiveType":"box"})),
            ],
            connections: vec![GraphConnection {
                from: "inner_src".into(),
                to: "nested".into(),
                input: "shape2".into(),
                out: "shape".into(),
            }],
            groups: Vec::new(),
            notes: Vec::new(),
        });
        let (commands, refreshed) =
            definition_port_commands(&document, "feature", 1, 1).expect("commands");
        assert_eq!(refreshed[0].interface.inputs, vec!["shape"]);
        let outer =
            refreshed.iter().find(|definition| definition.id == "outer").expect("outer refreshed");
        assert!(outer.connections.is_empty());
        let mut session = Session::new(document);
        session.apply_commands(&commands).expect("apply");
        assert!(session.document().connections.is_empty());
        let outer = session.document().definition("outer").expect("outer");
        assert!(outer.connections.is_empty());
        assert_eq!(
            outer.nodes.iter().find(|node| node.id == "nested").unwrap().values["inputs"],
            json!(["shape"])
        );
        session.undo().expect("undo").expect("change");
        assert_eq!(session.document().definition("feature").unwrap().interface.inputs.len(), 2);
        assert_eq!(session.document().connections.len(), 1);
    }

    #[test]
    fn root_interface_commands_resize_markers_and_drop_removed_wires() {
        let node = |id: &str, node_type: &str, values: Value| GraphNode {
            expressions: Default::default(),
            id: id.into(),
            node_type: node_type.into(),
            values,
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let mut document = GraphDocument::new("root-interface");
        document.root.interface = nodecraft_session::GraphInterface {
            inputs: vec!["shape".into(), "shape2".into()],
            outputs: vec!["shape".into()],
        };
        document.root.nodes = vec![
            node("in", "groupinput", json!({"ports":["shape", "shape2"]})),
            node("box", "solid", json!({"primitiveType":"box"})),
            node("out", "groupoutput", json!({"ports":["shape"]})),
        ];
        document.root.connections = vec![
            GraphConnection {
                from: "in".into(),
                to: "box".into(),
                input: "shape".into(),
                out: "shape2".into(),
            },
            GraphConnection {
                from: "box".into(),
                to: "out".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
        ];
        let commands = root_interface_commands(&document, Some(1), None).expect("commands");
        let mut session = Session::new(document);
        session.apply_commands(&commands).expect("apply");
        assert_eq!(session.document().root.interface.inputs, vec!["shape"]);
        assert_eq!(session.document().connections.len(), 1);
        assert_eq!(session.document().connections[0].from, "box");
        session.undo().expect("undo").expect("change");
        assert_eq!(session.document().root.interface.inputs.len(), 2);
        assert_eq!(session.document().connections.len(), 2);
    }

    fn exact_key(generation: u64, revision: u64, target: Option<String>) -> evaluation::ExactKey {
        evaluation::ExactKey::new(
            generation,
            "untitled-1".to_owned(),
            revision,
            target,
            None,
            None,
            None,
            false,
            false,
            &Default::default(),
            &Default::default(),
        )
    }

    #[test]
    fn replaced_sessions_get_a_new_evaluation_identity() {
        let first = exact_key(1, 0, Some("extrude".to_owned()));
        let replacement = exact_key(2, 0, Some("extrude".to_owned()));
        assert_ne!(first, replacement, "a replaced session must not reuse the old result");
    }

    #[test]
    fn exact_cache_keeps_other_targets_and_edits_invalidate() {
        let mut cache = evaluation::ExactCache::default();
        let u34 = exact_key(1, 5, Some("u34".to_owned()));
        let u10 = exact_key(1, 5, Some("u10".to_owned()));
        let edited_u34 = exact_key(1, 6, Some("u34".to_owned()));
        let evaluation = |target: &str, ms: f64| engine_bridge::Evaluation {
            target: target.to_owned(),
            node_errors: Default::default(),
            node_warnings: Default::default(),
            node_reports: Default::default(),
            error: None,
            elapsed_ms: ms,
            kernel_ms: ms,
            cache_hits: 0,
            cache_misses: 0,
            brep_hits: 0,
            part_hits: 0,
            exact_parts: Default::default(),
            node_curves: Default::default(),
            proof_generation: 0,
        };
        cache.insert(u34.clone(), evaluation("u34", 58.0));
        cache.insert(u10.clone(), evaluation("u10", 17.0));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get(&u34).expect("u34 retained").elapsed_ms, 58.0);
        assert_eq!(cache.get(&u10).expect("u10 retained").elapsed_ms, 17.0);
        assert!(cache.get(&edited_u34).is_none(), "an edit must miss the old content");
    }

    #[test]
    fn selection_outside_the_viewed_closure_is_validation_only() {
        let closure: HashSet<String> = ["u10", "crt0"].into_iter().map(str::to_owned).collect();
        let selected = vec!["u10".to_owned(), "u30".to_owned()];
        assert_eq!(
            evaluation::validation_targets_outside(&selected, &closure),
            vec!["u30".to_owned()],
            "a selected node inside the viewed closure is not a validation target"
        );
    }

    #[test]
    fn validation_diagnostics_only_merge_while_selected() {
        let mut base_errors = std::collections::BTreeMap::new();
        base_errors.insert("u10".to_owned(), "displayed failure".to_owned());
        let base_warnings = std::collections::BTreeMap::new();
        let mut results = std::collections::HashMap::new();
        results.insert(
            "u30".to_owned(),
            evaluation::ValidationDiagnostics {
                errors: [("u30".to_owned(), "cold union refused".to_owned())].into_iter().collect(),
                warnings: Default::default(),
            },
        );
        let (errors, _) = evaluation::merge_diagnostics(
            &base_errors,
            &base_warnings,
            &["u30".to_owned()],
            &results,
        );
        assert_eq!(errors.get("u10").map(String::as_str), Some("displayed failure"));
        assert_eq!(errors.get("u30").map(String::as_str), Some("cold union refused"));
        let (after, _) = evaluation::merge_diagnostics(&base_errors, &base_warnings, &[], &results);
        assert!(!after.contains_key("u30"), "deselecting the target must drop its validation glow");
    }

    #[test]
    fn display_quality_is_not_part_of_exact_identity() {
        // A quality tier only changes the display request. Two exact keys for
        // the same content are identical, so a tier change hits the exact map
        // instead of starting an EvalJob.
        let before = exact_key(1, 5, Some("u10".to_owned()));
        let after = exact_key(1, 5, Some("u10".to_owned()));
        assert_eq!(before, after);
    }

    #[test]
    fn suppression_toggle_flips_the_session_flag_through_the_shared_command() {
        let document = legacy_document(json!({
            "nodes": [
                {"id": "t1", "type": "translate", "suppressed": false, "values": {}, "x": 0.0, "y": 0.0}
            ],
            "connections": []
        }));
        let mut session = Session::new(document);
        let before = session.revision();
        let command = suppression_toggle_command(&session.document().nodes[0]);
        assert!(matches!(
            command,
            Command::SetSuppressed { ref node, suppressed: true } if node == "t1"
        ));
        let change = session.apply_commands(&[command]).expect("apply suppression");
        assert!(change.changed);
        assert!(session.document().nodes[0].suppressed);
        assert!(session.revision() > before, "a suppression edit changes the exact identity");

        let command = suppression_toggle_command(&session.document().nodes[0]);
        assert!(matches!(
            command,
            Command::SetSuppressed { ref node, suppressed: false } if node == "t1"
        ));
        session.apply_commands(&[command]).expect("apply unsuppression");
        assert!(!session.document().nodes[0].suppressed);
    }

    fn translate_chain(translate_x: f64, suppressed: bool) -> GraphDocument {
        legacy_document(json!({
            "nodes": [
                {"id": "p", "type": "primitive", "values": {"primitiveType": "box", "length": 40, "width": 20, "height": 10}, "x": 0.0, "y": 0.0},
                {"id": "t1", "type": "translate", "suppressed": suppressed, "values": {"x": translate_x, "y": 0.0, "z": 0.0, "rx": 0.0, "ry": 0.0, "rz": 0.0, "space": "world"}, "x": 200.0, "y": 0.0},
                {"id": "t2", "type": "translate", "values": {"x": 0.0, "y": 30.0, "z": 0.0, "rx": 0.0, "ry": 0.0, "rz": 0.0, "space": "world"}, "x": 400.0, "y": 0.0}
            ],
            "connections": [
                {"from": "p", "to": "t1", "in": "shape", "out": "shape"},
                {"from": "t1", "to": "t2", "in": "shape", "out": "shape"}
            ]
        }))
    }

    fn eval_downstream(document: &GraphDocument, target: &str) -> engine_bridge::Evaluation {
        let (evaluation, _) = engine_bridge::evaluate_flat_exact(
            document,
            target.to_owned(),
            nodecraft_engine::EngineCache::new(),
            None,
            false,
            &HashSet::new(),
            None,
            None,
            &[],
            None,
            false,
        );
        evaluation.expect("downstream evaluation")
    }

    fn part_keys(part: &nodecraft_exact::ExactPart) -> Vec<nodecraft_exact::BodyKey> {
        part.bodies.iter().map(|body| body.key).collect()
    }

    fn part_transforms(part: &nodecraft_exact::ExactPart) -> Vec<nodecraft_exact::Affine3> {
        part.bodies.iter().map(|body| *body.placement.matrix()).collect()
    }

    fn submit_for_test(
        evaluation: &engine_bridge::Evaluation,
        worker: &nodecraft_display::service::DisplayWorker,
        next: &mut u64,
        installed: &mut Option<evaluation::DisplaySnapshot>,
        pending: &mut Option<(u64, String, bool, Instant)>,
        quality: &mut Option<(u64, u64, String, bool, Instant)>,
    ) -> bool {
        let snapshot = evaluation::build_display(evaluation, None, None, None);
        evaluation::submit_exact_snapshot(
            evaluation::DisplaySubmission {
                evaluation,
                feature_ghost: false,
                snapshot,
                run_exporters: false,
                quality: nodecraft_display::default_quality(),
                body_quality: BTreeMap::new(),
                body_priority: Vec::new(),
            },
            worker,
            next,
            installed,
            pending,
            quality,
        )
    }

    #[test]
    fn unsuppressing_a_translate_hands_the_new_downstream_placement_to_display() {
        let suppressed = eval_downstream(&translate_chain(60.0, true), "t2");
        let active = eval_downstream(&translate_chain(60.0, false), "t2");
        let suppressed_part = suppressed.exact_parts.get("t2").expect("suppressed part");
        let active_part = active.exact_parts.get("t2").expect("active part");
        assert_eq!(
            part_keys(suppressed_part),
            part_keys(active_part),
            "placement-only changes keep the producing node's BodyKey",
        );
        assert_ne!(
            part_transforms(suppressed_part),
            part_transforms(active_part),
            "unsuppressing the translate changes the downstream placement",
        );

        let worker =
            nodecraft_display::service::DisplayWorker::start(8, || {}).expect("display worker");
        let mut next = 0;
        let mut installed = None;
        let mut pending = None;
        let mut quality = None;
        assert!(submit_for_test(
            &suppressed,
            &worker,
            &mut next,
            &mut installed,
            &mut pending,
            &mut quality
        ));
        let first = installed.as_ref().expect("first snapshot").id;
        assert!(submit_for_test(
            &active,
            &worker,
            &mut next,
            &mut installed,
            &mut pending,
            &mut quality
        ));
        let second = installed.as_ref().expect("second snapshot");
        assert!(second.id > first, "a newer snapshot must replace the older one");
        assert_eq!(second.id, pending.as_ref().expect("pending").0);
        assert_eq!(
            part_transforms(&second.snapshot.breakpoint["t2"]),
            part_transforms(active_part),
            "the submitted snapshot carries the translated placement",
        );

        // The worker's newest frame must be the unsuppressed snapshot. The
        // control toggle reaches this same submit_exact_snapshot path.
        let mut frame = None;
        for _ in 0..100 {
            frame = worker.latest_frame().filter(|frame| frame.revision == second.id);
            if frame.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let frame = frame.expect("published unsuppressed frame");
        assert_eq!(frame.snapshot_id, second.id);

        // The suppressed frame's display order is older no matter which request
        // sequence number the worker happened to give it, so it can never
        // replace the unsuppressed snapshot.
        let suppressed_order = evaluation::DisplayOrder { snapshot_id: first, revision: u64::MAX };
        let active_order = evaluation::DisplayOrder { snapshot_id: second.id, revision: second.id };
        assert!(suppressed_order.is_stale(Some(second.id)));
        assert!(!suppressed_order.supersedes(active_order));
        assert!(active_order.supersedes(suppressed_order));
    }

    fn test_lod_view() -> nodecraft_display::LodView {
        nodecraft_display::LodView {
            eye: [0.0, 0.0, 100.0],
            fov_y: 0.0,
            ortho_height: 50.0,
            viewport: [1100.0, 559.0],
            pixels_per_point: 2.0,
            error_px: 0.75,
        }
    }

    fn display_request(
        revision: u64,
        snapshot: std::sync::Arc<nodecraft_display::service::ExactSnapshot>,
        lod: &evaluation::LodRequest,
    ) -> nodecraft_display::service::DisplayRequest {
        nodecraft_display::service::DisplayRequest {
            revision,
            snapshot_id: revision,
            quality: lod.quality,
            body_quality: lod.body_quality.clone(),
            body_priority: lod.body_priority.clone(),
            feature_ghost: false,
            snapshot,
        }
    }

    fn planned_body(
        frame: &nodecraft_display::service::DisplayFrame,
        key: nodecraft_display::BodyKey,
    ) -> &nodecraft_display::PlanInstance {
        let body = nodecraft_display::body_instance_id(key, 0);
        frame
            .breakpoint
            .values()
            .flat_map(|part| part.plans.iter())
            .find(|plan| plan.body == body)
            .expect("body plan")
    }

    fn look_document(color: &str) -> GraphDocument {
        legacy_document(json!({
            "nodes": [
                {"id": "box", "type": "primitive",
                 "values": {"primitiveType": "box", "length": 40, "width": 20, "height": 10},
                 "x": 0.0, "y": 0.0},
                {"id": "look", "type": "look", "values": {"color": color},
                 "x": 200.0, "y": 0.0}
            ],
            "connections": [
                {"from": "box", "to": "look", "in": "shape", "out": "shape"}
            ]
        }))
    }

    /// A two-body Part: `a` and `b` are separate producing nodes combined into
    /// one Part, so each body has its own `BodyKey`.
    fn two_body_document(a_length: f64) -> GraphDocument {
        legacy_document(json!({
            "nodes": [
                {"id": "a", "type": "primitive",
                 "values": {"primitiveType": "box", "length": a_length, "width": 10, "height": 10},
                 "x": 0.0, "y": 0.0},
                {"id": "b", "type": "primitive",
                 "values": {"primitiveType": "box", "length": 10, "width": 10, "height": 10},
                 "x": 0.0, "y": 100.0},
                {"id": "moveb", "type": "translate", "values": {"x": 30.0},
                 "x": 200.0, "y": 100.0},
                {"id": "part", "type": "combine", "values": {},
                 "x": 400.0, "y": 0.0}
            ],
            "connections": [
                {"from": "a", "to": "part", "in": "shape", "out": "shape"},
                {"from": "b", "to": "moveb", "in": "shape", "out": "shape"},
                {"from": "moveb", "to": "part", "in": "shape", "out": "shape"}
            ]
        }))
    }

    fn one_body_document() -> GraphDocument {
        legacy_document(json!({
            "nodes": [
                {"id": "a", "type": "primitive",
                 "values": {"primitiveType": "box", "length": 10.0, "width": 10, "height": 10},
                 "x": 0.0, "y": 0.0},
                {"id": "part", "type": "combine", "values": {}, "x": 400.0, "y": 0.0}
            ],
            "connections": [
                {"from": "a", "to": "part", "in": "shape", "out": "shape"}
            ]
        }))
    }

    /// A colour edit is a new exact snapshot but not new geometry. It must keep
    /// the installed levels and bounds, request no preview tier, build no plan,
    /// and upload only the changed face colours.
    #[test]
    fn colour_edit_reuses_levels_plans_and_only_refreshes_colours() {
        let red = eval_downstream(&look_document("#ff0000"), "look");
        let blue = eval_downstream(&look_document("#0000ff"), "look");
        let red_part = red.exact_parts.get("look").expect("red part");
        let blue_part = blue.exact_parts.get("look").expect("blue part");
        assert_eq!(part_keys(red_part), part_keys(blue_part), "a Look keeps the source body plan",);
        let red = evaluation::build_display(&red, None, None, None);
        let blue = evaluation::build_display(&blue, None, None, None);

        let view = test_lod_view();
        let mut state = evaluation::LodState::default();
        let first = state.reconcile(&red, Some(view));
        let bounds_built = state.bounds_built;
        let second = state.reconcile(&blue, Some(view));

        assert_eq!(
            state.view,
            Some(view),
            "the exact submission installs the view, so no second quality request is needed",
        );
        assert_eq!(
            state.levels, first.body_quality,
            "a colour edit must not reset or re-choose a level",
        );
        assert_eq!(second.body_quality, first.body_quality);
        assert_eq!(state.bounds_built, bounds_built, "a colour edit must reuse the placed bounds",);
        assert_eq!(first.quality, nodecraft_display::default_quality());
        assert!(
            first
                .body_quality
                .values()
                .chain(second.body_quality.values())
                .all(|quality| matches!(quality, nodecraft_display::DisplayQuality::Full(_))),
            "the interactive path must not request a preview level",
        );

        let mut service = nodecraft_display::service::DisplayService::new(16);
        let first_frame = service
            .plan(&display_request(1, std::sync::Arc::clone(&red), &first))
            .expect("first frame");
        let cached = service.cache.len();
        let hits = service.cache.hits();
        let second_frame = service.plan(&display_request(2, blue, &second)).expect("colour frame");

        assert_eq!(service.cache.len(), cached, "no plan may be built for a colour edit");
        assert!(service.cache.hits() > hits, "the colour edit must reuse the cached plans");
        let key = part_keys(red_part)[0];
        let before = planned_body(&first_frame, key);
        let after = planned_body(&second_frame, key);
        assert!(
            std::sync::Arc::ptr_eq(&before.plan, &after.plan),
            "the same plan must be uploaded again, not rebuilt",
        );
        assert_ne!(
            before.face_colors, after.face_colors,
            "the colour table is the only display data that changes",
        );
    }

    /// A geometry edit changes the edited body's content key. Only that body is
    /// planned, and it is planned directly at its screen-space level on the
    /// first submission; the untouched body keeps its level and plan.
    #[test]
    fn geometry_edit_plans_only_the_changed_body_at_its_screen_level() {
        let before = eval_downstream(&two_body_document(10.0), "part");
        let after = eval_downstream(&two_body_document(20.0), "part");
        let before_part = before.exact_parts.get("part").expect("before part");
        let after_part = after.exact_parts.get("part").expect("after part");
        let before_keys = part_keys(before_part);
        let after_keys = part_keys(after_part);
        assert_eq!(before_keys.len(), 2);
        assert_eq!(after_keys.len(), 2);
        let unchanged = after_keys
            .iter()
            .find(|key| before_keys.contains(key))
            .copied()
            .expect("the unedited body keeps its key");
        let changed_before = before_keys
            .iter()
            .find(|key| **key != unchanged)
            .copied()
            .expect("the edited body's old key");
        let changed_after = after_keys
            .iter()
            .find(|key| **key != unchanged)
            .copied()
            .expect("the edited body's new key");
        assert_ne!(changed_before, changed_after, "the edited body has new geometry");

        let before = evaluation::build_display(&before, None, None, None);
        let after = evaluation::build_display(&after, None, None, None);
        let view = test_lod_view();
        let mut state = evaluation::LodState::default();
        let first = state.reconcile(&before, Some(view));
        let unchanged_level = first.body_quality[&unchanged];
        let second = state.reconcile(&after, Some(view));

        assert_eq!(
            state.view,
            Some(view),
            "the edited snapshot is submitted at its levels, not previewed then re-requested",
        );
        assert!(!state.levels.contains_key(&changed_before), "the old key disappears");
        assert!(state.levels.contains_key(&changed_after), "the new key gets a level");
        assert_eq!(
            second.body_quality[&unchanged], unchanged_level,
            "the unedited body's level must not be recomputed",
        );
        let expected = {
            let body = after_part
                .bodies
                .iter()
                .find(|body| body.key == changed_after)
                .expect("edited body");
            let bounds =
                nodecraft_display::body_bounds(&body.brep).expect("bounds").placed(&body.placement);
            nodecraft_display::quality_for(
                bounds,
                nodecraft_display::LodCamera {
                    eye: view.eye,
                    fov_y: view.fov_y,
                    ortho_height: view.ortho_height,
                },
                nodecraft_display::ViewportSize {
                    width: view.viewport[0],
                    height: view.viewport[1],
                },
                view.pixels_per_point,
                nodecraft_display::LodParams::new(view.error_px),
            )
        };
        assert_eq!(
            second.body_quality[&changed_after], expected,
            "the edited body is chosen at its quality_for level before the first request",
        );

        let mut service = nodecraft_display::service::DisplayService::new(16);
        let first_frame = service.plan(&display_request(1, before, &first)).expect("before frame");
        let cached = service.cache.len();
        let hits = service.cache.hits();
        let second_frame = service.plan(&display_request(2, after, &second)).expect("after frame");
        assert_eq!(service.cache.len(), cached + 1, "only the edited body may be planned",);
        assert_eq!(service.cache.hits(), hits + 1, "the untouched body must reuse its plan",);
        assert!(
            std::sync::Arc::ptr_eq(
                &planned_body(&first_frame, unchanged).plan,
                &planned_body(&second_frame, unchanged).plan,
            ),
            "the untouched body's plan must be untouched",
        );
    }

    /// Moving one body changes only its placement. The local bounds belong to
    /// the body geometry, so every move reuses the one measurement and the
    /// display plan cache gains nothing for bounds.
    #[test]
    fn moving_a_body_reuses_one_local_bounds_measurement_and_plans_nothing() {
        let result = eval_downstream(&one_body_document(), "part");
        let snapshot = evaluation::build_display(&result, None, None, None);
        let view = test_lod_view();
        let mut state = evaluation::LodState::default();
        nodecraft_layers::plan_stats::reset();
        let first = state.reconcile(&snapshot, Some(view));
        assert_eq!(state.bounds_built, 1, "one body geometry is measured once");
        assert_eq!(
            nodecraft_layers::plan_stats::calls(),
            0,
            "measuring bounds must not tessellate the body",
        );
        let key = *first.body_quality.keys().next().expect("body level");

        let mut service = nodecraft_display::service::DisplayService::new(16);
        let first_frame = service
            .plan(&display_request(1, std::sync::Arc::clone(&snapshot), &first))
            .expect("first frame");
        let cached = service.cache.len();
        let hits = service.cache.hits();
        assert_eq!(first_frame.breakpoint["part"].plans.len(), 1);

        for step in 1..=8 {
            let moved = moved_snapshot(&snapshot, key, [f64::from(step) * 0.5, 0.0, 0.0]);
            nodecraft_layers::plan_stats::reset();
            let request = state.reconcile(&moved, Some(view));
            assert_eq!(
                state.bounds_built, 1,
                "move {step} must reuse the body's local bounds, not re-measure them",
            );
            assert_eq!(
                nodecraft_layers::plan_stats::calls(),
                0,
                "move {step} must do zero tessellation just to place the bounds",
            );
            let frame = service
                .plan(&display_request(step as u64 + 1, moved, &request))
                .expect("moved frame");
            assert_eq!(
                service.cache.len(),
                cached,
                "move {step} must reuse the display plan; bounds add no tessellation",
            );
            assert_eq!(frame.breakpoint["part"].plans.len(), 1);
        }
        assert!(service.cache.hits() >= hits + 8, "every moved frame is a plan-cache hit",);
    }

    /// Two instances of one shared body are one geometry identity: the local
    /// bound is measured once and placed separately for each instance.
    #[test]
    fn two_instances_of_one_shared_body_build_bounds_once() {
        let result = eval_downstream(&one_body_document(), "part");
        let snapshot = evaluation::build_display(&result, None, None, None);
        let part = snapshot.breakpoint.get("part").expect("part");
        let body = part.bodies[0].clone();
        let mut placed = (*snapshot).clone();
        placed.breakpoint.get_mut("part").expect("part").bodies = vec![
            body.clone().with_placement(nodecraft_exact::Placement::from(
                nodecraft_exact::DisplayTransform::Place {
                    offset: [0.0, 0.0, 0.0],
                    rotation: [0.0; 3],
                },
            )),
            body.with_placement(nodecraft_exact::Placement::from(
                nodecraft_exact::DisplayTransform::Place {
                    offset: [100.0, 0.0, 0.0],
                    rotation: [0.0; 3],
                },
            )),
        ];
        let placed = std::sync::Arc::new(placed);
        let mut state = evaluation::LodState::default();
        nodecraft_layers::plan_stats::reset();
        let request = state.reconcile(&placed, Some(test_lod_view()));
        assert_eq!(
            nodecraft_layers::plan_stats::calls(),
            0,
            "a shared body's bounds are measured without tessellation",
        );
        assert_eq!(
            state.bounds_built, 1,
            "one shared body geometry is measured once for every instance",
        );
        assert_eq!(request.body_quality.len(), 1, "instances share one body key");
    }

    fn moved_snapshot(
        snapshot: &std::sync::Arc<nodecraft_display::service::ExactSnapshot>,
        key: nodecraft_display::BodyKey,
        offset: [f64; 3],
    ) -> std::sync::Arc<nodecraft_display::service::ExactSnapshot> {
        let mut moved = (**snapshot).clone();
        for part in moved.breakpoint.values_mut() {
            for body in &mut part.bodies {
                if body.key == key {
                    body.placement = nodecraft_exact::Placement::from(
                        nodecraft_exact::DisplayTransform::Place { offset, rotation: [0.0; 3] },
                    );
                }
            }
        }
        std::sync::Arc::new(moved)
    }

    /// A fast zoom-out that stops is one view change, not many. The LOD state
    /// must settle to the same rung a slow multi-step zoom-out reaches instead
    /// of staying one rung too fine forever.
    #[test]
    fn fast_zoom_out_settles_levels_in_one_view_change() {
        let result = eval_downstream(&one_body_document(), "part");
        let display = evaluation::build_display(&result, None, None, None);
        let view = |ortho_height: f64| nodecraft_display::LodView {
            eye: [0.0, 0.0, 100.0],
            fov_y: 0.0,
            ortho_height,
            viewport: [1100.0, 559.0],
            pixels_per_point: 1.0,
            error_px: 0.75,
        };
        let close = view(20.0);
        // 8x zoom-out in one view change.
        let far = view(160.0);
        let finest = nodecraft_display::DisplayQuality::Full(nodecraft_display::LOD_LADDER[0]);

        let mut fast = evaluation::LodState::default();
        let first = fast.reconcile(&display, Some(close));
        let key = *first.body_quality.keys().next().expect("body level");
        fast.levels.insert(key, finest);

        let mut slow = evaluation::LodState::default();
        let _ = slow.reconcile(&display, Some(close));
        slow.levels.insert(key, finest);
        for step in 1..=64 {
            let t = f64::from(step) / 64.0;
            let ortho_height = 20.0 * (160.0_f64 / 20.0).powf(t);
            let _ = slow.levels_for_view(view(ortho_height));
        }
        let slow_level = slow.levels[&key];

        let fast_levels = fast.levels_for_view(far);
        let fast_level = fast_levels.body_quality[&key];
        assert_eq!(
            fast_level, slow_level,
            "one fast zoom-out must land on the slow zoom's settled rung"
        );
        assert_ne!(fast_level, finest, "the settled level must move coarser after an 8x zoom-out");
    }

    /// Reconciliation follows the snapshot's body set: a vanished body drops
    /// its level, and a new body gets a level on the first submission.
    #[test]
    fn vanished_body_drops_its_level_and_a_new_body_gets_one() {
        let two = eval_downstream(&two_body_document(10.0), "part");
        let two_part = two.exact_parts.get("part").expect("two-body part");
        let two_keys = part_keys(two_part);
        assert_eq!(two_keys.len(), 2);
        let one_part = one_body_document();
        let one = eval_downstream(&one_part, "part");
        let one_key = part_keys(one.exact_parts.get("part").expect("one-body part"))[0];
        let a_key = *two_keys
            .iter()
            .find(|key| **key == one_key)
            .expect("a keeps its key after b is removed");
        let b_key = *two_keys.iter().find(|key| **key != a_key).expect("b key");
        let two = evaluation::build_display(&two, None, None, None);
        let view = test_lod_view();
        let mut state = evaluation::LodState::default();
        let first = state.reconcile(&two, Some(view));
        assert!(first.body_quality.contains_key(&a_key));
        assert!(first.body_quality.contains_key(&b_key));
        let built_two = state.bounds_built;

        // Remove b by evaluating a one-body Part with the same a.
        let one = evaluation::build_display(&one, None, None, None);
        let vanished = state.reconcile(&one, Some(view));
        assert!(vanished.body_quality.contains_key(&a_key));
        assert!(!vanished.body_quality.contains_key(&b_key));
        assert!(!state.levels.contains_key(&b_key), "the vanished level is dropped");
        assert_eq!(
            state.bounds_built, built_two,
            "the surviving body's bounds are reused; only the vanished body is dropped",
        );
        let built_one = state.bounds_built;

        // Add a new body c alongside a.
        let mut document = one_body_document();
        document.nodes.push(nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "c".to_owned(),
            node_type: "primitive".to_owned(),
            values: json!({"primitiveType": "box", "length": 6, "width": 6, "height": 6}),
            suppressed: false,
            x: 0.0,
            y: 200.0,
        });
        document.root.connections.push(nodecraft_session::GraphConnection {
            from: "c".to_owned(),
            to: "part".to_owned(),
            input: "shape".to_owned(),
            out: "shape".to_owned(),
        });
        let added = eval_downstream(&document, "part");
        let added_part = added.exact_parts.get("part").expect("added part");
        assert!(part_keys(added_part).contains(&a_key));
        let added_key = part_keys(added_part)
            .into_iter()
            .find(|key| *key != a_key && *key != b_key)
            .expect("new body key");
        let added = evaluation::build_display(&added, None, None, None);
        let fresh = state.reconcile(&added, Some(view));
        assert!(fresh.body_quality.contains_key(&a_key));
        assert!(
            fresh.body_quality.contains_key(&added_key),
            "a new body gets its level on the first submission",
        );
        assert_eq!(
            state.bounds_built,
            built_one + 1,
            "only the new body's bounds are computed; the surviving body reuses its bounds",
        );
        assert!(!fresh.body_quality.contains_key(&b_key), "a vanished body stays gone");
    }

    #[test]
    fn display_order_puts_the_exact_snapshot_before_the_request_sequence() {
        let normal = evaluation::DisplayOrder { snapshot_id: 7, revision: 7 };
        let quality_replan = evaluation::DisplayOrder { snapshot_id: 7, revision: 8 };
        assert!(
            quality_replan.supersedes(normal),
            "a later quality tier re-plans the same snapshot",
        );
        assert!(!quality_replan.is_stale(Some(7)));

        let older_snapshot_quality =
            evaluation::DisplayOrder { snapshot_id: 6, revision: u64::MAX };
        assert!(
            !older_snapshot_quality.supersedes(normal),
            "a quality frame for an older snapshot must not clear a newer staged frame",
        );
        assert!(normal.supersedes(older_snapshot_quality));
        assert!(older_snapshot_quality.is_stale(Some(7)));
    }

    #[test]
    fn editing_a_translate_placement_hands_the_new_downstream_placement_to_display() {
        let before = eval_downstream(&translate_chain(60.0, false), "t2");
        let after = eval_downstream(&translate_chain(100.0, false), "t2");
        let before_part = before.exact_parts.get("t2").expect("before part");
        let after_part = after.exact_parts.get("t2").expect("after part");
        assert_eq!(part_keys(before_part), part_keys(after_part));
        assert_ne!(part_transforms(before_part), part_transforms(after_part));

        let worker =
            nodecraft_display::service::DisplayWorker::start(8, || {}).expect("display worker");
        let mut next = 0;
        let mut installed = None;
        let mut pending = None;
        let mut quality = None;
        assert!(submit_for_test(
            &before,
            &worker,
            &mut next,
            &mut installed,
            &mut pending,
            &mut quality
        ));
        assert!(submit_for_test(
            &after,
            &worker,
            &mut next,
            &mut installed,
            &mut pending,
            &mut quality
        ));
        let second = installed.as_ref().expect("edited snapshot");
        assert_eq!(second.id, 2);
        assert_eq!(part_transforms(&second.snapshot.breakpoint["t2"]), part_transforms(after_part),);
    }

    #[test]
    fn an_identical_exact_review_is_still_handed_to_the_display_service() {
        let exact = eval_downstream(&translate_chain(60.0, false), "t2");
        let worker =
            nodecraft_display::service::DisplayWorker::start(8, || {}).expect("display worker");
        let mut next = 0;
        let mut installed = None;
        let mut pending = None;
        let mut quality = None;
        assert!(submit_for_test(
            &exact,
            &worker,
            &mut next,
            &mut installed,
            &mut pending,
            &mut quality
        ));
        assert!(submit_for_test(
            &exact,
            &worker,
            &mut next,
            &mut installed,
            &mut pending,
            &mut quality
        ));
        assert_eq!(next, 2, "the app must not cache a display identity of its own");
        assert_eq!(installed.as_ref().expect("snapshot").id, 2);
    }

    fn legacy_document(value: Value) -> GraphDocument {
        if value.get("root").is_some() {
            return serde_json::from_value(value).expect("document");
        }
        serde_json::from_value(json!({
            "schemaVersion": 1,
            "id": "root",
            "root": {
                "id": "root",
                "name": "Root",
                "kind": "graph",
                "nodes": value["nodes"].clone(),
                "connections": value["connections"].clone(),
            },
            "definitions": [],
        }))
        .expect("document")
    }

    #[test]
    fn selected_feature_previews_without_changing_the_breakpoint() {
        let document = legacy_document(json!({
            "nodes": [
                {"id": "extrude", "type": "extrude", "values": {}, "x": 0.0, "y": 0.0},
                {"id": "fillet", "type": "fillet", "values": {"edges": [{"id": "edge:0"}]}, "x": 0.0, "y": 0.0},
                {"id": "fillet-copy1", "type": "fillet", "values": {"edges": [{"id": "edge:0"}]}, "x": 0.0, "y": 0.0}
            ],
            "connections": [
                {"from": "extrude", "to": "fillet", "in": "shape", "out": "shape"},
                {"from": "fillet", "to": "fillet-copy1", "in": "shape", "out": "shape"}
            ]
        }));

        assert_eq!(feature_ghost_input(&document, "fillet"), Some("extrude".to_owned()));
        assert_eq!(feature_ghost_input(&document, "fillet-copy1"), Some("fillet".to_owned()));

        let inactive = legacy_document(json!({
            "nodes": [
                {"id": "extrude", "type": "extrude", "values": {}, "x": 0.0, "y": 0.0},
                {"id": "fillet", "type": "fillet", "values": {"edges": []}, "x": 0.0, "y": 0.0}
            ],
            "connections": [
                {"from": "extrude", "to": "fillet", "in": "shape", "out": "shape"}
            ]
        }));
        assert_eq!(feature_ghost_input(&inactive, "fillet"), None);
    }

    #[test]
    fn menu_rows_keep_stable_metrics_across_states() {
        let mut style = egui::Style::default();
        crate::theme::menu_style(&mut style);
        assert_eq!(style.spacing.button_padding, egui::vec2(12.0, 5.0));
        assert_eq!(style.spacing.item_spacing, egui::vec2(8.0, 2.0));
        let widgets = &style.visuals.widgets;
        for state in [&widgets.inactive, &widgets.hovered, &widgets.active, &widgets.open] {
            assert_eq!(state.expansion, 0.0);
            assert_eq!(state.bg_stroke, egui::Stroke::NONE);
            assert_eq!(state.corner_radius, egui::CornerRadius::same(5));
        }
    }

    fn history_fixture() -> GraphDocument {
        let nodes = vec![
            nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: "a".into(),
                node_type: "primitive".into(),
                values: json!({}),
                suppressed: false,
                x: 0.0,
                y: 0.0,
            },
            nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: "b".into(),
                node_type: "translate".into(),
                values: json!({}),
                suppressed: false,
                x: 100.0,
                y: 0.0,
            },
        ];
        let connections = vec![nodecraft_session::GraphConnection {
            from: "a".into(),
            to: "b".into(),
            input: "shape".into(),
            out: "shape".into(),
        }];
        GraphDocument {
            schema_version: 1,
            id: "history-fixture".into(),
            root: nodecraft_session::GraphDefinition {
                id: "root".into(),
                name: "Root".into(),
                kind: "graph".into(),
                nodes,
                connections,
                interface: Default::default(),
                groups: Vec::new(),
                notes: Vec::new(),
            },
            definitions: Vec::new(),
            ingested_sources: Vec::new(),
        }
    }

    #[test]
    fn session_undo_restores_deleted_cable() {
        let document = history_fixture();
        let mut session = Session::new(document);
        session
            .apply_commands(&[Command::Disconnect {
                from: "a".into(),
                to: "b".into(),
                input: "shape".into(),
            }])
            .expect("disconnect");
        assert!(session.document().connections.is_empty());
        assert!(session.has_undo());
        session.undo().expect("undo").expect("change");
        assert_eq!(session.document().connections.len(), 1);
        session.redo().expect("redo").expect("change");
        assert!(session.document().connections.is_empty());
    }

    #[test]
    fn session_drag_coalesces_and_undoes_as_one_transaction() {
        let mut session = Session::new(history_fixture());
        for (x, y) in [(10.0, 20.0), (30.0, 40.0), (50.0, 60.0)] {
            session
                .apply_commands_coalesced(
                    &[Command::SetPosition { node: "a".into(), x, y }],
                    Some("move:a"),
                    std::time::Duration::from_secs(1),
                )
                .expect("move");
        }
        session.undo().expect("undo").expect("change");
        let node = session.document().nodes.iter().find(|node| node.id == "a").expect("a");
        assert_eq!((node.x, node.y), (0.0, 0.0));
        assert!(!session.has_undo());
    }

    #[test]
    fn stable_connection_key_ignores_document_order() {
        let document = history_fixture();
        let key = ConnectionKey::from_connection(&document.connections[0]);
        let mut moved = document.clone();
        moved.root.nodes = document.nodes.iter().rev().cloned().collect();
        assert_eq!(ConnectionKey::from_connection(&moved.connections[0]), key);
    }
    #[test]
    fn clipboard_payload_roundtrips_node_descriptions() {
        let payload = NodeClipboard {
            nodes: history_fixture().root.nodes,
            connections: history_fixture().root.connections,
            definitions: Vec::new(),
            notes: Vec::new(),
        };
        let text = serde_json::to_string(&payload).expect("serialize");
        let decoded: NodeClipboard = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(decoded.nodes, payload.nodes);
        assert_eq!(decoded.connections, payload.connections);
        assert!(text.contains("\"nodes\""));
        assert!(text.contains("\"type\""));
    }

    #[test]
    fn graph_node_paste_carries_and_remaps_its_definition() {
        let definition = nodecraft_session::GraphDefinition {
            id: "feature".into(),
            name: "Feature".into(),
            kind: "graph".into(),
            interface: nodecraft_session::GraphInterface {
                inputs: vec!["shape".into()],
                outputs: vec!["shape".into()],
            },
            nodes: vec![
                GraphNode {
                    expressions: Default::default(),
                    id: "in".into(),
                    node_type: "groupinput".into(),
                    values: json!({"ports":["shape"]}),
                    suppressed: false,
                    x: 0.0,
                    y: 0.0,
                },
                GraphNode {
                    expressions: Default::default(),
                    id: "out".into(),
                    node_type: "groupoutput".into(),
                    values: json!({"ports":["shape"]}),
                    suppressed: false,
                    x: 0.0,
                    y: 0.0,
                },
            ],
            connections: Vec::new(),
            groups: Vec::new(),
            notes: Vec::new(),
        };
        let mut source = GraphDocument::new("source");
        source.definitions.push(definition);
        source.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "graph".into(),
            node_type: "graph".into(),
            values: json!({"definition":"feature","name":"Feature","inputs":["shape"],"outputs":["shape"]}),
            suppressed: false,
            x: 4.0,
            y: 8.0,
        });
        let selected: HashSet<&str> = ["graph".to_owned()]
            .into_iter()
            .map(|id| Box::leak(id.into_boxed_str()) as &str)
            .collect();
        let payload = clipboard_payload(&source, &selected, &HashSet::new()).expect("payload");
        assert_eq!(payload.definitions.len(), 1);
        let target = GraphDocument::new("target");
        let (commands, _, _) = paste_plan(&target, payload, None);
        let added_definition = commands
            .iter()
            .find_map(|command| match command {
                Command::AddDefinition { definition } => Some(definition),
                _ => None,
            })
            .expect("definition must be pasted with the node");
        let added_node = commands
            .iter()
            .find_map(|command| match command {
                Command::AddNode { node } => Some(node),
                _ => None,
            })
            .expect("node");
        assert_eq!(added_node.values["definition"], added_definition.id);
        assert_eq!(added_definition.name, "Feature");
    }

    #[test]
    fn hand_written_graph_clipboard_synthesizes_a_passthrough_definition() {
        let json = r#"{
            "nodes": [{"id":"graph","type":"graph","values":{"definition":"graph_definition","name":"Graph","inputs":["shape"],"outputs":["shape"]},"suppressed":false,"x":0,"y":0}],
            "connections": []
        }"#;
        let payload = parse_node_clipboard(json).expect("parse");
        let (commands, _, _) = paste_plan(&GraphDocument::new("target"), payload, None);
        assert!(commands.iter().any(|command| matches!(command, Command::AddDefinition { definition } if definition.id == "graph_definition")));
        assert!(commands.iter().any(|command| matches!(command, Command::AddNode { node } if node.values["definition"] == "graph_definition")));
        let mut session = Session::new(GraphDocument::new("target"));
        session.apply_commands(&commands).expect("paste applies");
    }

    #[test]
    fn duplicate_plan_copies_selection_with_fresh_ids_and_offset() {
        let document = history_fixture();
        let selected: HashSet<&str> = document.nodes.iter().map(|node| node.id.as_str()).collect();
        let payload =
            clipboard_payload(&document, &selected, &HashSet::new()).expect("selection payload");
        let (commands, selected, _) = paste_plan(&document, payload, None);
        let added: Vec<&GraphNode> = commands
            .iter()
            .filter_map(|command| match command {
                Command::AddNode { node } => Some(node),
                _ => None,
            })
            .collect();
        assert_eq!(added.len(), 2);
        assert!(added.iter().any(|node| node.id == "a-copy1"));
        assert!(added.iter().any(|node| node.id == "b-copy1"));
        assert_eq!(selected.len(), 2);
        let a = added.iter().find(|node| node.id == "a-copy1").expect("a copy");
        assert_eq!(a.x, PASTE_OFFSET);
        assert_eq!(a.y, PASTE_OFFSET);
        assert!(
            commands.iter().any(|command| matches!(
                command,
                Command::Connect { from, to, .. } if from == "a-copy1" && to == "b-copy1"
            )),
            "internal connection copied"
        );
    }

    #[test]
    fn pasted_ids_do_not_collide_with_existing_nodes() {
        let mut used: HashSet<String> = ["primitive".to_owned()].into_iter().collect();
        assert_eq!(unique_node_id("primitive", &mut used), "primitive-copy1");
        assert_eq!(unique_node_id("primitive", &mut used), "primitive-copy2");
    }

    #[test]
    fn paste_accepts_node_arrays_and_single_node_json() {
        let node = history_fixture().nodes[0].clone();
        let array = serde_json::to_string(&vec![node.clone()]).expect("array");
        assert_eq!(parse_node_clipboard(&array).expect("parse array").nodes.len(), 1);
        let single = serde_json::to_string(&node).expect("single");
        assert_eq!(parse_node_clipboard(&single).expect("parse single").nodes[0].id, "a");
    }

    #[test]
    fn clipboard_actions_come_from_egui_events() {
        assert_eq!(clipboard_action(&[egui::Event::Copy]), Some(ClipboardAction::Copy));
        assert_eq!(clipboard_action(&[egui::Event::Cut]), Some(ClipboardAction::Cut));
        assert_eq!(
            clipboard_action(&[egui::Event::Paste("nodes".to_owned())]),
            Some(ClipboardAction::Paste("nodes".to_owned()))
        );
        assert_eq!(clipboard_action(&[]), None);
    }

    #[test]
    fn dropped_files_are_classified_by_extension() {
        assert!(is_nodecraft_path(std::path::Path::new("/tmp/part.nodecraft")));
        assert!(is_nodecraft_path(std::path::Path::new("/tmp/PART.NODECRAFT")));
        assert!(!is_nodecraft_path(std::path::Path::new("/tmp/part.step")));
        assert!(!is_nodecraft_path(std::path::Path::new("/tmp/part")));
        assert!(is_step_path(std::path::Path::new("/tmp/part.step")));
        assert!(is_step_path(std::path::Path::new("/tmp/PART.STP")));
        assert!(!is_step_path(std::path::Path::new("/tmp/part.nodecraft")));
    }

    #[test]
    fn document_ids_follow_canonical_paths() {
        let dir = std::env::temp_dir().join(format!(
            "nodecraft-id-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |time| time.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("part.nodecraft");
        std::fs::write(&path, "{}").expect("file");
        let canonical = std::fs::canonicalize(&path).expect("canonical");
        let via_direct = document_id_for_path(&path);
        let via_dot = document_id_for_path(&dir.join(".").join("part.nodecraft"));
        assert_eq!(via_direct, via_dot);
        assert_eq!(via_direct, canonical.to_string_lossy());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn startup_prefers_explicit_then_last_then_fallback_document() {
        let explicit = Some(std::path::PathBuf::from("/tmp/explicit.nodecraft"));
        let last = Some(std::path::PathBuf::from("/tmp/last.nodecraft"));
        let fallback = Some(std::path::PathBuf::from("/tmp/fallback.nodecraft"));
        assert_eq!(
            choose_startup_document(explicit.clone(), last.clone(), fallback.clone()),
            explicit
        );
        assert_eq!(choose_startup_document(None, last.clone(), fallback.clone()), last);
        assert_eq!(choose_startup_document(None, None, fallback.clone()), fallback);
        assert_eq!(choose_startup_document(None, None, None), None);
    }

    #[test]
    fn evaluation_progress_fraction_is_bounded() {
        assert_eq!(progress_fraction(&EvalProgress { total: 10, exact_done: 0 }), 0.0);
        assert!((progress_fraction(&EvalProgress { total: 10, exact_done: 5 }) - 0.5).abs() < 1e-6);
        assert_eq!(progress_fraction(&EvalProgress { total: 10, exact_done: 10 }), 1.0);
        assert_eq!(progress_fraction(&EvalProgress { total: 10, exact_done: 20 }), 1.0);
        assert_eq!(progress_fraction(&EvalProgress { total: 0, exact_done: 0 }), 0.0);
    }

    #[test]
    fn transform_edit_preview_uses_the_transform_input() {
        let node = |id: &str, node_type: &str| GraphNode {
            expressions: Default::default(),
            id: id.into(),
            node_type: node_type.into(),
            values: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let mut document = GraphDocument::new("preview-input");
        document.nodes = vec![node("box", "primitive"), node("move", "translate")];
        document.connections = vec![GraphConnection {
            from: "box".into(),
            to: "move".into(),
            input: "shape".into(),
            out: "shape".into(),
        }];
        assert_eq!(transform_edit_input(&document, "move").as_deref(), Some("box"));
        assert_eq!(transform_edit_input(&document, "box"), None);
    }

    #[test]
    fn edit_overlay_has_separate_branch_and_breakpoint_bodies() {
        let tri = Mesh {
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            faces: vec![[0, 1, 2]],
            ..Mesh::default()
        };
        let overlay = dim_breakpoint_mesh(&tri);
        assert_eq!(overlay.faces.len(), 1);
        assert_eq!(overlay.face_groups.len(), 1);
        assert_eq!(overlay.face_colors.len(), 1);
        assert!(overlay.face_colors[0][0] < 0.32, "{:?}", overlay.face_colors);
    }

    #[test]
    fn ghost_alpha_follows_the_view_setting() {
        let mut view = crate::viewport::ViewSettings::default();
        assert!((ghost_alpha(&view) - 0.45).abs() < 1.0e-6);
        view.ghost_opacity = 0.8;
        assert!((ghost_alpha(&view) - 0.8).abs() < 1.0e-6);
        view.ghost_opacity = -1.0;
        assert_eq!(ghost_alpha(&view), 0.0);
        view.ghost_opacity = 2.0;
        assert_eq!(ghost_alpha(&view), 1.0);
    }

    #[test]
    fn gizmo_frame_uses_the_displayed_target_chain() {
        let node = |id: &str, node_type: &str, values: serde_json::Value| GraphNode {
            expressions: Default::default(),
            id: id.into(),
            node_type: node_type.into(),
            values,
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let mut document = GraphDocument::new("frame");
        document.nodes = vec![
            node("torus", "solid", serde_json::json!({"primitiveType": "torus"})),
            node("move", "translate", serde_json::json!({"rx": 90.0, "z": 6.0})),
            node("box", "solid", serde_json::json!({"primitiveType": "box"})),
            node("move2", "translate", serde_json::json!({"x": -24.0})),
            node("boolean", "boolean", serde_json::json!({"mode": "subtract"})),
            node("post", "translate", serde_json::json!({"x": 22.0})),
            node("look", "look", serde_json::json!({})),
        ];
        document.connections = vec![
            GraphConnection {
                from: "torus".into(),
                to: "move".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
            GraphConnection {
                from: "move".into(),
                to: "boolean".into(),
                input: "a".into(),
                out: "shape".into(),
            },
            GraphConnection {
                from: "box".into(),
                to: "move2".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
            GraphConnection {
                from: "move2".into(),
                to: "boolean".into(),
                input: "b".into(),
                out: "shape".into(),
            },
            GraphConnection {
                from: "boolean".into(),
                to: "post".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
            GraphConnection {
                from: "post".into(),
                to: "look".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
        ];
        let frame = transform_frame(&document, "move", "look").expect("frame");
        assert_eq!(frame.pivot, [22.0, 0.0, 6.0]);
        assert_eq!(frame.placement.apply_point([0.0, 0.0, 0.0]), [22.0, 0.0, 6.0]);
    }

    #[test]
    fn transform_frame_reads_missing_translate_fields_through_the_contract() {
        use nodecraft_session::placement::translate_values;
        let node = |id: &str, node_type: &str, values: serde_json::Value| GraphNode {
            expressions: Default::default(),
            id: id.into(),
            node_type: node_type.into(),
            values,
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let mut document = GraphDocument::new("frame-defaults");
        document.nodes = vec![
            node("box", "solid", serde_json::json!({"primitiveType": "box"})),
            // Every Translate field is absent. The gizmo/ghost frame must take
            // the contract defaults, not a private viewport fallback.
            node("move", "translate", serde_json::json!({})),
            node("look", "look", serde_json::json!({})),
        ];
        document.connections = vec![
            GraphConnection {
                from: "box".into(),
                to: "move".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
            GraphConnection {
                from: "move".into(),
                to: "look".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
        ];
        let frame = transform_frame(&document, "move", "look").expect("frame");
        // All six Translate contract defaults are 0.0, so a missing field is
        // observably equal to the old private fallback. This test pins the
        // path: the frame carries the resolver's value, and the promoted
        // contract-defaults-only ast-grep rule fails on a private read.
        assert_eq!(frame.translate, translate_values(&serde_json::json!({})));
        assert_eq!([frame.translate.x, frame.translate.y, frame.translate.z], [0.0, 0.0, 0.0]);
        assert_eq!([frame.translate.rx, frame.translate.ry, frame.translate.rz], [0.0, 0.0, 0.0]);
        assert_eq!(frame.pivot, [0.0, 0.0, 0.0]);
        assert_eq!(frame.placement.apply_point([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    }

    /// A Transform that feeds a repeater activates at copy 0, the untouched
    /// source body. The same rule covers Circular Pattern, combining Mirror and
    /// Scatter, so the gizmo never disappears or anchors to a downstream copy.
    fn assert_repeater_anchor(target: &str, values: serde_json::Value) {
        let node = |id: &str, node_type: &str, values: serde_json::Value| GraphNode {
            expressions: Default::default(),
            id: id.into(),
            node_type: node_type.into(),
            values,
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let link = |from: &str, to: &str| GraphConnection {
            from: from.into(),
            to: to.into(),
            input: "shape".into(),
            out: "shape".into(),
        };
        let start = serde_json::json!({
            "x": 34.0, "y": 0.0, "z": 0.0,
            "rx": 0.0, "ry": 0.0, "rz": 0.0,
        });
        let current = serde_json::json!({
            "x": 50.0, "y": 0.0, "z": 0.0,
            "rx": 0.0, "ry": 0.0, "rz": 0.0,
        });
        let mut document = GraphDocument::new(format!("repeater-{target}"));
        document.nodes = vec![
            node("box", "solid", serde_json::json!({"primitiveType": "box"})),
            node("move", "translate", start.clone()),
            node(target, target, values),
        ];
        document.connections = vec![link("box", "move"), link("move", target)];

        // The gizmo resolves through the repeater and sits on the source
        // copy, not at the origin and not on the reflected/rotated copy.
        let frame = transform_frame(&document, "move", target)
            .unwrap_or_else(|| panic!("{target}: upstream transform has no gizmo frame"));
        assert_eq!(frame.pivot, [34.0, 0.0, 0.0], "{target}: gizmo pivot");
        let placement = edit_placement(&document, "move", target)
            .unwrap_or_else(|| panic!("{target}: upstream transform has no edit placement"));
        assert_eq!(
            placement.apply_point([0.0, 0.0, 0.0]),
            [34.0, 0.0, 0.0],
            "{target}: branch ghost placement",
        );

        // A drag writes the Transform's values; the preview delta carries
        // the source copy from the old to the new placement so every copy
        // follows when the graph re-evaluates.
        let preview =
            nodecraft_session::placement::preview_transform(frame.chain, &start, &current);
        assert_eq!(
            preview.apply_point([34.0, 0.0, 0.0]),
            [50.0, 0.0, 0.0],
            "{target}: dragged values must move the source copy",
        );
    }

    #[test]
    fn upstream_transform_gizmo_anchors_at_copy_zero_of_circular_pattern() {
        assert_repeater_anchor("circularpattern", serde_json::json!({"count": 4}));
    }

    #[test]
    fn upstream_transform_gizmo_anchors_at_copy_zero_of_mirror() {
        assert_repeater_anchor(
            "mirror",
            serde_json::json!({"plane": "yz", "offset": 10.0, "combine": true}),
        );
    }

    #[test]
    fn deep_transform_overlay_uses_the_input_mesh() {
        let node = |id: &str, node_type: &str, values: serde_json::Value| GraphNode {
            expressions: Default::default(),
            id: id.into(),
            node_type: node_type.into(),
            values,
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let mut document = GraphDocument::new("overlay-plan");
        document.nodes = vec![
            node("box", "solid", serde_json::json!({"primitiveType": "box"})),
            node("move", "translate", serde_json::json!({"x": -24.0})),
            node("sphere", "solid", serde_json::json!({"primitiveType": "sphere"})),
            node("boolean", "boolean", serde_json::json!({"mode": "union"})),
            node("fillet", "fillet", serde_json::json!({})),
            node("look", "look", serde_json::json!({})),
        ];
        document.connections = vec![
            GraphConnection {
                from: "box".into(),
                to: "move".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
            GraphConnection {
                from: "move".into(),
                to: "boolean".into(),
                input: "a".into(),
                out: "shape".into(),
            },
            GraphConnection {
                from: "sphere".into(),
                to: "boolean".into(),
                input: "b".into(),
                out: "shape".into(),
            },
            GraphConnection {
                from: "boolean".into(),
                to: "fillet".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
            GraphConnection {
                from: "fillet".into(),
                to: "look".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
        ];
        let preview = Mesh { vertices: vec![[0.0; 3]], faces: vec![[0, 0, 0]], ..Mesh::default() };
        let breakpoint = preview.clone();
        let plan =
            transform_ghost_for(&document, "move", "look", Some(&preview), Some(&breakpoint), 0.45);
        assert!(plan.is_some(), "deep transform should get a branch overlay");
        assert!((plan.unwrap().alpha - 0.45).abs() < 1.0e-6);
        let plan = transform_ghost_for(
            &document,
            "move",
            "boolean",
            Some(&preview),
            Some(&breakpoint),
            0.45,
        );
        assert!(plan.is_some(), "a Boolean breakpoint should also get the branch overlay");
    }

    #[test]
    fn topology_pick_gate_opens_for_the_edit_input_overlay() {
        let node = |id: &str, node_type: &str| GraphNode {
            expressions: Default::default(),
            id: id.into(),
            node_type: node_type.into(),
            values: serde_json::json!({}),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let link = |from: &str, to: &str, input: &str| GraphConnection {
            from: from.into(),
            to: to.into(),
            input: input.into(),
            out: "shape".into(),
        };
        let mut document = GraphDocument::new("edge-gate");
        document.nodes =
            vec![node("box", "solid"), node("fillet", "fillet"), node("out", "combine")];
        document.connections = vec![link("box", "fillet", "shape"), link("fillet", "out", "shape")];
        let preview = edit_preview_target_for(&document, "fillet");
        assert_eq!(preview.as_deref(), Some("box"));
        let edge = crate::viewport::SelectionMode::Edge;
        assert!(topology_pick_gate_open(
            Some("out"),
            "fillet",
            Some("box"),
            preview.as_deref(),
            edge
        ));
        assert!(!topology_pick_gate_open(Some("out"), "fillet", Some("box"), None, edge));
        // Face picking uses the same gate, but has no input-ghost exemption.
        let face = crate::viewport::SelectionMode::Face;
        assert!(topology_pick_gate_open(Some("box"), "box", Some("box"), None, face));
        assert!(!topology_pick_gate_open(Some("shell"), "box", Some("box"), Some("box"), face));
        assert!(topology_pick_gate_open(Some("box"), "box", None, None, face));

        let mut references = Vec::new();
        merge_edge_reference(
            &mut references,
            &crate::viewport::EdgePick { id: "edge:1".into(), center: [1.0, 2.0, 3.0] },
            None,
        );
        assert_eq!(references.len(), 1);
        assert_eq!(references[0]["id"], "edge:1");
        merge_edge_reference(
            &mut references,
            &crate::viewport::EdgePick { id: "edge:1".into(), center: [1.0, 2.0, 3.0] },
            None,
        );
        assert!(references.is_empty(), "second pick toggles the edge off");
    }

    #[test]
    fn feature_edit_ghost_previews_its_input_without_replacing_the_breakpoint() {
        let node = |id: &str, node_type: &str, values: serde_json::Value| GraphNode {
            expressions: Default::default(),
            id: id.into(),
            node_type: node_type.into(),
            values,
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let link = |from: &str, to: &str, input: &str| GraphConnection {
            from: from.into(),
            to: to.into(),
            input: input.into(),
            out: "shape".into(),
        };
        let mut document = GraphDocument::new("feature-ghost");
        document.nodes = vec![
            node("box", "solid", serde_json::json!({"primitiveType": "box"})),
            node("move", "translate", serde_json::json!({"x": 12.0})),
            node("boolean", "boolean", serde_json::json!({"mode": "union"})),
            node("chamfer", "chamfer", serde_json::json!({})),
            node("out", "combine", serde_json::json!({})),
        ];
        document.connections = vec![
            link("box", "move", "shape"),
            link("move", "boolean", "a"),
            link("boolean", "chamfer", "shape"),
            link("chamfer", "out", "shape"),
        ];
        assert_eq!(edit_preview_input(&document, "chamfer").as_deref(), Some("boolean"));
        let preview = Mesh { vertices: vec![[0.0; 3]], faces: vec![[0, 0, 0]], ..Mesh::default() };
        let plan =
            transform_ghost_for(&document, "chamfer", "out", Some(&preview), Some(&preview), 0.45)
                .expect("feature ghost");
        assert_eq!(plan.branch.vertices, preview.vertices);
    }

    #[test]
    fn double_click_activation_policy_is_one_place() {
        assert_eq!(node_activation("group"), NodeActivation::EnterGroup);
        assert_eq!(node_activation("graph"), NodeActivation::EnterGraph);
        assert_eq!(node_activation("script"), NodeActivation::EditScript);
        assert_eq!(node_activation("drawing"), NodeActivation::EditDrawing);
        assert_eq!(node_activation("form"), NodeActivation::EditForm);
        assert_eq!(node_activation("translate"), NodeActivation::EditNode);
        assert_eq!(node_activation("boolean"), NodeActivation::EditNode);
    }

    #[test]
    fn double_click_activation_enters_form_edit_mode() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let cc = eframe::CreationContext::_new_kittest(ctx);
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let mut document = GraphDocument::new("form-edit");
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "f1".to_owned(),
            node_type: "form".to_owned(),
            values: json!({
                "primitive": "quadball",
                "width": 40.0,
                "depth": 40.0,
                "height": 40.0,
            }),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        app.open_session(Session::new(document), None, "form-edit".to_owned());
        app.editing_sketch = Some("stale-sketch".to_owned());

        app.activate_node("f1");
        assert!(app.selected_nodes.contains("f1"));
        assert_eq!(
            app.editing_form.as_deref(),
            Some("f1"),
            "double-clicking form node must enter Form Edit Mode"
        );
        assert!(app.editing_sketch.is_none(), "entering Form Edit Mode must clear editing_sketch");
        assert!(app.inspector_open, "entering Form Edit Mode must open the Inspector");
    }

    #[test]
    fn double_click_activation_opens_drawing_editor_and_breadcrumb() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let cc = eframe::CreationContext::_new_kittest(ctx);
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let mut document = GraphDocument::new("spider");
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "d1".to_owned(),
            node_type: "drawing".to_owned(),
            values: json!({
                "views": "ortho4",
                "scale": 1.0,
                "title": "Spider Chassis"
            }),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        app.open_session(Session::new(document), None, "spider".to_owned());

        app.activate_node("d1");
        assert!(app.drawing_editor.is_some(), "double-clicking drawing node must open editor");
        let crumbs: Vec<String> = app.breadcrumb_entries().into_iter().map(|e| e.label).collect();
        assert_eq!(crumbs.len(), 2);
        assert_eq!(crumbs[1], "2D Drawing · Spider Chassis");

        // Clicking the parent breadcrumb exits back to the node graph.
        app.navigate_breadcrumb(0);
        assert!(
            app.drawing_editor.is_none(),
            "clicking parent breadcrumb must close drawing editor"
        );
        assert_eq!(app.breadcrumb_entries().len(), 1);
    }

    #[test]
    fn selecting_disconnected_drawing_node_does_not_oscillate_validation_selection() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let cc = eframe::CreationContext::_new_kittest(ctx);
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let mut document = GraphDocument::new("copied-drawing");
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "box1".to_owned(),
            node_type: "box".to_owned(),
            values: json!({ "width": 10.0, "depth": 10.0, "height": 10.0 }),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "d_copy".to_owned(),
            node_type: "drawing".to_owned(),
            values: json!({ "views": "ortho4", "scale": 1.0 }),
            suppressed: false,
            x: 200.0,
            y: 0.0,
        });
        app.open_session(Session::new(document), None, "copied-drawing".to_owned());
        app.selected_nodes.insert("d_copy".to_owned());

        // sync_selection_preview and evaluate must agree on validation_selection
        // so selecting a disconnected drawing/bom node never re-triggers eval.
        app.evaluate();
        assert_eq!(app.validation_selection, Some(Vec::new()));
        let gen_before = app.proof_generation;
        app.sync_selection_preview();
        assert_eq!(app.validation_selection, Some(Vec::new()));
        assert_eq!(
            app.proof_generation, gen_before,
            "sync_selection_preview must not re-trigger evaluation for a selected drawing node"
        );
    }

    #[test]
    fn double_click_activation_routes_script_to_edit_script() {
        assert_eq!(node_activation("script"), NodeActivation::EditScript);

        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let cc = eframe::CreationContext::_new_kittest(ctx);
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let mut document = GraphDocument::new("script-activation");
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "s1".to_owned(),
            node_type: "script".to_owned(),
            values: json!({
                "name": "Bracket",
                "language": nodecraft_node_contract::DEFAULT_SCRIPT_LANGUAGE,
                "code": nodecraft_node_contract::DEFAULT_SCRIPT_CODE,
            }),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        app.open_session(Session::new(document), None, "script activation".to_owned());

        app.activate_node("s1");
        assert!(app.selected_nodes.contains("s1"));
        let editor = app.script_editor.as_ref().expect("script editor opened on double click");
        assert_eq!(editor.node_id, "s1");
        assert_eq!(editor.name, "Bracket");
        assert_eq!(editor.language, "rhai");
        assert!(!editor.is_dirty());
        assert!(editor.diagnostics.is_empty(), "default script should lint cleanly");
    }

    #[test]
    fn selection_alone_does_not_activate_an_edit_target() {
        let selected = HashSet::from(["move".to_owned()]);
        assert!(!selection_is_edit_target(&selected, None));
        assert!(!selection_is_edit_target(&selected, Some("other")));
        assert!(selection_is_edit_target(&selected, Some("move")));
    }

    #[test]
    fn transform_preview_is_skipped_for_sketch_inputs() {
        let node = |id: &str, node_type: &str| GraphNode {
            expressions: Default::default(),
            id: id.into(),
            node_type: node_type.into(),
            values: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let mut sketch_graph = GraphDocument::new("sketch-transform");
        sketch_graph.nodes =
            vec![node("s0", "spline"), node("t0", "translate"), node("roof", "loft")];
        sketch_graph.connections = vec![
            GraphConnection {
                from: "s0".into(),
                to: "t0".into(),
                input: "shape".into(),
                out: "sketch".into(),
            },
            GraphConnection {
                from: "t0".into(),
                to: "roof".into(),
                input: "sections".into(),
                out: "shape".into(),
            },
        ];
        assert!(NodeCraftApp::transform_input_contains_sketch(&sketch_graph, "t0"));

        let mut solid_graph = GraphDocument::new("solid-transform");
        solid_graph.nodes = vec![node("p", "primitive"), node("t", "translate")];
        solid_graph.connections = vec![GraphConnection {
            from: "p".into(),
            to: "t".into(),
            input: "shape".into(),
            out: "shape".into(),
        }];
        assert!(!NodeCraftApp::transform_input_contains_sketch(&solid_graph, "t"));

        // A solid generated from a sketch (Sketch -> Extrude -> Fillet -> Translate)
        // is a 3D solid, not a raw sketch; both Fillet and Translate must get their
        // 3D edit ghost and pickable edges.
        let mut extruded_graph = GraphDocument::new("extruded-fillet");
        extruded_graph.nodes = vec![
            node("s", "sketch"),
            node("e", "extrude"),
            node("f", "fillet"),
            node("t", "translate"),
        ];
        extruded_graph.connections = vec![
            GraphConnection {
                from: "s".into(),
                to: "e".into(),
                input: "profile".into(),
                out: "sketch".into(),
            },
            GraphConnection {
                from: "e".into(),
                to: "f".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
            GraphConnection {
                from: "f".into(),
                to: "t".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
        ];
        assert!(!NodeCraftApp::transform_input_contains_sketch(&extruded_graph, "f"));
        assert!(!NodeCraftApp::transform_input_contains_sketch(&extruded_graph, "t"));
        let preview = Mesh::default();
        let breakpoint = Mesh::default();
        assert!(
            transform_ghost_for(&extruded_graph, "f", "t", Some(&preview), Some(&breakpoint), 0.5,)
                .is_some(),
            "fillet on an extruded sketch must still produce a pickable edit ghost"
        );
    }

    #[test]
    fn app_settings_round_trip_recent_files() {
        let settings = AppSettings {
            view: crate::viewport::ViewSettings::default(),
            theme: Some("punk".to_owned()),
            activity: ActivitySettings::default(),
            feature_overlay: true,
            engine_threads: 0,
            tessellation_threads: 0,
            workload_profiler: true,
            kernel_fixes: true,
            debug_window: true,
            debug_tab: DebugTab::Camera,
            cable_routing: "bezier-routing".to_owned(),
            tool_dock_offset_y: 12.0,
            dock_mode: "surfacing".to_owned(),
            tool_dock_shortcut: "Cmd+M".to_owned(),
            tool_search_shortcut: "Cmd+F".to_owned(),
            canvas_pan_shortcut: "Space".to_owned(),
            recent_files: vec!["/tmp/one.nodecraft".to_owned(), "/tmp/two.nodecraft".to_owned()],
        };
        let text = serde_json::to_string(&settings).expect("serialize settings");
        let parsed: AppSettings = serde_json::from_str(&text).expect("parse settings");
        assert_eq!(parsed.theme.as_deref(), Some("punk"));
        assert_eq!(
            parsed.recent_files,
            vec!["/tmp/one.nodecraft".to_owned(), "/tmp/two.nodecraft".to_owned()]
        );
        assert_eq!(parsed.view, crate::viewport::ViewSettings::default());
        assert_eq!(parsed.activity, ActivitySettings::default());
        assert!(parsed.feature_overlay);
        assert!(parsed.debug_window);
        assert_eq!(parsed.debug_tab, DebugTab::Camera);
        assert_eq!(parsed.cable_routing, "bezier-routing");
        assert_eq!(parsed.tool_dock_offset_y, 12.0);
        assert_eq!(parsed.dock_mode, "surfacing");
    }

    #[test]
    fn app_settings_debug_window_defaults_off_on_the_frame_tab() {
        let mut value =
            serde_json::to_value(AppSettings::default()).expect("serialize default settings");
        let object = value.as_object_mut().expect("settings object");
        object.remove("debug_window");
        object.remove("debug_tab");
        let parsed: AppSettings = serde_json::from_value(value).expect("parse settings");
        assert!(!parsed.debug_window);
        assert_eq!(parsed.debug_tab, DebugTab::Frame);
    }

    #[test]
    fn legacy_debug_settings_migrate_and_unknown_overlay_keys_are_ignored() {
        let legacy = serde_json::json!({
            "gpu_profiler": true,
            "show_view_matrix": true,
            "show_gpu_info": true,
        });
        let parsed: AppSettings =
            serde_json::from_value(legacy).expect("old settings must keep loading");
        assert!(parsed.debug_window, "gpu_profiler migrates to debug_window");
        assert_eq!(parsed.debug_tab, DebugTab::Frame);

        let text = serde_json::to_string(&parsed).expect("serialize settings");
        let value: serde_json::Value = serde_json::from_str(&text).expect("parse settings json");
        let object = value.as_object().expect("settings object");
        assert_eq!(object.get("debug_window").and_then(serde_json::Value::as_bool), Some(true));
        assert!(!object.contains_key("gpu_profiler"));
        assert!(!object.contains_key("show_view_matrix"));
        assert!(!object.contains_key("show_gpu_info"));
    }

    #[test]
    fn document_save_paths_are_cross_platform() {
        let base = std::path::PathBuf::from("folder");
        assert_eq!(normalize_document_path(base.join("part")), base.join("part.nodecraft"));
        assert_eq!(
            normalize_document_path(base.join("part.nodecraft")),
            base.join("part.nodecraft")
        );
        assert_eq!(
            normalize_document_path(base.join("part.NODECRAFT")),
            base.join("part.NODECRAFT")
        );
    }

    #[test]
    fn saved_graph_round_trips_on_a_cross_platform_path() {
        let dir = std::env::temp_dir().join(format!(
            "nodecraft-save-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |time| time.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = normalize_document_path(dir.join("part"));
        let document = history_fixture();
        let text = serde_json::to_string_pretty(&document).expect("serialize");
        std::fs::write(&path, text).expect("write");
        let loaded: GraphDocument =
            serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("parse");
        assert_eq!(loaded, document);
        assert_eq!(path.extension().and_then(|value| value.to_str()), Some("nodecraft"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_directories_are_defined_for_every_platform() {
        let home = std::ffi::OsStr::new("/home/test");
        let appdata = std::ffi::OsStr::new("C:\\Users\\test\\AppData\\Roaming");
        let userprofile = std::ffi::OsStr::new("C:\\Users\\test");
        let xdg = std::ffi::OsStr::new("/home/test/.config");
        assert_eq!(
            config_dir_for(ConfigPlatform::MacOs, Some(home), None, None, None),
            Some(PathBuf::from("/home/test/Library/Application Support/NodeCraft"))
        );
        assert_eq!(
            config_dir_for(ConfigPlatform::Windows, None, Some(appdata), None, None),
            Some(PathBuf::from("C:\\Users\\test\\AppData\\Roaming").join("NodeCraft"))
        );
        assert_eq!(
            config_dir_for(ConfigPlatform::Windows, None, None, Some(userprofile), None),
            Some(PathBuf::from("C:\\Users\\test/AppData/Roaming/NodeCraft"))
        );
        assert_eq!(
            config_dir_for(ConfigPlatform::Unix, Some(home), None, None, None),
            Some(PathBuf::from("/home/test/.config/nodecraft"))
        );
        assert_eq!(
            config_dir_for(ConfigPlatform::Unix, Some(home), None, None, Some(xdg)),
            Some(PathBuf::from("/home/test/.config/nodecraft"))
        );
    }

    fn clipboard_fixture() -> GraphDocument {
        let node =
            |id: &str, node_type: &str, values: Value, x: f64| nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: id.into(),
                node_type: node_type.into(),
                values,
                suppressed: false,
                x,
                y: 0.0,
            };
        let mut document = GraphDocument::new("clipboard");
        document.nodes = vec![
            node("sketch", "sketch", json!({}), 0.0),
            node("translate", "translate", json!({}), 100.0),
            node("loft", "loft", json!({}), 200.0),
        ];
        document.connections = vec![
            nodecraft_session::GraphConnection {
                from: "sketch".into(),
                to: "translate".into(),
                input: "shape".into(),
                out: "sketch".into(),
            },
            nodecraft_session::GraphConnection {
                from: "translate".into(),
                to: "loft".into(),
                input: "sections".into(),
                out: "shape".into(),
            },
        ];
        document
    }

    /// The inspector's list moves a Loft's sections between its ports: each wire keeps the
    /// output it comes from, and undo puts the wires back.
    #[test]
    fn a_new_section_order_moves_the_wires_between_the_loft_ports() {
        let mut document = GraphDocument::new("order");
        for (id, node_type) in
            [("a", "sketch"), ("b", "translate"), ("c", "sketch"), ("d", "sketch"), ("l", "loft")]
        {
            document.nodes.push(GraphNode {
                expressions: Default::default(),
                id: id.into(),
                node_type: node_type.into(),
                values: json!({}),
                suppressed: false,
                x: 0.0,
                y: 0.0,
            });
        }
        // Wired top first, so the order of the loft is not that of the wires.
        for (from, input, out) in [
            ("d", "top", "sketch"),
            ("b", "sections", "shape"),
            ("c", "sections", "sketch"),
            ("a", "bottom", "sketch"),
        ] {
            document.connections.push(GraphConnection {
                from: from.into(),
                to: "l".into(),
                input: input.into(),
                out: out.into(),
            });
        }
        let wires = |session: &Session| -> Vec<(String, String, String)> {
            loft_section_wires(session.document(), "l")
                .into_iter()
                .map(|link| (link.from, link.input, link.out))
                .collect()
        };
        let row = |from: &str, input: &str, out: &str| {
            (from.to_owned(), input.to_owned(), out.to_owned())
        };
        let mut session = Session::new(document);
        let before = wires(&session);
        assert_eq!(
            before,
            [
                row("a", "bottom", "sketch"),
                row("b", "sections", "shape"),
                row("c", "sections", "sketch"),
                row("d", "top", "sketch")
            ]
        );
        let links = loft_section_wires(session.document(), "l");
        session.apply_commands(&reorder_loft_commands(&links, &[1, 0, 3, 2])).expect("reorder");
        assert_eq!(
            wires(&session),
            [
                row("b", "bottom", "shape"),
                row("a", "sections", "sketch"),
                row("d", "sections", "sketch"),
                row("c", "top", "sketch")
            ]
        );
        session.undo().expect("undo");
        assert_eq!(wires(&session), before);
    }

    #[test]
    fn copying_a_single_node_does_not_copy_external_links() {
        let document = clipboard_fixture();
        let selected: HashSet<&str> = ["translate"].into_iter().collect();
        let payload = clipboard_payload(&document, &selected, &HashSet::new()).expect("payload");
        assert_eq!(payload.nodes.len(), 1);
        assert!(payload.connections.is_empty());
    }

    #[test]
    fn copying_a_source_does_not_copy_its_outgoing_link() {
        let document = clipboard_fixture();
        let selected: HashSet<&str> = ["sketch"].into_iter().collect();
        let payload = clipboard_payload(&document, &selected, &HashSet::new()).expect("payload");
        assert_eq!(payload.nodes.len(), 1);
        assert!(payload.connections.is_empty());
    }

    #[test]
    fn copying_a_multiselect_keeps_internal_links_only() {
        let document = clipboard_fixture();
        let selected: HashSet<&str> = ["translate", "loft"].into_iter().collect();
        let payload = clipboard_payload(&document, &selected, &HashSet::new()).expect("payload");
        assert_eq!(payload.nodes.len(), 2);
        assert_eq!(payload.connections.len(), 1);
        assert_eq!(payload.connections[0].from, "translate");
        assert_eq!(payload.connections[0].to, "loft");
    }

    #[test]
    fn pasting_single_loft_does_not_restore_upstream_sections() {
        let document = clipboard_fixture();
        let selected: HashSet<&str> = ["loft"].into_iter().collect();
        let payload = clipboard_payload(&document, &selected, &HashSet::new()).expect("payload");
        let (commands, _, _) = paste_plan(&document, payload, None);
        assert!(commands.iter().any(
            |command| matches!(command, Command::AddNode { node } if node.node_type == "loft")
        ));
        assert!(!commands.iter().any(
            |command| matches!(command, Command::Connect { input, .. } if input == "sections")
        ));
    }

    #[test]
    fn pasting_sources_and_loft_together_reconnects_new_sources() {
        let document = clipboard_fixture();
        let selected: HashSet<&str> = ["sketch", "translate", "loft"].into_iter().collect();
        let payload = clipboard_payload(&document, &selected, &HashSet::new()).expect("payload");
        let (commands, _, _) = paste_plan(&document, payload, None);
        assert!(commands.iter().any(|command| matches!(
            command,
            Command::Connect { from, to, input, .. }
                if input == "sections" && from == "translate-copy1" && to == "loft-copy1"
        )));
    }

    #[test]
    fn pasting_into_a_document_without_the_source_drops_the_cable() {
        let source = clipboard_fixture();
        let selected: HashSet<&str> = ["loft"].into_iter().collect();
        let payload = clipboard_payload(&source, &selected, &HashSet::new()).expect("payload");
        let destination = GraphDocument::new("destination");
        let (commands, _, _) = paste_plan(&destination, payload, None);
        assert!(commands.iter().any(
            |command| matches!(command, Command::AddNode { node } if node.node_type == "loft")
        ));
        assert!(!commands.iter().any(|command| matches!(command, Command::Connect { .. })));
    }

    #[test]
    fn pasted_nodes_apply_to_the_session() {
        let document = clipboard_fixture();
        let selected: HashSet<&str> = ["translate", "loft"].into_iter().collect();
        let payload = clipboard_payload(&document, &selected, &HashSet::new()).expect("payload");
        let (commands, _, _) = paste_plan(&document, payload, None);
        let mut session = Session::new(document);
        session.apply_commands(&commands).expect("paste");
        assert_eq!(session.document().nodes.len(), 5);
        assert!(session.document().connections.iter().any(|link| {
            link.input == "sections" && link.from == "translate-copy1" && link.to == "loft-copy1"
        }));
    }

    #[test]
    fn shake_disconnects_only_cables_crossing_the_selection() {
        let document = history_fixture();
        let selected: HashSet<String> = ["a".to_owned()].into_iter().collect();
        let commands = disconnection_commands_for_selection(&document, &selected);
        assert!(matches!(
            commands.as_slice(),
            [Command::Disconnect { from, to, .. }] if from == "a" && to == "b"
        ));
        let both: HashSet<String> = ["a".to_owned(), "b".to_owned()].into_iter().collect();
        assert!(disconnection_commands_for_selection(&document, &both).is_empty());
    }

    #[test]
    fn graph_interface_cables_can_be_deleted() {
        let mut document = GraphDocument::new("interface");
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "in".into(),
            node_type: "groupinput".into(),
            values: json!({"ports": ["shape"]}),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "out".into(),
            node_type: "groupoutput".into(),
            values: json!({"ports": ["shape"]}),
            suppressed: false,
            x: 120.0,
            y: 0.0,
        });
        document.connections.push(GraphConnection {
            from: "in".into(),
            to: "out".into(),
            input: "shape".into(),
            out: "shape".into(),
        });
        let cables: HashSet<ConnectionKey> = [ConnectionKey {
            from: "in".into(),
            to: "out".into(),
            input: "shape".into(),
            out: "shape".into(),
        }]
        .into_iter()
        .collect();
        let commands = delete_selection_commands(Some(&document), &HashSet::new(), &cables);
        assert_eq!(
            commands,
            vec![Command::Disconnect {
                from: "in".into(),
                to: "out".into(),
                input: "shape".into(),
            }]
        );
    }

    #[test]
    fn deleting_nodes_does_not_disconnect_cables_removed_with_them() {
        let nodes: HashSet<String> = ["a".to_owned()].into_iter().collect();
        let cables: HashSet<ConnectionKey> = [ConnectionKey {
            from: "a".into(),
            to: "b".into(),
            input: "shape".into(),
            out: "shape".into(),
        }]
        .into_iter()
        .collect();
        let commands = delete_selection_commands(None, &nodes, &cables);
        assert_eq!(commands, vec![Command::RemoveNode { id: "a".into() }]);
    }

    #[test]
    fn tool_insert_uses_the_primary_geometry_ports() {
        assert_eq!(
            NodeCraftApp::auto_connect_ports("primitive", "chamfer"),
            Some(("shape", "shape"))
        );
        assert_eq!(
            NodeCraftApp::auto_connect_ports("primitive", "fillet"),
            Some(("shape", "shape"))
        );
        assert_eq!(NodeCraftApp::auto_connect_ports("primitive", "look"), Some(("shape", "shape")));
        assert_eq!(NodeCraftApp::auto_connect_ports("primitive", "boolean"), Some(("a", "shape")));
        assert_eq!(NodeCraftApp::auto_connect_ports("sketch", "loft"), Some(("bottom", "sketch")));
        assert_eq!(NodeCraftApp::auto_connect_ports("exporter", "chamfer"), None);
        assert_eq!(NodeCraftApp::auto_connect_ports("groupoutput", "graph"), None);
        assert_eq!(NodeCraftApp::auto_connect_ports("primitive", "primitive"), None);
    }

    #[test]
    fn auto_connect_splices_inline_when_output_matches() {
        let make_node = |id: &str, ty: &str| GraphNode {
            id: id.into(),
            node_type: ty.into(),
            values: serde_json::json!({}),
            expressions: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let mut doc = GraphDocument::new("splice");
        doc.nodes = vec![make_node("extrude", "extrude"), make_node("place", "translate")];
        doc.connections = vec![GraphConnection {
            from: "extrude".into(),
            to: "place".into(),
            input: "shape".into(),
            out: "shape".into(),
        }];

        // Inserting Fillet (shape -> shape) off Extrude splices Extrude -> Fillet -> Place.
        let cmds = NodeCraftApp::auto_connect_splice_commands(
            &doc,
            "extrude",
            "shape",
            "fillet",
            "shape",
            Some("shape"),
        );
        assert_eq!(
            cmds,
            vec![
                Command::Connect {
                    from: "extrude".into(),
                    to: "fillet".into(),
                    input: "shape".into(),
                    out: "shape".into(),
                },
                Command::Disconnect {
                    from: "extrude".into(),
                    to: "place".into(),
                    input: "shape".into(),
                },
                Command::Connect {
                    from: "fillet".into(),
                    to: "place".into(),
                    input: "shape".into(),
                    out: "shape".into(),
                },
            ]
        );

        // Inserting Exporter (no output) off Extrude connects without unhooking Place.
        let exporter_cmds = NodeCraftApp::auto_connect_splice_commands(
            &doc, "extrude", "shape", "exp", "shape", None,
        );
        assert_eq!(exporter_cmds.len(), 1);

        // Inserting Extrude (sketch -> shape) off Sketch does not hijack Sketch -> Sweep(path).
        let mut sketch_doc = GraphDocument::new("sketch-branch");
        sketch_doc.nodes = vec![make_node("s", "sketch"), make_node("sw", "sweep")];
        sketch_doc.connections = vec![GraphConnection {
            from: "s".into(),
            to: "sw".into(),
            input: "path".into(),
            out: "sketch".into(),
        }];
        let extrude_cmds = NodeCraftApp::auto_connect_splice_commands(
            &sketch_doc,
            "s",
            "sketch",
            "e",
            "profile",
            Some("shape"),
        );
        assert_eq!(extrude_cmds.len(), 1);
    }

    #[test]
    fn auto_connect_inherits_parent_frame_membership() {
        let make_node = |id: &str, ty: &str| GraphNode {
            id: id.into(),
            node_type: ty.into(),
            values: serde_json::json!({}),
            expressions: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let mut doc = GraphDocument::new("framed");
        doc.nodes = vec![make_node("box", "solid")];
        doc.groups = vec![nodecraft_session::NodeGroup {
            id: "frame_1".into(),
            name: "Chassis".into(),
            color: "#334155".into(),
            nodes: vec!["box".into()],
            notes: Vec::new(),
            x: 0.0,
            y: 0.0,
            width: 300.0,
            height: 200.0,
        }];

        let cmds = NodeCraftApp::auto_connect_splice_commands(
            &doc,
            "box",
            "shape",
            "fillet",
            "shape",
            Some("shape"),
        );
        assert!(
            cmds.iter().any(|cmd| matches!(
                cmd,
                Command::SetGroup { group }
                    if group.id == "frame_1"
                        && group.nodes == vec!["box".to_owned(), "fillet".to_owned()]
            )),
            "auto-connecting off a framed parent must add the new node to the same frame"
        );
    }

    #[test]
    fn auto_connect_placement_pushes_downstream_and_close_nodes_down() {
        let step_y = f64::from(NODE_HEIGHT) + 56.0;
        let make_node = |id: &str, ty: &str, x: f64, y: f64| GraphNode {
            id: id.into(),
            node_type: ty.into(),
            values: serde_json::json!({}),
            expressions: Default::default(),
            suppressed: false,
            x,
            y,
        };
        let mut doc = GraphDocument::new("push-down");
        doc.nodes = vec![
            make_node("extrude", "extrude", 0.0, 0.0),
            make_node("place", "translate", 0.0, step_y),
            make_node("look", "look", 0.0, step_y * 2.0),
            // A nearby unconnected node sitting right below `look`.
            make_node("nearby", "look", 10.0, step_y * 3.0 - 10.0),
        ];
        doc.connections = vec![
            GraphConnection {
                from: "extrude".into(),
                to: "place".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
            GraphConnection {
                from: "place".into(),
                to: "look".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
        ];
        let added = make_node("fillet", "fillet", 0.0, 0.0);
        let initial = NodeCraftApp::auto_connect_position(
            0.0,
            0.0,
            node_width(&doc.nodes[0]),
            node_width(&added),
        );
        let (x, y, moved) =
            NodeCraftApp::auto_connect_placement(&doc, &added, "extrude", initial, CableRouting::J);
        assert_eq!((x, y), initial, "inserted node stays centered below source");
        let moved_map: HashMap<&str, (f64, f64)> =
            moved.iter().map(|(id, px, py)| (id.as_str(), (*px, *py))).collect();
        let (place_x, place_y) = moved_map["place"];
        let (look_x, look_y) = moved_map["look"];
        let (nearby_x, nearby_y) = moved_map["nearby"];
        assert_eq!(place_x, 0.0, "downstream node moves down, not sideways");
        assert_eq!(look_x, 0.0, "downstream child moves down, not sideways");
        assert_eq!(nearby_x, 10.0, "nearby node moves down, not sideways");
        assert!(place_y >= y + f64::from(NODE_HEIGHT) + 56.0 - 1e-6);
        assert!(look_y > place_y);
        assert!(nearby_y > look_y);
    }

    #[test]
    fn free_node_placement_puts_nodes_below_without_overlap() {
        let mut document = history_fixture();
        let max_y = document
            .nodes
            .iter()
            .map(|node| node.y + f64::from(node_extent(node).height))
            .fold(f64::NEG_INFINITY, f64::max);
        let template = document.nodes[0].clone();
        let first = GraphNode {
            expressions: Default::default(),
            id: "free-one".into(),
            ..template.clone()
        };
        let (x1, y1) = NodeCraftApp::free_node_placement(&document, &first);
        assert!(y1 >= max_y);
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            x: x1,
            y: y1,
            ..first.clone()
        });
        let second =
            GraphNode { expressions: Default::default(), id: "free-two".into(), ..template };
        let (x2, y2) = NodeCraftApp::free_node_placement(&document, &second);
        let first_rect = node_extent(&first).padded_rect(x1, y1);
        let second_rect = node_extent(&second).padded_rect(x2, y2);
        assert!(!first_rect.intersects(second_rect));
    }

    #[test]
    fn auto_connect_placement_avoids_an_existing_node() {
        let mut document = history_fixture();
        let mut blocker = document.nodes[0].clone();
        blocker.id = "blocker".into();
        blocker.node_type = "chamfer".into();
        blocker.x = 0.0;
        blocker.y = f64::from(NODE_HEIGHT + 56.0);
        document.nodes.push(blocker.clone());
        let mut added = blocker.clone();
        added.id = "new".into();
        added.node_type = "fillet".into();
        let initial = NodeCraftApp::auto_connect_position(
            document.nodes[0].x,
            document.nodes[0].y,
            node_width(&document.nodes[0]),
            node_width(&added),
        );
        let (x, y, moved) =
            NodeCraftApp::auto_connect_placement(&document, &added, "a", initial, CableRouting::J);
        let placed = egui::Rect::from_min_size(
            egui::pos2(x as f32, y as f32),
            egui::vec2(node_width(&added), NODE_HEIGHT),
        );
        let (blocker_x, blocker_y) = moved
            .iter()
            .find(|(id, _, _)| id == "blocker")
            .map(|(_, x, y)| (*x, *y))
            .unwrap_or((blocker.x, blocker.y));
        let blocked = egui::Rect::from_min_size(
            egui::pos2(blocker_x as f32, blocker_y as f32),
            egui::vec2(node_width(&blocker), NODE_HEIGHT),
        );
        assert!(!placed.intersects(blocked));
    }

    #[test]
    fn auto_connect_placement_moves_a_blocked_branch_and_children() {
        let mut document = history_fixture();
        let y = f64::from(NODE_HEIGHT + 56.0);
        let mut blocker = document.nodes[0].clone();
        blocker.id = "blocker".into();
        blocker.node_type = "chamfer".into();
        blocker.x = 0.0;
        blocker.y = y;
        let mut child = blocker.clone();
        child.id = "child".into();
        child.node_type = "fillet".into();
        child.y = y + f64::from(NODE_HEIGHT) + 24.0;
        let blocker_width = f64::from(node_width(&blocker));
        let mut right = blocker.clone();
        right.id = "right".into();
        right.x = blocker_width + 28.0;
        right.y = y;
        let mut left = blocker.clone();
        left.id = "left".into();
        left.x = -blocker_width - 28.0;
        left.y = y;
        let mut below = blocker.clone();
        below.id = "below".into();
        below.x = 0.0;
        below.y = y + f64::from(NODE_HEIGHT) + 28.0;
        document.nodes.extend([blocker.clone(), child, right, left, below]);
        document.connections.push(GraphConnection {
            from: "blocker".into(),
            to: "child".into(),
            input: "shape".into(),
            out: "shape".into(),
        });
        let mut added = blocker.clone();
        added.id = "new".into();
        added.node_type = "fillet".into();
        let initial = NodeCraftApp::auto_connect_position(
            document.nodes[0].x,
            document.nodes[0].y,
            node_width(&document.nodes[0]),
            node_width(&added),
        );
        let (x, y, moved) =
            NodeCraftApp::auto_connect_placement(&document, &added, "a", initial, CableRouting::J);
        let moved_ids: HashSet<&str> = moved.iter().map(|(id, _, _)| id.as_str()).collect();
        assert!(moved_ids.contains("blocker"), "{moved:?}");
        assert!(moved_ids.contains("child"), "{moved:?}");
        let placed = egui::Rect::from_min_size(
            egui::pos2(x as f32, y as f32),
            egui::vec2(node_width(&added), NODE_HEIGHT),
        );
        for node in &document.nodes {
            let (nx, ny) = moved
                .iter()
                .find(|(id, _, _)| id == &node.id)
                .map(|(_, x, y)| (*x, *y))
                .unwrap_or((node.x, node.y));
            let rect = egui::Rect::from_min_size(
                egui::pos2(nx as f32, ny as f32),
                egui::vec2(node_width(node), NODE_HEIGHT),
            );
            assert!(!placed.intersects(rect), "{} overlaps new node", node.id);
        }
    }

    #[test]
    fn breadcrumb_stays_above_node_canvas_after_canvas_click() {
        let ctx = egui::Context::default();
        let cc = eframe::CreationContext::_new_kittest(ctx.clone());
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 800.0));
        let panel = egui::Rect::from_min_size(egui::pos2(60.0, 48.0), egui::vec2(520.0, 720.0));
        let canvas_id = egui::LayerId::new(egui::Order::Foreground, egui::Id::new("node-editor"));
        let breadcrumb_id =
            egui::LayerId::new(BREADCRUMB_LAYER_ORDER, egui::Id::new("node-editor-breadcrumb"));

        let run_frame = |app: &mut NodeCraftApp, events: Vec<egui::Event>| {
            let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
            let mut out = ctx.run_ui(input, |ui| {
                egui::Area::new(egui::Id::new("node-editor"))
                    .order(egui::Order::Foreground)
                    .fixed_pos(panel.min)
                    .interactable(true)
                    .show(ui.ctx(), |ui| {
                        let _ = ui.allocate_exact_size(panel.size(), egui::Sense::click_and_drag());
                    });
                app.show_breadcrumb(ui.ctx(), panel);
            });
            out.textures_delta.clear();
        };

        run_frame(&mut app, Vec::new());
        // Simulate clicking inside the node canvas, which promotes `node-editor`
        // within `Order::Foreground`.
        let click_pos = panel.center();
        run_frame(
            &mut app,
            vec![
                egui::Event::PointerMoved(click_pos),
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: Default::default(),
                },
            ],
        );
        run_frame(&mut app, Vec::new());

        let top_at_breadcrumb = ctx.layer_id_at(panel.min + egui::vec2(24.0, 16.0));
        assert_eq!(
            top_at_breadcrumb,
            Some(breadcrumb_id),
            "breadcrumb must remain above the node canvas after clicking the canvas (canvas={canvas_id:?})",
        );
    }

    #[test]
    fn tool_dock_menu_renders_above_breadcrumb() {
        assert!(POPUP_MENU_LAYER_ORDER > BREADCRUMB_LAYER_ORDER);
        let ctx = egui::Context::default();
        let cc = eframe::CreationContext::_new_kittest(ctx.clone());
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 560.0));
        let workspace = egui::Rect::from_min_size(egui::pos2(0.0, 32.0), egui::vec2(1280.0, 528.0));
        let panel = app.node_editor.panel_rect(workspace);
        app.open_tool_menu(nodecraft_node_contract::DockSection::Modify, false);

        let menu_id =
            egui::LayerId::new(POPUP_MENU_LAYER_ORDER, egui::Id::new("node-tool-dock-menu"));
        let breadcrumb_id =
            egui::LayerId::new(BREADCRUMB_LAYER_ORDER, egui::Id::new("node-editor-breadcrumb"));

        let mut run_frame = || {
            let input = egui::RawInput { screen_rect: Some(screen), ..Default::default() };
            let mut out = ctx.run_ui(input, |ui| {
                app.show_tool_dock(ui.ctx(), workspace, None);
                app.show_breadcrumb(ui.ctx(), panel);
            });
            out.textures_delta.clear();
        };
        run_frame();
        run_frame();

        let menu_rect = app.tool_menu_rect.expect("Modify tool menu must be open");
        let breadcrumb_rect =
            egui::Rect::from_min_size(panel.min + egui::vec2(16.0, 7.0), egui::vec2(220.0, 22.0));
        let overlap = menu_rect.intersect(breadcrumb_rect);
        assert!(
            overlap.is_positive(),
            "expected Modify menu ({menu_rect:?}) to overlap breadcrumb ({breadcrumb_rect:?}) on a compact workspace"
        );
        let top_at_overlap = ctx.layer_id_at(overlap.center());
        assert_eq!(
            top_at_overlap,
            Some(menu_id),
            "tool dock menu must paint above the breadcrumb bar (breadcrumb={breadcrumb_id:?})",
        );
    }

    #[test]
    fn empty_sketch_display_frame_preserves_camera_instead_of_zooming_in() {
        let ctx = egui::Context::default();
        let cc = eframe::CreationContext::_new_kittest(ctx);
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        app.viewport.camera.distance = 85.0;
        let initial_distance = app.viewport.camera.distance;

        let mut empty_frame = nodecraft_display::service::DisplayFrame {
            revision: 1,
            snapshot_id: 1,
            ..Default::default()
        };
        empty_frame.breakpoint.insert(
            "sketch".to_owned(),
            nodecraft_display::PartPlans {
                plans: Vec::new(),
                stats: Vec::new(),
                bounds_mesh: Mesh::default(),
            },
        );
        app.apply_display_frame(&empty_frame, "sketch", false, false);
        assert!(app.mesh.is_none(), "an empty sketch frame must not install a placeholder mesh");
        assert_eq!(
            app.viewport.camera.distance, initial_distance,
            "creating a sketch must not refit the camera to an empty mesh's 1 mm fallback radius",
        );

        // Even when a downstream feature produces its first non-empty mesh while
        // the user is actively editing a sketch, the camera must stay put.
        app.editing_sketch = Some("sketch".to_owned());
        app.preserve_view_for_next_mesh = false;
        let mut first_mesh_frame = nodecraft_display::service::DisplayFrame {
            revision: 2,
            snapshot_id: 2,
            ..Default::default()
        };
        first_mesh_frame.breakpoint.insert(
            "extrude".to_owned(),
            nodecraft_display::PartPlans {
                plans: Vec::new(),
                stats: Vec::new(),
                bounds_mesh: app_pick_mesh(),
            },
        );
        app.apply_display_frame(&first_mesh_frame, "extrude", false, false);
        assert_eq!(
            app.viewport.camera.distance, initial_distance,
            "an active sketch edit must not auto-fit the camera on the first generated mesh",
        );
    }

    #[test]
    fn entering_a_topology_selection_keeps_the_viewport_camera() {
        // Once the camera is initialized (or preservation was explicitly requested),
        // no node or breakpoint evaluation moves the 3D viewport camera; only the
        // initial uninitialized load frames the scene.
        assert!(!mesh_preserves_camera(false, false, false, false, false));
        assert!(mesh_preserves_camera(true, true, true, false, false));
        assert!(mesh_preserves_camera(true, true, false, false, false));
        assert!(mesh_preserves_camera(true, true, false, true, false));
        assert!(mesh_preserves_camera(false, false, false, true, false));
        assert!(mesh_preserves_camera(true, true, true, false, true));
        assert!(mesh_preserves_camera(true, true, false, true, true));
    }

    #[test]
    fn sketch_view_plane_follows_downstream_translate_transform() {
        let base = nodecraft_exact::DatumPlane::world("xy", 0.0).expect("xy plane");
        let affine = nodecraft_session::placement::Affine3::from_translate(&serde_json::json!({
            "x": 408.0,
            "y": -125.0,
            "z": 115.0,
            "rx": 0.0,
            "ry": 90.0,
            "rz": 0.0,
        }));
        let placed = transform_datum_plane(base, affine);
        assert!((placed.origin[0] - 408.0).abs() < 1e-6);
        assert!((placed.origin[1] - (-125.0)).abs() < 1e-6);
        assert!((placed.origin[2] - 115.0).abs() < 1e-6);
        // Rotating XY plane +90° around Y maps +Z normal to +X and +X axis to -Z.
        assert!((placed.normal[0] - 1.0).abs() < 1e-6);
        assert!(placed.normal[1].abs() < 1e-6);
        assert!(placed.normal[2].abs() < 1e-6);
        assert!(placed.x[0].abs() < 1e-6);
        assert!((placed.x[2] - (-1.0)).abs() < 1e-6);
        assert!((placed.y[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn only_a_captures_own_screenshot_event_can_answer_it() {
        assert_eq!(
            screenshot_event_id(&egui::UserData::default()),
            None,
            "an uncorrelated screenshot event must not answer a capture"
        );
        assert_eq!(screenshot_event_id(&egui::UserData::new(7_u64)), Some(7));
    }

    #[test]
    fn a_control_capture_reports_timeout_without_closing_the_app() {
        let request = CaptureRequest {
            path: PathBuf::from("capture.png"),
            id: 3,
            reply: None,
            exit_after: false,
            model_only: true,
            saved_chrome: None,
            saved_grid: None,
            saved_camera: None,
            started: Instant::now(),
            frames: 0,
            requests: 0,
        };
        let text = request.finish(Err("screenshot timed out".to_owned()));
        let value: serde_json::Value = serde_json::from_str(&text).expect("capture reply JSON");
        assert_eq!(value["ok"], serde_json::Value::Bool(false));
        assert_eq!(value["error"], serde_json::Value::String("screenshot timed out".into()));
        assert!(!request.exit_after, "a control capture must keep the app running");
    }

    #[test]
    fn a_stale_frame_cannot_consume_a_view_request() {
        let request = ViewRequest { tab_id: 7, target: "t2".to_owned(), minimum_revision: 10 };
        assert!(
            !view_request_matches(Some(&request), 7, "t2", 10),
            "a frame already in flight must not frame the old geometry"
        );
        assert!(!view_request_matches(Some(&request), 7, "t2", 9));
        assert!(view_request_matches(Some(&request), 7, "t2", 11));
        assert!(!view_request_matches(Some(&request), 8, "t2", 11));
        assert!(!view_request_matches(Some(&request), 7, "t1", 11));
        assert!(!view_request_matches(None, 7, "t2", 11));
    }

    #[test]
    fn selection_spec_defers_to_the_node_opting_in() {
        assert_eq!(
            NodeCraftApp::selection_spec("chamfer"),
            Some(("edges", crate::viewport::SelectionMode::Edge))
        );
        assert_eq!(
            NodeCraftApp::selection_spec("shell"),
            Some(("faces", crate::viewport::SelectionMode::Face))
        );
        for node_type in ["extrude", "offsetfaces"] {
            assert_eq!(
                NodeCraftApp::selection_spec(node_type),
                Some(("faces", crate::viewport::SelectionMode::Face)),
                "{node_type} opts into face selection",
            );
        }
        assert_eq!(NodeCraftApp::selection_spec("primitive"), None);
    }

    #[test]
    fn auto_connected_nodes_align_below_their_source() {
        let source = history_fixture().nodes[0].clone();
        let mut added = source.clone();
        added.node_type = "chamfer".to_owned();
        let (x, y) = NodeCraftApp::auto_connect_position(
            source.x,
            source.y,
            node_width(&source),
            node_width(&added),
        );
        assert_eq!(y, source.y + f64::from(NODE_HEIGHT) + 56.0);
        assert_eq!(x, source.x + f64::from(node_width(&source) - node_width(&added)) * 0.5);
    }

    #[test]
    fn viewer_overlay_rect_excludes_panel_and_inspector() {
        let viewport = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1000.0, 700.0));
        let node_panel = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(300.0, 700.0));
        let inspector =
            egui::Rect::from_min_max(egui::pos2(700.0, 300.0), egui::pos2(1000.0, 700.0));
        let viewer = viewer_content_rect(viewport, node_panel, inspector);
        assert_eq!(viewer.left(), 300.0);
        assert_eq!(viewer.right(), 700.0);
        assert_eq!(viewer.top(), 0.0);
        assert_eq!(viewer.bottom(), 700.0);
    }

    #[test]
    fn undo_movement_animation_only_tracks_moved_nodes() {
        let before_document = history_fixture();
        let mut after_document = before_document.clone();
        after_document.nodes[1].x = 240.0;
        let before = node_positions(&before_document);
        let after = node_positions(&after_document);
        let (start, end) = moved_positions(&before, &after);
        assert_eq!(start.len(), 1);
        assert_eq!(start.get("b"), Some(&(100.0, 0.0)));
        assert_eq!(end.get("b"), Some(&(240.0, 0.0)));
    }

    fn app_pick_mesh() -> Mesh {
        Mesh {
            vertices: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
            faces: vec![[0, 1, 2], [0, 2, 3]],
            face_groups: vec!["face:0".to_owned(), "face:0".to_owned()],
            ..Default::default()
        }
    }

    fn run_app_ui(
        app: &mut NodeCraftApp,
        ctx: &egui::Context,
        frame: &mut eframe::Frame,
        screen: egui::Rect,
        events: Vec<egui::Event>,
    ) {
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                focused: true,
                ..Default::default()
            },
            |ui| app.ui_inner(ui, frame),
        );
        output.textures_delta.clear();
    }

    fn run_app_frame(
        app: &mut NodeCraftApp,
        ctx: &egui::Context,
        frame: &mut eframe::Frame,
        screen: egui::Rect,
        events: Vec<egui::Event>,
    ) {
        app.logic_inner(ctx, frame);
        run_app_ui(app, ctx, frame, screen, events);
    }

    fn settle_app(
        app: &mut NodeCraftApp,
        ctx: &egui::Context,
        frame: &mut eframe::Frame,
        screen: egui::Rect,
    ) {
        for _ in 0..300 {
            run_app_frame(app, ctx, frame, screen, Vec::new());
            if app.eval_pending.is_none() && app.pending_display.is_none() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    fn click_app(
        app: &mut NodeCraftApp,
        ctx: &egui::Context,
        frame: &mut eframe::Frame,
        screen: egui::Rect,
        point: egui::Pos2,
    ) {
        let primary = egui::PointerButton::Primary;
        run_app_frame(app, ctx, frame, screen, vec![egui::Event::PointerMoved(point)]);
        run_app_frame(
            app,
            ctx,
            frame,
            screen,
            vec![egui::Event::PointerButton {
                pos: point,
                button: primary,
                pressed: true,
                modifiers: Default::default(),
            }],
        );
        // The headless app has no GPU tessellation, so install the CPU mesh the
        // CPU pick path needs after the frame's polling has run.
        app.logic_inner(ctx, frame);
        app.viewport.set_plans(Vec::new());
        app.viewport.set_mesh(Some(&app_pick_mesh()));
        run_app_ui(
            app,
            ctx,
            frame,
            screen,
            vec![egui::Event::PointerButton {
                pos: point,
                button: primary,
                pressed: false,
                modifiers: Default::default(),
            }],
        );
        settle_app(app, ctx, frame, screen);
    }

    fn shell_volume(app: &NodeCraftApp) -> Option<f64> {
        let (_, evaluation) = app.last_exact.as_ref()?;
        let part = evaluation.exact_parts.get("shell")?;
        let breps = part.realized_breps().ok()?;
        let record = nodecraft_step::record_of_brep(breps.first()?).ok()?;
        nodecraft_step::record_volume(&record).ok()
    }

    /// Shown the shell's input body during face selection, a viewport click must
    /// reach the `faces` value, keep the session open, toggle on a second click,
    /// highlight the committed faces and leave a valid shell behind when the
    /// session ends.
    #[test]
    fn shell_face_selection_picks_toggles_and_persists_end_to_end() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let cc = eframe::CreationContext::_new_kittest(ctx.clone());
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let node = |id: &str, node_type: &str, values: Value| GraphNode {
            expressions: Default::default(),
            id: id.into(),
            node_type: node_type.into(),
            values,
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let mut document = GraphDocument::new("shell-face-selection");
        document.nodes.push(node(
            "box",
            "primitive",
            json!({"primitiveType": "box", "length": 20.0, "width": 20.0, "height": 20.0}),
        ));
        document.nodes.push(node(
            "shell",
            "shell",
            json!({"thickness": 1.0, "direction": "inward", "faces": []}),
        ));
        document.connections.push(GraphConnection {
            from: "box".into(),
            to: "shell".into(),
            input: "shape".into(),
            out: "shape".into(),
        });
        app.open_session(Session::new(document), None, "shell face selection".to_owned());
        app.selected_nodes.clear();
        app.selected_nodes.insert("shell".to_owned());
        app.viewer_breakpoint = Some("shell".to_owned());

        let mut frame = eframe::Frame::_new_kittest();
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1200.0, 800.0));
        // A previous tab's large default document can still be finishing on the
        // worker. Wait for this test's own target, not just any exact result.
        for _ in 0..2000 {
            run_app_frame(&mut app, &ctx, &mut frame, screen, Vec::new());
            if app.last_exact.as_ref().is_some_and(|(_, evaluation)| evaluation.target == "shell") {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(app.eval_target.as_deref(), Some("shell"), "the closed shell evaluated");
        let closed_volume = shell_volume(&app).expect("closed shell exact body");

        assert!(app.begin_selection_session("shell", "faces"), "inspector starts face selection");
        settle_app(&mut app, &ctx, &mut frame, screen);
        assert_eq!(app.viewport.selection_mode(), crate::viewport::SelectionMode::Face);
        assert_eq!(app.eval_target.as_deref(), Some("box"));
        assert_eq!(app.viewport.displayed_target(), Some("box"));
        assert!(app.face_pick_target.as_deref() == Some("box"));

        // The regression: validation used the breakpoint closure while the
        // display evaluated the feature's input, so every frame resubmitted a
        // cached evaluation and a fresh display snapshot. That changed the GPU
        // pick scene under the click and the face pick was dropped as stale.
        let settled_evaluations = (app.eval_next, app.display_next);
        for _ in 0..20 {
            run_app_frame(&mut app, &ctx, &mut frame, screen, Vec::new());
        }
        assert_eq!(
            (app.eval_next, app.display_next),
            settled_evaluations,
            "an idle face session must not resubmit its display every frame",
        );

        let shell_faces = |app: &NodeCraftApp| {
            let node = app
                .session
                .as_ref()
                .expect("session")
                .document()
                .nodes
                .iter()
                .find(|node| node.id == "shell")
                .expect("shell");
            crate::inspector::topology_reference_ids(node, "faces")
        };
        let panel = app.node_editor.panel_rect(screen);
        let face_point =
            egui::pos2(panel.right() + (screen.right() - panel.right()) * 0.5, screen.center().y);
        click_app(&mut app, &ctx, &mut frame, screen, face_point);
        assert_eq!(shell_faces(&app), vec!["face:0".to_owned()]);
        assert_eq!(app.viewport.selection_mode(), crate::viewport::SelectionMode::Face);
        assert!(
            app.viewport.selected_faces().contains("face:0"),
            "the committed face must highlight in the viewport",
        );

        click_app(&mut app, &ctx, &mut frame, screen, face_point);
        assert!(shell_faces(&app).is_empty(), "a second click toggles the same face off");
        assert!(
            app.viewport.selected_faces().is_empty(),
            "the removed face must stop highlighting",
        );

        click_app(&mut app, &ctx, &mut frame, screen, face_point);
        assert_eq!(shell_faces(&app), vec!["face:0".to_owned()]);
        click_app(
            &mut app,
            &ctx,
            &mut frame,
            screen,
            egui::pos2(panel.right() + 30.0, screen.top() + 80.0),
        );
        assert_eq!(
            app.viewport.selection_mode(),
            crate::viewport::SelectionMode::Object,
            "an empty click ends the session",
        );
        assert!(app.face_pick_target.is_none());
        assert_eq!(shell_faces(&app), vec!["face:0".to_owned()], "the opening persists");
        assert_eq!(app.eval_target.as_deref(), Some("shell"));
        let opened_volume = shell_volume(&app).expect("opened shell exact body");
        assert!(
            (opened_volume - closed_volume).abs() > 1.0,
            "the shell re-evaluated with the picked face removed: {closed_volume} -> {opened_volume}",
        );

        // Escape clears the edit target; it does not end a topology session.
        assert!(app.begin_selection_session("shell", "faces"));
        settle_app(&mut app, &ctx, &mut frame, screen);
        run_app_frame(
            &mut app,
            &ctx,
            &mut frame,
            screen,
            vec![egui::Event::Key {
                key: egui::Key::Escape,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Default::default(),
            }],
        );
        assert_eq!(
            app.viewport.selection_mode(),
            crate::viewport::SelectionMode::Face,
            "Escape keeps the topology session",
        );
    }

    #[test]
    fn control_script_create_edit_and_state_round_trip() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let cc = eframe::CreationContext::_new_kittest(ctx);
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        app.open_session(
            Session::new(GraphDocument::new("script-control")),
            None,
            "script control test".to_owned(),
        );

        let initial_state: Value = serde_json::from_str(
            &app.execute_control_command(control_server::Command::ScriptEditorState),
        )
        .expect("initial script state JSON");
        assert_eq!(initial_state["open"], Value::Bool(false));
        assert_eq!(initial_state["node_id"], Value::Null);

        let initial_code = "fn controls() {\n    [length(\"width\", \"Width\", 20.0, 2.0, 100.0, 1.0)]\n}\nscx.box(width, 10.0, 10.0)";
        let created: Value = serde_json::from_str(&app.execute_control_command(
            control_server::Command::CreateScriptNode {
                name: Some("Block".to_owned()),
                code: Some(initial_code.to_owned()),
                params: Some(serde_json::Map::from_iter([("width".to_owned(), json!(40.0))])),
                connect_from: None,
                open_editor: true,
            },
        ))
        .expect("create script JSON");
        assert_eq!(created["ok"], Value::Bool(true));
        let node_id = created["node_id"].as_str().expect("created node_id").to_owned();
        assert_eq!(created["controls"].as_array().map(Vec::len), Some(1));
        assert_eq!(created["controls"][0]["key"], json!("width"));
        assert_eq!(created["inputs"], json!(["shape"]));
        assert_eq!(created["outputs"], json!(["shape"]));
        assert_eq!(created["diagnostics"].as_array().map(Vec::len), Some(0));

        // Range splice: replace "box" with "sphere" or change 10.0 -> 25.0.
        let target = "10.0, 10.0)";
        let start_char = initial_code.chars().count() - target.chars().count();
        let end_char = start_char + "10.0".chars().count();
        let edited: Value = serde_json::from_str(&app.execute_control_command(
            control_server::Command::EditScriptNode {
                node: None,
                code: None,
                replace_range: Some((start_char, end_char, "25.0".to_owned())),
                name: Some("Wide Block".to_owned()),
                params: None,
                open_editor: None,
            },
        ))
        .expect("edit script JSON");
        assert_eq!(edited["ok"], Value::Bool(true));
        assert_eq!(edited["node_id"], json!(node_id));
        assert_eq!(edited["controls"][0]["key"], json!("width"));
        assert_eq!(edited["caret"]["char_offset"], json!(start_char + 4));
        assert_eq!(edited["caret"]["line"], json!(4));
        assert_eq!(edited["selection"], Value::Null);
        assert_eq!(edited["diagnostics"].as_array().map(Vec::len), Some(0));

        let state: Value = serde_json::from_str(
            &app.execute_control_command(control_server::Command::ScriptEditorState),
        )
        .expect("script editor state JSON");
        assert_eq!(state["open"], Value::Bool(true));
        assert_eq!(state["node_id"], json!(node_id));
        assert_eq!(state["name"], json!("Wide Block"));
        assert_eq!(state["dirty"], Value::Bool(false));
        assert_eq!(state["caret"]["char_offset"], json!(start_char + 4));
        assert_eq!(state["caret"]["line"], json!(4));
        assert_eq!(state["selection"], Value::Null);
        assert_eq!(state["controls"][0]["key"], json!("width"));
        assert_eq!(state["inputs"], json!(["shape"]));
        assert_eq!(state["outputs"], json!(["shape"]));
        assert_eq!(state["diagnostics"].as_array().map(Vec::len), Some(0));
        assert!(state["code"].as_str().is_some_and(|c| c.ends_with("25.0, 10.0)")));

        // Introduce a syntax error and confirm diagnostics report it.
        let broken: Value = serde_json::from_str(&app.execute_control_command(
            control_server::Command::EditScriptNode {
                node: Some(node_id.clone()),
                code: Some("let broken = ;".to_owned()),
                replace_range: None,
                name: None,
                params: None,
                open_editor: None,
            },
        ))
        .expect("broken edit JSON");
        assert_eq!(broken["ok"], Value::Bool(true));
        assert!(
            broken["diagnostics"].as_array().is_some_and(|diags| !diags.is_empty()),
            "syntax error should surface in diagnostics"
        );
    }

    #[test]
    fn script_ports_sync_connect_and_prune_stale_connections() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let cc = eframe::CreationContext::_new_kittest(ctx);
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        let mut document = GraphDocument::new("script-ports");
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "box_a".to_owned(),
            node_type: "primitive".to_owned(),
            values: json!({ "primitiveType": "box" }),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "box_b".to_owned(),
            node_type: "primitive".to_owned(),
            values: json!({ "primitiveType": "box" }),
            suppressed: false,
            x: 0.0,
            y: 120.0,
        });
        document.nodes.push(GraphNode {
            expressions: Default::default(),
            id: "sink".to_owned(),
            node_type: "look".to_owned(),
            values: json!({}),
            suppressed: false,
            x: 400.0,
            y: 0.0,
        });
        app.open_session(Session::new(document), None, "script ports test".to_owned());

        let code_v1 = "fn inputs() { [\"target\", \"item\"] }\nfn outputs() { [\"shape\"] }\nscx.subtract(target, item)";
        let created: Value = serde_json::from_str(&app.execute_control_command(
            control_server::Command::CreateScriptNode {
                name: Some("Cutter".to_owned()),
                code: Some(code_v1.to_owned()),
                params: None,
                connect_from: Some("box_a".to_owned()),
                open_editor: true,
            },
        ))
        .expect("create script JSON");
        assert_eq!(created["ok"], Value::Bool(true));
        let node_id = created["node_id"].as_str().expect("node_id").to_owned();
        assert_eq!(created["inputs"], json!(["target", "item"]));
        assert_eq!(created["outputs"], json!(["shape"]));

        {
            let doc = app.session.as_ref().expect("session").document();
            assert!(doc.connections.iter().any(|link| {
                link.from == "box_a" && link.to == node_id && link.input == "target"
            }));
        }

        // Wire second input `item` and outgoing `shape`.
        assert!(app.apply_commands(
            &[
                Command::Connect {
                    from: "box_b".to_owned(),
                    to: node_id.clone(),
                    input: "item".to_owned(),
                    out: "shape".to_owned(),
                },
                Command::Connect {
                    from: node_id.clone(),
                    to: "sink".to_owned(),
                    input: "shape".to_owned(),
                    out: "shape".to_owned(),
                },
            ],
            Some("wire-test"),
        ));

        // Edit script to drop `target` and rename output to `result`.
        let code_v2 = "fn inputs() { [\"item\"] }\nfn outputs() { [\"result\"] }\nitem";
        let edited: Value = serde_json::from_str(&app.execute_control_command(
            control_server::Command::EditScriptNode {
                node: Some(node_id.clone()),
                code: Some(code_v2.to_owned()),
                replace_range: None,
                name: None,
                params: None,
                open_editor: None,
            },
        ))
        .expect("edit script JSON");
        assert_eq!(edited["ok"], Value::Bool(true));
        assert_eq!(edited["inputs"], json!(["item"]));
        assert_eq!(edited["outputs"], json!(["result"]));

        let doc = app.session.as_ref().expect("session").document();
        let script_node = doc.nodes.iter().find(|n| n.id == node_id).expect("script node");
        assert_eq!(script_node.values["inputs"], json!(["item"]));
        assert_eq!(script_node.values["outputs"], json!(["result"]));
        assert!(
            !doc.connections.iter().any(|link| link.to == node_id && link.input == "target"),
            "stale incoming `target` connection must be removed"
        );
        assert!(
            doc.connections.iter().any(|link| link.to == node_id && link.input == "item"),
            "surviving incoming `item` connection must remain"
        );
        assert!(
            !doc.connections.iter().any(|link| link.from == node_id && link.out == "shape"),
            "stale outgoing `shape` connection must be removed"
        );
    }

    #[test]
    fn control_graph_mutations_are_undoable() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let cc = eframe::CreationContext::_new_kittest(ctx);
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        app.open_session(
            Session::new(GraphDocument::new("mcp-edit-test")),
            None,
            "mcp edit test".to_owned(),
        );

        let added_a: Value =
            serde_json::from_str(&app.execute_control_command(control_server::Command::AddNode {
                id: Some("box_1".to_owned()),
                node_type: "solid".to_owned(),
                values: Some(json!({"primitiveType": "box", "length": 12.0})),
                x: Some(0.0),
                y: Some(0.0),
            }))
            .expect("add box_1");
        assert_eq!(added_a["ok"], Value::Bool(true));

        let added_b: Value =
            serde_json::from_str(&app.execute_control_command(control_server::Command::AddNode {
                id: Some("move_1".to_owned()),
                node_type: "translate".to_owned(),
                values: Some(json!({"z": 5.0})),
                x: Some(0.0),
                y: Some(160.0),
            }))
            .expect("add move_1");
        assert_eq!(added_b["ok"], Value::Bool(true));

        let wired: Value =
            serde_json::from_str(&app.execute_control_command(control_server::Command::Connect {
                from: "box_1".to_owned(),
                to: "move_1".to_owned(),
                input: "shape".to_owned(),
                out: "shape".to_owned(),
            }))
            .expect("connect");
        assert_eq!(wired["ok"], Value::Bool(true));

        let framed: Value = serde_json::from_str(&app.execute_control_command(
            control_server::Command::UpsertFrame {
                id: Some("f1".to_owned()),
                name: Some("Stage".to_owned()),
                color: Some("#3b82f6".to_owned()),
                nodes: vec!["box_1".to_owned(), "move_1".to_owned()],
            },
        ))
        .expect("frame");
        assert_eq!(framed["ok"], Value::Bool(true));

        let doc = app.session.as_ref().unwrap().document();
        assert_eq!(doc.nodes.len(), 2);
        assert_eq!(doc.connections.len(), 1);
        assert_eq!(doc.groups.len(), 1);

        // Undo the frame, then undo the connection.
        app.session.as_mut().unwrap().undo().expect("undo frame");
        assert!(app.session.as_ref().unwrap().document().groups.is_empty());
        app.session.as_mut().unwrap().undo().expect("undo connect");
        assert!(app.session.as_ref().unwrap().document().connections.is_empty());

        // Batch creates a sketch + builds an airfoil + wires extrude in ONE undoable transaction.
        let batch: Value = serde_json::from_str(&app.execute_control_command(
            control_server::Command::Batch(vec![
                json!({"op": "add_node", "id": "sk1", "type": "sketch", "x": 0.0, "y": 300.0}),
                json!({
                    "op": "sketch_ops",
                    "node": "sk1",
                    "ops": [
                        {"op": "arc_sagitta", "a": [16.0, 0.7], "b": [35.5, 0.35], "sagitta": 3.8},
                        {"op": "line", "a": [35.5, 0.35], "b": [35.5, -0.35]},
                        {"op": "arc_sagitta", "a": [16.0, -0.7], "b": [35.5, -0.35], "sagitta": 2.0},
                        {"op": "line", "a": [16.0, -0.7], "b": [16.0, 0.7]}
                    ]
                }),
                json!({"op": "add_node", "id": "ex1", "type": "extrude", "values": {"amount": 10.0}, "x": 0.0, "y": 460.0}),
                json!({"op": "connect", "from": "sk1", "to": "ex1", "in": "profile", "out": "sketch"}),
            ]),
        ))
        .expect("batch");
        assert_eq!(batch["ok"], Value::Bool(true));
        assert!(app.session.as_ref().unwrap().document().nodes.iter().any(|n| n.id == "ex1"));
        // One undo reverts the entire batch atomically.
        app.session.as_mut().unwrap().undo().expect("undo batch");
        assert!(!app.session.as_ref().unwrap().document().nodes.iter().any(|n| n.id == "sk1"));
        assert!(!app.session.as_ref().unwrap().document().nodes.iter().any(|n| n.id == "ex1"));

        // Re-create frame f1, confirm /state exposes groups, then move_node and remove_frame
        // together in one undoable batch.
        let framed: Value = serde_json::from_str(&app.execute_control_command(
            control_server::Command::UpsertFrame {
                id: Some("f1".to_owned()),
                name: Some("Stage".to_owned()),
                color: Some("#3b82f6".to_owned()),
                nodes: vec!["box_1".to_owned()],
            },
        ))
        .expect("re-frame");
        assert_eq!(framed["ok"], Value::Bool(true));

        let state: Value =
            serde_json::from_str(&app.execute_control_command(control_server::Command::State))
                .expect("state");
        assert_eq!(state["groups"].as_array().map(Vec::len), Some(1));
        assert_eq!(state["groups"][0]["id"], Value::String("f1".to_owned()));

        let batch2: Value = serde_json::from_str(&app.execute_control_command(
            control_server::Command::Batch(vec![
                json!({"op": "move_node", "id": "box_1", "x": 120.0, "y": 240.0}),
                json!({"op": "remove_frame", "id": "f1"}),
            ]),
        ))
        .expect("batch move_node + remove_frame");
        assert_eq!(batch2["ok"], Value::Bool(true));
        let doc = app.session.as_ref().unwrap().document();
        let box_node = doc.nodes.iter().find(|n| n.id == "box_1").unwrap();
        assert_eq!((box_node.x, box_node.y), (120.0, 240.0));
        assert!(doc.groups.is_empty());

        app.session.as_mut().unwrap().undo().expect("undo move_node + remove_frame batch");
        let doc = app.session.as_ref().unwrap().document();
        let box_node = doc.nodes.iter().find(|n| n.id == "box_1").unwrap();
        assert_eq!((box_node.x, box_node.y), (0.0, 0.0));
        assert_eq!(doc.groups.len(), 1);
        assert_eq!(doc.groups[0].id, "f1");
    }
}
