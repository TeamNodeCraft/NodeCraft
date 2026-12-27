//! GPU node editor overlay.
//!
//! Card ports, headers, cards and connection wires are built as a custom wgpu draw
//! list (`node_editor_gpu`). Text and panel chrome stay egui, which eframe also
//! tessellates and renders with wgpu. The editor never reduces the viewport size: it
//! is an overlay over the full 3D view.

mod notes;

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2};
use nodecraft_session::GraphDocument;

pub use notes::{note_bounds, note_fitted_to_text};

use crate::gpu::{
    CableVertex, GeometryBuilder, NodeCallback, NodeDraw, NodeGeometry, NodeText, ShapeInstance,
    circle_path, squircle_rect_path,
};
use crate::routing::CableRouting;

/// Minimum card width: room for the square operation icon between the small
/// left suppress control and the large right eye control, with edge padding for
/// the top/bottom ports. Cards only grow when their port count or title needs it.
pub const NODE_MIN_WIDTH: f32 = 152.0;
pub const NODE_HEIGHT: f32 = 104.0;
/// Shared corner radius for operation cards (GPU SDF, shadow, glow, Lyon path,
/// and CPU fallback all read this single constant).
pub const NODE_CORNER_RADIUS: f32 = 14.0;
/// Minimum (and target) center-to-center spacing between adjacent ports on a card edge.
/// Cards stay at `NODE_MIN_WIDTH` when fewer ports need less room, clumping ports around
/// the center at this spacing, and grow only when a port row exceeds the minimum width.
const PORT_SPACING: f32 = 28.0;
const PORT_EDGE_INSET: f32 = 22.0;
const CABLE_HIT_THRESHOLD: f32 = 18.0;
/// Keep an acquired insertion target while the pointer is still close to its
/// moved path. This absorbs one frame of node/path movement without making the
/// target flicker or jump to a different cable.
const CABLE_HIT_RELEASE: f32 = 24.0;
const BUTTON_RADIUS: f32 = 15.0;
const VIEW_BUTTON_RADIUS: f32 = 30.0;
/// The eye control is centred on the card's right edge, so the node needs this
/// much extra width in fitting, lasso bounds and layout.
pub const NODE_RIGHT_PADDING: f32 = VIEW_BUTTON_RADIUS;
/// The suppress control is centred on the card's left edge.
pub const NODE_LEFT_PADDING: f32 = BUTTON_RADIUS;
const CANVAS_TOP: f32 = 36.0;
const MIN_ZOOM: f32 = 0.02;
const MAX_ZOOM: f32 = 4.0;
const PANEL_FRACTION: f32 = 0.38;
const PANEL_MIN: f32 = 260.0;
const PANEL_DEFAULT_MAX: f32 = 520.0;
const PANEL_MAX_FRACTION: f32 = 0.72;
const PANEL_INSET: f32 = 12.0;
const PANEL_RADIUS: f32 = 14.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutMode {
    Timeline,
    Centered,
}

impl LayoutMode {
    const ALL: [LayoutMode; 2] = [LayoutMode::Timeline, LayoutMode::Centered];
    fn label(self) -> &'static str {
        match self {
            LayoutMode::Timeline => "Timeline",
            LayoutMode::Centered => "Centred",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ConnectionKey {
    pub from: String,
    pub to: String,
    pub input: String,
    pub out: String,
}

impl ConnectionKey {
    pub fn from_connection(connection: &nodecraft_session::GraphConnection) -> Self {
        Self {
            from: connection.from.clone(),
            to: connection.to.clone(),
            input: connection.input.clone(),
            out: connection.out.clone(),
        }
    }
}

#[derive(Debug)]
pub enum NodeEditorAction {
    SelectNode {
        id: String,
        additive: bool,
    },
    SelectCable {
        key: ConnectionKey,
        additive: bool,
    },
    Connect {
        from: String,
        to: String,
        input: String,
        out: String,
    },
    /// Auto-insert a `convert` node between two convertible data ports with
    /// mismatched scalar/vector types (e.g. `XYZW -> INT` or `FLOAT -> XYZ`).
    ConnectWithConvert {
        from: String,
        to: String,
        input: String,
        out: String,
        target_type: String,
        swizzle: String,
    },
    /// Auto-insert a `frame` (`Coordinate Frame`) node when dragging a `3D`
    /// solid onto a `PLANE` (`frame`) port so the user can choose which
    /// reference frame on the solid to extract (`top`, `bottom`, `center`, …).
    ConnectWithFrame {
        from: String,
        to: String,
        input: String,
        out: String,
    },
    InsertNodeOnCable {
        node: String,
        connection: ConnectionKey,
        input: String,
        out: String,
    },
    SetViewerBreakpoint {
        id: String,
    },
    ToggleSuppressed {
        id: String,
    },
    EnterGroup {
        id: String,
    },
    /// Double-click entered a node for editing (inspector/gizmo target), which
    /// is independent of graph selection and the viewer breakpoint.
    ActivateNode {
        id: String,
    },
    SetLassoSelection {
        nodes: HashSet<String>,
        notes: HashSet<String>,
        live: bool,
    },
    /// Move nodes and notes together. Every move of one drag has the same
    /// `gesture`, so the whole drag is one undo step.
    MoveNodes {
        positions: Vec<(String, f64, f64)>,
        notes: Vec<(String, f64, f64)>,
        gesture: u64,
    },
    SelectNote {
        id: String,
        additive: bool,
    },
    /// Replace a note after a resize, a keystroke, or opening or collapsing it.
    /// `gesture` groups one drag or one typing session into a single undo step.
    SetNote {
        note: nodecraft_session::CanvasNote,
        gesture: u64,
    },
    /// The user shook the selected nodes left/right: detach the selection from
    /// cables crossing its boundary, keeping cables inside the selection.
    ShakeSelection {
        nodes: HashSet<String>,
    },
    SetPositions(Vec<(String, f64, f64)>),
    CleanupLayout {
        mode: LayoutMode,
    },
    SelectGroup {
        id: String,
    },
    EditGroup {
        id: String,
    },
    /// Move a Frame that has no members to move instead.
    MoveGroup {
        id: String,
        x: f64,
        y: f64,
        gesture: u64,
    },
    /// Dragged nodes and notes joined the Frame being edited. `gesture` is the
    /// drag's, so moving in and joining undo together.
    AddNodesToGroup {
        group_id: String,
        nodes: Vec<String>,
        notes: Vec<String>,
        gesture: u64,
    },
    RemoveNodesFromGroup {
        group_id: String,
        nodes: Vec<String>,
        notes: Vec<String>,
        gesture: u64,
    },
    Deselect,
}

struct GroupDrag {
    id: String,
    last_pointer: Pos2,
    gesture: u64,
}

enum ViewAnimationTarget {
    Roi { roi: Rect, max_zoom: Option<f32> },
    Direct { pan: Vec2, zoom: f32 },
}

struct ViewAnimation {
    started: Instant,
    duration: Duration,
    target: ViewAnimationTarget,
    start_pan: Vec2,
    start_zoom: f32,
}

struct PanAnimation {
    started: Instant,
    duration: Duration,
    start_pan: Vec2,
    target_pan: Vec2,
}

/// Detects a deliberate left/right shake during a node drag. Normal dragging
/// moves in one direction; a shake reverses horizontal direction repeatedly
/// within a short window while staying roughly on the same row.
struct ShakeDetector {
    last_direction: i32,
    reversals: u8,
    horizontal: f32,
    vertical: f32,
    last_reversal: Option<Instant>,
    fired: bool,
}

impl Default for ShakeDetector {
    fn default() -> Self {
        Self {
            last_direction: 0,
            reversals: 0,
            horizontal: 0.0,
            vertical: 0.0,
            last_reversal: None,
            fired: false,
        }
    }
}

impl ShakeDetector {
    fn push(&mut self, delta: Vec2, now: Instant) -> bool {
        if self.fired {
            return false;
        }
        self.horizontal += delta.x.abs();
        self.vertical += delta.y.abs();
        if delta.x.abs() < 2.0 {
            return false;
        }
        let direction = if delta.x > 0.0 { 1 } else { -1 };
        if self.last_direction != 0 && direction != self.last_direction {
            let within_window = self
                .last_reversal
                .is_none_or(|last| now.duration_since(last) <= Duration::from_millis(420));
            self.reversals = if within_window { self.reversals.saturating_add(1) } else { 1 };
            self.last_reversal = Some(now);
        }
        self.last_direction = direction;
        if self.reversals >= 4 && self.horizontal >= 64.0 && self.vertical <= self.horizontal * 0.55
        {
            self.fired = true;
            return true;
        }
        false
    }
}

struct NodeDrag {
    /// The node under the pointer; `None` when a note is what was grabbed.
    primary: Option<String>,
    ids: Vec<String>,
    /// Notes moving with the nodes.
    notes: Vec<String>,
    gesture: u64,
    last_pointer: Pos2,
    shake: ShakeDetector,
}

#[derive(Clone)]
struct WirePort {
    node_id: String,
    port: String,
    is_input: bool,
    position: Pos2,
}

struct WireDrag {
    origin: WirePort,
    current: Pos2,
}

#[derive(Clone, PartialEq, Eq)]
struct InsertCandidate {
    node: String,
    connection: ConnectionKey,
    input: String,
    out: String,
}

struct InsertPreview {
    candidate: InsertCandidate,
    progress: f32,
    target: f32,
    shift: f32,
    shift_target: f32,
    shift_from: f32,
    shift_started: f32,
    previous: Option<InsertCandidate>,
    previous_shift: f32,
    previous_from: f32,
    previous_started: f32,
    exit_since: Option<Instant>,
}

impl InsertPreview {
    fn set_shift_target(&mut self, target: f32, now: f32) {
        if (self.shift_target - target).abs() > 0.5 {
            self.shift_from = self.shift;
            self.shift_started = now;
            self.shift_target = target;
        }
    }

    fn matches(&self, candidate: &InsertCandidate) -> bool {
        self.candidate.node == candidate.node
            && self.candidate.connection == candidate.connection
            && self.candidate.input == candidate.input
            && self.candidate.out == candidate.out
    }
}

#[derive(Clone, Copy)]
struct ActivityGlow {
    started: Instant,
    ended: Option<Instant>,
}

pub struct NodeEditor {
    pan: Vec2,
    zoom: f32,
    view_document: Option<String>,
    gpu_ready: bool,
    width: f32,
    left_dock: f32,
    maximized: bool,
    right_inset: f32,
    view_label: Option<String>,
    header_visible: bool,
    resize_start: Option<(f32, f32)>,
    resize_dragging: bool,
    geometry_key: Option<u64>,
    occlusion_key: Option<u64>,
    occlusion: Option<HashMap<String, Vec<Rect>>>,
    geometry: Option<Arc<NodeGeometry>>,
    shapes: Option<Arc<Vec<ShapeInstance>>>,
    cables: Option<Arc<Vec<CableVertex>>>,
    layout_mode: LayoutMode,
    layout_menu_open: bool,
    fit_next: bool,
    minimap_drag: Option<(Pos2, Vec2)>,
    pan_grab_key: Option<egui::Key>,
    pan_grabbing: bool,
    lasso: Option<(Pos2, Pos2)>,
    lasso_base: Option<HashSet<String>>,
    lasso_additive: bool,
    lasso_last: Option<(HashSet<String>, HashSet<String>)>,
    lasso_note_base: HashSet<String>,
    selected_notes: HashSet<String>,
    note_press: Option<notes::NotePress>,
    note_resize: Option<notes::NoteResize>,
    note_edit: Option<notes::NoteEdit>,
    note_layouts: notes::NoteLayouts,
    gesture_serial: u64,
    z_order: Vec<String>,
    node_drag: Option<NodeDrag>,
    group_drag: Option<GroupDrag>,
    selected_group: Option<String>,
    editing_group: Option<String>,
    group_bounds_anim: HashMap<String, [f32; 4]>,
    group_anim_last: Option<Instant>,
    detached_from_group: Option<String>,
    wire_drag: Option<WireDrag>,
    insert_target: Option<InsertCandidate>,
    insert_preview: Option<InsertPreview>,
    context_menu: Option<(String, Pos2)>,
    icons: HashMap<String, egui::TextureHandle>,
    theme: crate::theme::CanvasTheme,
    cable_routing: CableRouting,
    /// Screen rects belonging to host overlays (the tool dock and its menu).
    /// Pointer actions inside them never reach the canvas.
    pointer_blockers: Vec<Rect>,
    last_viewport: Option<Rect>,
    view_animation: Option<ViewAnimation>,
    pan_animation: Option<PanAnimation>,
    pending_focus_node: Option<String>,
    node_fades: HashMap<String, Instant>,
    known_nodes: HashSet<String>,
    fade_document: Option<String>,
    glow_pulse: Option<Instant>,
    error_nodes: HashSet<String>,
    warning_nodes: HashSet<String>,
    traced_primary: Option<String>,
    traced_lineage: HashSet<String>,
    hover_preview_node: Option<String>,
    last_selected: HashSet<String>,
    activity: HashMap<String, ActivityGlow>,
    activity_fade_in: Duration,
    activity_hold: Duration,
    activity_fade_out: Duration,
    /// Stable clock origin for glow activity timestamps sent to the shader.
    clock_start: Instant,
    /// Smooth fade-in / fade-out state for the hovered port tag fan.
    port_fan_fade: Option<PortFanFade>,
    /// Smooth fade-in / fade-out state for the pinned source tag during wire drag.
    drag_origin_fade: Option<PortFanFade>,
    #[cfg(test)]
    last_glow_key: Option<u64>,
}

#[derive(Clone)]
struct PortFanFade {
    port: WirePort,
    alpha: f32,
    last_frame: Instant,
    invalid: bool,
}

impl Default for NodeEditor {
    fn default() -> Self {
        Self {
            pan: Vec2::new(18.0, 76.0),
            zoom: 1.0,
            view_document: None,
            gpu_ready: false,
            width: 0.0,
            left_dock: 0.0,
            maximized: false,
            right_inset: 0.0,
            view_label: None,
            header_visible: true,
            resize_start: None,
            resize_dragging: false,
            geometry_key: None,
            occlusion_key: None,
            occlusion: None,
            geometry: None,
            shapes: None,
            cables: None,
            layout_mode: LayoutMode::Timeline,
            layout_menu_open: false,
            fit_next: false,
            minimap_drag: None,
            pan_grab_key: Some(egui::Key::Space),
            pan_grabbing: false,
            lasso: None,
            lasso_base: None,
            lasso_additive: false,
            lasso_last: None,
            lasso_note_base: HashSet::new(),
            selected_notes: HashSet::new(),
            note_press: None,
            note_resize: None,
            note_edit: None,
            note_layouts: notes::NoteLayouts::default(),
            gesture_serial: 0,
            z_order: Vec::new(),
            node_drag: None,
            group_drag: None,
            selected_group: None,
            editing_group: None,
            group_bounds_anim: HashMap::new(),
            group_anim_last: None,
            detached_from_group: None,
            wire_drag: None,
            insert_target: None,
            insert_preview: None,
            context_menu: None,
            icons: HashMap::new(),
            theme: crate::theme::CanvasTheme::default(),
            cable_routing: CableRouting::J,
            pointer_blockers: Vec::new(),
            last_viewport: None,
            view_animation: None,
            pan_animation: None,
            pending_focus_node: None,
            node_fades: HashMap::new(),
            known_nodes: HashSet::new(),
            fade_document: None,
            glow_pulse: None,
            error_nodes: HashSet::new(),
            warning_nodes: HashSet::new(),
            traced_primary: None,
            traced_lineage: HashSet::new(),
            hover_preview_node: None,
            last_selected: HashSet::new(),
            activity: HashMap::new(),
            activity_fade_in: Duration::from_millis(40),
            // Activity must remain visible after a very fast node completes.
            activity_hold: Duration::from_millis(500),
            activity_fade_out: Duration::from_millis(40),
            clock_start: Instant::now(),
            port_fan_fade: None,
            drag_origin_fade: None,
            #[cfg(test)]
            last_glow_key: None,
        }
    }
}

/// One place to tune new-node appearance.
const NODE_FADE_IN: Duration = Duration::from_millis(140);

/// Selection-pulse envelope: 40 ms fade up, 500 ms hold, 40 ms fade down.
fn glow_strength(elapsed: Duration) -> f32 {
    const UP: f32 = 0.040;
    const HOLD: f32 = 0.500;
    const DOWN: f32 = 0.040;
    let t = elapsed.as_secs_f32();
    if t < UP {
        t / UP
    } else if t < UP + HOLD {
        1.0
    } else if t < UP + HOLD + DOWN {
        1.0 - (t - UP - HOLD) / DOWN
    } else {
        0.0
    }
}

fn activity_strength(
    started: Instant,
    ended: Option<Instant>,
    now: Instant,
    fade_in: Duration,
    hold: Duration,
    fade_out: Duration,
) -> f32 {
    let Some(ended) = ended else {
        return if fade_in.is_zero() {
            1.0
        } else {
            (now.duration_since(started).as_secs_f32() / fade_in.as_secs_f32()).clamp(0.0, 1.0)
        };
    };
    let fade_start = ended.max(started + hold);
    if now < fade_start {
        1.0
    } else if fade_out.is_zero() {
        0.0
    } else {
        (1.0 - now.duration_since(fade_start).as_secs_f32() / fade_out.as_secs_f32())
            .clamp(0.0, 1.0)
    }
}

impl NodeEditor {
    pub fn panel_width(&self) -> f32 {
        self.width
    }

    pub fn set_panel_width(&mut self, width: f32) {
        self.width = width;
    }

    pub fn set_maximized(&mut self, maximized: bool) {
        self.maximized = maximized;
    }

    pub fn set_view_label(&mut self, label: Option<String>) {
        self.view_label = label;
    }

    pub fn set_header_visible(&mut self, visible: bool) {
        self.header_visible = visible;
    }

    pub fn set_right_inset(&mut self, right_inset: f32) {
        self.right_inset = right_inset;
    }

    pub fn set_left_dock_width(&mut self, width: f32) {
        self.left_dock = width.max(0.0);
    }

    /// Key held with primary drag to grab and pan the canvas (default `Space`).
    pub fn set_pan_grab_key(&mut self, key: Option<egui::Key>) {
        self.pan_grab_key = key;
    }

    /// Screen rects whose clicks belong to a host overlay, not the canvas.
    fn allow_idle_port_hover(&self, chrome_clicked: bool) -> bool {
        !self.layout_menu_open
            && !chrome_clicked
            && !self.pan_grabbing
            && self.lasso.is_none()
            && self.node_drag.is_none()
            && self.group_drag.is_none()
            && self.minimap_drag.is_none()
    }

    pub fn set_pointer_blockers(&mut self, rects: Vec<Rect>) {
        self.pointer_blockers = rects;
    }

    /// Screen-space rect of the node panel from the last painted frame.
    ///
    /// Used by the host to scope canvas keyboard actions (Delete) to pointer
    /// interaction with the node editor rather than the whole window.
    /// True on the frame a divider drag starts, runs or ends.
    pub fn is_resizing(&self) -> bool {
        self.resize_dragging
    }

    pub fn panel_screen_rect(&self) -> Option<Rect> {
        self.last_viewport.map(|viewport| self.panel_rect(viewport))
    }

    pub fn panel_rect(&self, viewport: Rect) -> Rect {
        let inset_viewport = viewport.shrink(PANEL_INSET);
        if self.maximized {
            let left = inset_viewport.min.x + self.left_dock;
            let right = (inset_viewport.max.x - self.right_inset.max(0.0)).max(left + PANEL_MIN);
            return Rect::from_min_max(
                Pos2::new(left, inset_viewport.min.y),
                Pos2::new(right, inset_viewport.max.y),
            );
        }
        let default = (viewport.width() * PANEL_FRACTION).clamp(PANEL_MIN, PANEL_DEFAULT_MAX);
        let width = if self.width > 0.0 { self.width } else { default };
        let max_width = ((inset_viewport.width() - self.left_dock).max(PANEL_MIN)
            * PANEL_MAX_FRACTION)
            .max(PANEL_MIN);
        let width = width.clamp(PANEL_MIN, max_width);
        // Float inside the workspace with the same margin as the inspector and
        // leave room for the left-hand tool dock.
        let left = inset_viewport.min.x + self.left_dock;
        Rect::from_min_size(
            Pos2::new(left, inset_viewport.min.y),
            Vec2::new(width, inset_viewport.height()),
        )
    }

    /// Right-edge resize interaction and edge grip for the floating panel.
    ///
    /// Returns `true` when the divider is hovered, clicked, dragged, or just
    /// finished dragging so callers can suppress underlying canvas actions.
    pub fn interact_panel_resize(&mut self, ui: &egui::Ui, viewport: Rect, panel: Rect) -> bool {
        if self.maximized {
            self.resize_dragging = false;
            self.resize_start = None;
            return false;
        }
        // Vertical grab divider. Interaction is created after the panel contents so
        // dragging the strip resizes the panel rather than panning or editing inside it.
        let divider = Rect::from_min_max(
            Pos2::new(panel.max.x - 4.0, panel.min.y + 12.0),
            Pos2::new(panel.max.x + 4.0, panel.max.y - 12.0),
        );
        let resize =
            ui.interact(divider, egui::Id::new("node-editor-resize"), Sense::click_and_drag());
        self.resize_dragging = resize.drag_started() || resize.dragged() || resize.drag_stopped();
        let divider_active =
            resize.hovered() || resize.clicked() || resize.dragged() || resize.drag_stopped();
        if resize.hovered() || resize.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        if resize.drag_started() {
            // Anchor the drag to the pointer, not to per-frame deltas. If the
            // pointer overshoots min/max, moving back must first recover that
            // overshoot before the divider moves again.
            self.resize_start =
                resize.interact_pointer_pos().map(|pointer| (panel.width(), pointer.x));
        }
        if resize.dragged() {
            if let Some((start_width, start_pointer)) = self.resize_start {
                if let Some(pointer) = resize.interact_pointer_pos() {
                    self.width = (start_width + (pointer.x - start_pointer))
                        .clamp(PANEL_MIN, (viewport.width() * PANEL_MAX_FRACTION).max(PANEL_MIN));
                }
            }
        }
        if resize.drag_stopped() {
            self.resize_start = None;
        }
        // The inspector's edge grip, mirrored onto the panel's right side.
        let grip = if resize.hovered() || resize.dragged() {
            self.theme.color(self.theme.highlight)
        } else {
            self.theme.with_alpha(self.theme.muted, 70)
        };
        ui.painter().rect_filled(
            Rect::from_min_max(
                Pos2::new(panel.max.x - 1.0, panel.center().y - 26.0),
                Pos2::new(panel.max.x + 1.0, panel.center().y + 26.0),
            ),
            egui::CornerRadius::same(1),
            grip,
        );
        divider_active
    }

    /// The graph-space rectangle the viewport currently shows, below the panel
    /// header. Every caller that maps between screen and graph coordinates uses
    /// this one rect.
    pub fn visible_graph_rect(&self, viewport: Rect) -> Rect {
        panel_canvas(self.panel_rect(viewport))
    }

    /// Pan just enough to bring `graph` into the visible canvas with padding.
    /// Used after inserting a node so a card placed below the current view does
    /// not appear off-screen.
    pub fn ensure_graph_rect_visible(&mut self, viewport: Rect, graph: Rect, padding: f32) {
        let panel = self.panel_rect(viewport);
        let canvas = panel_canvas(panel);
        let screen = graph_to_screen(graph, canvas, self.pan, self.zoom);
        let mut delta = ensure_visible_delta(canvas, screen, padding);
        // Keep the added node clear of the minimap. Move the canvas up just enough
        // if the target would sit underneath it.
        let minimap = node_minimap_rect(panel).expand(padding);
        let adjusted = screen.translate(delta);
        if adjusted.intersects(minimap) {
            delta.y -= adjusted.max.y - (minimap.min.y - padding);
        }
        let target = self.pan + delta;
        if target != self.pan {
            self.view_animation = None;
            self.pending_focus_node = None;
            self.pan_animation = Some(PanAnimation {
                started: Instant::now(),
                duration: Duration::from_millis(220),
                start_pan: self.pan,
                target_pan: target,
            });
        }
    }

    pub fn install_gpu(
        &mut self,
        render_state: &egui_wgpu::RenderState,
        msaa_samples: u32,
        depth: wgpu::TextureFormat,
    ) {
        // Diagnostic escape hatch for exercising the CPU fallback renderer.
        if std::env::var_os("NODECRAFT_CPU_NODES").is_some() {
            self.gpu_ready = false;
            return;
        }
        self.gpu_ready = crate::gpu::install(render_state, msaa_samples, depth);
    }

    pub fn gpu_ready(&self) -> bool {
        self.gpu_ready
    }

    #[cfg(test)]
    fn set_gpu_ready_for_test(&mut self, ready: bool) {
        self.gpu_ready = ready;
    }

    fn icon_texture(
        &mut self,
        ctx: &egui::Context,
        name: &str,
        source: &'static [u8],
        colour: [u8; 4],
    ) -> egui::TextureHandle {
        if let Some(texture) = self.icons.get(name) {
            return texture.clone();
        }
        let svg = colorized_icon_svg(source, colour);
        let image = egui_extras::image::load_svg_bytes_with_size(
            svg.as_bytes(),
            egui::SizeHint::Size { width: 128, height: 128, maintain_aspect_ratio: true },
            &Default::default(),
        );
        let image = image.unwrap_or_else(|_| egui::ColorImage::example());
        let texture =
            ctx.load_texture(format!("node-icon-{name}"), image, egui::TextureOptions::LINEAR);
        self.icons.insert(name.to_owned(), texture.clone());
        texture
    }

    pub fn set_theme(&mut self, theme: crate::theme::CanvasTheme) {
        self.theme = theme;
        self.icons.clear();
        self.geometry_key = None;
    }

    /// App setting (not theme): smooth bezier cables or orthogonal J routing.
    pub fn set_cable_routing(&mut self, routing: CableRouting) {
        if self.cable_routing != routing {
            self.cable_routing = routing;
            self.geometry_key = None;
        }
    }

    /// Drop transient pointer state when switching editor tabs/sessions.
    pub fn reset_interaction(&mut self) {
        self.node_drag = None;
        self.wire_drag = None;
        self.context_menu = None;
        self.lasso = None;
        self.lasso_base = None;
        self.lasso_additive = false;
        self.lasso_last = None;
        self.note_press = None;
        self.note_resize = None;
        self.note_edit = None;
        self.resize_start = None;
        self.resize_dragging = false;
        self.layout_menu_open = false;
        self.minimap_drag = None;
        self.pan_grabbing = false;
    }

    pub fn reset_view(&mut self) {
        self.view_document = None;
        self.view_animation = None;
        self.pan_animation = None;
        self.pending_focus_node = None;
        self.fit_next = true;
    }

    pub fn zoom_out(&mut self) {
        self.zoom = (self.zoom * 0.82).max(MIN_ZOOM);
    }

    pub fn request_fit(&mut self) {
        self.view_animation = None;
        self.pan_animation = None;
        self.pending_focus_node = None;
        self.fit_next = true;
    }

    /// Snapshot of the current canvas `(pan, zoom)` for temporary view previews
    /// that can animate back if the user cancels.
    #[must_use]
    pub fn view_state(&self) -> (Vec2, f32) {
        (self.pan, self.zoom)
    }

    /// Compute a comfortable graph-space ROI framing a single node and its
    /// immediate surroundings for `animate_to_roi`.
    #[must_use]
    pub fn node_roi(document: &GraphDocument, node_id: &str) -> Option<Rect> {
        let node = document.nodes.iter().find(|n| n.id == node_id)?;
        Some(graph_rect(node).expand2(Vec2::new(220.0, 180.0)))
    }

    /// Smoothly move the camera from the current view to a fit of `roi`
    /// (graph coordinates). Node positions are animated by the app in parallel.
    pub fn animate_to_roi(&mut self, roi: Rect, duration: Duration) {
        self.animate_to_roi_with_max_zoom(roi, None, duration);
    }

    /// Smoothly move the camera to center on `roi`, capping zoom at `max_zoom`
    /// (e.g. `0.30` for 30%) so the surrounding graph context stays visible.
    pub fn animate_to_roi_with_max_zoom(
        &mut self,
        roi: Rect,
        max_zoom: Option<f32>,
        duration: Duration,
    ) {
        if roi.width() <= 1.0 && roi.height() <= 1.0 {
            return;
        }
        self.fit_next = false;
        self.pan_animation = None;
        self.pending_focus_node = None;
        self.view_animation = Some(ViewAnimation {
            started: Instant::now(),
            duration,
            target: ViewAnimationTarget::Roi { roi, max_zoom },
            start_pan: self.pan,
            start_zoom: self.zoom,
        });
    }

    /// Smoothly animate the camera back to an explicit `(pan, zoom)` view state.
    pub fn animate_to_view(&mut self, pan: Vec2, zoom: f32, duration: Duration) {
        let zoom = zoom.clamp(MIN_ZOOM, MAX_ZOOM);
        if (pan - self.pan).length_sq() < 0.25 && (zoom - self.zoom).abs() < 1e-4 {
            self.view_animation = None;
            return;
        }
        self.fit_next = false;
        self.pan_animation = None;
        self.pending_focus_node = None;
        self.view_animation = Some(ViewAnimation {
            started: Instant::now(),
            duration,
            target: ViewAnimationTarget::Direct { pan, zoom },
            start_pan: self.pan,
            start_zoom: self.zoom,
        });
    }

    /// Convert a screen position to canvas graph coordinates. Returns None until
    /// the first frame has established the panel viewport.
    pub fn graph_pos(&self, screen: Pos2) -> Option<Pos2> {
        let canvas = self.visible_graph_rect(self.last_viewport?);
        Some(screen_to_graph(screen, canvas, self.pan, self.zoom))
    }

    /// Routed cable paths in graph coordinates, optionally using temporary node
    /// positions (used by placement before the moves are committed).
    pub fn connection_paths(
        document: &GraphDocument,
        positions: &HashMap<String, (f64, f64)>,
        style: CableRouting,
    ) -> Vec<(Vec<Pos2>, ConnectionKey)> {
        let nodes: HashMap<&str, &nodecraft_session::GraphNode> =
            document.nodes.iter().map(|node| (node.id.as_str(), node)).collect();
        let mut paths = Vec::new();
        for connection in &document.connections {
            let Some(from) = nodes.get(connection.from.as_str()).copied() else { continue };
            let Some(to) = nodes.get(connection.to.as_str()).copied() else { continue };
            let (fx, fy) = positions.get(&from.id).copied().unwrap_or((from.x, from.y));
            let (tx, ty) = positions.get(&to.id).copied().unwrap_or((to.x, to.y));
            let source = Rect::from_min_size(
                Pos2::new(fx as f32, fy as f32),
                Vec2::new(node_width(from), NODE_HEIGHT),
            );
            let target = Rect::from_min_size(
                Pos2::new(tx as f32, ty as f32),
                Vec2::new(node_width(to), NODE_HEIGHT),
            );
            let outputs = node_outputs(from);
            let inputs = node_inputs(to);
            let x0 = port_x(source, port_index(&outputs, &connection.out), outputs.len(), 1.0);
            let y0 = source.max.y;
            let x1 = port_x(target, port_index(&inputs, &connection.input), inputs.len(), 1.0);
            let y1 = target.min.y;
            let points =
                crate::routing::route_nodes_for(style, source, target, x0, y0, x1, y1, 1.0)
                    .polyline(32);
            paths.push((points, ConnectionKey::from_connection(connection)));
        }
        paths
    }

    fn insert_candidate(
        &self,
        ctx: &egui::Context,
        document: &GraphDocument,
        panel: Rect,
    ) -> Option<InsertCandidate> {
        let drag = self.node_drag.as_ref()?;
        if !ctx.input(|input| input.modifiers.shift) {
            return None;
        }
        let primary = drag.primary.as_ref()?;
        let node = document.nodes.iter().find(|node| &node.id == primary)?;
        let (input, out) = insertion_ports(node)?;
        // Interactive drags probe from the pointer. Headless/MCP insertion has
        // no pointer, so use the centre of the dragged node instead.
        let probe = insertion_probe(ctx.pointer_latest_pos(), node, panel, self.pan, self.zoom);
        let held = self.insert_target.as_ref().map(|target| target.connection.clone());
        // The preview shifts downstream cards, so the path actually painted this
        // frame comes from the preview document. Hit-test that path first; while
        // the shift animates, accept the original path as a hold so the target
        // does not drop out from under the pointer.
        let preview = self.preview_document(document);
        let hit_document = preview.as_ref().unwrap_or(document);
        let connection = cable_hit_with_hold_for(
            self.cable_routing,
            hit_document,
            panel,
            self.pan,
            self.zoom,
            probe,
            held.as_ref(),
        )
        .or_else(|| {
            let held = held.as_ref()?;
            (cable_hit_with_hold_for(
                self.cable_routing,
                document,
                panel,
                self.pan,
                self.zoom,
                probe,
                Some(held),
            ) == Some(held.clone()))
            .then_some(held.clone())
        })?;
        if &connection.from == primary || &connection.to == primary {
            return None;
        }
        Some(InsertCandidate {
            node: primary.clone(),
            connection,
            input: input.to_owned(),
            out: out.to_owned(),
        })
    }

    fn update_insert_preview(
        &mut self,
        ctx: &egui::Context,
        document: &GraphDocument,
        panel: Rect,
    ) {
        let hovered = self.insert_candidate(ctx, document, panel);
        // Cable choice is immediate; the room-making shift animates in at once
        // but once shifted it is held briefly before retracting.
        self.insert_target = hovered.clone();
        let now_instant = Instant::now();
        let now = ctx.input(|input| input.time) as f32;
        if let Some(candidate) = hovered {
            if self.insert_preview.as_ref().is_none_or(|preview| !preview.matches(&candidate)) {
                let previous = self
                    .insert_preview
                    .as_ref()
                    .map(|preview| (preview.candidate.clone(), preview.shift));
                self.insert_preview = Some(InsertPreview {
                    candidate,
                    progress: 0.0,
                    target: 1.0,
                    shift: 0.0,
                    shift_target: 0.0,
                    shift_from: 0.0,
                    shift_started: now,
                    previous: previous.as_ref().map(|(candidate, _)| candidate.clone()),
                    previous_shift: previous.as_ref().map(|(_, shift)| *shift).unwrap_or(0.0),
                    previous_from: previous.as_ref().map(|(_, shift)| *shift).unwrap_or(0.0),
                    previous_started: now,
                    exit_since: None,
                });
            }
            if let Some(preview) = &mut self.insert_preview {
                preview.target = 1.0;
                preview.set_shift_target(1.0, now);
                preview.exit_since = None;
            }
        } else if let Some(preview) = &mut self.insert_preview {
            preview.target = 0.0;
            let exit = *preview.exit_since.get_or_insert(now_instant);
            if now_instant.duration_since(exit) >= Duration::from_secs(1) {
                preview.set_shift_target(0.0, now);
            }
        }

        if let Some(preview) = &mut self.insert_preview {
            let dt = ctx.input(|input| input.stable_dt).clamp(0.0, 0.05);
            let fade = dt / 0.18;
            preview.progress = if preview.target > 0.5 {
                (preview.progress + fade).min(1.0)
            } else {
                (preview.progress - fade).max(0.0)
            };
            let t = ((now - preview.shift_started) / 0.45).clamp(0.0, 1.0);
            let eased = t * t * (3.0 - 2.0 * t);
            preview.shift =
                preview.shift_from + (preview.shift_target - preview.shift_from) * eased;
            let previous_t = ((now - preview.previous_started) / 0.45).clamp(0.0, 1.0);
            let previous_eased = previous_t * previous_t * (3.0 - 2.0 * previous_t);
            preview.previous_shift = preview.previous_from * (1.0 - previous_eased);
            if preview.previous_shift <= 0.001 {
                preview.previous = None;
            }
            if preview.progress <= 0.0
                && preview.shift <= 0.0
                && preview.shift_target <= 0.0
                && preview.previous.is_none()
            {
                self.insert_preview = None;
            } else {
                ctx.request_repaint();
            }
        }
    }

    fn preview_document(&self, document: &GraphDocument) -> Option<GraphDocument> {
        let preview = self.insert_preview.as_ref()?;
        if preview.shift <= 0.001 && preview.previous_shift <= 0.001 {
            return None;
        }
        let mut preview_document = document.clone();
        let descendants = downstream_nodes(document, &preview.candidate.connection.to);
        let previous_descendants = preview
            .previous
            .as_ref()
            .map(|candidate| downstream_nodes(document, &candidate.connection.to));
        let unit = f64::from(NODE_HEIGHT + 80.0);
        for node in &mut preview_document.nodes {
            let mut amount = 0.0;
            if node.id != preview.candidate.node && descendants.contains(&node.id) {
                amount += preview.shift;
            }
            if let (Some(previous), Some(previous_descendants)) =
                (preview.previous.as_ref(), previous_descendants.as_ref())
            {
                if node.id != previous.node && previous_descendants.contains(&node.id) {
                    amount += preview.previous_shift;
                }
            }
            if amount > 0.001 {
                node.y += unit * f64::from(amount);
            }
        }
        Some(preview_document)
    }

    pub fn set_error_nodes(&mut self, nodes: HashSet<String>) {
        if self.error_nodes != nodes {
            self.error_nodes = nodes;
        }
    }

    pub fn set_warning_nodes(&mut self, nodes: HashSet<String>) {
        if self.warning_nodes != nodes {
            self.warning_nodes = nodes;
        }
    }

    /// Highlight a traced upstream lineage (e.g. from a 3D-to-node reverse lookup).
    /// `primary` receives the strongest accent ring/glow; nodes in `lineage` and
    /// cables between them are highlighted along the shared card/cable render path.
    pub fn set_traced_lineage(&mut self, primary: Option<String>, lineage: HashSet<String>) {
        if self.traced_primary != primary || self.traced_lineage != lineage {
            self.traced_primary = primary;
            self.traced_lineage = lineage;
            self.geometry_key = None;
        }
    }

    /// Clear any active reverse-lookup lineage highlight.
    pub fn clear_traced_lineage(&mut self) {
        if self.traced_primary.is_some() || !self.traced_lineage.is_empty() {
            self.traced_primary = None;
            self.traced_lineage.clear();
            self.geometry_key = None;
        }
    }

    /// Snapshot of the current traced lineage `(primary, lineage)` so temporary
    /// previews (such as the 3D right-click provenance menu) can restore it on cancel.
    #[must_use]
    pub fn traced_state(&self) -> (Option<String>, HashSet<String>) {
        (self.traced_primary.clone(), self.traced_lineage.clone())
    }

    /// Set or clear a subtle hover preview node (e.g. while hovering a 3D body,
    /// face, edge, or provenance menu entry). Updates only the glow key, never
    /// forcing a full card/cable geometry rebuild.
    pub fn set_hover_preview_node(&mut self, node_id: Option<String>) {
        if self.hover_preview_node != node_id {
            self.hover_preview_node = node_id;
        }
    }

    fn trace_state(&self) -> TraceState<'_> {
        TraceState {
            primary: self.traced_primary.as_deref(),
            lineage: Some(&self.traced_lineage),
            hover_preview: self.hover_preview_node.as_deref(),
        }
    }

    /// Smoothly pan the canvas so `node_id` is centered in the visible canvas
    /// panel without changing the current zoom level.
    pub fn focus_node(&mut self, node_id: &str, document: &GraphDocument) {
        let Some(node) = document.nodes.iter().find(|node| node.id == node_id) else {
            self.pending_focus_node = None;
            return;
        };
        self.view_animation = None;
        self.fit_next = false;
        let Some(viewport) = self.last_viewport else {
            self.pending_focus_node = Some(node.id.clone());
            return;
        };
        self.pending_focus_node = None;
        let canvas = self.visible_graph_rect(viewport);
        let rect = graph_rect(node);
        let target_pan =
            canvas.center().to_vec2() - canvas.min.to_vec2() - rect.center().to_vec2() * self.zoom;
        if target_pan != self.pan {
            self.pan_animation = Some(PanAnimation {
                started: Instant::now(),
                duration: Duration::from_millis(260),
                start_pan: self.pan,
                target_pan,
            });
        } else {
            self.pan_animation = None;
        }
    }

    /// Restart the selected-node glow envelope. Called when evaluation
    /// completes so the pulse follows the result rather than the click.
    pub fn pulse_glow(&mut self) {
        self.glow_pulse = Some(Instant::now());
    }

    pub fn set_activity_timings(&mut self, fade_in_ms: u64, hold_ms: u64, fade_out_ms: u64) {
        self.activity_fade_in = Duration::from_millis(fade_in_ms);
        self.activity_hold = Duration::from_millis(hold_ms.clamp(16, 160));
        self.activity_fade_out = Duration::from_millis(fade_out_ms);
    }

    pub fn clear_activity(&mut self) {
        self.activity.clear();
    }

    pub fn activity_started(&mut self, node_id: &str) {
        self.activity
            .insert(node_id.to_owned(), ActivityGlow { started: Instant::now(), ended: None });
    }

    pub fn activity_finished(&mut self, node_id: &str) {
        if let Some(activity) = self.activity.get_mut(node_id)
            && activity.ended.is_none()
        {
            activity.ended = Some(Instant::now());
        }
    }

    pub fn set_selected_group(&mut self, id: Option<&str>) {
        self.selected_group = id.map(str::to_owned);
    }

    pub fn set_editing_group(&mut self, id: Option<&str>) {
        self.editing_group = id.map(str::to_owned);
    }

    fn update_group_animations(
        &mut self,
        ctx: &egui::Context,
        document: &GraphDocument,
        now: Instant,
    ) {
        let dt = self.group_anim_last.replace(now).map_or(0.016, |prev| {
            now.saturating_duration_since(prev).as_secs_f32().clamp(0.0, 0.05)
        });
        let alpha = 1.0 - (-16.0 * dt).exp();
        let active_ids: HashSet<&str> = document.groups.iter().map(|g| g.id.as_str()).collect();
        self.group_bounds_anim.retain(|id, _| active_ids.contains(id.as_str()));
        let mut animating = false;
        let dragging_idx = self
            .group_drag
            .as_ref()
            .and_then(|d| document.groups.iter().position(|g| g.id == d.id));
        for (idx, group) in document.groups.iter().enumerate() {
            let target = group_world_bounds(group, document);
            // Snap immediately while dragging this frame or an enclosing parent frame
            // so nested frames stay 1:1 locked to the cursor together.
            let rigid_drag = dragging_idx.is_some_and(|d_idx| {
                d_idx == idx || group_index_is_nested_in(idx, d_idx, document, &[])
            });
            let entry = self.group_bounds_anim.entry(group.id.clone()).or_insert(target);
            if rigid_drag {
                *entry = target;
            } else {
                let mut max_diff = 0.0_f32;
                for i in 0..4 {
                    let diff = (target[i] - entry[i]).abs();
                    max_diff = max_diff.max(diff);
                    if diff < 0.25 {
                        entry[i] = target[i];
                    } else {
                        entry[i] += (target[i] - entry[i]) * alpha;
                    }
                }
                if max_diff >= 0.25 {
                    animating = true;
                }
            }
        }
        if animating {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }

    fn animated_group_world_bounds(
        &self,
        group: &nodecraft_session::NodeGroup,
        document: &GraphDocument,
    ) -> [f32; 4] {
        self.group_bounds_anim
            .get(&group.id)
            .copied()
            .unwrap_or_else(|| group_world_bounds(group, document))
    }

    fn animated_group_rect(
        &self,
        group: &nodecraft_session::NodeGroup,
        document: &GraphDocument,
        canvas: Rect,
        pan: Vec2,
        zoom: f32,
    ) -> (Rect, Rect) {
        let world = self.animated_group_world_bounds(group, document);
        group_screen_rect_from_world(world, canvas, pan, zoom)
    }

    pub fn show(
        &mut self,
        ctx: &egui::Context,
        viewport: Rect,
        document: &GraphDocument,
        selected_nodes: &HashSet<String>,
        selected_connections: &HashSet<ConnectionKey>,
        viewer_breakpoint: Option<&str>,
        backdrop: Option<(egui::TextureId, egui::Rect)>,
    ) -> Vec<NodeEditorAction> {
        self.last_viewport = Some(viewport);
        if self.last_selected != *selected_nodes {
            self.last_selected = selected_nodes.clone();
            if !selected_nodes.is_empty() {
                self.glow_pulse = Some(Instant::now());
            }
        }
        let glow = self.glow_pulse.map_or(0.0, |started| glow_strength(started.elapsed()));
        if glow > 0.0 {
            ctx.request_repaint_after(Duration::from_millis(16));
        } else if self.glow_pulse.is_some() {
            self.glow_pulse = None;
        }
        let panel = self.panel_rect(viewport);
        if self.width <= 0.0 {
            self.width = panel.width();
        }
        let fit_canvas = panel_canvas(panel);
        if self.fit_next {
            self.fit_next = false;
            self.fit_graph(fit_canvas, document);
            self.view_document = Some(document.id.clone());
        }
        if self.view_document.as_deref() != Some(document.id.as_str()) {
            self.view_document = Some(document.id.clone());
            self.view_animation = None;
            self.fit_graph(fit_canvas, document);
        }
        if let Some(node_id) = self.pending_focus_node.take() {
            self.focus_node(&node_id, document);
        }
        self.tick_view_animation(fit_canvas, ctx);
        self.tick_pan_animation(ctx);
        self.update_insert_preview(ctx, document, panel);
        self.update_node_fades(document);
        let preview_document = self.preview_document(document);
        let document = preview_document.as_ref().unwrap_or(document);
        let now = Instant::now();
        let node_fades = self.node_fade_map(document, now);
        if !node_fades.is_empty() {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
        self.activity.retain(|_, activity| {
            activity.ended.is_none_or(|ended| {
                now < ended.max(activity.started + self.activity_hold) + self.activity_fade_out
            })
        });
        if !self.activity.is_empty() {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
        let mut activity_glows = Vec::new();
        if !self.activity.is_empty() || !selected_nodes.is_empty() {
            let nodes: HashMap<&str, &nodecraft_session::GraphNode> =
                document.nodes.iter().map(|node| (node.id.as_str(), node)).collect();
            let accent = self.theme.f32(self.theme.node_activity);
            for (id, activity) in &self.activity {
                if self.error_nodes.contains(id) {
                    continue;
                }
                let Some(node) = nodes.get(id.as_str()) else { continue };
                let strength = activity_strength(
                    activity.started,
                    activity.ended,
                    now,
                    self.activity_fade_in,
                    self.activity_hold,
                    self.activity_fade_out,
                );
                if strength > 0.0 {
                    let start_ms = milliseconds_since(self.clock_start, activity.started);
                    let end_ms = activity
                        .ended
                        .map_or(-1.0, |ended| milliseconds_since(self.clock_start, ended));
                    shape_glow(
                        &mut activity_glows,
                        graph_rect(node),
                        accent,
                        3.0,
                        1.0,
                        1.0,
                        Some((start_ms, end_ms)),
                    );
                }
            }
            // Selection glow is dynamic, but only through the uniform envelope;
            // its instances are the card rect and do not change with zoom.
            for id in selected_nodes {
                if self.error_nodes.contains(id) {
                    continue;
                }
                if let Some(node) = nodes.get(id.as_str()) {
                    shape_glow(&mut activity_glows, graph_rect(node), accent, 2.0, 0.0, 1.0, None);
                }
            }
        }
        if !self.trace_state().is_empty() {
            let trace = self.trace_state();
            let highlight = self.theme.f32(self.theme.highlight);
            for node in &document.nodes {
                if self.error_nodes.contains(&node.id) {
                    continue;
                }
                match trace.node_highlight(&node.id) {
                    TraceHighlight::Primary => {
                        shape_glow(
                            &mut activity_glows,
                            graph_rect(node),
                            highlight,
                            4.0,
                            0.95,
                            1.15,
                            None,
                        );
                    }
                    TraceHighlight::Lineage => {
                        shape_glow(
                            &mut activity_glows,
                            graph_rect(node),
                            highlight,
                            4.0,
                            0.55,
                            0.95,
                            None,
                        );
                    }
                    TraceHighlight::None => {}
                }
            }
        }
        if !self.warning_nodes.is_empty() {
            for id in &self.warning_nodes {
                if let Some(node) = document.nodes.iter().find(|node| &node.id == id) {
                    shape_glow(
                        &mut activity_glows,
                        graph_rect(node),
                        self.theme.f32(self.theme.node_warning),
                        4.0,
                        0.7,
                        1.0,
                        None,
                    );
                }
            }
        }
        if !self.error_nodes.is_empty() {
            for id in &self.error_nodes {
                if let Some(node) = document.nodes.iter().find(|node| &node.id == id) {
                    shape_glow(
                        &mut activity_glows,
                        graph_rect(node),
                        self.theme.f32(self.theme.node_error),
                        5.0,
                        1.0,
                        1.25,
                        None,
                    );
                }
            }
            ctx.request_repaint_after(Duration::from_millis(100));
        }

        self.sync_z_order(document);
        let mut clicked = None;
        // A double-clicked node is activated after selection has been emitted;
        // see the action ordering at the end of this frame.
        let mut activated: Option<String> = None;
        let mut moved_nodes = None;
        let mut actions = Vec::new();
        let drag_owned_at_start = self.node_drag.is_some()
            || self.note_resize.is_some()
            || self.wire_drag.is_some()
            || self.lasso.is_some()
            || self.pan_grabbing;
        let mut over_note = false;
        let mut chrome_clicked = false;
        let mut divider_active = false;
        let mut empty_canvas_clicked = false;
        let mut overlay_texts: Vec<(String, Pos2, f32, Rect, Vec<Rect>, f32)> = Vec::new();
        let base_key = geometry_key_for(
            self.cable_routing,
            document,
            selected_nodes,
            selected_connections,
            &self.z_order,
            viewer_breakpoint,
            &self.theme,
            self.trace_state(),
        );
        let mut key = base_key;
        if !node_fades.is_empty() {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            key.hash(&mut hasher);
            for (id, alpha) in &node_fades {
                id.hash(&mut hasher);
                alpha.to_bits().hash(&mut hasher);
            }
            key = hasher.finish();
        }
        // Glow bytes depend on geometry/selection (already in base_key) plus the
        // activity/warning/error state. They deliberately exclude node fades,
        // camera transforms and the per-frame animation clock.
        let glow_key = glow_key_for(
            base_key,
            &self.warning_nodes,
            &self.error_nodes,
            &self.activity,
            self.clock_start,
            self.hover_preview_node.as_deref(),
        );
        #[cfg(test)]
        {
            self.last_glow_key = Some(glow_key);
        }
        if self.geometry_key != Some(key) {
            if self.gpu_ready {
                let shapes = build_shape_instances(
                    document,
                    selected_nodes,
                    &self.z_order,
                    viewer_breakpoint,
                    &self.theme,
                    &node_fades,
                    self.trace_state(),
                );
                self.shapes = Some(Arc::new(shapes));
                self.geometry = None;
            } else {
                let geometry = build_geometry(
                    document,
                    selected_nodes,
                    &self.z_order,
                    viewer_breakpoint,
                    &self.theme,
                    &node_fades,
                    self.trace_state(),
                );
                self.geometry = Some(Arc::new(geometry));
                self.shapes = None;
            }
            let cables = build_cables_for(
                self.cable_routing,
                document,
                selected_nodes,
                selected_connections,
                &self.theme,
                self.trace_state(),
            );
            self.cables = Some(Arc::new(cables));
            self.geometry_key = Some(key);
        }
        // Always carry the cached geometry into the callback. egui may prepare a
        // second pass in the same frame, and a None here would prevent the upload
        // from ever reaching the renderer even though the geometry exists.
        let geometry = self.geometry.clone();
        let shapes = self.shapes.clone();
        let cables = self.cables.clone();
        let ppp = ctx.pixels_per_point();
        let mut draw = NodeDraw {
            geometry_key: key,
            glow_key,
            geometry,
            backdrop_shapes: Vec::new(),
            shapes,
            glows: activity_glows,
            cables,
            cable_vertex_budget: match self.cable_routing {
                CableRouting::Bezier | CableRouting::Straight => 48 * 6,
                CableRouting::J => 192 * 6,
            },
            transform: [
                self.zoom,
                panel_canvas(panel).min.x + self.pan.x,
                panel_canvas(panel).min.y + self.pan.y,
                0.0,
            ],
            clip: [panel.min.x + 1.0, panel.min.y + 1.0, panel.max.x - 1.0, panel.max.y - 1.0],
            clip_radius: PANEL_RADIUS - 1.0,
            ppp,
            // Multiplier for cable subdivision; one place to tune the visual
            // smoothness/vertex-cost tradeoff.
            curve_resolution: 1.5,
            glow: [glow, 0.0, 0.0, 0.0],
            glow_radius: glow_radius(self.zoom),
            glow_time_ms: milliseconds_since(self.clock_start, now),
            activity_fade_in_ms: self.activity_fade_in.as_secs_f64() as f32 * 1000.0,
            activity_hold_ms: self.activity_hold.as_secs_f64() as f32 * 1000.0,
            activity_fade_out_ms: self.activity_fade_out.as_secs_f64() as f32 * 1000.0,
            texts: Vec::new(),
        };

        egui::Area::new(egui::Id::new("node-editor"))
            .order(egui::Order::Foreground)
            .fixed_pos(panel.min)
            .interactable(true)
            .show(ctx, |ui| {
                ui.set_clip_rect(panel);
                let painter = ui.painter().with_clip_rect(panel);
                if let Some((texture, uv)) = backdrop {
                    // The blurred framebuffer is rendered with a gutter around the
                    // panel crop for edge sampling; display only the inner crop.
                    crate::squircle::image(&painter, texture, panel, uv, PANEL_RADIUS);
                } else {
                    painter.add(crate::squircle::shape(
                        panel,
                        PANEL_RADIUS,
                        self.theme.color(self.theme.blur_tint),
                        Stroke::NONE,
                    ));
                }
                painter.add(crate::squircle::shape(
                    panel,
                    PANEL_RADIUS,
                    Color32::TRANSPARENT,
                    Stroke::new(1.0, self.theme.color(self.theme.border)),
                ));
                if self.header_visible {
                    // No header band: the panel name sits directly on the canvas.
                    let header_font = egui::FontId::proportional(12.0);
                    let header_colour = self.theme.color(self.theme.text);
                    let header_y = panel.min.y + 18.0;
                    let clip_right = (panel.max.x - 16.0).max(panel.min.x + 16.0);
                    let fade_start = clip_right - ELISION_FADE_WIDTH;
                    let mut cursor_x = panel.min.x + 16.0;
                    cursor_x += paint_elided_text(
                        &painter,
                        egui::pos2(cursor_x, header_y),
                        "NODE EDITOR",
                        header_font.clone(),
                        header_colour,
                        clip_right,
                        ELISION_FADE_WIDTH,
                    );
                    if let Some(label) = self.view_label.as_deref() {
                        let chevron_colour = self.theme.color(self.theme.muted);
                        for segment in label.split(" ❯ ") {
                            if cursor_x >= clip_right {
                                break;
                            }
                            cursor_x += 9.0;
                            let chevron_x = cursor_x - 4.5;
                            let chevron_alpha = elision_alpha(chevron_x, fade_start, clip_right);
                            if chevron_alpha > 0.01 {
                                let stroke = egui::Stroke::new(
                                    1.4,
                                    chevron_colour.gamma_multiply(chevron_alpha),
                                );
                                painter.line_segment(
                                    [
                                        egui::pos2(chevron_x, header_y - 4.0),
                                        egui::pos2(chevron_x + 4.5, header_y),
                                    ],
                                    stroke,
                                );
                                painter.line_segment(
                                    [
                                        egui::pos2(chevron_x + 4.5, header_y),
                                        egui::pos2(chevron_x, header_y + 4.0),
                                    ],
                                    stroke,
                                );
                            }
                            cursor_x += 6.0;
                            if cursor_x >= clip_right {
                                break;
                            }
                            cursor_x += paint_elided_text(
                                &painter,
                                egui::pos2(cursor_x, header_y),
                                segment,
                                header_font.clone(),
                                header_colour,
                                clip_right,
                                ELISION_FADE_WIDTH,
                            );
                        }
                    }
                }

                let canvas = panel_canvas(panel);
                let mini = node_minimap_rect(panel);
                let pointer = ui.ctx().pointer_latest_pos();
                let canvas_layer = ui.layer_id();
                let pointer_over_foreground = pointer.is_some_and(|pointer| {
                    ui.ctx().layer_id_at(pointer).is_some_and(|layer| {
                        layer.order >= egui::Order::Foreground && layer.id != canvas_layer.id
                    })
                });
                self.sync_note_edit(ui.ctx(), document, &mut actions);
                // Notes cover what is under them, so nothing below one reacts.
                over_note = self.note_press.is_some()
                    || pointer.is_some_and(|pointer| {
                        panel.contains(pointer)
                            && !mini.contains(pointer)
                            && self.note_at(&document.notes, canvas, pointer).is_some()
                    });
                let pan_grab_ready = self.pan_grab_key.is_some_and(|key| {
                    !ui.ctx().egui_wants_keyboard_input()
                        && !pointer_over_foreground
                        && pointer.is_some_and(|pointer| {
                            canvas.contains(pointer) && !mini.contains(pointer)
                        })
                        && ui.ctx().input(|input| input.key_down(key))
                });
                if !ui.ctx().input(|input| input.pointer.primary_down()) {
                    self.pan_grabbing = false;
                } else if pan_grab_ready && ui.ctx().input(|input| input.pointer.primary_pressed())
                {
                    self.pan_grabbing = true;
                    self.view_animation = None;
                    self.pan_animation = None;
                }
                if self.pan_grabbing {
                    let delta = ui.ctx().input(|input| input.pointer.delta());
                    if delta != Vec2::ZERO {
                        self.view_animation = None;
                        self.pan_animation = None;
                        self.pan += delta;
                    }
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                } else if pan_grab_ready {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                }
                if self.wire_drag.is_none()
                    && !self.pan_grabbing
                    && !pan_grab_ready
                    && !pointer_over_foreground
                    && !over_note
                    && pointer.is_some_and(|pointer| panel.contains(pointer))
                    && ui.ctx().input(|input| input.pointer.primary_pressed())
                {
                    if let Some(port) = pointer
                        .and_then(|pointer| port_at(document, canvas, self.pan, self.zoom, pointer))
                    {
                        self.wire_drag = Some(WireDrag { current: port.position, origin: port });
                    }
                }
                let response = ui.interact(
                    canvas,
                    egui::Id::new("node-editor-canvas"),
                    Sense::click_and_drag(),
                );
                self.pan_by_drag(&response);
                // Start the lasso on the press, not after egui's drag threshold.
                // Waiting for drag_started makes the rubber band visibly lag the
                // pointer by several pixels. The node/minimap hit checks keep a
                // normal node press or chrome click from starting a lasso.
                if self.wire_drag.is_none()
                    && !self.pan_grabbing
                    && !pan_grab_ready
                    && !pointer_over_foreground
                    && ui.ctx().input(|input| input.pointer.primary_pressed())
                    && let Some(pointer) = pointer
                {
                    let over_node = over_note
                        || document.nodes.iter().any(|node| {
                            node_bounds(node, canvas, self.pan, self.zoom).contains(pointer)
                        });
                    let want_lasso = ui.ctx().input(|i| i.modifiers.command || i.modifiers.shift);
                    let mut group_handled = false;
                    if !over_node && panel.contains(pointer) && !mini.contains(pointer) {
                        for group in groups_in_paint_order(document).into_iter().rev() {
                            let (outer, header) = self
                                .animated_group_rect(group, document, canvas, self.pan, self.zoom);
                            if group_edit_button_rect(header, self.zoom).contains(pointer) {
                                actions.push(NodeEditorAction::EditGroup { id: group.id.clone() });
                                group_handled = true;
                                break;
                            }
                            if !want_lasso && outer.contains(pointer) {
                                actions
                                    .push(NodeEditorAction::SelectGroup { id: group.id.clone() });
                                let gesture = self.next_gesture();
                                self.group_drag = Some(GroupDrag {
                                    id: group.id.clone(),
                                    last_pointer: pointer,
                                    gesture,
                                });
                                group_handled = true;
                                break;
                            }
                        }
                    }
                    if !group_handled
                        && canvas.contains(pointer)
                        && !mini.contains(pointer)
                        && !over_node
                    {
                        self.lasso = Some((pointer, pointer));
                        self.lasso_base = Some(selected_nodes.clone());
                        self.lasso_note_base = self.selected_notes.clone();
                        self.lasso_additive = want_lasso;
                        self.lasso_last = None;
                    }
                }
                if let Some(drag) = &mut self.wire_drag {
                    if let Some(pointer) = ui.ctx().pointer_latest_pos() {
                        drag.current = pointer;
                        if ui.ctx().input(|input| input.pointer.primary_down()) {
                            let autoscroll = drag_autoscroll(canvas, pointer);
                            if autoscroll != Vec2::ZERO {
                                self.view_animation = None;
                                self.pan_animation = None;
                                self.pan -= autoscroll;
                                ui.ctx().request_repaint();
                            }
                        }
                    }
                    if !ui.ctx().input(|input| input.pointer.primary_down()) {
                        let target = ui.ctx().pointer_latest_pos().filter(|_| !over_note).and_then(
                            |pointer| port_at(document, canvas, self.pan, self.zoom, pointer),
                        );
                        if let Some(target) = target {
                            let (from, to, input, out) = if drag.origin.is_input {
                                (
                                    target.node_id.clone(),
                                    drag.origin.node_id.clone(),
                                    drag.origin.port.to_owned(),
                                    target.port.to_owned(),
                                )
                            } else {
                                (
                                    drag.origin.node_id.clone(),
                                    target.node_id.clone(),
                                    target.port.to_owned(),
                                    drag.origin.port.to_owned(),
                                )
                            };
                            match wire_drop_outcome(document, &drag.origin, &target) {
                                WireDropOutcome::Direct => {
                                    actions.push(NodeEditorAction::Connect {
                                        from,
                                        to,
                                        input,
                                        out,
                                    });
                                }
                                WireDropOutcome::AutoInsert(insert) => match insert {
                                    AutoInsertSpec::Convert { target_type, swizzle } => {
                                        actions.push(NodeEditorAction::ConnectWithConvert {
                                            from,
                                            to,
                                            input,
                                            out,
                                            target_type: target_type.to_owned(),
                                            swizzle: swizzle.to_owned(),
                                        });
                                    }
                                    AutoInsertSpec::Frame => {
                                        actions.push(NodeEditorAction::ConnectWithFrame {
                                            from,
                                            to,
                                            input,
                                            out,
                                        });
                                    }
                                },
                                WireDropOutcome::Invalid => {}
                            }
                        }
                        self.wire_drag = None;
                    }
                }
                if let Some((start, end)) = self.lasso {
                    let end = response.interact_pointer_pos().unwrap_or(end);
                    self.lasso = Some((start, end));
                    let lasso_rect = Rect::from_two_pos(start, end);
                    let nodes = lasso_selection(
                        document,
                        canvas,
                        self.pan,
                        self.zoom,
                        lasso_rect,
                        self.lasso_base.as_ref().unwrap_or(&selected_nodes),
                        self.lasso_additive,
                    );
                    let notes = notes::lasso_notes(
                        &document.notes,
                        canvas,
                        self.pan,
                        self.zoom,
                        lasso_rect,
                        &self.lasso_note_base,
                        self.lasso_additive,
                    );
                    let selection = (nodes, notes);
                    if self.lasso_last.as_ref() != Some(&selection) {
                        self.lasso_last = Some(selection.clone());
                        let (nodes, notes) = selection;
                        actions.push(NodeEditorAction::SetLassoSelection {
                            nodes,
                            notes,
                            live: true,
                        });
                    }
                }
                if !ui.ctx().input(|input| input.pointer.primary_down()) {
                    if let Some((start, end)) = self.lasso.take() {
                        let lasso_rect = Rect::from_two_pos(start, end);
                        let nodes = lasso_selection(
                            document,
                            canvas,
                            self.pan,
                            self.zoom,
                            lasso_rect,
                            self.lasso_base.as_ref().unwrap_or(&selected_nodes),
                            self.lasso_additive,
                        );
                        let notes = notes::lasso_notes(
                            &document.notes,
                            canvas,
                            self.pan,
                            self.zoom,
                            lasso_rect,
                            &self.lasso_note_base,
                            self.lasso_additive,
                        );
                        self.lasso_base = None;
                        self.lasso_last = None;
                        actions.push(NodeEditorAction::SetLassoSelection {
                            nodes,
                            notes,
                            live: false,
                        });
                    }
                }
                // Navigation gestures belong to the panel, not to whatever widget is
                // under the pointer. Keep zoom/pan working while hovering node cards.
                let pointer_over_panel =
                    ui.ctx().pointer_latest_pos().is_some_and(|pointer| panel.contains(pointer));
                if pointer_over_panel && !pointer_over_foreground {
                    let gesture = crate::gesture::TrackpadGesture::read(ui.ctx());
                    if (gesture.zoom - 1.0).abs() > f32::EPSILON {
                        let anchor = gesture.pointer.unwrap_or(canvas.center());
                        self.zoom_about(canvas, anchor, gesture.zoom);
                    } else if gesture.wheel != egui::Vec2::ZERO {
                        let anchor = gesture.pointer.unwrap_or(canvas.center());
                        self.zoom_about(canvas, anchor, gesture.wheel_zoom_factor());
                    } else if gesture.pan != egui::Vec2::ZERO {
                        // Two-finger trackpad movement pans the graph.
                        self.view_animation = None;
                        self.pan_animation = None;
                        self.pan += gesture.pan;
                    }
                }

                if let Some(drag) = &mut self.group_drag {
                    let down = ui.ctx().input(|i| i.pointer.primary_down());
                    if !down {
                        self.group_drag = None;
                    } else if let Some(pointer) = ui.ctx().pointer_latest_pos() {
                        let delta = pointer - drag.last_pointer;
                        drag.last_pointer = pointer;
                        if delta != Vec2::ZERO
                            && let Some(group) = document.groups.iter().find(|g| g.id == drag.id)
                        {
                            let delta = delta / self.zoom;
                            let gesture = drag.gesture;
                            let (positions, notes) =
                                moved_by(document, &group.nodes, &group.notes, delta);
                            if positions.is_empty() && notes.is_empty() {
                                actions.push(NodeEditorAction::MoveGroup {
                                    id: group.id.clone(),
                                    x: group.x + f64::from(delta.x),
                                    y: group.y + f64::from(delta.y),
                                    gesture,
                                });
                            } else {
                                actions.push(NodeEditorAction::MoveNodes {
                                    positions,
                                    notes,
                                    gesture,
                                });
                            }
                        }
                    }
                }

                // Keep a node drag alive independently of what is under the
                // pointer. Run before finalizing `draw_pan` / `draw.transform`
                // so edge autoscroll takes effect on the same frame without
                // 1-frame lag between geometry and overlays.
                if let Some(drag) = &mut self.node_drag {
                    let down = ui.ctx().input(|i| i.pointer.primary_down());
                    if !down {
                        let gesture = drag.gesture;
                        let dropped = moved_by(document, &drag.ids, &drag.notes, Vec2::ZERO);
                        let detached_from = self.detached_from_group.take();
                        self.node_drag = None;
                        let mut inserting = false;
                        if ui.ctx().input(|i| i.modifiers.shift) {
                            if let Some(candidate) = self.insert_target.take() {
                                actions.push(NodeEditorAction::InsertNodeOnCable {
                                    node: candidate.node,
                                    connection: candidate.connection,
                                    input: candidate.input,
                                    out: candidate.out,
                                });
                                inserting = true;
                            }
                        }
                        self.insert_target = None;
                        // If the drag did not join, leave the preview alive so its
                        // downstream shift can ease back out instead of snapping.
                        if inserting {
                            self.insert_preview = None;
                        }
                        // Only the group currently in edit mode accepts what is dropped.
                        if let Some(edit_gid) = self.editing_group.clone()
                            && detached_from.as_deref() != Some(edit_gid.as_str())
                            && let Some(group) = document.groups.iter().find(|g| g.id == edit_gid)
                        {
                            actions.extend(joining_group(group, document, &dropped, gesture));
                        }
                    } else if let Some(pointer) = ui.ctx().pointer_latest_pos() {
                        let pointer_delta = pointer - drag.last_pointer;
                        drag.last_pointer = pointer;
                        // While dragging near an edge, pan the canvas smoothly and
                        // move the dragged nodes by the same amount, keeping them
                        // under the pointer as the graph scrolls.
                        // Keep panning at full speed no matter how far the pointer
                        // travels outside the panel. The drag is captured by the
                        // LMB state, not by the pointer remaining over the canvas.
                        let autoscroll = drag_autoscroll(canvas, pointer);
                        if autoscroll != Vec2::ZERO {
                            self.view_animation = None;
                            self.pan_animation = None;
                            // The canvas scrolls opposite the node's drag direction:
                            // dragging right reveals graph to the right.
                            self.pan -= autoscroll;
                        }
                        let delta = pointer_delta + autoscroll;
                        if drag.shake.push(delta, Instant::now()) && !drag.ids.is_empty() {
                            actions.push(NodeEditorAction::ShakeSelection {
                                nodes: drag.ids.iter().cloned().collect(),
                            });
                        }
                        if delta != Vec2::ZERO {
                            let gesture = drag.gesture;
                            let moved =
                                moved_by(document, &drag.ids, &drag.notes, delta / self.zoom);
                            // Only the group with edit mode enabled allows pulling nodes
                            // and notes in or out: pulling a member far enough away
                            // detaches it, and bringing an outside one into the edited
                            // group expands it.
                            if let Some(edit_gid) = self.editing_group.clone()
                                && let Some(group) =
                                    document.groups.iter().find(|g| g.id == edit_gid)
                            {
                                if let Some(leave) = leaving_group(group, document, &moved, gesture)
                                {
                                    self.detached_from_group = Some(edit_gid);
                                    actions.push(leave);
                                }
                                if let Some(join) = joining_group(group, document, &moved, gesture)
                                {
                                    self.detached_from_group = None;
                                    actions.push(join);
                                }
                            }
                            let (positions, notes) = moved;
                            if !positions.is_empty() || !notes.is_empty() {
                                moved_nodes = Some((positions, notes, gesture));
                            }
                        }
                        if autoscroll != Vec2::ZERO {
                            ui.ctx().request_repaint();
                        }
                    }
                }

                // Quantize the nav offset to physical pixels so the retained card
                // geometry and glyphon labels move on the same pixel grid. Also
                // refresh the transform after this frame's gesture and autoscroll
                // updates: the callback otherwise uses last frame's pan while
                // labels use the new pan, which is the source of relative jitter.
                let draw_pan =
                    Vec2::new((self.pan.x * ppp).round() / ppp, (self.pan.y * ppp).round() / ppp);
                draw.transform = [
                    self.zoom,
                    panel.min.x + draw_pan.x,
                    panel_canvas(panel).min.y + draw_pan.y,
                    0.0,
                ];

                // One viewport test per node per frame. Every remaining loop uses
                // this list instead of walking the whole graph repeatedly.
                let visible_nodes: Vec<&nodecraft_session::GraphNode> = document
                    .nodes
                    .iter()
                    .filter(|node| {
                        node_bounds(node, canvas, draw_pan, self.zoom)
                            .intersects(canvas.expand(VIEW_BUTTON_RADIUS * self.zoom))
                    })
                    .collect();

                // Only nodes under the pointer need egui interaction regions.
                // Creating a widget for every visible node makes the graph cost
                // scale with the viewport, not with the pointer's neighbourhood.
                let pointer = ui.ctx().pointer_latest_pos();
                // A press that began on a node stays with it when the pointer moves
                // onto a note.
                let pressed_off_notes = self.note_press.is_none()
                    && ui.input(|input| {
                        (input.pointer.primary_down() && !input.pointer.primary_pressed())
                            || input.pointer.primary_released()
                    });
                let nodes_react = !over_note || pressed_off_notes;
                let interactive_nodes: Vec<&nodecraft_session::GraphNode> = match pointer {
                    Some(pointer) if panel.contains(pointer) && nodes_react => visible_nodes
                        .iter()
                        .copied()
                        .filter(|node| {
                            let rect = node_rect(node, canvas, self.pan, self.zoom);
                            if rect.contains(pointer) {
                                return true;
                            }
                            let (suppress_center, view_center) = button_centers(rect);
                            let suppress_hit =
                                nodecraft_node_contract::supports_suppress(&node.node_type)
                                    && round_button_hit(
                                        suppress_center,
                                        pointer,
                                        BUTTON_RADIUS * self.zoom,
                                    );
                            let view_hit = nodecraft_node_contract::supports_viewer_breakpoint(
                                &node.node_type,
                            ) && round_button_hit(
                                view_center,
                                pointer,
                                VIEW_BUTTON_RADIUS * self.zoom,
                            );
                            suppress_hit || view_hit
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                for node in &interactive_nodes {
                    let rect = node_rect(node, canvas, self.pan, self.zoom);
                    let (suppress_center, view_center) = button_centers(rect);
                    if nodecraft_node_contract::supports_suppress(&node.node_type) {
                        let power_rect =
                            round_button_rect(suppress_center, BUTTON_RADIUS * self.zoom)
                                .intersect(panel);
                        if pointer.is_some_and(|pointer| {
                            round_button_hit(suppress_center, pointer, BUTTON_RADIUS * self.zoom)
                        }) {
                            let power = ui.interact(
                                power_rect,
                                egui::Id::new(("node-power", &node.id)),
                                Sense::click(),
                            );
                            if power.hovered() {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                            if power.clicked() {
                                actions.push(NodeEditorAction::ToggleSuppressed {
                                    id: node.id.clone(),
                                });
                            }
                            // The power control sits above the card. Do not register
                            // the node drag/click region underneath it, otherwise the
                            // card steals the button hit.
                            continue;
                        }
                    }
                    if nodecraft_node_contract::supports_viewer_breakpoint(&node.node_type) {
                        let eye_rect = Rect::from_center_size(
                            view_center,
                            Vec2::splat(VIEW_BUTTON_RADIUS * 2.0 * self.zoom),
                        );
                        let eye_hit = eye_rect.intersect(panel);
                        let over_eye = pointer.is_some_and(|pointer| eye_hit.contains(pointer));
                        if over_eye {
                            let eye = ui.interact(
                                eye_hit,
                                egui::Id::new(("node-eye", &node.id)),
                                Sense::click(),
                            );
                            if eye.hovered() {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                            if eye.clicked() {
                                // Shift-click steps the viewer to the first consumer, which
                                // is the explicit way to inspect the graph after this
                                // breakpoint without moving it implicitly on selection.
                                let target = if ui.ctx().input(|input| input.modifiers.shift) {
                                    document
                                        .connections
                                        .iter()
                                        .find(|link| link.from == node.id)
                                        .map_or_else(|| node.id.clone(), |link| link.to.clone())
                                } else {
                                    node.id.clone()
                                };
                                actions.push(NodeEditorAction::SetViewerBreakpoint { id: target });
                                chrome_clicked = true;
                            }
                            eye.on_hover_text("View output · Shift-click: next node");
                            continue;
                        }
                    }
                    let response = ui.interact(
                        rect,
                        egui::Id::new(("node", &node.id)),
                        Sense::click_and_drag(),
                    );
                    if self.wire_drag.is_none()
                        && !self.pan_grabbing
                        && !pan_grab_ready
                        && response.drag_started_by(egui::PointerButton::Primary)
                    {
                        self.bring_to_front(&node.id);
                        // A drag exceeds egui's click threshold, so `clicked()` never
                        // fires on release. Select an unselected node as the drag
                        // starts; dragging a node that is already selected keeps the
                        // existing multi-selection intact.
                        if !selected_nodes.contains(node.id.as_str()) {
                            clicked = Some(node.id.clone());
                        }
                        let ids = if selected_nodes.contains(node.id.as_str())
                            && selected_nodes.len() > 1
                        {
                            document
                                .nodes
                                .iter()
                                .filter(|candidate| selected_nodes.contains(candidate.id.as_str()))
                                .map(|candidate| candidate.id.clone())
                                .collect()
                        } else {
                            vec![node.id.clone()]
                        };
                        let notes = if selected_nodes.contains(node.id.as_str()) {
                            self.selected_notes.iter().cloned().collect()
                        } else {
                            Vec::new()
                        };
                        let gesture = self.next_gesture();
                        self.node_drag = response.interact_pointer_pos().map(|pointer| NodeDrag {
                            primary: Some(node.id.clone()),
                            ids,
                            notes,
                            gesture,
                            last_pointer: pointer,
                            shake: ShakeDetector::default(),
                        });
                    }
                    if response.double_clicked() {
                        activated = Some(node.id.clone());
                    }
                    if response.clicked() {
                        clicked = Some(node.id.clone());
                    }
                    if node.node_type == "group"
                        && response.secondary_clicked()
                        && let Some(pointer) = pointer
                    {
                        self.context_menu = Some((node.id.clone(), pointer));
                    }
                }
                if let Some((group_id, position)) = self.context_menu.clone() {
                    let mut enter = false;
                    let mut dismiss = false;
                    let area = egui::Area::new(egui::Id::new("node-context-menu"))
                        .order(egui::Order::Foreground)
                        .fixed_pos(position)
                        .show(ui.ctx(), |ui| {
                            egui::Frame::menu(ui.style()).show(ui, |ui| {
                                if ui.button("Enter Group").clicked() {
                                    enter = true;
                                    ui.close();
                                }
                                if ui.button("Cancel").clicked() {
                                    dismiss = true;
                                    ui.close();
                                }
                            });
                        });
                    if enter {
                        actions.push(NodeEditorAction::EnterGroup { id: group_id });
                        self.context_menu = None;
                    } else if dismiss
                        || (ui.ctx().input(|input| input.pointer.any_click())
                            && ui
                                .ctx()
                                .pointer_latest_pos()
                                .is_some_and(|pointer| !area.response.rect.contains(pointer)))
                    {
                        self.context_menu = None;
                    }
                }

                let occlusion_key = {
                    let mut hasher = std::collections::hash_map::DefaultHasher::new();
                    key.hash(&mut hasher);
                    canvas.min.x.to_bits().hash(&mut hasher);
                    canvas.min.y.to_bits().hash(&mut hasher);
                    canvas.width().to_bits().hash(&mut hasher);
                    canvas.height().to_bits().hash(&mut hasher);
                    draw_pan.x.to_bits().hash(&mut hasher);
                    draw_pan.y.to_bits().hash(&mut hasher);
                    self.zoom.to_bits().hash(&mut hasher);
                    hasher.finish()
                };
                let blockers_by_node =
                    if self.occlusion_key == Some(occlusion_key) && self.node_fades.is_empty() {
                        self.occlusion.clone().unwrap_or_default()
                    } else {
                        let map = occlusion_map(
                            &visible_nodes,
                            &self.z_order,
                            &node_fades,
                            canvas,
                            draw_pan,
                            self.zoom,
                        );
                        self.occlusion = Some(map.clone());
                        self.occlusion_key = Some(occlusion_key);
                        map
                    };
                for node in &visible_nodes {
                    let rect = node_rect(node, canvas, draw_pan, self.zoom);
                    let text_size = 11.0 * self.zoom;
                    if text_size < 7.0 {
                        break;
                    }
                    let title = node_title(&node.node_type).to_uppercase();
                    let text_width =
                        (title.chars().count() as f32 * text_size * 0.62).max(text_size * 2.0);
                    let text_top = rect.max.y - 24.0 * self.zoom;
                    let label_rect = Rect::from_min_size(
                        Pos2::new(rect.center().x - text_width * 0.5, text_top - text_size * 0.5),
                        Vec2::new(text_width, text_size * 1.5),
                    );
                    let blockers = blockers_by_node.get(&node.id);
                    if blockers.map_or(true, Vec::is_empty) {
                        let fade = self.node_fade_alpha(&node.id, now);
                        draw.texts.push(NodeText {
                            text: title.clone(),
                            center_x: rect.center().x,
                            top: rect.max.y - 24.0 * self.zoom,
                            size: 11.0 * self.zoom,
                            color: fade_color(self.theme.text, fade),
                            bounds: glyphon::TextBounds::default(),
                        });
                    } else {
                        overlay_texts.push((
                            title.clone(),
                            Pos2::new(rect.center().x, text_top),
                            text_size,
                            label_rect,
                            blockers.cloned().unwrap_or_default(),
                            self.node_fade_alpha(&node.id, now),
                        ));
                    }
                }
                // Smoothly animate group box bounds and build hardware-accelerated
                // GPU backdrop shapes (rendered underneath cables, cards, and ports).
                self.update_group_animations(ui.ctx(), document, now);
                let mut group_overlays: Vec<(String, Rect, Rect, Rect, bool)> = Vec::new();
                if !document.groups.is_empty() {
                    for group in groups_in_paint_order(document) {
                        let world = self.animated_group_world_bounds(group, document);
                        let (outer, header) =
                            group_screen_rect_from_world(world, canvas, draw_pan, self.zoom);
                        if !outer.intersects(panel) {
                            continue;
                        }
                        let selected = self.selected_group.as_deref() == Some(group.id.as_str());
                        let editing = self.editing_group.as_deref() == Some(group.id.as_str());
                        let base = parse_group_color(&group.color);
                        let r = base.r() as f32 / 255.0;
                        let g = base.g() as f32 / 255.0;
                        let b = base.b() as f32 / 255.0;
                        let fill_alpha = if selected || editing { 0.22 } else { 0.13 };
                        let w = (world[2] - world[0]).max(1.0);
                        let h = (world[3] - world[1]).max(1.0);
                        if self.gpu_ready {
                            // Subtle outer-only squircle ambient shadow behind the Frame so it
                            // lifts off the canvas without darkening the translucent interior.
                            draw.backdrop_shapes.push(ShapeInstance {
                                center: [world[0] + w * 0.5, world[1] + h * 0.5],
                                size: [w, h],
                                fill: [0.0, 0.0, 0.0, 0.13],
                                stroke: [0.0, 0.0, 0.0, 0.0],
                                radius: 28.0,
                                stroke_width: 32.0,
                                kind: 7.0,
                                _pad: 0.0,
                            });
                            // Clean squircle frame area — outline appears only when selected.
                            // `kind: -1.0` keeps squircle SDF even with a stroke; `_pad: 1.0`
                            // enables faint thick 45° stripes in edit mode.
                            draw.backdrop_shapes.push(ShapeInstance {
                                center: [world[0] + w * 0.5, world[1] + h * 0.5],
                                size: [w, h],
                                fill: [r, g, b, fill_alpha],
                                stroke: [r, g, b, if selected { 0.85 } else { 0.0 }],
                                radius: 28.0,
                                stroke_width: if selected { 2.0 } else { 0.0 },
                                kind: -1.0,
                                _pad: if editing { 1.0 } else { 0.0 },
                            });
                        } else {
                            let group_painter = painter.with_clip_rect(panel);
                            let outline = if selected {
                                Stroke::new(
                                    (2.0 * self.zoom).clamp(1.25, 3.0),
                                    Color32::from_rgba_unmultiplied(
                                        base.r(),
                                        base.g(),
                                        base.b(),
                                        217,
                                    ),
                                )
                            } else {
                                Stroke::NONE
                            };
                            group_painter.add(crate::squircle::shape(
                                outer,
                                (28.0 * self.zoom).clamp(8.0, 56.0),
                                Color32::from_rgba_unmultiplied(
                                    base.r(),
                                    base.g(),
                                    base.b(),
                                    (fill_alpha * 255.0) as u8,
                                ),
                                outline,
                            ));
                        }
                        let title =
                            if group.name.trim().is_empty() { "Frame" } else { group.name.trim() };
                        let edit_rect = group_edit_button_rect(header, self.zoom);
                        let edit_hovered = pointer.is_some_and(|p| {
                            edit_rect.contains(p) && !pointer_over_foreground && !over_note
                        });
                        group_overlays.push((
                            title.to_owned(),
                            outer,
                            header,
                            edit_rect,
                            edit_hovered,
                        ));
                    }
                }

                if self.gpu_ready {
                    ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                        ctx.content_rect(),
                        NodeCallback(draw),
                    ));
                }

                // Draw group titles and top-right Edit button (using existing Fluent edit icon)
                // clipped to `panel` so they follow the exact same top boundary as GPU shapes.
                if !group_overlays.is_empty() {
                    let edit_tex = self.icon_texture(
                        ui.ctx(),
                        "group-edit",
                        include_bytes!("../../../../vendor/fluent/edit.svg"),
                        [245, 248, 252, 235],
                    );
                    let group_ui_painter = painter.with_clip_rect(panel);
                    for (title, outer, _header, edit_rect, edit_hovered) in &group_overlays {
                        if *edit_hovered {
                            let btn_bg = Color32::from_rgba_unmultiplied(255, 255, 255, 44);
                            group_ui_painter.add(crate::squircle::shape(
                                *edit_rect,
                                (9.0 * self.zoom).clamp(3.0, 18.0),
                                btn_bg,
                                Stroke::NONE,
                            ));
                        }
                        let icon_rect = header_action_icon_rect(*edit_rect, self.zoom);
                        if icon_rect.is_positive() {
                            let tint = Color32::from_rgba_unmultiplied(
                                255,
                                255,
                                255,
                                if *edit_hovered { 255 } else { 205 },
                            );
                            group_ui_painter.image(
                                edit_tex.id(),
                                icon_rect,
                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                tint,
                            );
                        }
                        paint_frame_title(
                            &group_ui_painter,
                            panel,
                            *outer,
                            *edit_rect,
                            self.zoom,
                            title,
                            Color32::from_rgba_unmultiplied(245, 248, 252, 240),
                        );
                    }
                }

                if self.gpu_ready {
                    for (text, position, size, label_rect, blockers, fade) in &overlay_texts {
                        for part in subtract_rects(*label_rect, blockers) {
                            painter.with_clip_rect(part).text(
                                *position,
                                egui::Align2::CENTER_TOP,
                                text,
                                egui::FontId::proportional(*size),
                                fade_color32(self.theme.color(self.theme.text), *fade),
                            );
                        }
                    }
                }

                // CPU fallback if the wgpu node pipeline could not initialize.
                if !self.gpu_ready {
                    let trace = self.trace_state();
                    let highlighted = highlighted_edges(document, selected_nodes);
                    for index in ordered_cable_connections(
                        document,
                        selected_nodes,
                        selected_connections,
                        trace,
                    ) {
                        let connection = &document.connections[index];
                        let Some(from) =
                            document.nodes.iter().find(|node| node.id == connection.from)
                        else {
                            continue;
                        };
                        let Some(to) = document.nodes.iter().find(|node| node.id == connection.to)
                        else {
                            continue;
                        };
                        let start = node_rect(from, canvas, draw_pan, self.zoom);
                        let end = node_rect(to, canvas, draw_pan, self.zoom);
                        let outputs = node_outputs(from);
                        let inputs = node_inputs(to);
                        let x0 = port_x(
                            start,
                            port_index(&outputs, &connection.out),
                            outputs.len(),
                            self.zoom,
                        );
                        let y0 = start.max.y;
                        let x1 = port_x(
                            end,
                            port_index(&inputs, &connection.input),
                            inputs.len(),
                            self.zoom,
                        );
                        let y1 = end.min.y;
                        let points = crate::routing::route_nodes_for(
                            self.cable_routing,
                            start,
                            end,
                            x0,
                            y0,
                            x1,
                            y1,
                            self.zoom,
                        )
                        .polyline(64);
                        let key = ConnectionKey::from_connection(connection);
                        let selected = selected_connections.contains(&key)
                            || highlighted.contains(&index)
                            || trace.is_traced_cable(connection);
                        let is_data = connection_is_data(from, to, connection);
                        let core = cable_core_color(&self.theme, is_data, selected);
                        let outline = if selected {
                            self.theme.cable_selected_outline
                        } else {
                            self.theme.cable_outline
                        };
                        let core_width = self.theme.cable_width.clamp(1.0, 32.0);
                        let total_width = (core_width
                            + self.theme.cable_outline_width.clamp(0.0, 15.0))
                        .max(core_width);
                        // The fallback must use the same theme colours, alpha and
                        // widths as the GPU cable path.
                        painter.add(egui::Shape::line(
                            points.clone(),
                            Stroke::new(total_width, self.theme.color(outline)),
                        ));
                        painter.add(egui::Shape::line(
                            points,
                            Stroke::new(core_width, self.theme.color(core)),
                        ));
                    }
                    for node in &document.nodes {
                        let rect = node_rect(node, canvas, draw_pan, self.zoom);
                        if !rect.intersects(canvas) {
                            continue;
                        }
                        let selected_here = selected_nodes.contains(node.id.as_str());
                        let (border_color, border_width) = card_border_style(
                            selected_here,
                            trace.node_highlight(node.id.as_str()),
                            &self.theme,
                        );
                        painter.add(crate::squircle::shape(
                            rect,
                            NODE_CORNER_RADIUS * self.zoom,
                            self.theme.color(self.theme.card),
                            Stroke::new(border_width, self.theme.color(border_color)),
                        ));
                        for (index, port) in node_inputs(node).iter().enumerate() {
                            let x = port_x(rect, index, node_inputs(node).len(), self.zoom);
                            painter.circle_filled(
                                Pos2::new(x, rect.min.y),
                                8.0 * self.zoom,
                                self.theme.color(self.theme.card),
                            );
                            painter.circle_stroke(
                                Pos2::new(x, rect.min.y),
                                8.0 * self.zoom,
                                Stroke::new(
                                    2.0,
                                    self.theme.color(if inlet_is_data(node, port) {
                                        self.theme.port_input
                                    } else {
                                        self.theme.accent
                                    }),
                                ),
                            );
                        }
                        for (port, port_name) in node_outputs(node).iter().enumerate() {
                            let x = port_x(rect, port, node_outputs(node).len(), self.zoom);
                            painter.circle_filled(
                                Pos2::new(x, rect.max.y),
                                8.0 * self.zoom,
                                self.theme.color(self.theme.card),
                            );
                            painter.circle_stroke(
                                Pos2::new(x, rect.max.y),
                                8.0 * self.zoom,
                                Stroke::new(
                                    2.0,
                                    self.theme.color(if outlet_is_data(node, port_name) {
                                        self.theme.port_input
                                    } else {
                                        self.theme.accent
                                    }),
                                ),
                            );
                        }
                        let text_size = 11.0 * self.zoom;
                        if text_size >= 7.0 {
                            let title = node_title(&node.node_type).to_uppercase();
                            let text_top = rect.max.y - 24.0 * self.zoom;
                            let text_width = (title.chars().count() as f32 * text_size * 0.62)
                                .max(text_size * 2.0);
                            let label_rect = Rect::from_min_size(
                                Pos2::new(
                                    rect.center().x - text_width * 0.5,
                                    text_top - text_size * 0.5,
                                ),
                                Vec2::new(text_width, text_size * 1.5),
                            );
                            let color = fade_color32(
                                self.theme.color(self.theme.text),
                                self.node_fade_alpha(&node.id, now),
                            );
                            let blockers =
                                blockers_by_node.get(&node.id).map(Vec::as_slice).unwrap_or(&[]);
                            for part in subtract_rects(label_rect, blockers) {
                                painter.with_clip_rect(part).text(
                                    Pos2::new(rect.center().x, text_top),
                                    egui::Align2::CENTER_TOP,
                                    &title,
                                    egui::FontId::proportional(text_size),
                                    color,
                                );
                            }
                        }
                    }
                }

                // Node-type icons sit above the card, below the divider. The SVG
                // is rasterized once per type into a texture; per-frame icon work
                // is then a single textured quad, not an SVG parse for every node.
                // Nodes whose contract declares a `CardBadge` (e.g. Convert /
                // Swizzle) render a generic two-tone pill badge in that slot.
                for node in &visible_nodes {
                    let rect = node_rect(node, canvas, draw_pan, self.zoom);
                    let size = 56.0 * self.zoom;
                    if size < 8.0 {
                        break;
                    }
                    let blockers = blockers_by_node.get(&node.id).cloned().unwrap_or_default();
                    let node_fade = self.node_fade_alpha(&node.id, now);
                    if let Some(badge) =
                        nodecraft_node_contract::card_badge(&node.node_type, &node.values)
                    {
                        paint_card_badge(
                            &painter,
                            &badge,
                            rect,
                            self.zoom,
                            &blockers,
                            node_fade,
                            &self.theme,
                        );
                    } else {
                        let icon_rect = Rect::from_center_size(
                            Pos2::new(rect.center().x, rect.center().y - 4.0 * self.zoom),
                            Vec2::splat(size),
                        );
                        let (name, source) = icon_for(node);
                        let texture = self.icon_texture(ui.ctx(), name, source, self.theme.text);
                        // Large, low-opacity silhouette, clipped against any card
                        // that is in front of this node.
                        let visible = subtract_rects(icon_rect, &blockers);
                        for part in visible {
                            painter.with_clip_rect(part).image(
                                texture.id(),
                                icon_rect,
                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                Color32::from_rgba_unmultiplied(
                                    255,
                                    255,
                                    255,
                                    (150.0 * node_fade) as u8,
                                ),
                            );
                        }
                    }
                    let (suppress_center, view_center) = button_centers(rect);
                    for (enabled, name, source, center, size) in [
                        (
                            nodecraft_node_contract::supports_suppress(&node.node_type),
                            "power",
                            include_bytes!("../../../../vendor/fluent/power.svg")
                                as &'static [u8],
                            suppress_center,
                            16.0 * self.zoom,
                        ),
                        (
                            nodecraft_node_contract::supports_viewer_breakpoint(&node.node_type),
                            "eye",
                            include_bytes!("../../../../vendor/fluent/eye.svg") as &'static [u8],
                            view_center,
                            34.0 * self.zoom,
                        ),
                    ] {
                        if !enabled {
                            continue;
                        }
                        let texture = self.icon_texture(ui.ctx(), name, source, self.theme.text);
                        let button_icon = Rect::from_center_size(center, Vec2::splat(size));
                        for part in subtract_rects(button_icon, &blockers) {
                            painter.with_clip_rect(part).image(
                                texture.id(),
                                button_icon,
                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                Color32::from_rgba_unmultiplied(
                                    255,
                                    255,
                                    255,
                                    (255.0 * node_fade) as u8,
                                ),
                            );
                        }
                    }
                }

                let pointer_is_free = !pointer_over_foreground
                    && self.wire_drag.is_none()
                    && self.lasso.is_none()
                    && self.node_drag.is_none();
                let note_view = notes::NoteView {
                    panel,
                    canvas,
                    draw_pan,
                    pointer: pointer.filter(|pointer| {
                        over_note
                            && pointer_is_free
                            && !self.pointer_blockers.iter().any(|rect| rect.contains(*pointer))
                    }),
                    pressed: pointer_over_panel
                        && !pointer_over_foreground
                        && ui.input(|input| input.pointer.primary_pressed()),
                };
                self.show_notes(ui, document, selected_nodes, note_view, &mut actions);

                divider_active = self.interact_panel_resize(ui, viewport, panel);
                if divider_active {
                    // The divider straddles the panel edge. Suppress every canvas action
                    // for the press/drag/release so resizing can never select, deselect or
                    // start a lasso.
                    chrome_clicked = true;
                }

                // Swift-editor minimap: bottom-right, square, dark rounded card
                // showing the currently loaded patch and the viewport rectangle.
                painter.add(crate::squircle::shape(
                    mini,
                    MINIMAP_RADIUS,
                    self.theme.color(self.theme.minimap_bg),
                    Stroke::new(1.0, self.theme.color(self.theme.minimap_border)),
                ));

                if !document.nodes.is_empty() || !document.notes.is_empty() {
                    // Fit both the graph and the current viewport ROI. When the
                    // viewport pans away from the nodes, the node marks shrink so
                    // both stay visible in the minimap.
                    let roi = minimap_view_bounds(canvas, self.pan, self.zoom);
                    let (mut min_x, mut min_y) = (roi.min.x, roi.min.y);
                    let (mut max_x, mut max_y) = (roi.max.x, roi.max.y);
                    let note_rects = document.notes.iter().map(notes::note_bounds);
                    for r in document.nodes.iter().map(graph_rect).chain(note_rects.clone()) {
                        min_x = min_x.min(r.min.x);
                        min_y = min_y.min(r.min.y);
                        max_x = max_x.max(r.max.x);
                        max_y = max_y.max(r.max.y);
                    }
                    let graph_w = (max_x - min_x).max(1.0);
                    let graph_h = (max_y - min_y).max(1.0);
                    let pad = 8.0;
                    let scale = ((mini.width() - 2.0 * pad) / graph_w)
                        .min((mini.height() - 2.0 * pad) / graph_h)
                        .max(0.001);
                    let graph_center = Vec2::new((min_x + max_x) * 0.5, (min_y + max_y) * 0.5);
                    let offset = mini.center().to_vec2() - graph_center * scale;
                    // `offset` is already an absolute screen position: do not add
                    // mini.min again or the patch lands outside the minimap.
                    let map = |p: Pos2| offset + Vec2::new(p.x, p.y) * scale;
                    for r in note_rects {
                        let rect = Rect::from_min_max(map(r.min).to_pos2(), map(r.max).to_pos2());
                        painter.add(crate::squircle::shape(
                            rect,
                            minimap_mark_radius(rect),
                            Color32::TRANSPARENT,
                            Stroke::new(1.0, self.theme.color(self.theme.minimap_node)),
                        ));
                    }
                    let stride = (document.nodes.len() / 2048).max(1);
                    for (index, node) in document.nodes.iter().enumerate().step_by(stride) {
                        let r = graph_rect(node);
                        let a = map(r.min);
                        let b = map(r.max);
                        let rect = Rect::from_min_max(Pos2::new(a.x, a.y), Pos2::new(b.x, b.y));
                        let selected_here =
                            selected_nodes.contains(document.nodes[index].id.as_str());
                        painter.add(crate::squircle::shape(
                            rect,
                            minimap_mark_radius(rect),
                            if selected_here {
                                self.theme.color(self.theme.accent)
                            } else {
                                self.theme.color(self.theme.minimap_node)
                            },
                            Stroke::NONE,
                        ));
                    }
                    let view_min = map(roi.min);
                    let view_max = map(roi.max);
                    let view_rect = Rect::from_min_max(
                        Pos2::new(view_min.x.min(view_max.x), view_min.y.min(view_max.y)),
                        Pos2::new(view_min.x.max(view_max.x), view_min.y.max(view_max.y)),
                    )
                    .intersect(mini);
                    if view_rect.is_positive() {
                        let roi = self.theme.color(self.theme.accent);
                        painter.add(crate::squircle::shape(
                            view_rect,
                            minimap_view_radius(view_rect),
                            // 15% tint of the ROI accent behind its outline.
                            self.theme.with_alpha(self.theme.accent, 38),
                            Stroke::new(1.0, roi),
                        ));
                    }

                    // Canvas zoom is relative to 1 graph unit = 1 egui point.
                    // Keep the readout inside the minimap's top-right corner.
                    let percent = format!("{}%", zoom_percent(self.zoom));
                    let font = egui::FontId::proportional(14.0);
                    let galley =
                        painter.layout_no_wrap(percent, font, self.theme.color(self.theme.text));
                    let text_pos = egui::pos2(
                        mini.max.x - 9.0 - galley.size().x,
                        mini.max.y - 9.0 - galley.size().y,
                    );
                    painter.rect_filled(
                        egui::Rect::from_min_size(
                            text_pos - egui::vec2(5.0, 3.0),
                            galley.size() + egui::vec2(10.0, 6.0),
                        ),
                        egui::CornerRadius::same(5),
                        self.theme.with_alpha(self.theme.window, 200),
                    );
                    painter.galley(text_pos, galley, self.theme.color(self.theme.text));

                    let minimap = ui.interact(
                        mini,
                        egui::Id::new("node-editor-minimap"),
                        Sense::click_and_drag(),
                    );
                    if minimap.clicked() {
                        chrome_clicked = true;
                    }
                    if minimap.hovered() || minimap.dragged() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                    if let Some(pointer) = minimap.interact_pointer_pos() {
                        if minimap.drag_started() {
                            self.view_animation = None;
                            self.pan_animation = None;
                            // Anchor a minimap drag to the viewport's current pan so
                            // grabbing the view rect never jumps it under the cursor.
                            self.minimap_drag = Some((pointer, self.pan));
                        }
                        if minimap.dragged() {
                            if let Some((start_pointer, start_pan)) = self.minimap_drag {
                                self.view_animation = None;
                                self.pan_animation = None;
                                let delta = pointer - start_pointer;
                                self.pan =
                                    start_pan - Vec2::new(delta.x, delta.y) / scale * self.zoom;
                                ui.ctx().request_repaint();
                            }
                        } else if minimap.clicked() {
                            self.view_animation = None;
                            self.pan_animation = None;
                            let graph = (pointer - offset).to_vec2() / scale;
                            self.pan = canvas.center() - canvas.min - graph * self.zoom;
                            ui.ctx().request_repaint();
                        }
                    }
                    if minimap.drag_stopped() {
                        self.minimap_drag = None;
                    }
                }

                // Zoom-to-fit above the minimap, matching the viewport home control:
                // icon only, circular hover card, right edge aligned to the minimap.
                let fit_icon_size = 18.0;
                let fit_icon = Rect::from_min_size(
                    Pos2::new(mini.max.x - fit_icon_size, mini.min.y - 10.0 - fit_icon_size),
                    Vec2::splat(fit_icon_size),
                );
                let fit_rect = Rect::from_center_size(fit_icon.center(), Vec2::splat(30.0));
                let fit = ui
                    .interact(fit_rect, egui::Id::new("node-editor-fit"), Sense::click())
                    .on_hover_text("Zoom to fit");
                if fit.hovered() {
                    painter.circle_filled(
                        fit_icon.center(),
                        14.0,
                        self.theme.with_alpha(self.theme.highlight, 26),
                    );
                    painter.circle_stroke(
                        fit_icon.center(),
                        14.0,
                        Stroke::new(1.0, self.theme.with_alpha(self.theme.muted, 100)),
                    );
                }
                if fit.hovered() || fit.clicked() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                }
                if fit.clicked() {
                    chrome_clicked = true;
                    self.animate_fit(document);
                    ui.ctx().request_repaint();
                }
                let fit_icon_colour = if fit.hovered() {
                    hex_colour(self.theme.icon_hover)
                } else {
                    hex_colour(self.theme.icon)
                };
                let svg =
                    std::str::from_utf8(include_bytes!("../../../../vendor/fluent/zoom_fit.svg"))
                        .unwrap_or_default()
                        .replace("#b4b4b4", &fit_icon_colour);
                let image = egui::Image::from_bytes(
                    format!(
                        "bytes://nodecraft-zoom-fit-{}.svg",
                        fit_icon_colour.trim_start_matches('#')
                    ),
                    svg.into_bytes(),
                )
                .fit_to_exact_size(Vec2::splat(fit_icon_size));
                ui.put(fit_icon, image);

                // Cleanup above fit. Left click runs the current layout mode;
                // right click opens the Timeline/Centred mode menu.
                let cleanup_size = 18.0;
                let cleanup_icon = Rect::from_center_size(
                    Pos2::new(fit_icon.center().x, fit_icon.min.y - 18.0 - cleanup_size * 0.5),
                    Vec2::splat(cleanup_size),
                );
                let cleanup_rect = Rect::from_center_size(cleanup_icon.center(), Vec2::splat(30.0));
                let cleanup = ui
                    .interact(cleanup_rect, egui::Id::new("node-editor-cleanup"), Sense::click())
                    .on_hover_text(format!(
                        "Clean up layout ({}) · right-click for mode",
                        self.layout_mode.label()
                    ));
                if cleanup.hovered() || cleanup.dragged() {
                    painter.circle_filled(
                        cleanup_icon.center(),
                        14.0,
                        self.theme.with_alpha(self.theme.highlight, 26),
                    );
                    painter.circle_stroke(
                        cleanup_icon.center(),
                        14.0,
                        Stroke::new(1.0, self.theme.with_alpha(self.theme.muted, 100)),
                    );
                }
                if cleanup.hovered() || cleanup.clicked() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                }
                if cleanup.clicked() {
                    chrome_clicked = true;
                    actions.push(NodeEditorAction::CleanupLayout { mode: self.layout_mode });
                    ui.ctx().request_repaint();
                }
                let toggled_layout_menu = cleanup.secondary_clicked();
                if toggled_layout_menu {
                    self.layout_menu_open = !self.layout_menu_open;
                }
                let cleanup_icon_colour = if cleanup.hovered() {
                    hex_colour(self.theme.icon_hover)
                } else {
                    hex_colour(self.theme.icon)
                };
                let svg =
                    std::str::from_utf8(include_bytes!("../../../../vendor/fluent/broom.svg"))
                        .unwrap_or_default()
                        .replace("#b4b4b4", &cleanup_icon_colour);
                let image = egui::Image::from_bytes(
                    format!(
                        "bytes://nodecraft-layout-cleanup-{}.svg",
                        cleanup_icon_colour.trim_start_matches('#')
                    ),
                    svg.into_bytes(),
                )
                .fit_to_exact_size(Vec2::splat(cleanup_size));
                ui.put(cleanup_icon, image);

                if self.layout_menu_open {
                    let menu_width = layout_menu_width(ui);
                    let menu_height = layout_menu_height(LayoutMode::ALL.len());
                    let menu_pos =
                        Pos2::new(cleanup_icon.min.x - menu_width - 8.0, cleanup_icon.max.y + 4.0);
                    let mut chosen = None;
                    let menu_response =
                        egui::Area::new(egui::Id::new("node-layout-mode-menu"))
                            .order(egui::Order::Foreground)
                            .fixed_pos(menu_pos)
                            .show(ui.ctx(), |ui| {
                                let frame = egui::Rect::from_min_size(
                                    menu_pos,
                                    egui::vec2(menu_width, menu_height),
                                );
                                ui.painter().add(crate::squircle::shape(
                                    frame,
                                    10.0,
                                    self.theme.color(self.theme.popup),
                                    egui::Stroke::new(1.0, self.theme.color(self.theme.border)),
                                ));
                                ui.scope_builder(
                                    egui::UiBuilder::new().max_rect(frame.shrink2(egui::vec2(
                                        LAYOUT_MENU_PADDING,
                                        LAYOUT_MENU_PADDING,
                                    ))),
                                    |ui| {
                                        ui.spacing_mut().item_spacing =
                                            egui::vec2(6.0, LAYOUT_MENU_ROW_GAP);
                                        ui.set_min_width(menu_width - LAYOUT_MENU_PADDING * 2.0);
                                        for mode in LayoutMode::ALL {
                                            let response = layout_menu_row(
                                                ui,
                                                &self.theme,
                                                self.layout_mode == mode,
                                                mode.label(),
                                            );
                                            if response.clicked() {
                                                chosen = Some(mode);
                                            }
                                        }
                                    },
                                );
                            });
                    if !toggled_layout_menu && menu_response.response.clicked_elsewhere() {
                        self.layout_menu_open = false;
                    }
                    if let Some(mode) = chosen {
                        self.layout_mode = mode;
                        self.layout_menu_open = false;
                        actions.push(NodeEditorAction::CleanupLayout { mode });
                        ui.ctx().request_repaint();
                    }
                }
                if let Some((start, end)) = self.lasso {
                    let rect = Rect::from_two_pos(start, end);
                    painter.add(crate::squircle::shape(
                        rect,
                        0.0,
                        Color32::from_rgba_unmultiplied(10, 132, 255, 26),
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(10, 132, 255, 190)),
                    ));
                }
                // Smooth fade-in / fade-out for the pinned source tag during wire drag
                // and for the hovered port tag fan.
                let drag_origin_target =
                    self.wire_drag.as_ref().map(|drag| (drag.origin.clone(), false));
                let drag_origin_alpha =
                    step_port_fan_fade(&mut self.drag_origin_fade, drag_origin_target, now);
                if let Some((fade_state, alpha)) =
                    self.drag_origin_fade.as_ref().zip(drag_origin_alpha)
                    && let Some(origin_node) =
                        document.nodes.iter().find(|n| n.id == fade_state.port.node_id)
                {
                    paint_compatible_port_highlights(
                        &painter,
                        document,
                        &visible_nodes,
                        &fade_state.port,
                        canvas,
                        draw_pan,
                        self.zoom,
                        &self.theme,
                        alpha,
                    );
                    paint_hovered_port_fan(
                        &painter,
                        document,
                        origin_node,
                        &fade_state.port,
                        canvas,
                        draw_pan,
                        self.zoom,
                        &self.theme,
                        false,
                        alpha,
                        false,
                    );
                }

                let hovered_target = ui
                    .ctx()
                    .pointer_latest_pos()
                    .filter(|p| {
                        canvas.contains(*p)
                            && !over_note
                            && !self.pointer_blockers.iter().any(|rect| rect.contains(*p))
                    })
                    .and_then(|pointer| port_at(document, canvas, draw_pan, self.zoom, pointer))
                    .and_then(|active_port| match &self.wire_drag {
                        Some(drag) => {
                            let same_port = active_port.node_id == drag.origin.node_id
                                && active_port.is_input == drag.origin.is_input
                                && active_port.port == drag.origin.port;
                            if same_port {
                                None
                            } else {
                                let invalid = matches!(
                                    wire_drop_outcome(document, &drag.origin, &active_port),
                                    WireDropOutcome::Invalid
                                );
                                Some((active_port, invalid))
                            }
                        }
                        None => self
                            .allow_idle_port_hover(chrome_clicked)
                            .then_some((active_port, false)),
                    });
                let hovered_alpha =
                    step_port_fan_fade(&mut self.port_fan_fade, hovered_target, now);
                if let Some((fade_state, alpha)) = self.port_fan_fade.as_ref().zip(hovered_alpha)
                    && let Some(node) =
                        document.nodes.iter().find(|n| n.id == fade_state.port.node_id)
                {
                    paint_hovered_port_fan(
                        &painter,
                        document,
                        node,
                        &fade_state.port,
                        canvas,
                        draw_pan,
                        self.zoom,
                        &self.theme,
                        true,
                        alpha,
                        fade_state.invalid,
                    );
                }
                if self.port_fan_fade.as_ref().is_some_and(|f| f.alpha > 0.0 && f.alpha < 1.0)
                    || self
                        .drag_origin_fade
                        .as_ref()
                        .is_some_and(|f| f.alpha > 0.0 && f.alpha < 1.0)
                {
                    ui.ctx().request_repaint();
                }
                // Paint the active dragged wire in front of both source and destination port tags.
                if let Some(drag) = &self.wire_drag {
                    let mut end = drag.current;
                    let mut invalid_snap = false;
                    if let Some(target) =
                        ui.ctx().pointer_latest_pos().filter(|_| !over_note).and_then(|pointer| {
                            port_at(document, canvas, draw_pan, self.zoom, pointer)
                        })
                    {
                        let same_port = target.node_id == drag.origin.node_id
                            && target.is_input == drag.origin.is_input
                            && target.port == drag.origin.port;
                        if !same_port {
                            end = target.position;
                            invalid_snap = matches!(
                                wire_drop_outcome(document, &drag.origin, &target),
                                WireDropOutcome::Invalid
                            );
                        }
                    }
                    let origin_pos =
                        port_screen_position(document, &drag.origin, canvas, draw_pan, self.zoom);
                    let (wire_start, wire_end) =
                        if drag.origin.is_input { (end, origin_pos) } else { (origin_pos, end) };
                    if invalid_snap {
                        dashed_curve_with_colour(
                            &painter,
                            wire_start,
                            wire_end,
                            self.zoom,
                            self.theme.color(self.theme.node_error),
                            0.0,
                            self.cable_routing,
                        );
                    } else {
                        dashed_curve(&painter, wire_start, wire_end, self.zoom, self.cable_routing);
                    }
                }
                if let Some(preview) = &self.insert_preview {
                    if preview.progress > 0.01 {
                        let candidate = &preview.candidate;
                        let source =
                            document.nodes.iter().find(|node| node.id == candidate.connection.from);
                        let target =
                            document.nodes.iter().find(|node| node.id == candidate.connection.to);
                        let inserted = document.nodes.iter().find(|node| node.id == candidate.node);
                        if let (Some(source), Some(target), Some(inserted)) =
                            (source, target, inserted)
                        {
                            let source_rect = node_rect(source, canvas, draw_pan, self.zoom);
                            let target_rect = node_rect(target, canvas, draw_pan, self.zoom);
                            let inserted_rect = node_rect(inserted, canvas, draw_pan, self.zoom);
                            let source_out = Pos2::new(
                                port_x(
                                    source_rect,
                                    port_index(&node_outputs(source), &candidate.connection.out),
                                    node_outputs(source).len(),
                                    self.zoom,
                                ),
                                source_rect.max.y,
                            );
                            let inserted_in = Pos2::new(
                                port_x(
                                    inserted_rect,
                                    port_index(&node_inputs(inserted), &candidate.input),
                                    node_inputs(inserted).len(),
                                    self.zoom,
                                ),
                                inserted_rect.min.y,
                            );
                            let inserted_out = Pos2::new(
                                port_x(
                                    inserted_rect,
                                    port_index(&node_outputs(inserted), &candidate.out),
                                    node_outputs(inserted).len(),
                                    self.zoom,
                                ),
                                inserted_rect.max.y,
                            );
                            let target_in = Pos2::new(
                                port_x(
                                    target_rect,
                                    port_index(&node_inputs(target), &candidate.connection.input),
                                    node_inputs(target).len(),
                                    self.zoom,
                                ),
                                target_rect.min.y,
                            );
                            let alpha = (preview.progress * 255.0) as u8;
                            let colour = Color32::from_rgba_unmultiplied(124, 156, 255, alpha);
                            let phase = ui.ctx().input(|input| input.time) as f32 * 42.0;
                            dashed_curve_with_colour(
                                &painter,
                                source_out,
                                inserted_in,
                                self.zoom,
                                colour,
                                phase,
                                self.cable_routing,
                            );
                            dashed_curve_with_colour(
                                &painter,
                                inserted_out,
                                target_in,
                                self.zoom,
                                colour,
                                phase,
                                self.cable_routing,
                            );
                        }
                    }
                }
                empty_canvas_clicked = response.clicked() && !chrome_clicked && clicked.is_none();
            });

        if let Some((positions, notes, gesture)) = moved_nodes {
            actions.push(NodeEditorAction::MoveNodes { positions, notes, gesture });
        }
        if let Some(id) = clicked {
            self.bring_to_front(&id);
            let additive = ctx.input(|i| i.modifiers.command || i.modifiers.shift);
            actions.push(NodeEditorAction::SelectNode { id, additive });
        } else if let Some(pointer) = ctx.pointer_latest_pos() {
            if !over_note && panel.contains(pointer) && ctx.input(|i| i.pointer.primary_clicked()) {
                let additive = ctx.input(|i| i.modifiers.command || i.modifiers.shift);
                if let Some(key) =
                    cable_hit_for(self.cable_routing, document, panel, self.pan, self.zoom, pointer)
                {
                    actions.push(NodeEditorAction::SelectCable { key, additive });
                } else if empty_canvas_clicked {
                    let over_group = document.groups.iter().any(|group| {
                        let (outer, _) =
                            group_rect(group, document, panel_canvas(panel), self.pan, self.zoom);
                        outer.contains(pointer)
                    });
                    if !over_group {
                        actions.push(NodeEditorAction::Deselect);
                    }
                }
            }
        } else if empty_canvas_clicked {
            actions.push(NodeEditorAction::Deselect);
        }
        // Activation must come after SelectNode/Deselect: those actions clear the
        // app's edit target, while double-click activation sets it. Keeping the
        // ordering here means the app does not have to guess whether a selection
        // came from a single or double click.
        if let Some(id) = activated {
            actions.push(NodeEditorAction::ActivateNode { id });
        }
        if divider_active || self.resize_dragging {
            // The divider straddles the panel edge. Suppress every canvas action
            // for the press/drag/release so resizing can never select, deselect or
            // start a lasso.
            drop_pointer_actions(&mut actions);
        }
        let drag_owned = drag_owned_at_start
            || self.node_drag.is_some()
            || self.note_resize.is_some()
            || self.wire_drag.is_some()
            || self.lasso.is_some();
        if !drag_owned
            && ctx.pointer_latest_pos().is_some_and(|pointer| {
                self.pointer_blockers.iter().any(|rect| rect.contains(pointer))
            })
        {
            drop_pointer_actions(&mut actions);
        }
        actions
    }

    fn sync_z_order(&mut self, document: &GraphDocument) {
        let ids: HashSet<&str> = document.nodes.iter().map(|node| node.id.as_str()).collect();
        self.z_order.retain(|id| ids.contains(id.as_str()));
        let mut seen: HashSet<String> = self.z_order.iter().cloned().collect();
        for node in &document.nodes {
            if seen.insert(node.id.clone()) {
                self.z_order.push(node.id.clone());
            }
        }
    }

    fn bring_to_front(&mut self, id: &str) {
        if let Some(index) = self.z_order.iter().position(|candidate| candidate == id) {
            let id = self.z_order.remove(index);
            self.z_order.push(id);
        }
    }

    /// Smooth zoom-to-fit for the current document.
    pub fn animate_fit(&mut self, document: &GraphDocument) {
        if let Some(roi) = document_roi(document) {
            self.animate_to_roi(roi, Duration::from_millis(450));
        }
    }

    fn tick_pan_animation(&mut self, ctx: &egui::Context) {
        let Some(animation) = &self.pan_animation else { return };
        let progress = (animation.started.elapsed().as_secs_f32()
            / animation.duration.as_secs_f32().max(0.001))
        .clamp(0.0, 1.0);
        let eased = progress * progress * (3.0 - 2.0 * progress);
        self.pan = animation.start_pan + (animation.target_pan - animation.start_pan) * eased;
        if progress >= 1.0 {
            self.pan_animation = None;
        } else {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }

    fn update_node_fades(&mut self, document: &GraphDocument) {
        let now = Instant::now();
        if self.fade_document.as_deref() != Some(document.id.as_str()) {
            self.fade_document = Some(document.id.clone());
            self.known_nodes = document.nodes.iter().map(|node| node.id.clone()).collect();
            self.node_fades.clear();
            return;
        }
        for node in &document.nodes {
            if self.known_nodes.insert(node.id.clone()) {
                self.node_fades.insert(node.id.clone(), now);
            }
        }
        let live: HashSet<&str> = document.nodes.iter().map(|node| node.id.as_str()).collect();
        self.node_fades.retain(|id, _| live.contains(id.as_str()));
    }

    fn node_fade_alpha(&self, id: &str, now: Instant) -> f32 {
        let Some(started) = self.node_fades.get(id) else { return 1.0 };
        let Some(elapsed) = now.checked_duration_since(*started) else { return 0.0 };
        let t = (elapsed.as_secs_f32() / NODE_FADE_IN.as_secs_f32().max(0.001)).clamp(0.0, 1.0);
        // Smoothstep; change NODE_FADE_IN for timing and this for the curve.
        t * t * (3.0 - 2.0 * t)
    }

    /// Start a fade for a node the app has just added, so the fade and the
    /// view-pan animation begin on the same frame.
    pub fn begin_node_fade(&mut self, id: &str) {
        self.begin_node_fade_after(id, Duration::ZERO);
    }

    /// Start a fade for a newly added node after `delay` (e.g. after downstream
    /// nodes finish sliding down out of the way). While waiting, the node stays
    /// at alpha 0.0 so it never crossfades over moving nodes.
    pub fn begin_node_fade_after(&mut self, id: &str, delay: Duration) {
        self.known_nodes.insert(id.to_owned());
        self.node_fades.insert(id.to_owned(), Instant::now() + delay);
    }

    fn node_fade_map(&self, document: &GraphDocument, now: Instant) -> HashMap<String, f32> {
        document
            .nodes
            .iter()
            .filter_map(|node| {
                let alpha = self.node_fade_alpha(&node.id, now);
                (alpha < 1.0).then(|| (node.id.clone(), alpha))
            })
            .collect()
    }

    fn tick_view_animation(&mut self, canvas: Rect, ctx: &egui::Context) {
        let Some(animation) = &self.view_animation else { return };
        let progress = (animation.started.elapsed().as_secs_f32()
            / animation.duration.as_secs_f32().max(0.001))
        .clamp(0.0, 1.0);
        let eased = progress * progress * (3.0 - 2.0 * progress);
        let (target_pan, target_zoom) = match animation.target {
            ViewAnimationTarget::Roi { roi, max_zoom } => {
                let (pan, zoom) = fitted_view(canvas, roi);
                if let Some(cap) = max_zoom
                    && zoom > cap
                {
                    let capped_zoom = cap.clamp(MIN_ZOOM, MAX_ZOOM);
                    let capped_pan = canvas.center().to_vec2()
                        - canvas.min.to_vec2()
                        - roi.center().to_vec2() * capped_zoom;
                    (capped_pan, capped_zoom)
                } else {
                    (pan, zoom)
                }
            }
            ViewAnimationTarget::Direct { pan, zoom } => (pan, zoom),
        };
        let start_zoom = animation.start_zoom.max(0.001);
        let target_zoom = target_zoom.max(0.001);
        let half = canvas.center() - canvas.min;
        let start_center = (half - animation.start_pan) / start_zoom;
        let target_center = (half - target_pan) / target_zoom;
        let zoom = start_zoom * (target_zoom / start_zoom).powf(eased);
        let center = start_center + (target_center - start_center) * eased;
        self.zoom = zoom;
        self.pan = half - center * zoom;
        if progress >= 1.0 {
            self.view_animation = None;
        } else {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }

    fn fit_graph(&mut self, canvas: Rect, document: &GraphDocument) {
        let Some(roi) = document_roi(document) else {
            return;
        };
        let (pan, zoom) = fitted_view(canvas, roi);
        self.pan = pan;
        self.zoom = zoom;
    }

    /// Pan the view with a middle- or secondary-button drag, showing a grab hand cursor.
    fn pan_by_drag(&mut self, response: &egui::Response) {
        let panning = response.dragged_by(egui::PointerButton::Middle)
            || response.dragged_by(egui::PointerButton::Secondary);
        if panning {
            response.ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
            if response.drag_delta() != Vec2::ZERO {
                self.view_animation = None;
                self.pan_animation = None;
                self.pan += response.drag_delta();
            }
        }
    }

    fn zoom_about(&mut self, canvas: Rect, anchor: Pos2, factor: f32) {
        self.view_animation = None;
        self.pan_animation = None;
        let next = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        if (next - self.zoom).abs() < f32::EPSILON {
            return;
        }
        let local = anchor - canvas.min;
        let scale = next / self.zoom;
        // Keep the graph point under the pointer stationary while zooming.
        self.pan = local - (local - self.pan) * scale;
        self.zoom = next;
    }
}

/// Parse a user-configured pan-grab key name (e.g. `"Space"`, `"Spacebar"`, `"H"`).
/// An empty string disables key-held canvas grab panning.
pub fn parse_pan_grab_key(text: &str) -> Option<egui::Key> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.eq_ignore_ascii_case("space") || trimmed.eq_ignore_ascii_case("spacebar") {
        return Some(egui::Key::Space);
    }
    egui::Key::from_name(trimmed)
}

fn occlusion_map(
    nodes: &[&nodecraft_session::GraphNode],
    z_order: &[String],
    fades: &HashMap<String, f32>,
    canvas: Rect,
    pan: Vec2,
    zoom: f32,
) -> HashMap<String, Vec<Rect>> {
    if nodes.len() < 2 {
        return HashMap::new();
    }
    let ranks: HashMap<&str, usize> =
        z_order.iter().enumerate().map(|(rank, id)| (id.as_str(), rank)).collect();
    let cards: Vec<(usize, Rect)> = nodes
        .iter()
        .map(|node| {
            (
                ranks.get(node.id.as_str()).copied().unwrap_or(usize::MAX),
                node_rect(node, canvas, pan, zoom),
            )
        })
        .collect();
    // A card's left/right buttons protrude outside the card. Use those expanded
    // bounds for overlap detection; otherwise a back node's icon can draw over
    // a front node's eye/power button.
    let bounds: Vec<Rect> = nodes.iter().map(|node| node_bounds(node, canvas, pan, zoom)).collect();

    // Cards only occlude nearby cards. Hash them into screen-space cells sized
    // to the card itself, then compare each card with its local candidates.
    // Dense overlapping layouts still fall back toward pairwise work, but the
    // common sparse graph no longer pays an O(N²) price every frame.
    let cell = (NODE_MIN_WIDTH * zoom).max(16.0);
    let cell_of = |p: Pos2| ((p.x / cell).floor() as i32, (p.y / cell).floor() as i32);
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (index, bound) in bounds.iter().enumerate() {
        let (x0, y0) = cell_of(bound.min);
        let (x1, y1) = cell_of(bound.max);
        for y in y0..=y1 {
            for x in x0..=x1 {
                grid.entry((x, y)).or_default().push(index);
            }
        }
    }

    let mut map: HashMap<String, Vec<Rect>> = HashMap::new();
    let mut seen: HashSet<usize> = HashSet::new();
    for (index, node) in nodes.iter().enumerate() {
        let (rank, card) = cards[index];
        let bound = bounds[index];
        let mut candidates: Vec<usize> = Vec::new();
        let (x0, y0) = cell_of(bound.min);
        let (x1, y1) = cell_of(card.max);
        for y in y0..=y1 {
            for x in x0..=x1 {
                if let Some(indices) = grid.get(&(x, y)) {
                    for &candidate in indices {
                        if seen.insert(candidate) {
                            candidates.push(candidate);
                        }
                    }
                }
            }
        }
        for candidate in candidates {
            let (front_rank, front) = cards[candidate];
            let front_fade = fades.get(&nodes[candidate].id).copied().unwrap_or(1.0);
            if front_fade < 0.05 {
                continue;
            }
            if front_rank > rank && bounds[candidate].intersects(bound) {
                let blockers = map.entry(node.id.clone()).or_default();
                blockers.push(front);
                let (power, eye) = button_centers(front);
                if nodecraft_node_contract::supports_suppress(&nodes[candidate].node_type) {
                    blockers.push(Rect::from_center_size(
                        power,
                        Vec2::splat(BUTTON_RADIUS * 2.0 * zoom),
                    ));
                }
                if nodecraft_node_contract::supports_viewer_breakpoint(&nodes[candidate].node_type)
                {
                    blockers.push(Rect::from_center_size(
                        eye,
                        Vec2::splat(VIEW_BUTTON_RADIUS * 2.0 * zoom),
                    ));
                }
            }
        }
        // The candidate set is indexed by card index, so clearing by walking the
        // touched cells is cheaper than allocating a fresh HashSet per card.
        let (x0, y0) = cell_of(bound.min);
        let (x1, y1) = cell_of(bound.max);
        for y in y0..=y1 {
            for x in x0..=x1 {
                if let Some(indices) = grid.get(&(x, y)) {
                    for &candidate in indices {
                        seen.remove(&candidate);
                    }
                }
            }
        }
    }
    map
}

fn subtract_rects(area: Rect, blockers: &[Rect]) -> Vec<Rect> {
    let mut parts = vec![area];
    for blocker in blockers {
        let mut next = Vec::new();
        for part in parts {
            if !part.intersects(*blocker) {
                next.push(part);
                continue;
            }
            let overlap = part.intersect(*blocker);
            if overlap.min.x > part.min.x {
                next.push(Rect::from_min_max(part.min, Pos2::new(overlap.min.x, part.max.y)));
            }
            if overlap.max.x < part.max.x {
                next.push(Rect::from_min_max(Pos2::new(overlap.max.x, part.min.y), part.max));
            }
            if overlap.min.y > part.min.y {
                next.push(Rect::from_min_max(
                    Pos2::new(overlap.min.x, part.min.y),
                    Pos2::new(overlap.max.x, overlap.min.y),
                ));
            }
            if overlap.max.y < part.max.y {
                next.push(Rect::from_min_max(
                    Pos2::new(overlap.min.x, overlap.max.y),
                    Pos2::new(overlap.max.x, part.max.y),
                ));
            }
        }
        parts = next;
        if parts.is_empty() {
            break;
        }
    }
    parts
}

fn node_bounds(node: &nodecraft_session::GraphNode, canvas: Rect, pan: Vec2, zoom: f32) -> Rect {
    let rect = node_rect(node, canvas, pan, zoom);
    Rect::from_min_max(
        rect.min - Vec2::new(NODE_LEFT_PADDING * zoom, 0.0),
        rect.max + Vec2::new(NODE_RIGHT_PADDING * zoom, 0.0),
    )
}

fn lasso_selection(
    document: &GraphDocument,
    canvas: Rect,
    pan: Vec2,
    zoom: f32,
    lasso: Rect,
    base: &HashSet<String>,
    additive: bool,
) -> HashSet<String> {
    let rects =
        document.nodes.iter().map(|node| (node.id.as_str(), node_bounds(node, canvas, pan, zoom)));
    lasso_hits(rects, lasso, base, additive)
}

/// Ids whose screen rect the lasso touches. An additive lasso toggles them
/// against `base`.
fn lasso_hits<'a>(
    rects: impl Iterator<Item = (&'a str, Rect)>,
    lasso: Rect,
    base: &HashSet<String>,
    additive: bool,
) -> HashSet<String> {
    let mut selection: HashSet<String> = if additive { base.clone() } else { HashSet::new() };
    for (id, _) in rects.filter(|(_, rect)| rect.intersects(lasso)) {
        if !additive || !selection.remove(id) {
            selection.insert(id.to_owned());
        }
    }
    selection
}

/// Discard what the pointer did over host chrome. A note's own change always goes
/// through: typing does not come from the pointer, and [`NodeEditor::show_notes`]
/// starts nothing over chrome.
fn drop_pointer_actions(actions: &mut Vec<NodeEditorAction>) {
    actions.retain(|action| matches!(action, NodeEditorAction::SetNote { .. }));
}

fn wire_points_for(
    style: CableRouting,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    zoom: f32,
) -> Vec<Pos2> {
    crate::routing::route_for(style, x0, y0, x1, y1, zoom).polyline(64)
}

pub fn colorized_icon_svg(source: &[u8], theme_colour: [u8; 4]) -> String {
    let colour = hex_colour(theme_colour);
    let mut svg = std::str::from_utf8(source)
        .unwrap_or_default()
        .replace("#212121", &colour)
        .replace("#b4b4b4", &colour)
        .replace("#d8d8dc", &colour)
        // Affinity exports the boolean mode SVGs with CSS rgb() fills.
        .replace("rgb(33,33,33)", &colour)
        .replace("rgb(33, 33, 33)", &colour)
        .replace("currentColor", &colour);
    // Fluent outline SVGs often rely on the SVG default black fill. Inject the
    // theme colour on the root only when there is no explicit root paint.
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

/// Shared source of truth for resolving a node/tool's embedded SVG icon bytes.
/// Used by both canvas node cards (`icon_for`) and the dock flyout/search menus.
pub fn icon_for_tool(
    node_type: &str,
    primitive: Option<&str>,
    mode: Option<&str>,
) -> (&'static str, &'static [u8]) {
    if nodecraft_node_contract::is_script_node(node_type) {
        return ("scripts", include_bytes!("../../../../vendor/iconify-design/scripts.svg"));
    }
    let Some(metadata) = nodecraft_node_contract::metadata(node_type) else {
        return ("box", include_bytes!("../../../../vendor/iconify-design/nodes/box.svg"));
    };
    let name = match metadata.icon_kind {
        nodecraft_node_contract::IconKind::Static => metadata.icon,
        nodecraft_node_contract::IconKind::Primitive => primitive
            .and_then(nodecraft_node_contract::primitive_metadata)
            .map_or(metadata.icon, |primitive| primitive.icon),
        nodecraft_node_contract::IconKind::BooleanMode => {
            nodecraft_node_contract::boolean_icon(mode.unwrap_or("union"))
        }
    };
    (name, icon_bytes_by_name(name))
}

fn icon_bytes_by_name(name: &str) -> &'static [u8] {
    match name {
        "box" => include_bytes!("../../../../vendor/iconify-design/nodes/box.svg"),
        "sphere" => include_bytes!("../../../../vendor/iconify-design/nodes/sphere.svg"),
        "cylinder" => include_bytes!("../../../../vendor/iconify-design/nodes/cylinder.svg"),
        "cone" => include_bytes!("../../../../vendor/iconify-design/nodes/cone.svg"),
        "pyramid" => include_bytes!("../../../../vendor/iconify-design/nodes/pyramid.svg"),
        "wedge" => include_bytes!("../../../../vendor/iconify-design/nodes/wedge.svg"),
        "torus" => include_bytes!("../../../../vendor/iconify-design/nodes/torus.svg"),
        "sketch" => include_bytes!("../../../../vendor/iconify-design/nodes/sketch.svg"),
        "spline" => include_bytes!("../../../../vendor/iconify-design/nodes/spline.svg"),
        "helix" => include_bytes!("../../../../vendor/iconify-design/nodes/helix.svg"),
        "axis" => include_bytes!("../../../../vendor/iconify-design/nodes/axis.svg"),
        "plane" => include_bytes!("../../../../vendor/iconify-design/nodes/plane.svg"),
        "translate" => include_bytes!("../../../../vendor/iconify-design/nodes/translate.svg"),
        "scale" => include_bytes!("../../../../vendor/iconify-design/nodes/scale.svg"),
        "mirror" => include_bytes!("../../../../vendor/iconify-design/nodes/butterfly.svg"),
        "intersection" => include_bytes!("../../../../vendor/icons/boolean/intersection.svg"),
        "union" => include_bytes!("../../../../vendor/icons/boolean/union.svg"),
        "subtract" => include_bytes!("../../../../vendor/icons/boolean/subtract-a-b.svg"),
        "subtract-reverse" => include_bytes!("../../../../vendor/icons/boolean/subtract-b-a.svg"),
        "split" => include_bytes!("../../../../vendor/iconify-design/nodes/split.svg"),
        "combine" => include_bytes!("../../../../vendor/iconify-design/nodes/combine.svg"),
        "physics" => include_bytes!("../../../../vendor/iconify-design/nodes/physics.svg"),
        "chamfer" => include_bytes!("../../../../vendor/iconify-design/nodes/chamfer.svg"),
        "fillet" => include_bytes!("../../../../vendor/iconify-design/nodes/fillet.svg"),
        "look" => include_bytes!("../../../../vendor/iconify-design/nodes/look.svg"),
        "shell" => include_bytes!("../../../../vendor/iconify-design/nodes/shell.svg"),
        "thicken" => include_bytes!("../../../../vendor/iconify-design/nodes/thicken.svg"),
        "sheettosolid" => {
            include_bytes!("../../../../vendor/iconify-design/nodes/sheettosolid.svg")
        }
        "offsetfaces" => include_bytes!("../../../../vendor/iconify-design/nodes/offsetfaces.svg"),
        "draft" => include_bytes!("../../../../vendor/iconify-design/nodes/draft.svg"),
        "hole" => include_bytes!("../../../../vendor/iconify-design/nodes/hole.svg"),
        "nodegroup" => include_bytes!("../../../../vendor/iconify-design/nodes/group.svg"),
        "note" => include_bytes!("../../../../vendor/iconify-design/nodes/note.svg"),
        "extrude" => include_bytes!("../../../../vendor/iconify-design/nodes/extrude.svg"),
        "revolve" => include_bytes!("../../../../vendor/iconify-design/nodes/revolve.svg"),
        "sweep" => include_bytes!("../../../../vendor/iconify-design/nodes/sweep.svg"),
        "pipe" => include_bytes!("../../../../vendor/iconify-design/nodes/pipe.svg"),
        "loft" => include_bytes!("../../../../vendor/iconify-design/nodes/loft.svg"),
        "surface" => include_bytes!("../../../../vendor/iconify-design/nodes/surface.svg"),
        "scatter" => include_bytes!("../../../../vendor/iconify-design/nodes/scatter.svg"),
        "linearpattern" => {
            include_bytes!("../../../../vendor/iconify-design/nodes/linearpattern.svg")
        }
        "circular-pattern" => {
            include_bytes!("../../../../vendor/iconify-design/nodes/circular-pattern.svg")
        }
        "graph" => include_bytes!("../../../../vendor/iconify-design/nodes/share-network.svg"),
        "group" => include_bytes!("../../../../vendor/iconify-design/nodes/group.svg"),
        "import" => include_bytes!("../../../../vendor/iconify-design/nodes/import.svg"),
        "export" => include_bytes!("../../../../vendor/iconify-design/nodes/export.svg"),
        "linked" => include_bytes!("../../../../vendor/iconify-design/nodes/linked.svg"),
        "parameters" => include_bytes!("../../../../vendor/iconify-design/nodes/parameters.svg"),
        "valuelist" => include_bytes!("../../../../vendor/iconify-design/nodes/valuelist.svg"),
        "range" => include_bytes!("../../../../vendor/iconify-design/nodes/range.svg"),
        "listtransform" => {
            include_bytes!("../../../../vendor/iconify-design/nodes/listtransform.svg")
        }
        "liststep" => include_bytes!("../../../../vendor/iconify-design/nodes/liststep.svg"),
        "listslice" => include_bytes!("../../../../vendor/iconify-design/nodes/listslice.svg"),
        "listcombine" => include_bytes!("../../../../vendor/iconify-design/nodes/listcombine.svg"),
        "listdispatch" => {
            include_bytes!("../../../../vendor/iconify-design/nodes/listdispatch.svg")
        }
        "vector" => include_bytes!("../../../../vendor/iconify-design/nodes/vector.svg"),
        "convert" => include_bytes!("../../../../vendor/iconify-design/nodes/convert.svg"),
        "pattern2d" => include_bytes!("../../../../vendor/iconify-design/nodes/pattern2d.svg"),
        "offsetcurve" => include_bytes!("../../../../vendor/iconify-design/nodes/offsetcurve.svg"),
        "profile2d" => include_bytes!("../../../../vendor/iconify-design/nodes/profile2d.svg"),
        "populate" => include_bytes!("../../../../vendor/iconify-design/nodes/populate.svg"),
        "point" => include_bytes!("../../../../vendor/iconify-design/nodes/point.svg"),
        "frame" => include_bytes!("../../../../vendor/iconify-design/nodes/frame.svg"),
        "align" => include_bytes!("../../../../vendor/iconify-design/nodes/align.svg"),
        "selectbody" => include_bytes!("../../../../vendor/iconify-design/nodes/selectbody.svg"),
        "selectfaces" => include_bytes!("../../../../vendor/iconify-design/nodes/selectfaces.svg"),
        "selectedges" => include_bytes!("../../../../vendor/iconify-design/nodes/selectedges.svg"),
        "part" => include_bytes!("../../../../vendor/iconify-design/nodes/part.svg"),
        "joint" => include_bytes!("../../../../vendor/iconify-design/nodes/joint.svg"),
        "ik" => include_bytes!("../../../../vendor/iconify-design/nodes/ik.svg"),
        "measure" => include_bytes!("../../../../vendor/iconify-design/nodes/measure.svg"),
        "clearance" => include_bytes!("../../../../vendor/iconify-design/nodes/clearance.svg"),
        "dfmcnc" => include_bytes!("../../../../vendor/iconify-design/nodes/dfmcnc.svg"),
        "curvepattern" => {
            include_bytes!("../../../../vendor/iconify-design/nodes/curvepattern.svg")
        }
        "pointpattern" => {
            include_bytes!("../../../../vendor/iconify-design/nodes/pointpattern.svg")
        }
        "offsetsolid" => include_bytes!("../../../../vendor/iconify-design/nodes/offsetsolid.svg"),
        "hardware" => include_bytes!("../../../../vendor/iconify-design/nodes/hardware.svg"),
        "gear" => include_bytes!("../../../../vendor/iconify-design/nodes/gear.svg"),
        "weld" => include_bytes!("../../../../vendor/iconify-design/nodes/weld.svg"),
        "deform" => include_bytes!("../../../../vendor/iconify-design/nodes/deform.svg"),
        "fabrication" => include_bytes!("../../../../vendor/iconify-design/nodes/fabrication.svg"),
        "time" => include_bytes!("../../../../vendor/iconify-design/nodes/time.svg"),
        "wave" => include_bytes!("../../../../vendor/iconify-design/nodes/wave.svg"),
        "keyframe" => include_bytes!("../../../../vendor/iconify-design/nodes/keyframe.svg"),
        "scenetransform" => {
            include_bytes!("../../../../vendor/iconify-design/nodes/scenetransform.svg")
        }
        "animjoint" => include_bytes!("../../../../vendor/iconify-design/nodes/animjoint.svg"),
        "rib" => include_bytes!("../../../../vendor/iconify-design/nodes/rib.svg"),
        "boss" => include_bytes!("../../../../vendor/iconify-design/nodes/boss.svg"),
        "sheetmetal" => include_bytes!("../../../../vendor/iconify-design/nodes/sheetmetal.svg"),
        "tubebend" => include_bytes!("../../../../vendor/iconify-design/nodes/tubebend.svg"),
        "cableroute" => include_bytes!("../../../../vendor/iconify-design/nodes/cableroute.svg"),
        "projectcurve" => {
            include_bytes!("../../../../vendor/iconify-design/nodes/projectcurve.svg")
        }
        "patch" => include_bytes!("../../../../vendor/iconify-design/nodes/patch.svg"),
        "joincurves" => include_bytes!("../../../../vendor/iconify-design/nodes/joincurves.svg"),
        "blendsurface" => {
            include_bytes!("../../../../vendor/iconify-design/nodes/blendsurface.svg")
        }
        "bom" => include_bytes!("../../../../vendor/iconify-design/nodes/bom.svg"),
        "drawing" => include_bytes!("../../../../vendor/iconify-design/nodes/drawing.svg"),
        "maths" => include_bytes!("../../../../vendor/iconify-design/maths.svg"),
        _ => include_bytes!("../../../../vendor/iconify-design/nodes/box.svg"),
    }
}

fn icon_for(node: &nodecraft_session::GraphNode) -> (&'static str, &'static [u8]) {
    let primitive = node.values.get("primitiveType").and_then(|value| value.as_str());
    let mode = node
        .values
        .get("mode")
        .or_else(|| node.values.get("operation"))
        .or_else(|| node.values.get("op"))
        .and_then(|value| value.as_str());
    icon_for_tool(&node.node_type, primitive, mode)
}

fn node_title(node_type: &str) -> &'static str {
    nodecraft_node_contract::metadata(node_type).map_or("Node", |metadata| metadata.card_label)
}

fn node_inputs<'a>(node: &'a nodecraft_session::GraphNode) -> Cow<'a, [&'a str]> {
    if node.node_type == "group" {
        return Cow::Owned(graph_port_names(node, "inputs"));
    }
    if node.node_type == "graph" {
        return Cow::Owned(graph_node_ports(node, "inputs"));
    }
    if nodecraft_node_contract::is_script_node(&node.node_type) {
        let mut ports = graph_node_ports(node, "inputs");
        for key in script_control_ports(node) {
            if !ports.contains(&key) {
                ports.push(key);
            }
        }
        return Cow::Owned(ports);
    }
    if node.node_type == "groupinput" {
        return Cow::Owned(Vec::new());
    }
    if node.node_type == "groupoutput" {
        return Cow::Owned(graph_marker_ports(node));
    }
    // Intentionally distinct port sets that do not map 1:1 to
    // `descriptor.inputs` + numeric contract fields.
    match node.node_type.as_str() {
        "linkedpart" | "stepimporter" => return Cow::Borrowed(&[]),
        "spline" => return Cow::Borrowed(&["points"]),
        "sketch" => return Cow::Borrowed(&["plane"]),
        "axis" => {
            let mode = nodecraft_node_contract::resolve_choice("axis", &node.values, "mode");
            return Cow::Borrowed(match mode.as_deref() {
                Some("two-planes") => &["shape", "planeA", "planeB"],
                Some("two-points") => {
                    &["originX", "originY", "originZ", "pointBX", "pointBY", "pointBZ"]
                }
                _ => &["shape"],
            });
        }
        "chamfer" | "fillet" => return Cow::Borrowed(&["shape", "edges", "length"]),
        "boolean" | "fuse" => return Cow::Borrowed(&["a", "b"]),
        "exporter" => return Cow::Borrowed(&["shape"]),
        "parameters" => return Cow::Borrowed(&[]),
        "valuelist" => return Cow::Borrowed(&["list"]),
        "range" => return Cow::Borrowed(&["start", "end", "n"]),
        "populate" => {
            return Cow::Borrowed(&["boundary", "count", "radius", "seed"]);
        }
        "pattern2d" | "voronoi" => {
            return Cow::Borrowed(&[
                "boundary",
                "plane",
                "points",
                "count",
                "radius",
                "inset",
                "cornerRadius",
                "seed",
            ]);
        }
        "math" => {
            if let Some(ports) = node
                .values
                .get("inputs")
                .and_then(|value| value.as_array())
                .map(|arr| arr.iter().filter_map(|p| p.as_str()).collect::<Vec<_>>())
            {
                return Cow::Owned(ports);
            }
            return Cow::Borrowed(&["a", "b"]);
        }
        "listop" => return Cow::Borrowed(&["list"]),
        "liststep" => return Cow::Borrowed(&["list", "n"]),
        "listslice" => return Cow::Borrowed(&["list", "start", "end"]),
        "listcombine" => return Cow::Borrowed(&["a", "b"]),
        "listdispatch" => return Cow::Borrowed(&["list", "key"]),
        "vector" => return Cow::Borrowed(&["a", "b", "x", "y", "z", "w", "angle", "t"]),
        "convert" => return Cow::Borrowed(&["value"]),
        "ik" => {
            return Cow::Borrowed(&[
                "targetX", "targetY", "targetZ", "targetRx", "targetRy", "targetRz", "baseZ",
                "link1", "link2", "wristLen",
            ]);
        }
        "pointpattern" => return Cow::Borrowed(&["shape", "points", "z"]),
        _ => {}
    }
    if let Some(descriptor) = nodecraft_node_contract::descriptor(&node.node_type) {
        let mut ports: Vec<&'static str> = descriptor.inputs.iter().map(|port| port.name).collect();
        for field in nodecraft_node_contract::fields_for(&node.node_type, &node.values) {
            if matches!(
                field.kind,
                nodecraft_node_contract::FieldKind::Number { .. }
                    | nodecraft_node_contract::FieldKind::Vec2 { .. }
                    | nodecraft_node_contract::FieldKind::Vec3 { .. }
                    | nodecraft_node_contract::FieldKind::Quat { .. }
            ) && !ports.contains(&field.key)
            {
                ports.push(field.key);
            }
        }
        return Cow::Owned(ports);
    }
    Cow::Borrowed(&["shape"])
}

fn script_control_ports<'a>(node: &'a nodecraft_session::GraphNode) -> Vec<&'a str> {
    node.values
        .get("controls")
        .and_then(|value| value.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.get("key").and_then(|value| value.as_str()))
                .map(str::trim)
                .filter(|key| {
                    !key.is_empty() && !nodecraft_node_contract::is_reserved_script_field(key)
                })
                .collect()
        })
        .unwrap_or_default()
}

fn graph_node_ports<'a>(node: &'a nodecraft_session::GraphNode, field: &str) -> Vec<&'a str> {
    node.values
        .get(field)
        .and_then(|value| value.as_array())
        .map(|ports| ports.iter().filter_map(|port| port.as_str()).collect())
        .unwrap_or_else(|| vec!["shape"])
}

fn graph_marker_ports<'a>(node: &'a nodecraft_session::GraphNode) -> Vec<&'a str> {
    if let Some(ports) = node.values.get("ports").and_then(|value| value.as_array()) {
        return ports.iter().filter_map(|port| port.as_str()).collect();
    }
    node.values.get("port").and_then(|value| value.as_str()).into_iter().collect()
}

fn graph_port_names<'a>(node: &'a nodecraft_session::GraphNode, field: &str) -> Vec<&'a str> {
    node.values
        .get(field)
        .and_then(|value| value.as_array())
        .map(|ports| {
            ports
                .iter()
                .filter_map(|port| port.get("port").and_then(|value| value.as_str()))
                .collect()
        })
        .unwrap_or_else(|| vec!["shape"])
}

/// Whether an inlet port carries scalar/list data (orange) rather than
/// geometry (blue).
fn inlet_is_data(node: &nodecraft_session::GraphNode, port: &str) -> bool {
    if matches!(node.node_type.as_str(), "graph" | "group" | "groupinput" | "groupoutput") {
        return false;
    }
    if nodecraft_node_contract::is_script_node(&node.node_type) {
        return script_control_ports(node).contains(&port)
            && !graph_node_ports(node, "inputs").contains(&port);
    }
    if node.node_type == "populate" && port == "boundary" {
        return false;
    }
    if nodecraft_node_contract::is_data_node(&node.node_type) {
        return true;
    }
    if nodecraft_node_contract::descriptor(&node.node_type)
        .is_some_and(|descriptor| descriptor.inputs.iter().any(|input| input.name == port))
    {
        return false;
    }
    !matches!(
        port,
        "shape"
            | "profile"
            | "sketch"
            | "sections"
            | "bottom"
            | "top"
            | "a"
            | "b"
            | "faces"
            | "edges"
    )
}

/// Whether an outlet port carries scalar/list data (orange) rather than
/// geometry (blue).
fn outlet_is_data(node: &nodecraft_session::GraphNode, port: &str) -> bool {
    if matches!(
        node.node_type.as_str(),
        "graph" | "group" | "groupinput" | "groupoutput" | "script"
    ) {
        return false;
    }
    if nodecraft_node_contract::is_data_node(&node.node_type) {
        return true;
    }
    !matches!(port, "shape" | "sketch" | "plane" | "axis" | "flat")
}

fn downstream_nodes(document: &GraphDocument, start: &str) -> HashSet<String> {
    let mut result = HashSet::new();
    let mut queue = std::collections::VecDeque::from([start.to_owned()]);
    while let Some(node) = queue.pop_front() {
        if !result.insert(node.clone()) {
            continue;
        }
        for connection in document.connections.iter().filter(|link| link.from == node) {
            queue.push_back(connection.to.clone());
        }
    }
    result
}

fn insertion_ports<'a>(node: &'a nodecraft_session::GraphNode) -> Option<(&'a str, &'a str)> {
    let input = node_inputs(node).iter().copied().find(|port| {
        if inlet_is_data(node, port) {
            return false;
        }
        // Only splice geometry cables into geometry/sketch/any inlets — never datum frames/axes.
        nodecraft_node_contract::descriptor(&node.node_type).is_none_or(|desc| {
            desc.inputs.iter().find(|spec| spec.name == *port).is_none_or(|spec| {
                !matches!(
                    spec.kind,
                    nodecraft_node_contract::ValueKind::Plane
                        | nodecraft_node_contract::ValueKind::Axis
                )
            })
        })
    })?;
    let output = node_outputs(node).iter().copied().find(|port| !outlet_is_data(node, port))?;
    Some((input, output))
}

/// Default horizontal fade distance (in logical pixels) used to smoothly
/// elide overflowing single-line header/breadcrumb text directly in the text
/// glyph colors rather than painting an opaque mask over the backdrop.
pub const ELISION_FADE_WIDTH: f32 = 40.0;

/// Smoothstep opacity factor in `0.0..=1.0` for an element at horizontal
/// coordinate `x` approaching `clip_right` across `fade_start..clip_right`.
#[must_use]
pub fn elision_alpha(x: f32, fade_start: f32, clip_right: f32) -> f32 {
    if x <= fade_start {
        return 1.0;
    }
    if x >= clip_right || clip_right <= fade_start {
        return 0.0;
    }
    let t = ((clip_right - x) / (clip_right - fade_start)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Paint single-line text left-aligned at `left_center`, fading individual
/// glyph colors from full opacity to transparent directly inside the
/// [`egui::text::LayoutJob`] across `(clip_right - fade_width)..clip_right`.
///
/// Returns the unclipped width of `text` so callers can advance `cursor_x`.
pub fn paint_elided_text(
    painter: &egui::Painter,
    left_center: Pos2,
    text: &str,
    font: egui::FontId,
    color: Color32,
    clip_right: f32,
    fade_width: f32,
) -> f32 {
    if text.is_empty() || left_center.x >= clip_right {
        return 0.0;
    }
    let full = painter.layout_no_wrap(text.to_owned(), font.clone(), color);
    let full_size = full.size();
    let top_left = Pos2::new(left_center.x, left_center.y - full_size.y * 0.5);

    if left_center.x + full_size.x <= clip_right {
        painter.galley(top_left, full, color);
        return full_size.x;
    }

    let fade_start = clip_right - fade_width.max(1.0);
    let mut job = egui::text::LayoutJob::default();
    job.wrap.max_width = f32::INFINITY;

    if let Some(placed) = full.rows.first() {
        let glyphs = &placed.row.glyphs;
        let mut full_prefix_end = 0usize;
        let mut char_iter = text.char_indices().peekable();
        let mut glyph_idx = 0usize;

        while let Some(&(byte_idx, ch)) = char_iter.peek() {
            let next_byte = byte_idx + ch.len_utf8();
            let glyph_center_x = glyphs.get(glyph_idx).map_or_else(
                || left_center.x + full_size.x,
                |g| left_center.x + g.pos.x + g.advance_width * 0.5,
            );
            if glyph_center_x <= fade_start {
                full_prefix_end = next_byte;
                char_iter.next();
                glyph_idx += 1;
            } else {
                break;
            }
        }

        if full_prefix_end > 0 {
            job.append(
                &text[..full_prefix_end],
                0.0,
                egui::TextFormat::simple(font.clone(), color),
            );
        }

        for (byte_idx, ch) in char_iter {
            let glyph_left_x =
                glyphs.get(glyph_idx).map_or(clip_right, |g| left_center.x + g.pos.x);
            if glyph_left_x >= clip_right {
                break;
            }
            let glyph_center_x = glyphs
                .get(glyph_idx)
                .map_or(clip_right, |g| left_center.x + g.pos.x + g.advance_width * 0.5);
            let alpha = elision_alpha(glyph_center_x, fade_start, clip_right);
            if alpha > 0.005 {
                let next_byte = byte_idx + ch.len_utf8();
                job.append(
                    &text[byte_idx..next_byte],
                    0.0,
                    egui::TextFormat::simple(font.clone(), color.gamma_multiply(alpha)),
                );
            }
            glyph_idx += 1;
        }
    }

    if !job.text.is_empty() {
        let faded_galley = painter.layout_job(job);
        let clipped_rect = painter.clip_rect().intersect(Rect::from_min_max(
            Pos2::new(painter.clip_rect().min.x, painter.clip_rect().min.y),
            Pos2::new(clip_right, painter.clip_rect().max.y),
        ));
        painter.with_clip_rect(clipped_rect).galley(top_left, faded_galley, Color32::TRANSPARENT);
    }

    full_size.x
}

fn node_outputs<'a>(node: &'a nodecraft_session::GraphNode) -> Cow<'a, [&'a str]> {
    if node.node_type == "group" {
        return Cow::Owned(graph_port_names(node, "outputs"));
    }
    if node.node_type == "graph" || nodecraft_node_contract::is_script_node(&node.node_type) {
        return Cow::Owned(graph_node_ports(node, "outputs"));
    }
    if node.node_type == "groupinput" {
        return Cow::Owned(graph_marker_ports(node));
    }
    if node.node_type == "groupoutput" {
        return Cow::Owned(Vec::new());
    }
    if node.node_type == "keyframe" || node.node_type == "motionplan" {
        if let Some(layers) = node.values.get("layers").and_then(|v| v.as_array()) {
            let names: Vec<&str> = layers
                .iter()
                .filter_map(|layer| layer.get("name").and_then(|n| n.as_str()))
                .filter(|name| !name.is_empty())
                .collect();
            if !names.is_empty() {
                return Cow::Owned(names);
            }
        }
        if let Some(ports) =
            node.values.get("outputs").and_then(|value| value.as_array()).map(|arr| {
                arr.iter().filter_map(|p| p.as_str()).filter(|s| !s.is_empty()).collect::<Vec<_>>()
            })
            && !ports.is_empty()
        {
            return Cow::Owned(ports);
        }
        return if node.node_type == "motionplan" {
            Cow::Borrowed(&["j1", "j2", "j3", "j4", "j5", "j6"])
        } else {
            Cow::Borrowed(&["value"])
        };
    }
    if node.node_type == "parameters" {
        if let Some(ports) = node
            .values
            .get("outputs")
            .and_then(|value| value.as_array())
            .map(|arr| arr.iter().filter_map(|p| p.as_str()).collect::<Vec<_>>())
        {
            return Cow::Owned(ports);
        }
        if let Some(map) = node.values.get("entries").and_then(|value| value.as_object()) {
            let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
            keys.sort_unstable();
            return Cow::Owned(keys);
        }
        return Cow::Borrowed(&["width", "height"]);
    }
    // Every other node has fixed ports, and the contract is their one table.
    Cow::Borrowed(nodecraft_node_contract::output_ports(&node.node_type).unwrap_or(&["shape"]))
}

fn node_input_count(node: &nodecraft_session::GraphNode) -> usize {
    node_inputs(node).len()
}

fn port_x(rect: Rect, index: usize, count: usize, scale: f32) -> f32 {
    if count <= 1 {
        return rect.center().x;
    }
    let inset = PORT_EDGE_INSET * scale;
    let max_span = (rect.width() - 2.0 * inset).max(0.0);
    let span = ((count - 1) as f32 * PORT_SPACING * scale).min(max_span);
    let left = rect.center().x - span * 0.5;
    left + span * index as f32 / (count - 1) as f32
}

/// Live screen-space position of a port derived from the shared `node_rect` +
/// `port_x` transform, so a dragged wire's anchor always moves in lockstep with
/// its node when the canvas pans, autoscrolls, or zooms.
fn port_screen_position(
    document: &GraphDocument,
    port: &WirePort,
    canvas: Rect,
    pan: Vec2,
    zoom: f32,
) -> Pos2 {
    let Some(node) = document.nodes.iter().find(|n| n.id == port.node_id) else {
        return port.position;
    };
    let rect = node_rect(node, canvas, pan, zoom);
    if port.is_input {
        let inputs = node_inputs(node);
        let index = port_index(&inputs, &port.port);
        Pos2::new(port_x(rect, index, inputs.len(), zoom), rect.min.y)
    } else {
        let outputs = node_outputs(node);
        let index = port_index(&outputs, &port.port);
        Pos2::new(port_x(rect, index, outputs.len(), zoom), rect.max.y)
    }
}

fn port_at(
    document: &GraphDocument,
    canvas: Rect,
    pan: Vec2,
    zoom: f32,
    pointer: Pos2,
) -> Option<WirePort> {
    let radius = (12.0 * zoom).max(8.0);
    let mut best: Option<(f32, WirePort)> = None;
    for node in &document.nodes {
        let rect = node_rect(node, canvas, pan, zoom);
        if !rect.intersects(canvas) {
            continue;
        }
        for (index, port) in node_inputs(node).iter().enumerate() {
            let position =
                Pos2::new(port_x(rect, index, node_inputs(node).len(), zoom), rect.min.y);
            let distance = position.distance(pointer);
            if distance <= radius && best.as_ref().is_none_or(|(best, _)| distance < *best) {
                best = Some((
                    distance,
                    WirePort {
                        node_id: node.id.clone(),
                        port: port.to_string(),
                        is_input: true,
                        position,
                    },
                ));
            }
        }
        for (index, port) in node_outputs(node).iter().enumerate() {
            let position =
                Pos2::new(port_x(rect, index, node_outputs(node).len(), zoom), rect.max.y);
            let distance = position.distance(pointer);
            if distance <= radius && best.as_ref().is_none_or(|(best, _)| distance < *best) {
                best = Some((
                    distance,
                    WirePort {
                        node_id: node.id.clone(),
                        port: port.to_string(),
                        is_input: false,
                        position,
                    },
                ));
            }
        }
    }
    best.map(|(_, port)| port)
}

/// Returns `true` if adding a directed connection `from -> to` would introduce
/// a cycle in `document.connections` (including self-loops `from == to`).
fn would_create_cycle(document: &GraphDocument, from: &str, to: &str) -> bool {
    if from == to {
        return true;
    }
    let mut visited = HashSet::new();
    let mut stack = vec![to];
    while let Some(current) = stack.pop() {
        if current == from {
            return true;
        }
        if !visited.insert(current) {
            continue;
        }
        for conn in &document.connections {
            if conn.from == current {
                stack.push(conn.to.as_str());
            }
        }
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WireDropOutcome {
    Direct,
    AutoInsert(AutoInsertSpec),
    Invalid,
}

/// Single shared validity invariant for wire dragging, snapping, red `INVALID`
/// feedback, compatible-port highlights, and drop execution.
fn wire_drop_outcome(
    document: &GraphDocument,
    origin: &WirePort,
    target: &WirePort,
) -> WireDropOutcome {
    if origin.node_id == target.node_id || origin.is_input == target.is_input {
        return WireDropOutcome::Invalid;
    }
    let (out_port, in_port) = if origin.is_input { (target, origin) } else { (origin, target) };
    if would_create_cycle(document, &out_port.node_id, &in_port.node_id) {
        return WireDropOutcome::Invalid;
    }
    if port_compatible(document, origin, target) {
        WireDropOutcome::Direct
    } else if let Some(spec) = auto_insert_spec(document, origin, target) {
        WireDropOutcome::AutoInsert(spec)
    } else {
        WireDropOutcome::Invalid
    }
}

fn port_compatible(document: &GraphDocument, origin: &WirePort, target: &WirePort) -> bool {
    if origin.node_id == target.node_id || origin.is_input == target.is_input {
        return false;
    }
    let (out_port, in_port) = if origin.is_input { (target, origin) } else { (origin, target) };
    if would_create_cycle(document, &out_port.node_id, &in_port.node_id) {
        return false;
    }
    let Some(out_node) = document.nodes.iter().find(|n| n.id == out_port.node_id) else {
        return false;
    };
    let Some(in_node) = document.nodes.iter().find(|n| n.id == in_port.node_id) else {
        return false;
    };
    nodes_ports_compatible(document, out_node, &out_port.port, in_node, &in_port.port)
}

fn nodes_ports_compatible(
    document: &GraphDocument,
    out_node: &nodecraft_session::GraphNode,
    out_port: &str,
    in_node: &nodecraft_session::GraphNode,
    in_port: &str,
) -> bool {
    // Subgraph / script interface ports are user-defined and polymorphic.
    let is_polymorphic = |n: &nodecraft_session::GraphNode| {
        matches!(n.node_type.as_str(), "group" | "groupinput" | "groupoutput" | "graph")
            || nodecraft_node_contract::is_script_node(&n.node_type)
    };
    if is_polymorphic(out_node) || is_polymorphic(in_node) {
        return true;
    }
    let out_type = resolved_port_type(document, out_node, out_port, false);
    let in_type = resolved_port_type(document, in_node, in_port, true);
    port_types_compatible(out_type, in_type)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AutoInsertSpec {
    Convert { target_type: &'static str, swizzle: &'static str },
    Frame,
}

/// If two ports cannot connect directly but have a well-defined explicit adapter
/// (`Convert` for numeric/vector data types, or `Coordinate Frame` for extracting a
/// `PLANE` from a `3D` solid), return that adapter so dropping the wire auto-inserts it.
/// Impossible cross-domain pairs (e.g. `3D -> FLOAT`) return `None`.
fn auto_insert_spec(
    document: &GraphDocument,
    origin: &WirePort,
    target: &WirePort,
) -> Option<AutoInsertSpec> {
    if origin.node_id == target.node_id || origin.is_input == target.is_input {
        return None;
    }
    let (out_port, in_port) = if origin.is_input { (target, origin) } else { (origin, target) };
    if would_create_cycle(document, &out_port.node_id, &in_port.node_id) {
        return None;
    }
    if port_compatible(document, origin, target) {
        return None;
    }
    let out_node = document.nodes.iter().find(|n| n.id == out_port.node_id)?;
    let in_node = document.nodes.iter().find(|n| n.id == in_port.node_id)?;
    let out_type = resolved_port_type(document, out_node, &out_port.port, false);
    let in_type = resolved_port_type(document, in_node, &in_port.port, true);
    if out_type == "3D" && in_type == "PLANE" {
        return Some(AutoInsertSpec::Frame);
    }
    let is_convertible_data =
        |t: &str| matches!(t, "FLOAT" | "INT" | "BOOL" | "XY" | "XYZ" | "XYZW");
    if !is_convertible_data(out_type) || !is_convertible_data(in_type) {
        return None;
    }
    let (target_type, swizzle) = match (out_type, in_type) {
        ("XY" | "XYZ" | "XYZW", "FLOAT") => ("float", "x"),
        ("XY" | "XYZ" | "XYZW", "INT") => ("int", "x"),
        ("FLOAT" | "INT" | "BOOL", "XY") => ("xy", "xx"),
        ("XYZ" | "XYZW", "XY") => ("xy", "xy"),
        ("FLOAT" | "INT" | "BOOL", "XYZ") => ("xyz", "xxx"),
        ("XYZW", "XYZ") => {
            if in_port.port == "rot" {
                ("xyz", "euler")
            } else {
                ("xyz", "xyz")
            }
        }
        ("FLOAT" | "INT" | "BOOL", "XYZW") => ("xyzw", "xxx1"),
        ("XY", "XYZW") => ("xyzw", "xy01"),
        _ => return None,
    };
    Some(AutoInsertSpec::Convert { target_type, swizzle })
}

/// Shared port-type compatibility matrix used for wire snapping, destination hover
/// highlighting, and connection creation. Prevents impossible cross-domain routings
/// (such as plugging a 3D Solid into a FLOAT/XYZ value port, or a number into a
/// geometry/plane port).
fn port_types_compatible(out_type: &str, in_type: &str) -> bool {
    if out_type == in_type {
        return true;
    }
    matches!(
        (out_type, in_type),
        // Geometry polymorphism (including 2D sketch -> PLANE, since every 2D sketch
        // has one unambiguous plane)
        ("3D" | "2D", "ANY")
            | ("2D", "PLANE")
            | ("ANY", "3D" | "2D" | "PLANE" | "AXIS" | "ANY")
            // Any data type into Convert's polymorphic DATA input
            | ("FLOAT" | "INT" | "BOOL" | "XY" | "XYZ" | "XYZW" | "LIST" | "TEXT", "DATA")
            // Numeric & data coercions within the Data domain
            | ("INT", "FLOAT")
            | ("FLOAT", "INT")
            | ("BOOL", "INT" | "FLOAT")
            | ("XY", "XYZ")
            | ("XYZ", "XYZW")
            | ("LIST", "FLOAT" | "INT" | "XY" | "XYZ" | "XYZW" | "BOOL" | "TEXT" | "PTS")
            | ("FLOAT" | "INT" | "XY" | "XYZ" | "XYZW" | "BOOL" | "TEXT", "LIST")
    )
}

/// Paint a generic two-tone pill badge in the center of any node card whose
/// contract returns `Some(CardBadge)`, using the same `node_rect` transform and
/// `blockers` clipping path as every other node card overlay.
fn paint_card_badge(
    painter: &egui::Painter,
    badge: &nodecraft_node_contract::CardBadge,
    rect: Rect,
    zoom: f32,
    blockers: &[Rect],
    fade: f32,
    theme: &crate::theme::CanvasTheme,
) {
    if zoom * 14.0 < 6.0 || fade <= 0.01 {
        return;
    }
    let max_badge_w = (rect.width() - 28.0 * zoom).max(24.0 * zoom);

    let mut primary_font_size = (14.0 * zoom).clamp(7.0, 26.0);
    let mut secondary_font_size = (10.5 * zoom).clamp(6.0, 20.0);
    let accent_color = match badge.accent {
        nodecraft_node_contract::CardBadgeAccent::Data => theme.color(theme.data_cable_selected),
        nodecraft_node_contract::CardBadgeAccent::Geometry => theme.color(theme.accent),
    };
    let accent = fade_color32(accent_color, fade);
    let primary_fg = fade_color32(theme.color(theme.text), fade);
    let secondary_fg = fade_color32(Color32::from_rgb(16, 18, 22), fade);
    let inset_bg = fade_color32(Color32::from_rgb(20, 22, 27), fade);

    let mut primary_galley = painter.layout_no_wrap(
        badge.primary.clone(),
        egui::FontId::monospace(primary_font_size),
        primary_fg,
    );
    let mut secondary_galley = badge.secondary.as_ref().map(|text| {
        painter.layout_no_wrap(
            text.clone(),
            egui::FontId::monospace(secondary_font_size),
            secondary_fg,
        )
    });

    let pad_x = 8.0 * zoom;
    let cap_pad_x = 6.5 * zoom;
    let inset_margin = 2.0 * zoom;
    let sec_w_raw = secondary_galley.as_ref().map_or(0.0, |g| g.size().x + cap_pad_x * 2.0);
    let natural_w = primary_galley.size().x + pad_x * 2.0 + sec_w_raw + inset_margin * 2.0;
    if natural_w > max_badge_w && natural_w > 1.0 {
        let shrink = (max_badge_w / natural_w).clamp(0.55, 1.0);
        primary_font_size = (primary_font_size * shrink).max(6.5);
        secondary_font_size = (secondary_font_size * shrink).max(5.5);
        primary_galley = painter.layout_no_wrap(
            badge.primary.clone(),
            egui::FontId::monospace(primary_font_size),
            primary_fg,
        );
        secondary_galley = badge.secondary.as_ref().map(|text| {
            painter.layout_no_wrap(
                text.clone(),
                egui::FontId::monospace(secondary_font_size),
                secondary_fg,
            )
        });
    }

    let primary_w = primary_galley.size().x + pad_x * 2.0;
    let cap_w = secondary_galley.as_ref().map_or(0.0, |g| g.size().x + cap_pad_x * 2.0);
    let badge_w = (primary_w + cap_w + inset_margin * 2.0).min(max_badge_w);
    let sec_h = secondary_galley.as_ref().map_or(0.0, |g| g.size().y);
    let badge_h =
        (primary_galley.size().y.max(sec_h) + 10.0 * zoom).clamp(18.0 * zoom, 38.0 * zoom);
    let center = Pos2::new(rect.center().x, rect.center().y - 6.0 * zoom);
    let badge_rect = Rect::from_center_size(center, Vec2::new(badge_w, badge_h));
    let outer_r = (badge_h * 0.34).min(9.0 * zoom);
    let inner_r = (outer_r - inset_margin).max(2.0);
    let left_rect = Rect::from_min_max(
        Pos2::new(badge_rect.min.x + inset_margin, badge_rect.min.y + inset_margin),
        Pos2::new(
            (badge_rect.max.x - cap_w - if cap_w > 0.0 { 0.0 } else { inset_margin })
                .max(badge_rect.min.x + inset_margin + 4.0),
            badge_rect.max.y - inset_margin,
        ),
    );
    let right_rect =
        Rect::from_min_max(Pos2::new(left_rect.max.x, badge_rect.min.y), badge_rect.max);

    let primary_pos = Pos2::new(
        left_rect.center().x - primary_galley.size().x * 0.5,
        left_rect.center().y - primary_galley.size().y * 0.5,
    );
    let secondary_pos = secondary_galley.as_ref().map(|g| {
        Pos2::new(
            right_rect.center().x - g.size().x * 0.5,
            right_rect.center().y - g.size().y * 0.5,
        )
    });

    for part in subtract_rects(badge_rect, blockers) {
        let p = painter.with_clip_rect(part);
        // Outer accent pill (provides the border + solid right type cap).
        p.rect_filled(badge_rect, outer_r, accent);
        // Dark rounded inner recess on the left for the primary label.
        p.rect_filled(left_rect, inner_r, inset_bg);
        p.galley(primary_pos, primary_galley.clone(), primary_fg);
        if let (Some(pos), Some(galley)) = (secondary_pos, secondary_galley.as_ref()) {
            p.galley(pos, galley.clone(), secondary_fg);
        }
    }
}

/// Compact uppercase data-type badge shown in the coloured end cap of a port tag.
/// Single source of truth for both hovered and sibling port tags so port names stay
/// plain (`rot`, `pos`, `quantity`, `shape`) while the tag denotes the value type.
fn port_type_badge(
    node: &nodecraft_session::GraphNode,
    port_name: &str,
    is_input: bool,
) -> &'static str {
    if is_input {
        if node.node_type == "convert" {
            return "DATA";
        }
        if nodecraft_node_contract::is_script_node(&node.node_type)
            && let Some(control) =
                node.values.get("controls").and_then(|value| value.as_array()).and_then(|items| {
                    items.iter().find(|item| {
                        item.get("key").and_then(|value| value.as_str()) == Some(port_name)
                    })
                })
        {
            return match control.get("kind").and_then(|value| value.as_str()) {
                Some("switch") => "BOOL",
                Some("text" | "choice") => "TEXT",
                Some("unitless")
                    if control
                        .get("step")
                        .and_then(|value| value.as_f64())
                        .is_some_and(|s| (s - 1.0).abs() < 1e-9) =>
                {
                    "INT"
                }
                _ => "FLOAT",
            };
        }
        if let Some(spec) =
            nodecraft_node_contract::field_spec(&node.node_type, &node.values, port_name)
        {
            return match spec.kind {
                nodecraft_node_contract::FieldKind::Vec2 { .. } => "XY",
                nodecraft_node_contract::FieldKind::Vec3 { .. } => "XYZ",
                nodecraft_node_contract::FieldKind::Quat { .. } => "XYZW",
                nodecraft_node_contract::FieldKind::Number { step, .. } => {
                    if (step - 1.0).abs() < 1e-9 { "INT" } else { "FLOAT" }
                }
                nodecraft_node_contract::FieldKind::Switch => "BOOL",
                nodecraft_node_contract::FieldKind::Text { .. }
                | nodecraft_node_contract::FieldKind::Choice { .. } => "TEXT",
            };
        }
        if let Some(inlet) = nodecraft_node_contract::descriptor(&node.node_type)
            .and_then(|desc| desc.inputs.iter().find(|spec| spec.name == port_name))
        {
            return match inlet.kind {
                nodecraft_node_contract::ValueKind::Sketch => "2D",
                nodecraft_node_contract::ValueKind::Plane => "PLANE",
                nodecraft_node_contract::ValueKind::Axis => "AXIS",
                nodecraft_node_contract::ValueKind::Any => "ANY",
                nodecraft_node_contract::ValueKind::Geometry
                | nodecraft_node_contract::ValueKind::Part
                | nodecraft_node_contract::ValueKind::Shape => "3D",
                nodecraft_node_contract::ValueKind::Empty => "ANY",
            };
        }
        return match port_name {
            "faces" => "FACES",
            "edges" => "EDGES",
            "points" => "PTS",
            "list" | "a" | "b" if inlet_is_data(node, port_name) => "LIST",
            _ if inlet_is_data(node, port_name) => "FLOAT",
            _ => "3D",
        };
    }

    if node.node_type == "convert" {
        return match node.values.get("targetType").and_then(|v| v.as_str()) {
            Some("int") => "INT",
            Some("xy") => "XY",
            Some("xyz") => "XYZ",
            Some("xyzw") => "XYZW",
            _ => "FLOAT",
        };
    }
    if node.node_type == "keyframe" || node.node_type == "motionplan" {
        return "FLOAT";
    }
    if node.node_type == "parameters" {
        let meta_kind = node
            .values
            .get("meta")
            .and_then(|m| m.get(port_name))
            .and_then(|m| m.get("kind").or_else(|| m.get("type")))
            .and_then(|v| v.as_str());
        return match meta_kind {
            Some("xy") => "XY",
            Some("xyz") => "XYZ",
            Some("xyzw") => "XYZW",
            Some("int") => "INT",
            _ => "FLOAT",
        };
    }
    if node.node_type == "vector" && port_name == "vec" {
        return match node.values.get("mode").and_then(|v| v.as_str()) {
            Some("xy") => "XY",
            Some("xyzw") => "XYZW",
            _ => "XYZ",
        };
    }
    match port_name {
        "points" => "PTS",
        "faces" => "FACES",
        "edges" => "EDGES",
        "list" | "a" | "b" | "rows" | "issues" | "bends" => "LIST",
        "passed" | "interfering" | "valid" | "reachable" => "BOOL",
        "svg" => "SVG",
        "bbox" | "com" | "pos" => "XYZ",
        "count" | "partCount" | "edgeCount" | "collisions" | "frame" => "INT",
        "flat" => "3D",
        "shape" | "sketch" | "plane" | "axis" => {
            if let Some(desc) = nodecraft_node_contract::descriptor(&node.node_type) {
                match desc.output {
                    nodecraft_node_contract::ValueKind::Sketch => "2D",
                    nodecraft_node_contract::ValueKind::Plane => "PLANE",
                    nodecraft_node_contract::ValueKind::Axis => "AXIS",
                    nodecraft_node_contract::ValueKind::Any
                    | nodecraft_node_contract::ValueKind::Empty => "ANY",
                    nodecraft_node_contract::ValueKind::Geometry
                    | nodecraft_node_contract::ValueKind::Part
                    | nodecraft_node_contract::ValueKind::Shape => "3D",
                }
            } else {
                match port_name {
                    "sketch" => "2D",
                    "plane" => "PLANE",
                    "axis" => "AXIS",
                    _ => "3D",
                }
            }
        }
        _ if outlet_is_data(node, port_name) => "FLOAT",
        _ => "3D",
    }
}

/// Graph-aware port type resolver — single source of truth for port tags,
/// wire-drag compatibility, compatible-port highlights, auto-insert adapters,
/// and cable mismatch coloring.
///
/// Polymorphic nodes (`ValueKind::Any`, such as `boolean`, `fuse`, `scale`,
/// `thicken`, `translate`, `mirror`, `combine`, `align`, and pattern nodes)
/// resolve their concrete output type (`"2D"`, `"3D"`, `"PLANE"`, `"AXIS"`)
/// from their connected primary geometry inputs, and `boolean`/`fuse` constrain
/// their sibling operand input to match the connected operand's domain.
fn resolved_port_type(
    document: &GraphDocument,
    node: &nodecraft_session::GraphNode,
    port_name: &str,
    is_input: bool,
) -> &'static str {
    let mut visited = HashSet::new();
    resolved_port_type_inner(document, node, port_name, is_input, &mut visited)
}

fn resolved_port_type_inner<'a>(
    document: &'a GraphDocument,
    node: &'a nodecraft_session::GraphNode,
    port_name: &str,
    is_input: bool,
    visited: &mut HashSet<&'a str>,
) -> &'static str {
    let static_type = port_type_badge(node, port_name, is_input);
    if static_type != "ANY" {
        return static_type;
    }

    if is_input {
        // Boolean / Fuse require matching operand kinds: if the sibling operand
        // port already resolves to a concrete domain ("2D" or "3D"), constrain
        // this port to that same domain so mixed 2D+3D wiring is rejected upfront.
        if matches!(node.node_type.as_str(), "boolean" | "fuse") && matches!(port_name, "a" | "b") {
            let sibling = if port_name == "a" { "b" } else { "a" };
            let mut saw_2d = false;
            let mut saw_3d = false;
            if !visited.insert(node.id.as_str()) {
                return "ANY";
            }
            for conn in &document.connections {
                if conn.to == node.id
                    && conn.input == sibling
                    && let Some(src) = document.nodes.iter().find(|n| n.id == conn.from)
                {
                    let kind = resolved_port_type_inner(document, src, &conn.out, false, visited);
                    match kind {
                        "2D" => saw_2d = true,
                        "3D" => saw_3d = true,
                        _ => {}
                    }
                }
            }
            visited.remove(node.id.as_str());
            return match (saw_2d, saw_3d) {
                (true, false) => "2D",
                (false, true) => "3D",
                _ => "ANY",
            };
        }
        return "ANY";
    }

    // Polymorphic output: propagate concrete geometry domain from connected
    // primary `ValueKind::Any` inputs (excluding auxiliary plane/axis/data ports).
    if !visited.insert(node.id.as_str()) {
        return "ANY";
    }
    let desc = nodecraft_node_contract::descriptor(&node.node_type);
    let is_primary_geom_input = |input_name: &str| -> bool {
        if let Some(d) = desc {
            d.inputs.iter().any(|spec| {
                spec.name == input_name && spec.kind == nodecraft_node_contract::ValueKind::Any
            })
        } else {
            matches!(input_name, "shape" | "a" | "b")
        }
    };

    let mut saw_2d = false;
    let mut saw_3d = false;
    let mut saw_other: Option<&'static str> = None;
    let mut mixed_other = false;

    for conn in &document.connections {
        if conn.to != node.id || !is_primary_geom_input(&conn.input) {
            continue;
        }
        let Some(src) = document.nodes.iter().find(|n| n.id == conn.from) else {
            continue;
        };
        let kind = resolved_port_type_inner(document, src, &conn.out, false, visited);
        match kind {
            "2D" => saw_2d = true,
            "3D" => saw_3d = true,
            "ANY" => {}
            other => {
                if saw_other.is_some_and(|prev| prev != other) {
                    mixed_other = true;
                } else {
                    saw_other = Some(other);
                }
            }
        }
    }
    visited.remove(node.id.as_str());

    match (saw_2d, saw_3d, saw_other, mixed_other) {
        (true, false, None, false) => "2D",
        (false, true, None, false) => "3D",
        (false, false, Some(other), false) => other,
        (true, true, _, _) => {
            if matches!(node.node_type.as_str(), "boolean" | "fuse") {
                "ANY"
            } else {
                "3D"
            }
        }
        _ => "ANY",
    }
}

/// Human-readable port label shown in hover tags: a polymorphic `"shape"`
/// output that has resolved to a concrete domain displays `"sketch"` / `"plane"`
/// / `"axis"` while the underlying wire port id stays `"shape"`.
fn resolved_port_display_name<'a>(
    port_name: &'a str,
    resolved_type: &str,
    is_input: bool,
) -> &'a str {
    if !is_input && port_name == "shape" {
        match resolved_type {
            "2D" => return "sketch",
            "PLANE" => return "plane",
            "AXIS" => return "axis",
            _ => {}
        }
    }
    port_name
}

/// GPU-accelerated hover overlay for a node's port row:
/// - Fills the hovered port dot solidly with its port colour (blue/orange) + soft glow.
/// - Fans out every port on that edge as a luggage-style tag at `-48°`:
///   coloured pointed nose with eyelet hole -> plain port name -> coloured data-type cap.
/// Advance a port tag fade slot toward 1.0 when `target` is `Some` (140 ms fade-in)
/// or toward 0.0 when `target` is `None` (160 ms fade-out), returning the smoothstep
/// opacity when visible.
fn step_port_fan_fade(
    slot: &mut Option<PortFanFade>,
    target: Option<(WirePort, bool)>,
    now: Instant,
) -> Option<f32> {
    const FADE_IN_SECS: f32 = 0.14;
    const FADE_OUT_SECS: f32 = 0.16;
    match target {
        Some((port, invalid)) => {
            if let Some(state) = slot.as_mut() {
                let dt = now.saturating_duration_since(state.last_frame).as_secs_f32().min(0.05);
                state.port = port;
                state.invalid = invalid;
                state.alpha = (state.alpha + dt / FADE_IN_SECS).min(1.0);
                state.last_frame = now;
            } else {
                *slot = Some(PortFanFade { port, alpha: 0.01, last_frame: now, invalid });
            }
        }
        None => {
            if let Some(state) = slot.as_mut() {
                let dt = now.saturating_duration_since(state.last_frame).as_secs_f32().min(0.05);
                state.alpha = (state.alpha - dt / FADE_OUT_SECS).max(0.0);
                state.last_frame = now;
                if state.alpha <= 0.001 {
                    *slot = None;
                }
            }
        }
    }
    slot.as_ref().map(|s| {
        let t = s.alpha.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    })
}

/// Softly highlight every visible port that can legally accept (or auto-convert)
/// the currently dragged cable, sharing the same `port_compatible` / `auto_convert_spec`
/// invariant and smooth fade envelope as the drag-origin tag.
#[allow(clippy::too_many_arguments)]
fn paint_compatible_port_highlights(
    painter: &egui::Painter,
    document: &GraphDocument,
    visible_nodes: &[&nodecraft_session::GraphNode],
    origin: &WirePort,
    canvas: Rect,
    pan: Vec2,
    zoom: f32,
    theme: &crate::theme::CanvasTheme,
    fade: f32,
) {
    let fade = fade.clamp(0.0, 1.0);
    if fade <= 0.005 {
        return;
    }
    let dot_r = (8.0 * zoom).clamp(5.0, 14.0);
    let target_is_input = !origin.is_input;
    for node in visible_nodes {
        if node.id == origin.node_id {
            continue;
        }
        let rect = node_rect(node, canvas, pan, zoom);
        let edge_y = if target_is_input { rect.min.y } else { rect.max.y };
        let ports: Vec<String> = if target_is_input {
            node_inputs(node).iter().map(|p| (*p).to_owned()).collect()
        } else {
            node_outputs(node).iter().map(|p| (*p).to_owned()).collect()
        };
        let count = ports.len();
        for (index, port_name) in ports.iter().enumerate() {
            let candidate = WirePort {
                node_id: node.id.clone(),
                port: port_name.clone(),
                is_input: target_is_input,
                position: Pos2::ZERO,
            };
            let direct = port_compatible(document, origin, &candidate);
            let convertible = !direct && auto_insert_spec(document, origin, &candidate).is_some();
            if !direct && !convertible {
                continue;
            }
            let center = Pos2::new(port_x(rect, index, count, zoom), edge_y);
            let is_data = if target_is_input {
                inlet_is_data(node, port_name)
            } else {
                outlet_is_data(node, port_name)
            };
            let port_color = theme.color(if is_data { theme.port_input } else { theme.accent });
            // Outer soft halo
            painter.circle_filled(
                center,
                dot_r * 1.6,
                scale_alpha(
                    Color32::from_rgba_unmultiplied(
                        port_color.r(),
                        port_color.g(),
                        port_color.b(),
                        if direct { 70 } else { 48 },
                    ),
                    fade,
                ),
            );
            // Brightened port fill & crisp ring
            painter.circle_filled(
                center,
                dot_r * 0.92,
                scale_alpha(
                    Color32::from_rgba_unmultiplied(
                        port_color.r(),
                        port_color.g(),
                        port_color.b(),
                        if direct { 215 } else { 150 },
                    ),
                    fade,
                ),
            );
            painter.circle_stroke(
                center,
                dot_r * 1.02,
                Stroke::new(
                    (1.5 * zoom).clamp(1.1, 2.2),
                    scale_alpha(
                        Color32::from_rgba_unmultiplied(
                            255,
                            255,
                            255,
                            if direct { 190 } else { 130 },
                        ),
                        fade,
                    ),
                ),
            );
        }
    }
}

fn scale_alpha(color: Color32, fade: f32) -> Color32 {
    let a = (f32::from(color.a()) * fade.clamp(0.0, 1.0)).round() as u8;
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), a)
}

#[allow(clippy::too_many_arguments)]
fn paint_hovered_port_fan(
    painter: &egui::Painter,
    document: &GraphDocument,
    node: &nodecraft_session::GraphNode,
    active: &WirePort,
    canvas: Rect,
    pan: Vec2,
    zoom: f32,
    theme: &crate::theme::CanvasTheme,
    include_siblings: bool,
    fade: f32,
    invalid: bool,
) {
    let fade = fade.clamp(0.0, 1.0);
    if fade <= 0.005 {
        return;
    }
    let rect = node_rect(node, canvas, pan, zoom);
    let ports: Vec<String> = if active.is_input {
        node_inputs(node).iter().map(|p| (*p).to_owned()).collect()
    } else {
        node_outputs(node).iter().map(|p| (*p).to_owned()).collect()
    };
    let count = ports.len();
    if count == 0 {
        return;
    }

    let edge_y = if active.is_input { rect.min.y } else { rect.max.y };
    // Use the exact same diagonal up-right reading angle for both inputs and outputs.
    // Inputs sit above-right along `+dir`; outputs sit below-left along `-dir` so
    // they read at the same `-48°` angle without overlapping the node card.
    let angle = -48.0_f32.to_radians();
    let dir = Vec2::new(angle.cos(), angle.sin());
    let perp = Vec2::new(-angle.sin(), angle.cos());
    let dot_r = (8.0 * zoom).clamp(5.5, 14.0);
    let tip_gap = dot_r + 1.5 * zoom.clamp(0.7, 1.4);

    let draw_label = |index: usize, port_name: &str, is_hovered: bool| {
        let center = Pos2::new(port_x(rect, index, count, zoom), edge_y);
        let is_data = if active.is_input {
            inlet_is_data(node, port_name)
        } else {
            outlet_is_data(node, port_name)
        };
        let port_color = if is_hovered && invalid {
            theme.color(theme.node_error)
        } else {
            theme.color(if is_data { theme.port_input } else { theme.accent })
        };

        if is_hovered {
            painter.circle_filled(
                center,
                dot_r * 1.45,
                scale_alpha(
                    Color32::from_rgba_unmultiplied(
                        port_color.r(),
                        port_color.g(),
                        port_color.b(),
                        60,
                    ),
                    fade,
                ),
            );
            painter.circle_filled(center, dot_r, scale_alpha(port_color, fade));
            painter.circle_stroke(
                center,
                dot_r,
                Stroke::new(
                    1.5,
                    scale_alpha(Color32::from_rgba_unmultiplied(255, 255, 255, 200), fade),
                ),
            );
        }

        let font_size = if is_hovered {
            (11.0 * zoom).clamp(10.0, 14.0)
        } else {
            (9.8 * zoom).clamp(8.5, 12.0)
        };
        let badge_font_size = (font_size * 0.80).clamp(7.5, 11.5);
        let text_color = scale_alpha(
            if is_hovered { theme.color(theme.text) } else { theme.with_alpha(theme.text, 155) },
            fade,
        );
        let luma = 0.299 * f32::from(port_color.r())
            + 0.587 * f32::from(port_color.g())
            + 0.114 * f32::from(port_color.b());
        let badge_text_color = scale_alpha(
            if is_hovered {
                if luma > 145.0 {
                    Color32::from_rgb(18, 18, 22)
                } else {
                    Color32::from_rgb(248, 250, 252)
                }
            } else {
                theme.with_alpha(theme.text, 140)
            },
            fade,
        );

        let resolved_type = resolved_port_type(document, node, port_name, active.is_input);
        let display_name = resolved_port_display_name(port_name, resolved_type, active.is_input);
        let name_galley = painter.layout_no_wrap(
            display_name.to_owned(),
            egui::FontId::proportional(font_size),
            text_color,
        );
        let badge_label = if is_hovered && invalid { "INVALID" } else { resolved_type };
        let badge_galley = painter.layout_no_wrap(
            badge_label.to_owned(),
            egui::FontId::monospace(badge_font_size),
            badge_text_color,
        );

        let name_w = name_galley.size().x;
        let name_h = name_galley.size().y;
        let badge_text_w = badge_galley.size().x;
        let badge_text_h = badge_galley.size().y;

        let pad_x = if is_hovered { 6.5 } else { 5.0 };
        let pad_y = if is_hovered { 3.2 } else { 2.4 };
        let badge_pad_x = if is_hovered { 6.0 } else { 4.5 };
        let box_h = name_h.max(badge_text_h) + pad_y * 2.0;
        let frame_pad = (box_h * 0.10).clamp(1.5, 2.2);
        let tip_len = (box_h * 0.62).clamp(9.5, 14.5);
        let name_section_w = name_w + pad_x * 2.0;
        let badge_section_w = badge_text_w + badge_pad_x * 2.0;
        let nose_gap = frame_pad * 0.8;
        let total_w = nose_gap + name_section_w + badge_section_w;

        let (box_origin, name_origin, badge_origin, cutout_x0) = if active.is_input {
            // Tag nose points down-left toward the dot; cutout + type cap extend up-right along `+dir`.
            let shoulder = center + dir * (tip_gap + tip_len);
            let box_o = shoulder - perp * (box_h * 0.5);
            let name_o = (shoulder + dir * (nose_gap + pad_x)) - perp * (name_h * 0.5);
            let badge_o = (shoulder + dir * (nose_gap + name_section_w + badge_pad_x))
                - perp * (badge_text_h * 0.5);
            (box_o, name_o, badge_o, nose_gap)
        } else {
            // Tag nose points up-right toward the dot; type cap + cutout extend down-left along `-dir`.
            let shoulder = center - dir * (tip_gap + tip_len);
            let box_o = (shoulder - dir * total_w) - perp * (box_h * 0.5);
            let badge_o = (shoulder - dir * (total_w - badge_pad_x)) - perp * (badge_text_h * 0.5);
            let name_o =
                (shoulder - dir * (nose_gap + name_section_w - pad_x)) - perp * (name_h * 0.5);
            (box_o, name_o, badge_o, badge_section_w)
        };

        let corner_r = (box_h * 0.36).clamp(4.0, 8.5);
        let full_tag = rotated_tag_polygon(
            box_origin,
            dir,
            perp,
            total_w,
            box_h,
            corner_r,
            tip_len,
            active.is_input,
        );
        let cutout_h = (box_h - frame_pad * 2.0).max(4.0);
        let cutout_r = (cutout_h * 0.34).clamp(3.0, 6.5);
        let cutout_origin = box_origin + dir * cutout_x0 + perp * frame_pad;
        let cutout_poly =
            rotated_rounded_rect(cutout_origin, dir, perp, name_section_w, cutout_h, cutout_r);

        let bg = scale_alpha(
            if is_hovered {
                theme.with_alpha(theme.popup, 248)
            } else {
                theme.with_alpha(theme.popup, 200)
            },
            fade,
        );
        let outer_fill = scale_alpha(
            if is_hovered {
                port_color
            } else {
                // Blend a soft translucent accent over the dark popup base for sibling tags.
                let base = theme.popup;
                Color32::from_rgba_unmultiplied(
                    ((u16::from(base[0]) * 3 + u16::from(port_color.r())) / 4) as u8,
                    ((u16::from(base[1]) * 3 + u16::from(port_color.g())) / 4) as u8,
                    ((u16::from(base[2]) * 3 + u16::from(port_color.b())) / 4) as u8,
                    190,
                )
            },
            fade,
        );
        let border = if is_hovered {
            Stroke::NONE
        } else {
            Stroke::new(
                0.7,
                scale_alpha(
                    Color32::from_rgba_unmultiplied(
                        port_color.r(),
                        port_color.g(),
                        port_color.b(),
                        95,
                    ),
                    fade,
                ),
            )
        };

        // 1. Smooth fully-rounded outer tag filled with the port's accent colour
        //    (forms the rounded nose, subtle frame, and data-type end cap as one shape).
        painter.add(egui::Shape::convex_polygon(full_tag, outer_fill, border));
        // 2. Smooth rounded dark cutout pill behind the port name.
        painter.add(egui::Shape::convex_polygon(cutout_poly, bg, Stroke::NONE));
        // 3. Port name + type badge labels.
        painter.add(egui::Shape::Text(
            egui::epaint::TextShape::new(name_origin, name_galley, text_color).with_angle(angle),
        ));
        painter.add(egui::Shape::Text(
            egui::epaint::TextShape::new(badge_origin, badge_galley, badge_text_color)
                .with_angle(angle),
        ));
    };

    // Draw non-hovered sibling port labels first (when requested), then the active port on top.
    let mut hovered_index = None;
    for (index, port_name) in ports.iter().enumerate() {
        if port_name == &active.port {
            hovered_index = Some(index);
        } else if include_siblings {
            draw_label(index, port_name, false);
        }
    }
    if let Some(index) = hovered_index {
        draw_label(index, &ports[index], true);
    }
}

/// Strictly convex rotated rounded rectangle for the inner label cutout of a port tag.
fn rotated_rounded_rect(origin: Pos2, dir: Vec2, perp: Vec2, w: f32, h: f32, r: f32) -> Vec<Pos2> {
    let r = r.clamp(0.0, (w * 0.5).min(h * 0.5));
    let mut pts = Vec::with_capacity(28);
    let push_arc =
        |pts: &mut Vec<Pos2>, cx: f32, cy: f32, rad: f32, a0: f32, a1: f32, segs: usize| {
            for s in 0..=segs {
                let a = a0 + (a1 - a0) * (s as f32 / segs as f32);
                let lx = cx + rad * a.cos();
                let ly = cy + rad * a.sin();
                pts.push(origin + dir * lx + perp * ly);
            }
        };
    push_arc(&mut pts, w - r, r, r, -std::f32::consts::FRAC_PI_2, 0.0, 5);
    push_arc(&mut pts, w - r, h - r, r, 0.0, std::f32::consts::FRAC_PI_2, 5);
    push_arc(&mut pts, r, h - r, r, std::f32::consts::FRAC_PI_2, std::f32::consts::PI, 5);
    push_arc(&mut pts, r, r, r, std::f32::consts::PI, 3.0 * std::f32::consts::FRAC_PI_2, 5);
    pts
}

/// Build a strictly convex rotated tag polygon with C1-tangent rounded tail corners,
/// smooth rounded shoulders, and a rounded luggage-tag nose pointing toward the port dot
/// on either the left (`point_left = true`, top inputs) or right (`point_left = false`,
/// bottom outputs) end.
#[allow(clippy::too_many_arguments)]
fn rotated_tag_polygon(
    origin: Pos2,
    dir: Vec2,
    perp: Vec2,
    w: f32,
    h: f32,
    r: f32,
    tip_len: f32,
    point_left: bool,
) -> Vec<Pos2> {
    let half_h = h * 0.5;
    let theta = half_h.atan2(tip_len.max(1.0));
    let sin_t = theta.sin().max(0.15);
    let tan_half_t = (theta * 0.5).tan();
    let sr = (h * 0.28).min(tip_len * 0.45);
    let dx_s = (sr * tan_half_t).min(w * 0.25);
    let tip_r = (h * 0.17).min(tip_len * sin_t * 0.48);
    let tip_cx_offset = tip_r / sin_t;
    let r = r.clamp(0.0, ((w - dx_s) * 0.5).max(0.0).min(half_h));

    let mut pts = Vec::with_capacity(34);
    let push_arc =
        |pts: &mut Vec<Pos2>, cx: f32, cy: f32, rad: f32, a0: f32, a1: f32, segs: usize| {
            for s in 0..=segs {
                let a = a0 + (a1 - a0) * (s as f32 / segs as f32);
                let lx = cx + rad * a.cos();
                let ly = cy + rad * a.sin();
                pts.push(origin + dir * lx + perp * ly);
            }
        };

    if point_left {
        push_arc(&mut pts, w - r, r, r, -std::f32::consts::FRAC_PI_2, 0.0, 6);
        push_arc(&mut pts, w - r, h - r, r, 0.0, std::f32::consts::FRAC_PI_2, 6);
        push_arc(
            &mut pts,
            dx_s,
            h - sr,
            sr,
            std::f32::consts::FRAC_PI_2,
            std::f32::consts::FRAC_PI_2 + theta,
            4,
        );
        push_arc(
            &mut pts,
            -tip_len + tip_cx_offset,
            half_h,
            tip_r,
            std::f32::consts::FRAC_PI_2 + theta,
            3.0 * std::f32::consts::FRAC_PI_2 - theta,
            5,
        );
        push_arc(
            &mut pts,
            dx_s,
            sr,
            sr,
            3.0 * std::f32::consts::FRAC_PI_2 - theta,
            3.0 * std::f32::consts::FRAC_PI_2,
            4,
        );
    } else {
        push_arc(
            &mut pts,
            w - dx_s,
            sr,
            sr,
            -std::f32::consts::FRAC_PI_2,
            -std::f32::consts::FRAC_PI_2 + theta,
            4,
        );
        push_arc(
            &mut pts,
            w + tip_len - tip_cx_offset,
            half_h,
            tip_r,
            -std::f32::consts::FRAC_PI_2 + theta,
            std::f32::consts::FRAC_PI_2 - theta,
            5,
        );
        push_arc(
            &mut pts,
            w - dx_s,
            h - sr,
            sr,
            std::f32::consts::FRAC_PI_2 - theta,
            std::f32::consts::FRAC_PI_2,
            4,
        );
        push_arc(&mut pts, r, h - r, r, std::f32::consts::FRAC_PI_2, std::f32::consts::PI, 6);
        push_arc(&mut pts, r, r, r, std::f32::consts::PI, 3.0 * std::f32::consts::FRAC_PI_2, 6);
    }
    pts
}

fn cable_stroke(zoom: f32) -> Stroke {
    Stroke::new((3.2 * zoom).clamp(2.0, 4.5), Color32::from_rgba_unmultiplied(124, 156, 255, 230))
}

fn dashed_curve(painter: &egui::Painter, start: Pos2, end: Pos2, zoom: f32, style: CableRouting) {
    dashed_curve_with_colour(
        painter,
        start,
        end,
        zoom,
        Color32::from_rgba_unmultiplied(124, 156, 255, 230),
        0.0,
        style,
    );
}

fn dashed_curve_with_colour(
    painter: &egui::Painter,
    start: Pos2,
    end: Pos2,
    zoom: f32,
    colour: Color32,
    phase: f32,
    style: CableRouting,
) {
    let samples = wire_points_for(style, start.x, start.y, end.x, end.y, zoom);
    let stroke = Stroke::new(cable_stroke(zoom).width, colour);
    let dash = (8.0 * zoom).clamp(4.0, 11.0);
    let gap = (6.0 * zoom).clamp(3.0, 8.0);
    let cycle = dash + gap;
    let mut travelled = 0.0_f32;
    for pair in samples.windows(2) {
        let (from, to) = (pair[0], pair[1]);
        let length = from.distance(to);
        let mut local = 0.0_f32;
        while local < length - 1.0e-4 {
            let pattern = (travelled + local - phase).rem_euclid(cycle);
            let painting = pattern < dash;
            let step = (if painting { dash - pattern } else { cycle - pattern })
                .min(length - local)
                .max(0.001);
            let a = from + (to - from) * (local / length.max(1.0e-6));
            let b = from + (to - from) * ((local + step) / length.max(1.0e-6));
            if painting {
                painter.line_segment([a, b], stroke);
            }
            local += step;
        }
        travelled += length;
    }
}

fn port_index(ports: &[&str], name: &str) -> usize {
    ports.iter().position(|port| *port == name).unwrap_or(0)
}

pub fn node_width(node: &nodecraft_session::GraphNode) -> f32 {
    let min_width = if node.node_type == "group" {
        // Graph cards are intentionally wider than operation cards.
        280.0
    } else {
        NODE_MIN_WIDTH
    };
    let port_count = node_input_count(node).max(node_outputs(node).len());
    let ports_width = if port_count <= 1 {
        0.0
    } else {
        PORT_EDGE_INSET * 2.0 + (port_count - 1) as f32 * PORT_SPACING
    };
    min_width.max(ports_width)
}

/// Graph-space card and clearance metrics used by layout code. Keep background,
/// shadow and port overhang changes here rather than in placement call sites.
#[derive(Clone, Copy, Debug)]
pub struct NodeExtent {
    pub width: f32,
    pub height: f32,
    pub padding: f32,
}

impl NodeExtent {
    #[must_use]
    pub fn card_rect(self, x: f64, y: f64) -> Rect {
        Rect::from_min_size(Pos2::new(x as f32, y as f32), Vec2::new(self.width, self.height))
    }

    #[must_use]
    pub fn padded_rect(self, x: f64, y: f64) -> Rect {
        self.card_rect(x, y).expand(self.padding)
    }
}

#[must_use]
pub fn node_extent(node: &nodecraft_session::GraphNode) -> NodeExtent {
    const CLEARANCE: f32 = 24.0;
    NodeExtent { width: node_width(node), height: NODE_HEIGHT, padding: CLEARANCE }
}

fn graph_rect(node: &nodecraft_session::GraphNode) -> Rect {
    Rect::from_min_size(
        Pos2::new(node.x as f32, node.y as f32),
        Vec2::new(node_width(node), NODE_HEIGHT),
    )
}

fn insertion_probe(
    pointer: Option<Pos2>,
    node: &nodecraft_session::GraphNode,
    panel: Rect,
    pan: Vec2,
    zoom: f32,
) -> Pos2 {
    pointer.unwrap_or_else(|| node_screen_center(node, panel, pan, zoom))
}

fn node_screen_center(
    node: &nodecraft_session::GraphNode,
    panel: Rect,
    pan: Vec2,
    zoom: f32,
) -> Pos2 {
    node_rect(node, panel_canvas(panel), pan, zoom).center()
}

#[cfg(test)]
fn cable_hit(
    document: &GraphDocument,
    panel: Rect,
    pan: Vec2,
    zoom: f32,
    pointer: Pos2,
) -> Option<ConnectionKey> {
    cable_hit_for(CableRouting::J, document, panel, pan, zoom, pointer)
}

fn cable_hit_for(
    style: CableRouting,
    document: &GraphDocument,
    panel: Rect,
    pan: Vec2,
    zoom: f32,
    pointer: Pos2,
) -> Option<ConnectionKey> {
    cable_hit_with_hold_for(style, document, panel, pan, zoom, pointer, None)
}

#[cfg(test)]
fn cable_hit_with_hold(
    document: &GraphDocument,
    panel: Rect,
    pan: Vec2,
    zoom: f32,
    pointer: Pos2,
    held: Option<&ConnectionKey>,
) -> Option<ConnectionKey> {
    cable_hit_with_hold_for(CableRouting::J, document, panel, pan, zoom, pointer, held)
}

/// Hit-test the cable path reconstructed from the current node positions.
/// `held` keeps an existing target while the pointer is still within the wider
/// release band of its new path.
fn cable_hit_with_hold_for(
    style: CableRouting,
    document: &GraphDocument,
    panel: Rect,
    pan: Vec2,
    zoom: f32,
    pointer: Pos2,
    held: Option<&ConnectionKey>,
) -> Option<ConnectionKey> {
    let canvas_min = panel_canvas(panel).min;
    let map = |x: f32, y: f32| canvas_min + pan + Vec2::new(x, y) * zoom;
    let nodes: HashMap<&str, &nodecraft_session::GraphNode> =
        document.nodes.iter().map(|node| (node.id.as_str(), node)).collect();
    let mut best = (CABLE_HIT_THRESHOLD, None);
    let mut held_distance = f32::INFINITY;
    for connection in &document.connections {
        let Some(from) = nodes.get(connection.from.as_str()).copied() else { continue };
        let Some(to) = nodes.get(connection.to.as_str()).copied() else { continue };
        let source = map(from.x as f32, from.y as f32);
        let target = map(to.x as f32, to.y as f32);
        let source_rect =
            Rect::from_min_size(source, Vec2::new(node_width(from), NODE_HEIGHT) * zoom);
        let target_rect =
            Rect::from_min_size(target, Vec2::new(node_width(to), NODE_HEIGHT) * zoom);
        let outputs = node_outputs(from);
        let inputs = node_inputs(to);
        let x0 = port_x(source_rect, port_index(&outputs, &connection.out), outputs.len(), zoom);
        let y0 = source_rect.max.y;
        let x1 = port_x(target_rect, port_index(&inputs, &connection.input), inputs.len(), zoom);
        let y1 = target_rect.min.y;
        let route =
            crate::routing::route_nodes_for(style, source_rect, target_rect, x0, y0, x1, y1, zoom);
        // Broad phase: the cubic control hull always contains the curve.
        if !route.control_bounds().expand(CABLE_HIT_RELEASE).contains(pointer) {
            continue;
        }
        let samples = (32 / route.count.max(1)).max(4);
        let distance = route.distance_to(pointer, samples);
        let key = ConnectionKey::from_connection(connection);
        if held.is_some_and(|held| held == &key) {
            held_distance = distance;
        }
        if distance < best.0 {
            best = (distance, Some(key));
        }
    }
    if let Some(held) = held
        && held_distance <= CABLE_HIT_RELEASE
    {
        // A different cable already inside the acquire radius wins immediately;
        // otherwise the existing target keeps its small release slack.
        if let (distance, Some(candidate)) = best
            && distance <= CABLE_HIT_THRESHOLD
            && candidate != *held
        {
            return Some(candidate);
        }
        return Some(held.clone());
    }
    best.1
}

fn document_roi(document: &GraphDocument) -> Option<Rect> {
    let mut min = Pos2::new(f32::INFINITY, f32::INFINITY);
    let mut max = Pos2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
    let nodes = document.nodes.iter().map(|node| node_bounds(node, Rect::ZERO, Vec2::ZERO, 1.0));
    for rect in nodes.chain(document.notes.iter().map(notes::note_bounds)) {
        min.x = min.x.min(rect.min.x);
        min.y = min.y.min(rect.min.y);
        max.x = max.x.max(rect.max.x);
        max.y = max.y.max(rect.max.y);
    }
    (min.x.is_finite() && max.x.is_finite()).then(|| Rect::from_min_max(min, max))
}

const MINIMAP_SIZE: f32 = 105.6; // 132 px reduced by 20%
/// Corner radius for the minimap squircle, about 17% of its size.
const MINIMAP_RADIUS: f32 = 18.0;

/// Corner radius for the minimap's viewport ROI. The ROI can be tiny when
/// zoomed out; scaling by its shorter side keeps it rectangular instead of
/// giving a small rectangle oversized squircle corners.
/// Graph-space rectangle the canvas viewport currently shows.
fn minimap_view_bounds(canvas: Rect, pan: Vec2, zoom: f32) -> Rect {
    Rect::from_min_max(
        Pos2::new(-pan.x / zoom, -pan.y / zoom),
        Pos2::new((canvas.width() - pan.x) / zoom, (canvas.height() - pan.y) / zoom),
    )
}

fn minimap_view_radius(rect: Rect) -> f32 {
    let short_side = rect.width().min(rect.height());
    if short_side < 8.0 { 0.0 } else { (short_side * 0.18).min(10.0) }
}

/// Corner radius for a node or note mark in the minimap. It follows the shorter
/// side, so a small mark stays a card instead of turning into a pill.
fn minimap_mark_radius(rect: Rect) -> f32 {
    (rect.width().min(rect.height()) * 0.25).min(2.5)
}

fn node_minimap_rect(panel: Rect) -> Rect {
    Rect::from_min_size(
        Pos2::new(panel.max.x - 12.0 - MINIMAP_SIZE, panel.max.y - 12.0 - MINIMAP_SIZE),
        Vec2::splat(MINIMAP_SIZE),
    )
}

fn ensure_visible_delta(canvas: Rect, target: Rect, padding: f32) -> Vec2 {
    let min = canvas.min + Vec2::splat(padding);
    let max = canvas.max - Vec2::splat(padding);
    let mut delta = Vec2::ZERO;
    if target.max.x > max.x {
        delta.x = max.x - target.max.x;
    } else if target.min.x < min.x {
        delta.x = min.x - target.min.x;
    }
    if target.max.y > max.y {
        delta.y = max.y - target.max.y;
    } else if target.min.y < min.y {
        delta.y = min.y - target.min.y;
    }
    delta
}

fn fitted_view(canvas: Rect, roi: Rect) -> (Vec2, f32) {
    let pad = 24.0;
    let graph_w = roi.width().max(1.0);
    let graph_h = roi.height().max(1.0);
    // Fit may zoom out to make a large graph visible, but it must not magnify past
    // 100% when the graph already fits with room to spare.
    let zoom = ((canvas.width() - 2.0 * pad) / graph_w)
        .min((canvas.height() - 2.0 * pad) / graph_h)
        .clamp(MIN_ZOOM, MAX_ZOOM.min(1.0));
    let pan = canvas.center().to_vec2() - canvas.min.to_vec2() - roi.center().to_vec2() * zoom;
    (pan, zoom)
}

fn panel_canvas(panel: Rect) -> Rect {
    Rect::from_min_max(Pos2::new(panel.min.x, panel.min.y + CANVAS_TOP), panel.max)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TraceHighlight {
    None,
    Lineage,
    Primary,
}

#[derive(Clone, Copy, Default)]
struct TraceState<'a> {
    primary: Option<&'a str>,
    lineage: Option<&'a HashSet<String>>,
    hover_preview: Option<&'a str>,
}

impl<'a> TraceState<'a> {
    fn is_empty(&self) -> bool {
        self.primary.is_none()
            && self.hover_preview.is_none()
            && self.lineage.is_none_or(HashSet::is_empty)
    }

    fn contains_lineage(&self, id: &str) -> bool {
        self.primary == Some(id) || self.lineage.is_some_and(|set| set.contains(id))
    }

    fn node_highlight(&self, id: &str) -> TraceHighlight {
        if self.primary == Some(id) || self.hover_preview == Some(id) {
            TraceHighlight::Primary
        } else if self.lineage.is_some_and(|set| set.contains(id)) {
            TraceHighlight::Lineage
        } else {
            TraceHighlight::None
        }
    }

    fn is_traced_cable(&self, connection: &nodecraft_session::GraphConnection) -> bool {
        self.contains_lineage(&connection.from) && self.contains_lineage(&connection.to)
    }
}

fn card_border_style(
    selected: bool,
    trace: TraceHighlight,
    theme: &crate::theme::CanvasTheme,
) -> ([u8; 4], f32) {
    if selected {
        (theme.accent, 3.0)
    } else {
        match trace {
            TraceHighlight::Primary => (theme.highlight, 3.2),
            TraceHighlight::Lineage => (theme.highlight, 2.5),
            TraceHighlight::None => (theme.card_border, 2.0),
        }
    }
}

/// Walk incoming connections backwards from `node_id` to collect the full
/// upstream node tree (including `node_id` itself). Safe on cyclic graphs.
pub fn upstream_lineage(document: &GraphDocument, node_id: &str) -> HashSet<String> {
    let valid_nodes: HashSet<&str> = document.nodes.iter().map(|node| node.id.as_str()).collect();
    if !valid_nodes.contains(node_id) {
        return HashSet::new();
    }
    let mut incoming: HashMap<&str, Vec<&str>> = HashMap::new();
    for link in &document.connections {
        incoming.entry(link.to.as_str()).or_default().push(link.from.as_str());
    }
    let mut lineage = HashSet::new();
    let mut stack = vec![node_id];
    lineage.insert(node_id.to_owned());
    while let Some(current) = stack.pop() {
        let Some(parents) = incoming.get(current) else { continue };
        for &parent in parents {
            if valid_nodes.contains(parent) && lineage.insert(parent.to_owned()) {
                stack.push(parent);
            }
        }
    }
    lineage
}

#[cfg(test)]
fn geometry_key(
    document: &GraphDocument,
    selected: &HashSet<String>,
    selected_connections: &HashSet<ConnectionKey>,
    z_order: &[String],
    viewer_breakpoint: Option<&str>,
    theme: &crate::theme::CanvasTheme,
) -> u64 {
    geometry_key_for(
        CableRouting::J,
        document,
        selected,
        selected_connections,
        z_order,
        viewer_breakpoint,
        theme,
        TraceState::default(),
    )
}

fn hash_card_ports(
    node: &nodecraft_session::GraphNode,
    hasher: &mut std::collections::hash_map::DefaultHasher,
) {
    use std::hash::Hash;
    let inputs = node_inputs(node);
    inputs.len().hash(hasher);
    for port in inputs.iter() {
        port.hash(hasher);
        inlet_is_data(node, port).hash(hasher);
    }
    let outputs = node_outputs(node);
    outputs.len().hash(hasher);
    for port in outputs.iter() {
        port.hash(hasher);
        outlet_is_data(node, port).hash(hasher);
    }
}

fn geometry_key_for(
    routing: CableRouting,
    document: &GraphDocument,
    selected: &HashSet<String>,
    selected_connections: &HashSet<ConnectionKey>,
    z_order: &[String],
    viewer_breakpoint: Option<&str>,
    theme: &crate::theme::CanvasTheme,
    trace: TraceState<'_>,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    routing.setting_id().hash(&mut hasher);
    for node in &document.nodes {
        node.id.hash(&mut hasher);
        node.node_type.hash(&mut hasher);
        node.x.to_bits().hash(&mut hasher);
        node.y.to_bits().hash(&mut hasher);
        // Card port eyelets depend on these values. They are not part of the
        // node content hash, so without this the card would keep stale ports
        // until some unrelated interaction changed the geometry key.
        hash_card_ports(node, &mut hasher);
        // Suppression changes the shader hatch flag, so it must invalidate the
        // cached shape instances just like selection does.
        node.suppressed.hash(&mut hasher);
    }
    for connection in &document.connections {
        connection.from.hash(&mut hasher);
        connection.to.hash(&mut hasher);
        connection.input.hash(&mut hasher);
        connection.out.hash(&mut hasher);
    }
    let mut selected_nodes: Vec<&str> = selected.iter().map(String::as_str).collect();
    selected_nodes.sort_unstable();
    selected_nodes.hash(&mut hasher);
    z_order.hash(&mut hasher);
    viewer_breakpoint.hash(&mut hasher);
    let mut cables: Vec<(&str, &str, &str, &str)> = selected_connections
        .iter()
        .map(|key| (key.from.as_str(), key.to.as_str(), key.input.as_str(), key.out.as_str()))
        .collect();
    cables.sort_unstable();
    cables.hash(&mut hasher);
    theme.hash(&mut hasher);
    trace.primary.hash(&mut hasher);
    if let Some(lineage) = trace.lineage {
        let mut traced: Vec<&str> = lineage.iter().map(String::as_str).collect();
        traced.sort_unstable();
        traced.hash(&mut hasher);
    }
    hasher.finish()
}

/// Key for the glow instance buffer. Reuses the geometry/selection key and adds
/// only the state that is unique to glows. Activity timestamps are part of the
/// key because they are part of the bytes; the animation clock itself is not,
/// so fading never re-uploads. Camera/zoom are not inputs at all.
fn glow_key_for(
    geometry_key: u64,
    warning_nodes: &HashSet<String>,
    error_nodes: &HashSet<String>,
    activity: &HashMap<String, ActivityGlow>,
    clock_start: Instant,
    hover_preview: Option<&str>,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    geometry_key.hash(&mut hasher);
    hover_preview.hash(&mut hasher);
    let mut warnings: Vec<&str> = warning_nodes.iter().map(String::as_str).collect();
    warnings.sort_unstable();
    warnings.hash(&mut hasher);
    let mut errors: Vec<&str> = error_nodes.iter().map(String::as_str).collect();
    errors.sort_unstable();
    errors.hash(&mut hasher);
    let mut active: Vec<(&str, u32, Option<u32>)> = activity
        .iter()
        .map(|(id, glow)| {
            (
                id.as_str(),
                milliseconds_since(clock_start, glow.started).to_bits(),
                glow.ended.map(|ended| milliseconds_since(clock_start, ended).to_bits()),
            )
        })
        .collect();
    active.sort_unstable();
    active.hash(&mut hasher);
    hasher.finish()
}

fn build_geometry(
    document: &GraphDocument,
    selected: &HashSet<String>,
    z_order: &[String],
    viewer_breakpoint: Option<&str>,
    theme: &crate::theme::CanvasTheme,
    fades: &HashMap<String, f32>,
    trace: TraceState<'_>,
) -> NodeGeometry {
    let mut builder = GeometryBuilder::default();
    let rects: Vec<Rect> = document.nodes.iter().map(graph_rect).collect();
    let ranks: HashMap<&str, usize> =
        z_order.iter().enumerate().map(|(rank, id)| (id.as_str(), rank)).collect();
    let mut draw_order: Vec<usize> = (0..document.nodes.len()).collect();
    draw_order.sort_by_key(|&index| {
        ranks.get(document.nodes[index].id.as_str()).copied().unwrap_or(usize::MAX)
    });
    for index in draw_order {
        let rect = rects[index];
        let node = &document.nodes[index];
        let selected_here = selected.contains(node.id.as_str());
        let viewer_here = viewer_breakpoint == Some(node.id.as_str());
        let fade = fades.get(&node.id).copied().unwrap_or(1.0);
        let (border_color, border_width) =
            card_border_style(selected_here, trace.node_highlight(node.id.as_str()), theme);
        let card = squircle_rect_path(
            rect.min.x,
            rect.min.y,
            rect.width(),
            rect.height(),
            NODE_CORNER_RADIUS,
        );
        builder.fill_path(&card, fade_rgba(theme.f32(theme.card), fade));
        builder.stroke_path(&card, fade_rgba(theme.f32(border_color), fade), border_width);
        let (suppress_center, view_center) = button_centers(rect);
        if nodecraft_node_contract::supports_suppress(&node.node_type) {
            let suppress = circle_path(suppress_center.x, suppress_center.y, BUTTON_RADIUS);
            builder.fill_path(&suppress, fade_rgba(theme.f32(theme.control), fade));
            builder.stroke_path(&suppress, fade_rgba(theme.f32(theme.card_border), fade), 1.0);
        }
        if nodecraft_node_contract::supports_viewer_breakpoint(&node.node_type) {
            let view = circle_path(view_center.x, view_center.y, VIEW_BUTTON_RADIUS);
            builder.fill_path(
                &view,
                fade_rgba(
                    if viewer_here { theme.f32(theme.accent) } else { theme.f32(theme.control) },
                    fade,
                ),
            );
            builder.stroke_path(&view, fade_rgba(theme.f32(theme.card_border), fade), 1.0);
        }
        // Eyelet ports: fill the outer disc, stroke the accent ring, then paint
        // an opaque card-coloured inner disc over the ring's antialiased edge.
        // One eyelet is drawn per declared inlet/outlet, spread across the edge.
        let card_colour = fade_rgba(theme.f32(theme.card), fade);
        let inputs = node_inputs(node);
        for (index, port) in inputs.iter().enumerate() {
            let x = port_x(rect, index, inputs.len(), 1.0);
            let input = circle_path(x, rect.min.y, 8.0);
            builder.fill_path(&input, card_colour);
            let colour = if inlet_is_data(node, port) { theme.port_input } else { theme.accent };
            builder.stroke_path(&input, fade_rgba(theme.f32(colour), fade), 2.0);
            builder.fill_path(&circle_path(x, rect.min.y, 5.8), card_colour);
        }
        let outputs = node_outputs(node);
        for (port, port_name) in outputs.iter().enumerate() {
            let x = port_x(rect, port, outputs.len(), 1.0);
            let output = circle_path(x, rect.max.y, 8.0);
            builder.fill_path(&output, card_colour);
            let colour =
                if outlet_is_data(node, port_name) { theme.port_input } else { theme.accent };
            builder.stroke_path(&output, fade_rgba(theme.f32(colour), fade), 2.0);
            builder.fill_path(&circle_path(x, rect.max.y, 5.8), card_colour);
        }
    }
    builder.finish()
}

fn fade_color(color: [u8; 4], alpha: f32) -> [u8; 4] {
    [color[0], color[1], color[2], (f32::from(color[3]) * alpha) as u8]
}

fn fade_color32(color: egui::Color32, alpha: f32) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(
        color.r(),
        color.g(),
        color.b(),
        (f32::from(color.a()) * alpha) as u8,
    )
}

fn fade_rgba(color: [f32; 4], alpha: f32) -> [f32; 4] {
    [color[0], color[1], color[2], color[3] * alpha]
}

fn shape_circle(
    out: &mut Vec<ShapeInstance>,
    center: Pos2,
    diameter: f32,
    fill: [f32; 4],
    stroke: [f32; 4],
    stroke_width: f32,
) {
    out.push(ShapeInstance {
        center: [center.x, center.y],
        size: [diameter, diameter],
        fill,
        stroke,
        radius: 0.0,
        stroke_width,
        kind: 1.0,
        _pad: 0.0,
    });
}

/// Glow radius in graph units, with a screen-space floor so distant/zoomed-out
/// nodes still show a readable activity halo.
fn glow_radius(zoom: f32) -> f32 {
    (18.0 / zoom.max(0.01)).max(24.0)
}

/// Convert an activity timestamp to the same millisecond clock the glow shader
/// receives through the uniform. The key hashes this exact representation, so
/// a timestamp change always invalidates the uploaded instance bytes.
fn milliseconds_since(clock_start: Instant, instant: Instant) -> f32 {
    instant.saturating_duration_since(clock_start).as_secs_f64() as f32 * 1000.0
}

fn shape_glow(
    out: &mut Vec<ShapeInstance>,
    rect: Rect,
    color: [f32; 4],
    kind: f32,
    intensity: f32,
    radius_scale: f32,
    activity_ms: Option<(f32, f32)>,
) {
    // The instance stores the card rect; the shader expands it by the uniform
    // glow radius. That keeps the bytes independent of zoom and animation.
    let (start_ms, end_ms) = activity_ms.unwrap_or((0.0, -1.0));
    out.push(ShapeInstance {
        center: [rect.center().x, rect.center().y],
        size: [rect.width(), rect.height()],
        fill: [color[0], color[1], color[2], 0.55],
        // rg: activity timestamps, b: radius scale, a: static intensity.
        stroke: [start_ms, end_ms, radius_scale, intensity],
        radius: NODE_CORNER_RADIUS,
        stroke_width: 0.0,
        kind,
        _pad: 0.0,
    });
}

fn build_shape_instances(
    document: &GraphDocument,
    selected: &HashSet<String>,
    z_order: &[String],
    viewer_breakpoint: Option<&str>,
    theme: &crate::theme::CanvasTheme,
    fades: &HashMap<String, f32>,
    trace: TraceState<'_>,
) -> Vec<ShapeInstance> {
    let ranks: HashMap<&str, usize> =
        z_order.iter().enumerate().map(|(rank, id)| (id.as_str(), rank)).collect();
    let mut draw_order: Vec<usize> = (0..document.nodes.len()).collect();
    draw_order.sort_by_key(|&index| {
        ranks.get(document.nodes[index].id.as_str()).copied().unwrap_or(usize::MAX)
    });
    let card_fill = theme.f32(theme.card);
    let accent = theme.f32(theme.accent);
    let control = theme.f32(theme.control);
    let mut out = Vec::with_capacity(document.nodes.len() * 7);
    for index in draw_order {
        let node = &document.nodes[index];
        let rect = graph_rect(node);
        let selected_here = selected.contains(node.id.as_str());
        let viewer_here = viewer_breakpoint == Some(node.id.as_str());
        let fade = fades.get(&node.id).copied().unwrap_or(1.0);
        let fill = fade_rgba(card_fill, fade);
        let (border_color, border_width) =
            card_border_style(selected_here, trace.node_highlight(node.id.as_str()), theme);
        let stroke = fade_rgba(theme.f32(border_color), fade);
        let control = fade_rgba(control, fade);
        let has_suppress = nodecraft_node_contract::supports_suppress(&node.node_type);
        let has_view = nodecraft_node_contract::supports_viewer_breakpoint(&node.node_type);
        let (suppress_center, view_center) = button_centers(rect);
        // Subtle drop shadows under the card and eye button so nodes lift cleanly
        // off both the canvas and colored Frame backdrops.
        out.push(ShapeInstance {
            center: [rect.center().x, rect.center().y + 4.0],
            size: [rect.width(), rect.height()],
            fill: [0.0, 0.0, 0.0, 0.18 * fade],
            stroke: [0.0, 0.0, 0.0, 0.0],
            radius: NODE_CORNER_RADIUS,
            stroke_width: 24.0,
            kind: 6.0,
            _pad: 0.0,
        });
        if has_view {
            out.push(ShapeInstance {
                center: [view_center.x, view_center.y + 3.0],
                size: [VIEW_BUTTON_RADIUS * 2.0, VIEW_BUTTON_RADIUS * 2.0],
                fill: [0.0, 0.0, 0.0, 0.15 * fade],
                stroke: [0.0, 0.0, 0.0, 0.0],
                radius: VIEW_BUTTON_RADIUS,
                stroke_width: 14.0,
                kind: 6.0,
                _pad: 0.0,
            });
        }
        out.push(ShapeInstance {
            center: [rect.center().x, rect.center().y],
            size: [rect.width(), rect.height()],
            fill,
            stroke,
            radius: NODE_CORNER_RADIUS,
            stroke_width: border_width,
            kind: 0.0,
            _pad: if has_suppress && node.suppressed { 1.0 } else { 0.0 },
        });

        if has_suppress {
            shape_circle(&mut out, suppress_center, BUTTON_RADIUS * 2.0, control, stroke, 1.0);
        }
        if has_view {
            shape_circle(
                &mut out,
                view_center,
                VIEW_BUTTON_RADIUS * 2.0,
                if viewer_here { fade_rgba(accent, fade) } else { control },
                stroke,
                1.0,
            );
        }

        let inputs = node_inputs(node);
        for (port_index, port) in inputs.iter().enumerate() {
            let x = port_x(rect, port_index, inputs.len(), 1.0);
            let center = Pos2::new(x, rect.min.y);
            let ring = if inlet_is_data(node, port) { theme.f32(theme.port_input) } else { accent };
            shape_circle(&mut out, center, 16.0, fill, fade_rgba(ring, fade), 2.0);
            shape_circle(&mut out, center, 11.6, fill, fill, 0.0);
        }
        let outputs = node_outputs(node);
        for (port_index, port_name) in outputs.iter().enumerate() {
            let x = port_x(rect, port_index, outputs.len(), 1.0);
            let center = Pos2::new(x, rect.max.y);
            let ring =
                if outlet_is_data(node, port_name) { theme.f32(theme.port_input) } else { accent };
            shape_circle(&mut out, center, 16.0, fill, fade_rgba(ring, fade), 2.0);
            shape_circle(&mut out, center, 11.6, fill, fill, 0.0);
        }
    }
    out
}

/// Cable instance order inside the cable layer. Later entries paint on top.
///
/// Build three buckets in one pass so unrelated cables keep graph order without
/// sorting or cloning connection strings:
///
/// ```text
/// ordinary -> directly connected to selected node -> selected cable
/// ```
type CableRef<'a> = (&'a str, &'a str, &'a str, &'a str);

fn selected_cable_lookup(
    selected_connections: &HashSet<ConnectionKey>,
) -> Option<HashSet<CableRef<'_>>> {
    (!selected_connections.is_empty()).then(|| {
        selected_connections
            .iter()
            .map(|key| (key.from.as_str(), key.to.as_str(), key.input.as_str(), key.out.as_str()))
            .collect()
    })
}

fn ordered_cable_connections(
    document: &GraphDocument,
    selected: &HashSet<String>,
    selected_connections: &HashSet<ConnectionKey>,
    trace: TraceState<'_>,
) -> Vec<usize> {
    if selected.is_empty() && selected_connections.is_empty() && trace.is_empty() {
        return (0..document.connections.len()).collect();
    }

    // Borrow from the selected keys rather than allocating a ConnectionKey per
    // cable just to test membership.
    let selected_cables = selected_cable_lookup(selected_connections);

    let mut ordinary = Vec::with_capacity(document.connections.len());
    let mut connected = Vec::new();
    let mut selected_out = Vec::new();
    for (index, connection) in document.connections.iter().enumerate() {
        let is_selected = selected_cables.as_ref().is_some_and(|keys| {
            keys.contains(&(
                connection.from.as_str(),
                connection.to.as_str(),
                connection.input.as_str(),
                connection.out.as_str(),
            ))
        });
        if is_selected {
            selected_out.push(index);
        } else if selected.contains(&connection.from)
            || selected.contains(&connection.to)
            || trace.is_traced_cable(connection)
        {
            connected.push(index);
        } else {
            ordinary.push(index);
        }
    }
    ordinary.extend(connected);
    ordinary.extend(selected_out);
    ordinary
}

#[cfg(test)]
fn build_cables(
    document: &GraphDocument,
    selected: &HashSet<String>,
    selected_connections: &HashSet<ConnectionKey>,
    theme: &crate::theme::CanvasTheme,
) -> Vec<CableVertex> {
    build_cables_for(
        CableRouting::J,
        document,
        selected,
        selected_connections,
        theme,
        TraceState::default(),
    )
}

fn build_cables_for(
    routing_style: CableRouting,
    document: &GraphDocument,
    selected: &HashSet<String>,
    selected_connections: &HashSet<ConnectionKey>,
    theme: &crate::theme::CanvasTheme,
    trace: TraceState<'_>,
) -> Vec<CableVertex> {
    let nodes: HashMap<&str, &nodecraft_session::GraphNode> =
        document.nodes.iter().map(|node| (node.id.as_str(), node)).collect();
    let highlighted = highlighted_edges(document, selected);
    let selected_cables = selected_cable_lookup(selected_connections);
    let outline = theme.f32(theme.cable_outline);
    let selected_outline = theme.f32(theme.cable_selected_outline);
    let core_width = theme.cable_width.clamp(1.0, 32.0);
    let outline_width = theme.cable_outline_width.clamp(0.0, 15.0);
    let total_width = core_width + outline_width;
    let core_ratio = (core_width / total_width).clamp(0.05, 1.0);
    let mut cables = Vec::with_capacity(document.connections.len());
    for index in ordered_cable_connections(document, selected, selected_connections, trace) {
        let connection = &document.connections[index];
        let (Some(from_node), Some(to_node)) = (
            nodes.get(connection.from.as_str()).copied(),
            nodes.get(connection.to.as_str()).copied(),
        ) else {
            continue;
        };
        let start = graph_rect(from_node);
        let end = graph_rect(to_node);
        let outputs = node_outputs(from_node);
        let inputs = node_inputs(to_node);
        let from_x = port_x(start, port_index(&outputs, &connection.out), outputs.len(), 1.0);
        let to_x = port_x(end, port_index(&inputs, &connection.input), inputs.len(), 1.0);
        let routing = crate::routing::route_nodes_for(
            routing_style,
            start,
            end,
            from_x,
            start.max.y,
            to_x,
            end.min.y,
            1.0,
        );
        let is_selected = selected_cables.as_ref().is_some_and(|keys| {
            keys.contains(&(
                connection.from.as_str(),
                connection.to.as_str(),
                connection.input.as_str(),
                connection.out.as_str(),
            ))
        });
        let highlighted =
            highlighted.contains(&index) || is_selected || trace.is_traced_cable(connection);
        let is_data = connection_is_data(from_node, to_node, connection);
        let mismatched = !nodes_ports_compatible(
            document,
            from_node,
            &connection.out,
            to_node,
            &connection.input,
        );
        let core = theme.f32(if mismatched {
            theme.node_error
        } else {
            cable_core_color(theme, is_data, highlighted)
        });
        let outline = if highlighted { selected_outline } else { outline };
        cables.push(CableVertex::new(&routing, core, outline, total_width, core_ratio));
    }
    cables
}

fn connection_is_data(
    from_node: &nodecraft_session::GraphNode,
    to_node: &nodecraft_session::GraphNode,
    connection: &nodecraft_session::GraphConnection,
) -> bool {
    outlet_is_data(from_node, &connection.out) || inlet_is_data(to_node, &connection.input)
}

fn cable_core_color(
    theme: &crate::theme::CanvasTheme,
    is_data: bool,
    highlighted: bool,
) -> [u8; 4] {
    match (is_data, highlighted) {
        (true, true) => theme.data_cable_selected,
        (true, false) => theme.data_cable,
        (false, true) => theme.cable_selected,
        (false, false) => theme.cable,
    }
}

fn highlighted_edges(document: &GraphDocument, selected: &HashSet<String>) -> HashSet<usize> {
    if selected.is_empty() {
        return HashSet::new();
    }

    // Build adjacency once. The old traversal rescanned every connection for
    // every visited node, which made a selected node in a long chain quadratic.
    let mut incoming: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut outgoing: HashMap<&str, Vec<usize>> = HashMap::new();
    for (index, link) in document.connections.iter().enumerate() {
        incoming.entry(link.to.as_str()).or_default().push(index);
        outgoing.entry(link.from.as_str()).or_default().push(index);
    }

    let mut highlighted = HashSet::new();
    for selected_id in selected {
        for (adjacency, forward) in [(&incoming, false), (&outgoing, true)] {
            let mut seen = HashSet::from([selected_id.as_str()]);
            let mut queue = vec![selected_id.as_str()];
            while let Some(current) = queue.pop() {
                let Some(edges) = adjacency.get(current) else { continue };
                for &index in edges {
                    highlighted.insert(index);
                    let link = &document.connections[index];
                    let next = if forward { link.to.as_str() } else { link.from.as_str() };
                    if seen.insert(next) {
                        queue.push(next);
                    }
                }
            }
        }
    }
    highlighted
}

/// Canvas zoom percentage. 100% means one graph unit per egui point.
fn zoom_percent(zoom: f32) -> i32 {
    (zoom * 100.0).round() as i32
}

fn hex_colour(rgba: [u8; 4]) -> String {
    format!("#{:02x}{:02x}{:02x}", rgba[0], rgba[1], rgba[2])
}

/// Minimum screen-space hit radius for the small power control. At low zoom the
/// drawn circle is only a few pixels wide; the hit target stays a full round
/// area so the button remains usable without pixel hunting.
const POWER_MIN_HIT_RADIUS: f32 = 11.0;

fn round_button_hit(center: Pos2, pointer: Pos2, radius: f32) -> bool {
    pointer.distance(center) <= radius.max(POWER_MIN_HIT_RADIUS)
}

fn round_button_rect(center: Pos2, radius: f32) -> Rect {
    Rect::from_center_size(center, Vec2::splat(radius.max(POWER_MIN_HIT_RADIUS) * 2.0))
}

/// Edge distance that starts drag auto-panning.
const AUTOSCROLL_EDGE: f32 = 32.0;
/// Maximum auto-pan speed in screen pixels per frame.
const AUTOSCROLL_MAX: f32 = 14.0;

/// Auto-pan velocity while dragging near the canvas edge. The speed ramps
/// smoothly from zero at the dead-zone boundary to `AUTOSCROLL_MAX` at/past
/// the edge, so the canvas keeps moving while the pointer is held outside.
fn drag_autoscroll(canvas: Rect, pointer: Pos2) -> Vec2 {
    let ramp = |low: f32, high: f32, position: f32| {
        if position < low + AUTOSCROLL_EDGE {
            -(((low + AUTOSCROLL_EDGE) - position) / AUTOSCROLL_EDGE).clamp(0.0, 1.0)
                * AUTOSCROLL_MAX
        } else if position > high - AUTOSCROLL_EDGE {
            ((position - (high - AUTOSCROLL_EDGE)) / AUTOSCROLL_EDGE).clamp(0.0, 1.0)
                * AUTOSCROLL_MAX
        } else {
            0.0
        }
    };
    Vec2::new(
        ramp(canvas.left(), canvas.right(), pointer.x),
        ramp(canvas.top(), canvas.bottom(), pointer.y),
    )
}

fn button_centers(rect: Rect) -> (Pos2, Pos2) {
    let y = rect.center().y;
    (Pos2::new(rect.min.x, y), Pos2::new(rect.max.x, y))
}

const GROUP_HEADER_HEIGHT: f32 = 48.0;
const GROUP_PAD_X: f32 = 30.0;
const GROUP_PAD_TOP: f32 = 14.0;
const GROUP_PAD_BOTTOM: f32 = 26.0;
const GROUP_GAP: f32 = 40.0;
const GROUP_DETACH_DISTANCE: f32 = 48.0;

/// A node or note in a Frame. A node and a note may have the same id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum FrameMember<'a> {
    Node(&'a str),
    Note(&'a str),
}

impl FrameMember<'_> {
    /// A Frame may still list an item that has been deleted.
    fn exists(self, document: &GraphDocument) -> bool {
        match self {
            Self::Node(id) => document.nodes.iter().any(|node| node.id == id),
            Self::Note(id) => document.notes.iter().any(|note| note.id == id),
        }
    }

    /// The item's card in graph units.
    fn bounds(self, document: &GraphDocument) -> Option<Rect> {
        match self {
            Self::Node(id) => document
                .nodes
                .iter()
                .find(|node| node.id == id)
                .map(|node| node_bounds(node, Rect::ZERO, Vec2::ZERO, 1.0)),
            Self::Note(id) => {
                document.notes.iter().find(|note| note.id == id).map(notes::note_bounds)
            }
        }
    }
}

fn frame_members<'a>(
    nodes: impl IntoIterator<Item = &'a String>,
    notes: impl IntoIterator<Item = &'a String>,
) -> impl Iterator<Item = FrameMember<'a>> {
    let nodes = nodes.into_iter().map(|id| FrameMember::Node(id));
    nodes.chain(notes.into_iter().map(|id| FrameMember::Note(id)))
}

/// New graph positions of nodes, then of notes.
type Moved = (Vec<(String, f64, f64)>, Vec<(String, f64, f64)>);

/// Where a drag by `delta` graph units takes `nodes` and `notes`.
fn moved_by(document: &GraphDocument, nodes: &[String], notes: &[String], delta: Vec2) -> Moved {
    let (dx, dy) = (f64::from(delta.x), f64::from(delta.y));
    let nodes = nodes.iter().filter_map(|id| document.nodes.iter().find(|node| &node.id == id));
    let notes = notes.iter().filter_map(|id| document.notes.iter().find(|note| &note.id == id));
    (
        nodes.map(|node| (node.id.clone(), node.x + dx, node.y + dy)).collect(),
        notes.map(|note| (note.id.clone(), note.x + dx, note.y + dy)).collect(),
    )
}

/// The moved nodes and notes that are members of `group`, or that are not.
fn moved_ids(
    group: &nodecraft_session::NodeGroup,
    (nodes, notes): &Moved,
    members: bool,
) -> Option<(Vec<String>, Vec<String>)> {
    let pick = |moved: &[(String, f64, f64)], in_group: &[String]| -> Vec<String> {
        let ids = moved.iter().map(|(id, _, _)| id);
        ids.filter(|id| in_group.contains(id) == members).cloned().collect()
    };
    let picked = (pick(nodes, &group.nodes), pick(notes, &group.notes));
    (!picked.0.is_empty() || !picked.1.is_empty()).then_some(picked)
}

/// Members of `group` leave it when the whole selection is dragged clear of
/// everything that stays.
fn leaving_group(
    group: &nodecraft_session::NodeGroup,
    document: &GraphDocument,
    moved: &Moved,
    gesture: u64,
) -> Option<NodeEditorAction> {
    let (nodes, notes) = moved_ids(group, moved, true)?;
    let excluded: Vec<FrameMember> =
        frame_members(moved.0.iter().map(|(id, _, _)| id), moved.1.iter().map(|(id, _, _)| id))
            .collect();
    let rest = group_world_bounds_without(group, document, &excluded);
    let selection = selection_world_bounds(document, moved)?;
    (rect_distance_outside_rect(selection, rest) > GROUP_DETACH_DISTANCE).then(|| {
        NodeEditorAction::RemoveNodesFromGroup { group_id: group.id.clone(), nodes, notes, gesture }
    })
}

/// Nodes and notes join `group` when the selection they are in touches it.
fn joining_group(
    group: &nodecraft_session::NodeGroup,
    document: &GraphDocument,
    moved: &Moved,
    gesture: u64,
) -> Option<NodeEditorAction> {
    let (nodes, notes) = moved_ids(group, moved, false)?;
    let selection = selection_world_bounds(document, moved)?;
    (rect_distance_outside_rect(selection, group_world_bounds(group, document)) <= 0.0).then(|| {
        NodeEditorAction::AddNodesToGroup { group_id: group.id.clone(), nodes, notes, gesture }
    })
}

/// Union bounding box of dragged nodes and notes at their proposed world positions,
/// using the shared `node_bounds` (including suppress/eye button padding) and
/// `note_bounds` helpers.
fn selection_world_bounds(document: &GraphDocument, (nodes, notes): &Moved) -> Option<Rect> {
    let mut selection_box = Rect::NOTHING;
    for (id, nx, ny) in nodes {
        let bounds = if let Some(n) = document.nodes.iter().find(|n| n.id == *id) {
            node_bounds(n, Rect::ZERO, Vec2::ZERO, 1.0)
                .translate(Vec2::new((nx - n.x) as f32, (ny - n.y) as f32))
        } else {
            Rect::from_min_size(
                Pos2::new(*nx as f32, *ny as f32),
                Vec2::new(NODE_MIN_WIDTH, NODE_HEIGHT),
            )
        };
        selection_box = selection_box.union(bounds);
    }
    for (id, x, y) in notes {
        if let Some(note) = document.notes.iter().find(|note| &note.id == id) {
            let to = Vec2::new((x - note.x) as f32, (y - note.y) as f32);
            selection_box = selection_box.union(notes::note_bounds(note).translate(to));
        }
    }
    selection_box.is_positive().then_some(selection_box)
}

/// Euclidean gap between a node's full bounds and a frame's `[min_x, min_y, max_x, max_y]`.
/// Returns `0.0` whenever the node touches or overlaps the frame.
fn rect_distance_outside_rect(node: Rect, frame: [f32; 4]) -> f32 {
    let dx = (frame[0] - node.max.x).max(0.0).max(node.min.x - frame[2]);
    let dy = (frame[1] - node.max.y).max(0.0).max(node.min.y - frame[3]);
    (dx * dx + dy * dy).sqrt()
}

fn group_active_members<'a>(
    group: &'a nodecraft_session::NodeGroup,
    document: &GraphDocument,
    excluded: &[FrameMember],
) -> Vec<FrameMember<'a>> {
    let mut members: Vec<FrameMember<'a>> = frame_members(&group.nodes, &group.notes)
        .filter(|member| !excluded.contains(member) && member.exists(document))
        .collect();
    members.sort_unstable();
    members.dedup();
    members
}

/// True when `child_idx` is nested inside `parent_idx`: every active member of
/// `child` belongs to `parent`, and `parent` is strictly larger (or earlier on equal sets).
/// This defines a strict acyclic partial order across `document.groups`.
fn group_index_is_nested_in(
    child_idx: usize,
    parent_idx: usize,
    document: &GraphDocument,
    excluded: &[FrameMember],
) -> bool {
    if child_idx == parent_idx {
        return false;
    }
    let child_members = group_active_members(&document.groups[child_idx], document, excluded);
    if child_members.is_empty() {
        return false;
    }
    let parent_members = group_active_members(&document.groups[parent_idx], document, excluded);
    if parent_members.len() < child_members.len() {
        return false;
    }
    if parent_members.len() == child_members.len() && child_idx < parent_idx {
        return false;
    }
    child_members.iter().all(|member| parent_members.binary_search(member).is_ok())
}

fn group_nesting_depth(index: usize, document: &GraphDocument) -> usize {
    (0..document.groups.len())
        .filter(|&other| group_index_is_nested_in(index, other, document, &[]))
        .count()
}

/// Frames ordered back-to-front for painting: outer/parent frames first, nested child frames
/// in front of their parents. Hit-testing iterates this order in reverse (front-most child first).
pub fn groups_in_paint_order(document: &GraphDocument) -> Vec<&nodecraft_session::NodeGroup> {
    let mut indices: Vec<usize> = (0..document.groups.len()).collect();
    indices.sort_by_key(|&idx| (group_nesting_depth(idx, document), idx));
    indices.into_iter().map(|idx| &document.groups[idx]).collect()
}

fn group_world_bounds_without(
    group: &nodecraft_session::NodeGroup,
    document: &GraphDocument,
    excluded: &[FrameMember],
) -> [f32; 4] {
    let mut bounds: Option<[f32; 4]> = None;
    let union = |bounds: &mut Option<[f32; 4]>, b: [f32; 4]| {
        *bounds = Some(match *bounds {
            Some(acc) => [acc[0].min(b[0]), acc[1].min(b[1]), acc[2].max(b[2]), acc[3].max(b[3])],
            None => b,
        });
    };
    for member in group_active_members(group, document, excluded) {
        if let Some(rect) = member.bounds(document) {
            union(&mut bounds, [rect.min.x, rect.min.y, rect.max.x, rect.max.y]);
        }
    }
    // Include the full outer bounds (header + padding) of every nested child frame so
    // parent frames always clear child titles, edit buttons, and borders with their own padding.
    if let Some(parent_idx) = document.groups.iter().position(|g| g.id == group.id) {
        for (child_idx, child) in document.groups.iter().enumerate() {
            if group_index_is_nested_in(child_idx, parent_idx, document, excluded) {
                let child_bounds = group_world_bounds_without(child, document, excluded);
                union(&mut bounds, child_bounds);
            }
        }
    }
    if let Some(inner) = bounds {
        [
            inner[0] - GROUP_PAD_X,
            inner[1] - (GROUP_HEADER_HEIGHT + GROUP_PAD_TOP),
            inner[2] + GROUP_PAD_X,
            inner[3] + GROUP_PAD_BOTTOM,
        ]
    } else {
        [
            group.x as f32,
            group.y as f32,
            (group.x + group.width) as f32,
            (group.y + group.height) as f32,
        ]
    }
}

/// Compute a frame's target world-space `[min_x, min_y, max_x, max_y]`,
/// encompassing all member nodes and notes.
pub fn group_world_bounds(
    group: &nodecraft_session::NodeGroup,
    document: &GraphDocument,
) -> [f32; 4] {
    group_world_bounds_without(group, document, &[])
}

/// Finish a layout that `positions` planned for the nodes. Each frame's notes go
/// where its nodes go, then overlapping non-nested top-level frames are separated
/// using the shared `group_world_bounds` (which accounts for actual `node_bounds`
/// widths of wide multi-port nodes, eye buttons, notes, headers, and nested child
/// frame padding). Guarantees at least `GROUP_GAP` world units of clearance between
/// sibling frames. Returns the new position of every note that has to move.
#[must_use]
pub fn separate_overlapping_frames(
    document: &GraphDocument,
    positions: &mut HashMap<String, (f64, f64)>,
) -> HashMap<String, (f64, f64)> {
    let mut working = document.clone();
    for node in &mut working.nodes {
        if let Some(&(x, y)) = positions.get(&node.id) {
            node.x = x;
            node.y = y;
        }
    }
    carry_frame_notes(document, &mut working);
    push_frames_apart(document, &mut working);
    for node in &working.nodes {
        positions.insert(node.id.clone(), (node.x, node.y));
    }
    let before_and_after = document.notes.iter().zip(&working.notes);
    before_and_after
        .filter(|(before, after)| (before.x, before.y) != (after.x, after.y))
        .map(|(_, after)| (after.id.clone(), (after.x, after.y)))
        .collect()
}

/// Move the notes of each frame in `working` along with the frame's nodes, which
/// have moved there from where they are in `document`. A note keeps its distance
/// to the nodes' left and top edges or, when it is past the right or bottom one,
/// to that edge. So a note beside the nodes stays beside them however much room
/// they now take.
fn carry_frame_notes(document: &GraphDocument, working: &mut GraphDocument) {
    let nodes_rect = |group: &nodecraft_session::NodeGroup, document: &GraphDocument| {
        let cards = group.nodes.iter().filter_map(|id| FrameMember::Node(id).bounds(document));
        cards.reduce(Rect::union)
    };
    let shift = |note: f32, before: egui::Rangef, after: egui::Rangef| {
        if note >= before.max { after.max - before.max } else { after.min - before.min }
    };
    for (index, note) in document.notes.iter().enumerate() {
        // The innermost of nested frames has the fewest nodes.
        let nodes = document
            .groups
            .iter()
            .filter(|group| group.notes.contains(&note.id))
            .filter_map(|group| Some((group, nodes_rect(group, document)?)))
            .min_by_key(|(group, _)| group.nodes.len());
        if let Some((group, before)) = nodes
            && let Some(after) = nodes_rect(group, working)
        {
            let card = notes::note_bounds(note);
            let dx = shift(card.min.x, before.x_range(), after.x_range());
            let dy = shift(card.min.y, before.y_range(), after.y_range());
            working.notes[index].x += f64::from(dx);
            working.notes[index].y += f64::from(dy);
        }
    }
}

fn push_frames_apart(document: &GraphDocument, working: &mut GraphDocument) {
    let top_level: Vec<usize> =
        (0..working.groups.len()).filter(|&idx| group_nesting_depth(idx, working) == 0).collect();
    if top_level.len() < 2 {
        return;
    }
    let member_sets: Vec<Vec<FrameMember>> = top_level
        .iter()
        .map(|&idx| group_active_members(&document.groups[idx], document, &[]))
        .collect();

    const MAX_PASSES: usize = 32;
    for _ in 0..MAX_PASSES {
        let mut moved = false;
        let bounds: Vec<[f32; 4]> = top_level
            .iter()
            .map(|&idx| group_world_bounds(&working.groups[idx], working))
            .collect();
        let mut deltas: Vec<[f64; 2]> = vec![[0.0, 0.0]; top_level.len()];
        for a_i in 0..top_level.len() {
            for b_i in (a_i + 1)..top_level.len() {
                if member_sets[a_i].iter().any(|m| member_sets[b_i].binary_search(m).is_ok()) {
                    continue;
                }
                let a = bounds[a_i];
                let b = bounds[b_i];
                let overlap_x = (a[2].min(b[2]) - a[0].max(b[0])) + GROUP_GAP;
                let overlap_y = (a[3].min(b[3]) - a[1].max(b[1])) + GROUP_GAP;
                if overlap_x <= 0.5 || overlap_y <= 0.5 {
                    continue;
                }
                moved = true;
                if overlap_x <= overlap_y {
                    let push = f64::from(overlap_x) * 0.5 + 0.5;
                    let ax = f64::from(a[0] + a[2]) * 0.5;
                    let bx = f64::from(b[0] + b[2]) * 0.5;
                    if bx >= ax {
                        deltas[a_i][0] -= push;
                        deltas[b_i][0] += push;
                    } else {
                        deltas[a_i][0] += push;
                        deltas[b_i][0] -= push;
                    }
                } else {
                    let push = f64::from(overlap_y) * 0.5 + 0.5;
                    let ay = f64::from(a[1] + a[3]) * 0.5;
                    let by = f64::from(b[1] + b[3]) * 0.5;
                    if by >= ay {
                        deltas[a_i][1] -= push;
                        deltas[b_i][1] += push;
                    } else {
                        deltas[a_i][1] += push;
                        deltas[b_i][1] -= push;
                    }
                }
            }
        }
        if !moved {
            break;
        }
        for (slot, delta) in deltas.into_iter().enumerate() {
            if delta[0].abs() < 1e-6 && delta[1].abs() < 1e-6 {
                continue;
            }
            let g_idx = top_level[slot];
            let members = &member_sets[slot];
            for node in &mut working.nodes {
                if members.binary_search(&FrameMember::Node(&node.id)).is_ok() {
                    node.x += delta[0];
                    node.y += delta[1];
                }
            }
            for note in &mut working.notes {
                if members.binary_search(&FrameMember::Note(&note.id)).is_ok() {
                    note.x += delta[0];
                    note.y += delta[1];
                }
            }
            working.groups[g_idx].x += delta[0];
            working.groups[g_idx].y += delta[1];
        }
    }
}

fn group_screen_rect_from_world(
    world: [f32; 4],
    canvas: Rect,
    pan: Vec2,
    zoom: f32,
) -> (Rect, Rect) {
    let graph = Rect::from_min_max(Pos2::new(world[0], world[1]), Pos2::new(world[2], world[3]));
    let outer = graph_to_screen(graph, canvas, pan, zoom);
    let header_h = (GROUP_HEADER_HEIGHT * zoom).min(outer.height());
    let header = Rect::from_min_max(outer.min, Pos2::new(outer.max.x, outer.min.y + header_h));
    (outer, header)
}

/// Compute a visual group's outer frame and top header bar in screen space
/// using the exact same `node_rect` transform as cards, hit testing, and cables.
pub fn group_rect(
    group: &nodecraft_session::NodeGroup,
    document: &GraphDocument,
    canvas: Rect,
    pan: Vec2,
    zoom: f32,
) -> (Rect, Rect) {
    let world = group_world_bounds(group, document);
    group_screen_rect_from_world(world, canvas, pan, zoom)
}

/// Shared size (graph units) of header action buttons (frame edit, note toggle).
pub(super) const HEADER_ACTION_BUTTON_SIZE: f32 = 36.0;
/// Shared icon inset inside header action buttons (graph units).
pub(super) const HEADER_ACTION_ICON_INSET: f32 = 6.0;

/// Compute the painted icon rect inside a header action button so frame edit
/// and note toggle icons always share one exact visual size.
pub(super) fn header_action_icon_rect(button: Rect, zoom: f32) -> Rect {
    let inset = (HEADER_ACTION_ICON_INSET * zoom).clamp(2.0, 12.0);
    button.shrink(inset)
}

pub fn group_edit_button_rect(header: Rect, zoom: f32) -> Rect {
    let w = (38.0 * zoom).min(header.width() * 0.4);
    let h = (HEADER_ACTION_BUTTON_SIZE * zoom).min((header.height() - 6.0 * zoom).max(12.0));
    let margin = 12.0 * zoom;
    let right = header.max.x - margin;
    let cy = header.center().y;
    Rect::from_min_max(Pos2::new(right - w, cy - h * 0.5), Pos2::new(right, cy + h * 0.5))
}

/// Linear fade factor `[0.0, 1.0]` for a vertex at `x` inside `[fade_start_x, fade_end_x]`.
fn frame_title_right_fade(x: f32, fade_start_x: f32, fade_end_x: f32) -> f32 {
    if x <= fade_start_x {
        1.0
    } else if x >= fade_end_x || fade_end_x <= fade_start_x {
        0.0
    } else {
        ((fade_end_x - x) / (fade_end_x - fade_start_x)).clamp(0.0, 1.0)
    }
}

/// Paint a Frame title anchored at the top-left of its text metric inside the
/// frame (never vertically clipped by a shrunken zoomed header) with a smooth
/// per-vertex right-edge alpha fade whenever the title exceeds the frame width.
fn paint_frame_title(
    painter: &egui::Painter,
    panel: Rect,
    outer: Rect,
    edit_rect: Rect,
    zoom: f32,
    title: &str,
    color: Color32,
) {
    let font_size = (20.0 * zoom).clamp(10.0, 44.0);
    let left_pad = (18.0 * zoom).clamp(6.0, 28.0);
    let top_pad = (12.0 * zoom).clamp(4.0, 20.0);
    let text_pos = Pos2::new(outer.min.x + left_pad, outer.min.y + top_pad);
    let max_right = (edit_rect.min.x - (8.0 * zoom).clamp(4.0, 14.0)).max(text_pos.x);
    let avail_w = (max_right - text_pos.x).max(0.0);
    if avail_w <= 1.0 || outer.height() <= top_pad {
        return;
    }

    let font_id = egui::FontId::proportional(font_size);
    let galley = painter.layout_no_wrap(title.to_owned(), font_id.clone(), color);
    // Clip to the full frame vertically (top-left metric reflow, no top/bottom slicing)
    // and to `max_right` horizontally so the fade never overlaps the Edit button.
    let clip =
        Rect::from_min_max(Pos2::new(outer.min.x, outer.min.y), Pos2::new(max_right, outer.max.y))
            .intersect(panel);
    if !clip.is_positive() {
        return;
    }
    let clipped = painter.with_clip_rect(clip);

    if text_pos.x + galley.size().x <= max_right {
        clipped.galley(text_pos, galley, color);
        return;
    }

    let fade_w = (36.0 * zoom).clamp(18.0, 48.0).min(avail_w * 0.55);
    let fade_start_x = (max_right - fade_w).max(text_pos.x);

    let mut job = egui::text::LayoutJob::default();
    job.wrap.max_width = f32::INFINITY;
    let mut solid_end_byte = 0usize;
    let mut started_fade = false;

    for (char_idx, (byte_idx, ch)) in title.char_indices().enumerate() {
        let x0 = text_pos.x + galley.pos_from_cursor(egui::text::CCursor::new(char_idx)).min.x;
        let x1 = text_pos.x + galley.pos_from_cursor(egui::text::CCursor::new(char_idx + 1)).min.x;
        if x0 >= max_right {
            break;
        }
        let mid_x = 0.5 * (x0 + x1);
        let factor = frame_title_right_fade(mid_x, fade_start_x, max_right);
        if !started_fade && factor >= 0.999 {
            solid_end_byte = byte_idx + ch.len_utf8();
            continue;
        }
        if !started_fade {
            if solid_end_byte > 0 {
                job.append(
                    &title[..solid_end_byte],
                    0.0,
                    egui::TextFormat::simple(font_id.clone(), color),
                );
            }
            started_fade = true;
        }
        if factor > 0.01 {
            job.append(
                &title[byte_idx..byte_idx + ch.len_utf8()],
                0.0,
                egui::TextFormat::simple(font_id.clone(), color.gamma_multiply(factor)),
            );
        }
    }
    if !started_fade && solid_end_byte > 0 {
        job.append(&title[..solid_end_byte], 0.0, egui::TextFormat::simple(font_id, color));
    }

    if !job.is_empty() {
        let faded = painter.layout_job(job);
        clipped.galley(text_pos, faded, color);
    }
}

fn parse_group_color(hex: &str) -> Color32 {
    let cleaned = hex.trim().trim_start_matches('#');
    if cleaned.len() == 6
        && let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&cleaned[0..2], 16),
            u8::from_str_radix(&cleaned[2..4], 16),
            u8::from_str_radix(&cleaned[4..6], 16),
        )
    {
        return Color32::from_rgb(r, g, b);
    }
    Color32::from_rgb(59, 130, 246)
}

/// The canvas transform. Node cards, Frames and notes all reach the screen
/// through this one function.
fn graph_to_screen(graph: Rect, canvas: Rect, pan: Vec2, zoom: f32) -> Rect {
    Rect::from_min_size(canvas.min + pan + graph.min.to_vec2() * zoom, graph.size() * zoom)
}

/// Inverse of [`graph_to_screen`] for a point.
fn screen_to_graph(screen: Pos2, canvas: Rect, pan: Vec2, zoom: f32) -> Pos2 {
    ((screen - canvas.min - pan) / zoom).to_pos2()
}

fn node_rect(node: &nodecraft_session::GraphNode, canvas: Rect, pan: Vec2, zoom: f32) -> Rect {
    // Must match graph_rect exactly: card geometry, hit boxes, icons and labels
    // all use this transform. A legacy 24-point offset for (0, 0) nodes shifted
    // only labels/icons and made them look off-centre.
    graph_to_screen(graph_rect(node), canvas, pan, zoom)
}

fn layout_menu_width(ui: &egui::Ui) -> f32 {
    let font = egui::FontId::proportional(13.0);
    let longest = LayoutMode::ALL
        .iter()
        .map(|mode| {
            ui.ctx().fonts_mut(|fonts| {
                fonts
                    .layout_no_wrap(mode.label().to_owned(), font.clone(), egui::Color32::WHITE)
                    .size()
                    .x
            })
        })
        .fold(0.0_f32, f32::max);
    28.0 + longest + 12.0 + 16.0
}

const LAYOUT_MENU_ROW_HEIGHT: f32 = 26.0;
const LAYOUT_MENU_ROW_GAP: f32 = 2.0;
const LAYOUT_MENU_PADDING: f32 = 8.0;

fn layout_menu_height(row_count: usize) -> f32 {
    let rows = row_count as f32;
    let gaps = row_count.saturating_sub(1) as f32;
    rows * LAYOUT_MENU_ROW_HEIGHT + gaps * LAYOUT_MENU_ROW_GAP + LAYOUT_MENU_PADDING * 2.0
}

fn layout_menu_row(
    ui: &mut egui::Ui,
    theme: &crate::theme::CanvasTheme,
    selected: bool,
    label: &str,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), LAYOUT_MENU_ROW_HEIGHT),
        egui::Sense::click(),
    );
    if response.hovered() || response.clicked() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let fill =
        if response.hovered() { theme.color(theme.accent) } else { egui::Color32::TRANSPARENT };
    let text = if response.hovered() { egui::Color32::WHITE } else { theme.color(theme.text) };
    ui.painter().rect_filled(rect, egui::CornerRadius::same(5), fill);
    if selected {
        ui.painter().text(
            egui::pos2(rect.left() + 10.0, rect.center().y),
            egui::Align2::LEFT_CENTER,
            "✓",
            egui::FontId::proportional(13.0),
            text,
        );
    }
    ui.painter().text(
        egui::pos2(rect.left() + 28.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::proportional(13.0),
        text,
    );
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node_at(x: f64, y: f64) -> nodecraft_session::GraphNode {
        nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "n".into(),
            node_type: "primitive".into(),
            values: Default::default(),
            suppressed: false,
            x,
            y,
        }
    }

    fn cable_midpoint(
        document: &GraphDocument,
        panel: Rect,
        pan: Vec2,
        zoom: f32,
    ) -> (Pos2, ConnectionKey, Vec2) {
        let connection = &document.connections[0];
        let from = document.nodes.iter().find(|node| node.id == connection.from).unwrap();
        let to = document.nodes.iter().find(|node| node.id == connection.to).unwrap();
        let from_rect = graph_rect(from);
        let to_rect = graph_rect(to);
        let outputs = node_outputs(from);
        let inputs = node_inputs(to);
        let x0 = port_x(from_rect, port_index(&outputs, &connection.out), outputs.len(), 1.0);
        let x1 = port_x(to_rect, port_index(&inputs, &connection.input), inputs.len(), 1.0);
        let route = crate::routing::route_nodes(
            from_rect,
            to_rect,
            x0,
            from_rect.max.y,
            x1,
            to_rect.min.y,
            1.0,
        );
        let map = |point: Pos2| panel_canvas(panel).min + pan + point.to_vec2() * zoom;
        let (point, derivative) = route.sample(0.5);
        let normal = Vec2::new(-derivative.y, derivative.x).normalized();
        (map(point), ConnectionKey::from_connection(connection), normal)
    }

    #[test]
    fn minimap_view_bounds_follow_the_canvas_pan() {
        let canvas = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(100.0, 200.0));
        let bounds = minimap_view_bounds(canvas, Vec2::new(-10.0, 30.0), 2.0);
        assert_eq!(bounds.width(), 50.0);
        assert_eq!(bounds.height(), 100.0);
        assert_eq!(bounds.min, Pos2::new(5.0, -15.0));
    }

    #[test]
    fn minimap_view_radius_scales_with_the_roi() {
        assert_eq!(minimap_view_radius(Rect::from_min_size(Pos2::ZERO, Vec2::splat(4.0))), 0.0);
        let medium = minimap_view_radius(Rect::from_min_size(Pos2::ZERO, Vec2::splat(20.0)));
        assert!((medium - 3.6).abs() < 1.0e-6);
        assert_eq!(minimap_view_radius(Rect::from_min_size(Pos2::ZERO, Vec2::splat(200.0))), 10.0);
    }

    #[test]
    fn highlighted_edges_follow_the_chain_without_rescanning() {
        let mut document = GraphDocument::new("highlight-chain");
        for (id, x) in [("a", 0.0), ("b", 200.0), ("c", 400.0), ("d", 600.0)] {
            document.nodes.push(nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: id.into(),
                node_type: "translate".into(),
                values: Default::default(),
                suppressed: false,
                x,
                y: 0.0,
            });
        }
        for (from, to) in [("a", "b"), ("b", "c"), ("c", "d")] {
            document.connections.push(nodecraft_session::GraphConnection {
                from: from.into(),
                to: to.into(),
                input: "shape".into(),
                out: "shape".into(),
            });
        }
        let selected = HashSet::from(["b".to_owned()]);
        assert_eq!(highlighted_edges(&document, &selected), HashSet::from([0, 1, 2]));
        assert!(highlighted_edges(&document, &HashSet::new()).is_empty());
    }

    #[test]
    fn selected_and_directly_connected_cables_sort_last() {
        let mut document = GraphDocument::new("cable-layering");
        for (id, x) in [("a", 0.0), ("b", 200.0), ("c", 400.0), ("d", 600.0)] {
            document.nodes.push(nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: id.into(),
                node_type: "translate".into(),
                values: Default::default(),
                suppressed: false,
                x,
                y: 0.0,
            });
        }
        for (from, to) in [("a", "b"), ("b", "c"), ("c", "d")] {
            document.connections.push(nodecraft_session::GraphConnection {
                from: from.into(),
                to: to.into(),
                input: "shape".into(),
                out: "shape".into(),
            });
        }
        let mut selected = HashSet::from(["b".to_owned()]);
        let ordered =
            ordered_cable_connections(&document, &selected, &HashSet::new(), TraceState::default());
        assert_eq!(
            ordered
                .iter()
                .map(|&index| document.connections[index].from.as_str())
                .collect::<Vec<_>>(),
            ["c", "a", "b"]
        );

        selected.clear();
        let selected_cable =
            HashSet::from([ConnectionKey::from_connection(&document.connections[2])]);
        let ordered =
            ordered_cable_connections(&document, &selected, &selected_cable, TraceState::default());
        assert_eq!(ordered.last().map(|&index| document.connections[index].to.as_str()), Some("d"));
    }

    #[test]
    fn cable_instances_are_built_from_connection_endpoints() {
        let mut document = GraphDocument::new("cables");
        document.nodes = vec![
            nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: "a".into(),
                node_type: "primitive".into(),
                values: Default::default(),
                suppressed: false,
                x: 20.0,
                y: 30.0,
            },
            nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: "b".into(),
                node_type: "translate".into(),
                values: Default::default(),
                suppressed: false,
                x: 320.0,
                y: 430.0,
            },
        ];
        document.connections = vec![nodecraft_session::GraphConnection {
            from: "a".into(),
            to: "b".into(),
            input: "shape".into(),
            out: "shape".into(),
        }];
        let cables = build_cables(
            &document,
            &HashSet::new(),
            &HashSet::new(),
            &crate::theme::CanvasTheme::default(),
        );
        assert_eq!(cables.len(), 1);
        let count = cables[0].params[2] as usize;
        let point = |index: usize| -> [f32; 2] {
            let packed = cables[0].points[index / 2];
            if index % 2 == 0 { [packed[0], packed[1]] } else { [packed[2], packed[3]] }
        };
        let start = point(0);
        let end = point(count * 3);
        assert!(start[0] < end[0]);
        assert!(start[1] < end[1]);
        assert_eq!(cables[0].params[0], 7.0);
    }

    #[test]
    fn upward_cable_instances_carry_the_wrap_and_clear_the_cards() {
        let mut document = GraphDocument::new("cable-wrap");
        let bottom = nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "bottom".into(),
            node_type: "primitive".into(),
            values: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 300.0,
        };
        let top = nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "top".into(),
            node_type: "translate".into(),
            values: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        document.nodes = vec![bottom.clone(), top.clone()];
        document.connections = vec![nodecraft_session::GraphConnection {
            from: "bottom".into(),
            to: "top".into(),
            input: "shape".into(),
            out: "shape".into(),
        }];
        let cables = build_cables(
            &document,
            &HashSet::new(),
            &HashSet::new(),
            &crate::theme::CanvasTheme::default(),
        );
        assert_eq!(cables.len(), 1);
        let cable = cables[0];
        // Match whatever the shared routing function chose for this geometry:
        // the GPU instance must carry exactly that path.
        let from = graph_rect(&document.nodes[0]);
        let to = graph_rect(&document.nodes[1]);
        let outputs = node_outputs(&document.nodes[0]);
        let inputs = node_inputs(&document.nodes[1]);
        let x0 = port_x(from, port_index(&outputs, "shape"), outputs.len(), 1.0);
        let x1 = port_x(to, port_index(&inputs, "shape"), inputs.len(), 1.0);
        let expected = crate::routing::route_nodes(from, to, x0, from.max.y, x1, to.min.y, 1.0);
        assert_eq!(cable.params[2], expected.count as f32);
        let point = |index: usize| -> [f32; 2] {
            let packed = cable.points[index / 2];
            if index % 2 == 0 { [packed[0], packed[1]] } else { [packed[2], packed[3]] }
        };
        // Ports leave and enter vertically.
        assert!((point(1)[0] - point(0)[0]).abs() < 1.0e-3);
        assert!((point(24)[0] - point(23)[0]).abs() < 1.0e-3);

        // Ports leave and enter close to vertical regardless of the chosen shape.
        let start = point(0);
        let second = point(1);
        assert!((second[0] - start[0]).abs() < 1.0e-3);
    }

    #[test]
    fn cable_routing_style_changes_built_cables() {
        let mut document = GraphDocument::new("routing-style");
        let bottom = nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "bottom".into(),
            node_type: "primitive".into(),
            values: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 300.0,
        };
        let top = nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "top".into(),
            node_type: "translate".into(),
            values: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        document.nodes = vec![bottom, top];
        document.connections = vec![nodecraft_session::GraphConnection {
            from: "bottom".into(),
            to: "top".into(),
            input: "shape".into(),
            out: "shape".into(),
        }];
        let theme = crate::theme::CanvasTheme::default();
        let j = build_cables_for(
            CableRouting::J,
            &document,
            &HashSet::new(),
            &HashSet::new(),
            &theme,
            TraceState::default(),
        );
        let bezier = build_cables_for(
            CableRouting::Bezier,
            &document,
            &HashSet::new(),
            &HashSet::new(),
            &theme,
            TraceState::default(),
        );
        assert_eq!(j[0].params[2], 8.0);
        assert_eq!(bezier[0].params[2], 1.0);
    }

    #[test]
    fn cable_width_and_outline_width_come_from_theme() {
        let mut document = GraphDocument::new("cable-width");
        document.nodes = vec![
            nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: "a".into(),
                node_type: "primitive".into(),
                values: Default::default(),
                suppressed: false,
                x: 20.0,
                y: 30.0,
            },
            nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: "b".into(),
                node_type: "translate".into(),
                values: Default::default(),
                suppressed: false,
                x: 320.0,
                y: 430.0,
            },
        ];
        document.connections = vec![nodecraft_session::GraphConnection {
            from: "a".into(),
            to: "b".into(),
            input: "shape".into(),
            out: "shape".into(),
        }];
        let mut theme = crate::theme::CanvasTheme::default();
        theme.cable_width = 24.0;
        theme.cable_outline_width = 6.0;
        let cables = build_cables(&document, &HashSet::new(), &HashSet::new(), &theme);
        assert_eq!(cables[0].params[0], 30.0);
        assert!((cables[0].params[1] - 0.8).abs() < f32::EPSILON);
    }

    #[test]
    fn cable_alpha_comes_from_theme() {
        let mut document = GraphDocument::new("cable-alpha");
        document.nodes = vec![
            nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: "a".into(),
                node_type: "primitive".into(),
                values: Default::default(),
                suppressed: false,
                x: 20.0,
                y: 30.0,
            },
            nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: "b".into(),
                node_type: "translate".into(),
                values: Default::default(),
                suppressed: false,
                x: 320.0,
                y: 430.0,
            },
        ];
        document.connections = vec![nodecraft_session::GraphConnection {
            from: "a".into(),
            to: "b".into(),
            input: "shape".into(),
            out: "shape".into(),
        }];
        let mut theme = crate::theme::CanvasTheme::default();
        theme.cable = [10, 20, 30, 77];
        let cables = build_cables(&document, &HashSet::new(), &HashSet::new(), &theme);
        assert!((cables[0].core[0] - 10.0 / 255.0).abs() < f32::EPSILON);
        assert!((cables[0].core[1] - 20.0 / 255.0).abs() < f32::EPSILON);
        assert!((cables[0].core[2] - 30.0 / 255.0).abs() < f32::EPSILON);
        assert!((cables[0].core[3] - 77.0 / 255.0).abs() < f32::EPSILON);
    }

    #[test]
    fn left_tool_dock_offsets_the_floating_panel() {
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0));
        let mut editor = NodeEditor::default();
        let docked = editor.panel_rect(viewport);
        editor.set_left_dock_width(52.0);
        let shifted = editor.panel_rect(viewport);
        assert_eq!(shifted.min.x, docked.min.x + 52.0);
        assert_eq!(shifted.min.y, docked.min.y);
        assert_eq!(shifted.height(), docked.height());
    }

    #[test]
    #[ignore = "performance baseline; run with --ignored --nocapture"]
    fn baseline_canvas_frame_scaling() {
        use std::time::Instant;

        fn document(n: usize) -> GraphDocument {
            let mut document = GraphDocument::new("baseline-frame");
            let columns = (n as f64).sqrt().ceil() as usize;
            for index in 0..n {
                document.nodes.push(nodecraft_session::GraphNode {
                    expressions: Default::default(),
                    id: format!("n{index}"),
                    node_type: "translate".into(),
                    values: Default::default(),
                    suppressed: false,
                    x: (index % columns) as f64 * 220.0,
                    y: (index / columns) as f64 * 150.0,
                });
                if index > 0 {
                    document.connections.push(nodecraft_session::GraphConnection {
                        from: format!("n{}", index - 1),
                        to: format!("n{index}"),
                        input: "shape".into(),
                        out: "shape".into(),
                    });
                }
            }
            document
        }

        for n in [100usize, 1_000, 5_000, 10_000, 100_000] {
            let document = document(n);
            let context = egui::Context::default();
            let mut editor = NodeEditor::default();
            editor.set_gpu_ready_for_test(true);
            editor.set_theme(crate::theme::CanvasTheme::default());
            let mut input = egui::RawInput::default();
            input.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0)));
            let selected = HashSet::new();
            let selected_connections = HashSet::new();
            let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0));
            // Warm up layout and the cached geometry.
            for _ in 0..2 {
                let _ = context.run_ui(input.clone(), |ui| {
                    editor.show(
                        ui.ctx(),
                        viewport,
                        &document,
                        &selected,
                        &selected_connections,
                        None,
                        None,
                    );
                });
            }
            let mut total = 0.0;
            let frames = 4;
            for _ in 0..frames {
                let start = Instant::now();
                let _ = context.run_ui(input.clone(), |ui| {
                    editor.show(
                        ui.ctx(),
                        viewport,
                        &document,
                        &selected,
                        &selected_connections,
                        None,
                        None,
                    );
                });
                total += start.elapsed().as_secs_f64() * 1000.0;
            }
            println!("frame nodes={n:>6} avg_cpu_ms={:>8.2}", total / f64::from(frames));
        }
    }

    #[test]
    #[ignore = "performance baseline; run with --ignored --nocapture"]
    fn baseline_cable_hit_scaling() {
        use std::time::Instant;
        for n in [100usize, 1_000, 5_000, 10_000] {
            let mut document = GraphDocument::new("hit-baseline");
            let columns = (n as f64).sqrt().ceil() as usize;
            for index in 0..n {
                document.nodes.push(nodecraft_session::GraphNode {
                    expressions: Default::default(),
                    id: format!("n{index}"),
                    node_type: "translate".into(),
                    values: Default::default(),
                    suppressed: false,
                    x: (index % columns) as f64 * 220.0,
                    y: (index / columns) as f64 * 160.0,
                });
                if index > 0 {
                    document.connections.push(nodecraft_session::GraphConnection {
                        from: format!("n{}", index - 1),
                        to: format!("n{index}"),
                        input: "shape".into(),
                        out: "shape".into(),
                    });
                }
            }
            let panel = Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0));
            let pointer = panel.center();
            let _ = cable_hit(&document, panel, Vec2::ZERO, 1.0, pointer);
            let samples = 20;
            let start = Instant::now();
            for _ in 0..samples {
                let _ = cable_hit(&document, panel, Vec2::ZERO, 1.0, pointer);
            }
            let hit_ms = start.elapsed().as_secs_f64() * 1000.0 / samples as f64;
            let node_lookup: HashMap<&str, &nodecraft_session::GraphNode> =
                document.nodes.iter().map(|node| (node.id.as_str(), node)).collect();
            let start = Instant::now();
            for _ in 0..samples {
                for connection in &document.connections {
                    let from = node_lookup[connection.from.as_str()];
                    let to = node_lookup[connection.to.as_str()];
                    let from_rect = graph_rect(from);
                    let to_rect = graph_rect(to);
                    let outputs = node_outputs(from);
                    let inputs = node_inputs(to);
                    let x0 = port_x(from_rect, port_index(&outputs, "shape"), outputs.len(), 1.0);
                    let x1 = port_x(to_rect, port_index(&inputs, "shape"), inputs.len(), 1.0);
                    let _ = crate::routing::route_nodes_for(
                        CableRouting::J,
                        from_rect,
                        to_rect,
                        x0,
                        from_rect.max.y,
                        x1,
                        to_rect.min.y,
                        1.0,
                    )
                    .polyline(64);
                }
            }
            let route_ms = start.elapsed().as_secs_f64() * 1000.0 / samples as f64;
            println!(
                "hit nodes={n:>6} avg_ms={hit_ms:8.3} route_polyline_ms={route_ms:8.3} cables={}",
                document.connections.len()
            );
        }
    }

    #[test]
    #[ignore = "performance baseline; run with --ignored --nocapture"]
    fn baseline_activity_glow_scaling() {
        use std::time::Instant;
        fn document(n: usize) -> GraphDocument {
            let mut document = GraphDocument::new("activity-baseline");
            let columns = (n as f64).sqrt().ceil() as usize;
            for index in 0..n {
                document.nodes.push(nodecraft_session::GraphNode {
                    expressions: Default::default(),
                    id: format!("n{index}"),
                    node_type: "translate".into(),
                    values: Default::default(),
                    suppressed: false,
                    x: (index % columns) as f64 * 220.0,
                    y: (index / columns) as f64 * 150.0,
                });
            }
            document
        }
        let document = document(5_000);
        let context = egui::Context::default();
        let mut editor = NodeEditor::default();
        editor.set_gpu_ready_for_test(true);
        editor.set_theme(crate::theme::CanvasTheme::default());
        for node in &document.nodes {
            editor.activity_started(&node.id);
        }
        let mut input = egui::RawInput::default();
        input.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0)));
        let selected = HashSet::new();
        let selected_connections = HashSet::new();
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0));
        for _ in 0..2 {
            let mut output = context.run_ui(input.clone(), |ui| {
                editor.show(
                    ui.ctx(),
                    viewport,
                    &document,
                    &selected,
                    &selected_connections,
                    None,
                    None,
                );
            });
            output.textures_delta.clear();
        }
        let start = Instant::now();
        let mut output = context.run_ui(input.clone(), |ui| {
            editor.show(
                ui.ctx(),
                viewport,
                &document,
                &selected,
                &selected_connections,
                None,
                None,
            );
        });
        output.textures_delta.clear();
        let with_activity = start.elapsed().as_secs_f64() * 1000.0;
        editor.clear_activity();
        for _ in 0..2 {
            let mut output = context.run_ui(input.clone(), |ui| {
                editor.show(
                    ui.ctx(),
                    viewport,
                    &document,
                    &selected,
                    &selected_connections,
                    None,
                    None,
                );
            });
            output.textures_delta.clear();
        }
        let start = Instant::now();
        let mut output = context.run_ui(input.clone(), |ui| {
            editor.show(
                ui.ctx(),
                viewport,
                &document,
                &selected,
                &selected_connections,
                None,
                None,
            );
        });
        output.textures_delta.clear();
        println!(
            "activity glow nodes=5000 with={with_activity:.2}ms without={:.2}ms",
            start.elapsed().as_secs_f64() * 1000.0
        );
    }

    #[test]
    fn geometry_key_invalidates_when_math_inputs_change() {
        let mut document = GraphDocument::new("math-key-ports");
        document.nodes.push(nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "m".into(),
            node_type: "math".into(),
            values: serde_json::json!({ "expression": "a + b", "inputs": ["a", "b"] }),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        let selected = HashSet::new();
        let connections = HashSet::new();
        let z_order = vec!["m".into()];
        let theme = crate::theme::CanvasTheme::default();
        let before = geometry_key(&document, &selected, &connections, &z_order, None, &theme);

        document.nodes[0].values = serde_json::json!({
            "expression": "a + b + c + d",
            "inputs": ["a", "b", "c", "d"],
        });
        let after = geometry_key(&document, &selected, &connections, &z_order, None, &theme);
        assert_ne!(before, after, "changing math inputs must invalidate the cached card geometry");
    }

    #[test]
    fn cable_geometry_key_includes_port_names() {
        let mut document = GraphDocument::new("key-ports");
        document.nodes.push(nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "a".into(),
            node_type: "translate".into(),
            values: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        document.nodes.push(nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "b".into(),
            node_type: "translate".into(),
            values: Default::default(),
            suppressed: false,
            x: 200.0,
            y: 0.0,
        });
        let selected = HashSet::new();
        let connections = HashSet::new();
        let z_order = vec!["a".into(), "b".into()];
        document.connections.push(nodecraft_session::GraphConnection {
            from: "a".into(),
            to: "b".into(),
            input: "shape".into(),
            out: "shape".into(),
        });
        let first = geometry_key(
            &document,
            &selected,
            &connections,
            &z_order,
            None,
            &crate::theme::CanvasTheme::default(),
        );
        document.connections[0].input = "other".into();
        let second = geometry_key(
            &document,
            &selected,
            &connections,
            &z_order,
            None,
            &crate::theme::CanvasTheme::default(),
        );
        assert_ne!(first, second);
    }

    #[test]
    fn theme_change_rekeys_canvas_geometry() {
        let document = GraphDocument::new("key-theme");
        let selected = HashSet::new();
        let connections = HashSet::new();
        let z_order = Vec::new();
        let theme = crate::theme::CanvasTheme::default();
        let first = geometry_key(&document, &selected, &connections, &z_order, None, &theme);
        let mut changed = theme;
        changed.card = [1, 2, 3, 4];
        let second = geometry_key(&document, &selected, &connections, &z_order, None, &changed);
        assert_ne!(first, second);
    }

    #[test]
    #[ignore = "performance baseline; run with --ignored --nocapture"]
    fn baseline_canvas_scaling() {
        use std::time::Instant;

        fn document(n: usize) -> GraphDocument {
            let mut document = GraphDocument::new("baseline");
            let columns = (n as f64).sqrt().ceil() as usize;
            for index in 0..n {
                document.nodes.push(nodecraft_session::GraphNode {
                    expressions: Default::default(),
                    id: format!("n{index}"),
                    node_type: "translate".into(),
                    values: Default::default(),
                    suppressed: false,
                    x: (index % columns) as f64 * 220.0,
                    y: (index / columns) as f64 * 150.0,
                });
                if index > 0 {
                    document.connections.push(nodecraft_session::GraphConnection {
                        from: format!("n{}", index - 1),
                        to: format!("n{index}"),
                        input: "shape".into(),
                        out: "shape".into(),
                    });
                }
            }
            document
        }

        let theme = crate::theme::CanvasTheme::default();
        let selected = HashSet::new();
        let connections = HashSet::new();
        for n in [100usize, 1_000, 5_000, 10_000, 100_000] {
            let document = document(n);
            let z_order: Vec<String> = document.nodes.iter().map(|node| node.id.clone()).collect();
            let start = Instant::now();
            let key = geometry_key(
                &document,
                &selected,
                &connections,
                &z_order,
                None,
                &crate::theme::CanvasTheme::default(),
            );
            let key_ms = start.elapsed().as_secs_f64() * 1000.0;

            let start = Instant::now();
            let geometry = build_geometry(
                &document,
                &selected,
                &z_order,
                None,
                &theme,
                &HashMap::new(),
                TraceState::default(),
            );
            let geometry_ms = start.elapsed().as_secs_f64() * 1000.0;

            let start = Instant::now();
            let shapes = build_shape_instances(
                &document,
                &selected,
                &z_order,
                None,
                &theme,
                &HashMap::new(),
                TraceState::default(),
            );
            let shapes_ms = start.elapsed().as_secs_f64() * 1000.0;

            let start = Instant::now();
            let cables = build_cables(&document, &selected, &connections, &theme);
            let cables_ms = start.elapsed().as_secs_f64() * 1000.0;

            let start = Instant::now();
            let visible: Vec<&nodecraft_session::GraphNode> = document.nodes.iter().collect();
            let _occlusion = occlusion_map(
                &visible,
                &z_order,
                &HashMap::new(),
                Rect::from_min_size(Pos2::ZERO, Vec2::new(1400.0, 900.0)),
                Vec2::ZERO,
                1.0,
            );
            let occlusion_ms = start.elapsed().as_secs_f64() * 1000.0;

            println!(
                "nodes={n:>6} key_ms={key_ms:>7.2} geometry_ms={geometry_ms:>9.2} shapes_ms={shapes_ms:>7.2} shape_count={:>8} cables_ms={cables_ms:>7.2} occlusion_ms={occlusion_ms:>9.2} verts={:>9} indices={:>9} cables={} key={key:x}",
                shapes.len(),
                geometry.vertices.len(),
                geometry.indices.len(),
                cables.len(),
            );
        }
    }

    #[test]
    fn drag_autoscroll_ramps_at_the_canvas_edges() {
        let canvas = Rect::from_min_max(Pos2::new(100.0, 100.0), Pos2::new(900.0, 700.0));
        assert_eq!(drag_autoscroll(canvas, Pos2::new(500.0, 400.0)), Vec2::ZERO);
        let right = drag_autoscroll(canvas, Pos2::new(899.0, 400.0));
        assert!(right.x > 0.0 && right.y == 0.0);
        let far_right = drag_autoscroll(canvas, Pos2::new(1_000.0, 400.0));
        assert!(far_right.x > right.x);
        assert!(far_right.x <= AUTOSCROLL_MAX + 0.001);
        let left = drag_autoscroll(canvas, Pos2::new(101.0, 400.0));
        assert!(left.x < 0.0);
        let top = drag_autoscroll(canvas, Pos2::new(500.0, 101.0));
        assert!(top.y < 0.0);
        let bottom = drag_autoscroll(canvas, Pos2::new(500.0, 699.0));
        assert!(bottom.y > 0.0);
    }

    #[test]
    fn activity_hold_is_clamped_to_one_frame_through_160ms() {
        let mut editor = NodeEditor::default();
        editor.set_activity_timings(40, 5, 40);
        assert_eq!(editor.activity_hold, Duration::from_millis(16));
        editor.set_activity_timings(40, 500, 40);
        assert_eq!(editor.activity_hold, Duration::from_millis(160));
        editor.set_activity_timings(40, 80, 40);
        assert_eq!(editor.activity_hold, Duration::from_millis(80));
    }

    #[test]
    fn glow_envelope_fades_up_holds_and_fades_down() {
        assert!((glow_strength(Duration::ZERO) - 0.0).abs() < 1e-6);
        assert!((glow_strength(Duration::from_millis(20)) - 0.5).abs() < 1e-6);
        assert!((glow_strength(Duration::from_millis(40)) - 1.0).abs() < 1e-6);
        assert!((glow_strength(Duration::from_millis(300)) - 1.0).abs() < 1e-6);
        assert!((glow_strength(Duration::from_millis(540)) - 1.0).abs() < 1e-6);
        assert!((glow_strength(Duration::from_millis(560)) - 0.5).abs() < 1e-6);
        assert!((glow_strength(Duration::from_millis(580)) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn activity_glow_only_fades_down_after_the_end_signal() {
        let started = Instant::now();
        let fade_in = Duration::from_millis(40);
        let hold = Duration::from_millis(500);
        let fade_out = Duration::from_millis(40);
        let strength = |ended, now| activity_strength(started, ended, now, fade_in, hold, fade_out);
        assert!(strength(None, started) < 0.01);
        assert!((strength(None, started + Duration::from_millis(40)) - 1.0).abs() < 1e-6);
        assert!((strength(None, started + Duration::from_secs(5)) - 1.0).abs() < 1e-6);

        // A fast node still holds for 500 ms after start before fading.
        let ended = started + Duration::from_millis(5);
        assert!((strength(Some(ended), ended) - 1.0).abs() < 1e-6);
        assert!((strength(Some(ended), started + Duration::from_millis(499)) - 1.0).abs() < 1e-6);
        assert!((strength(Some(ended), started + Duration::from_millis(520)) - 0.5).abs() < 1e-6);
        assert!(strength(Some(ended), started + Duration::from_millis(540)) < 0.01);

        // A slow node starts fading when its end signal arrives.
        let ended = started + Duration::from_secs(2);
        assert!((strength(Some(ended), ended) - 1.0).abs() < 1e-6);
        assert!((strength(Some(ended), ended + Duration::from_millis(20)) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn glow_keeps_a_minimum_screen_size_when_zoomed_out() {
        assert!((glow_radius(1.0) - 24.0).abs() < 1e-6);
        let far = glow_radius(0.02);
        assert!(far * 0.02 >= 18.0 - 1e-6, "screen radius {}", far * 0.02);
        assert!(glow_radius(0.02) > glow_radius(1.0));
    }

    #[test]
    fn glow_instances_store_the_card_and_uniform_radius() {
        let rect = Rect::from_min_size(Pos2::new(40.0, 60.0), Vec2::new(220.0, 104.0));
        let mut glows = Vec::new();
        shape_glow(&mut glows, rect, [0.2, 0.4, 0.9, 1.0], 2.0, 0.5, 1.0, None);
        assert_eq!(glows.len(), 1);
        let glow = &glows[0];
        assert_eq!(glow.kind, 2.0);
        // The shader expands by glow_radius from the uniform, so the instance
        // stays the card rect at every zoom.
        assert_eq!(glow.size, [rect.width(), rect.height()]);
        assert!((glow.center[0] - rect.center().x).abs() < 1e-6);
        assert!((glow.center[1] - rect.center().y).abs() < 1e-6);
        assert!((glow.stroke[3] - 0.5).abs() < 1e-6);
        assert!((glow.stroke[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn glow_activity_bytes_carry_timestamps_not_per_frame_intensity() {
        let rect = Rect::from_min_size(Pos2::new(40.0, 60.0), Vec2::new(220.0, 104.0));
        let mut glows = Vec::new();
        shape_glow(&mut glows, rect, [0.2, 0.4, 0.9, 1.0], 3.0, 1.0, 1.0, Some((125.0, -1.0)));
        let glow = &glows[0];
        assert_eq!(glow.stroke[0], 125.0, "start timestamp");
        assert_eq!(glow.stroke[1], -1.0, "still-running sentinel");
        assert_eq!(glow.stroke[3], 1.0, "static intensity");
    }

    #[test]
    fn group_rect_encompasses_members_using_shared_node_transform() {
        let mut doc = GraphDocument::new("groups");
        let mut a = node_of("solid", serde_json::json!({}));
        a.id = "a".into();
        doc.nodes.push(a);
        let mut b = node_of("solid", serde_json::json!({}));
        b.id = "b".into();
        b.x = 240.0;
        b.y = 140.0;
        doc.nodes.push(b);
        let group = nodecraft_session::NodeGroup {
            id: "g1".into(),
            name: "Hub".into(),
            color: "#3b82f6".into(),
            nodes: vec!["a".into(), "b".into()],
            notes: Vec::new(),
            x: 0.0,
            y: 0.0,
            width: 200.0,
            height: 150.0,
        };
        doc.groups.push(group.clone());
        let canvas = Rect::from_min_size(Pos2::new(40.0, 60.0), Vec2::new(800.0, 600.0));
        let pan = Vec2::new(25.0, -15.0);
        let zoom = 1.5;
        let (outer, header) = group_rect(&group, &doc, canvas, pan, zoom);
        let ra = node_bounds(&doc.nodes[0], canvas, pan, zoom);
        let rb = node_bounds(&doc.nodes[1], canvas, pan, zoom);
        assert!(outer.contains_rect(ra));
        assert!(outer.contains_rect(rb));
        assert!((ra.min.x - outer.min.x - GROUP_PAD_X * zoom).abs() < 1e-3);
        assert!((outer.max.x - rb.max.x - GROUP_PAD_X * zoom).abs() < 1e-3);
        assert!((header.height() - GROUP_HEADER_HEIGHT * zoom).abs() < 1e-3);
        assert!((header.max.y + GROUP_PAD_TOP * zoom - ra.min.y).abs() < 1e-3);
    }

    #[test]
    fn frame_entry_and_exit_use_full_node_bounds_not_center() {
        let frame = [0.0, 0.0, 200.0, 150.0];
        let mut wide = node_of("axis", serde_json::json!({}));
        wide.x = 200.0 + f64::from(NODE_LEFT_PADDING) - 5.0;
        wide.y = 20.0;
        let bounds = node_bounds(&wide, Rect::ZERO, Vec2::ZERO, 1.0);
        // Center is well outside the frame, yet the node's left edge overlaps it -> enters.
        assert!(bounds.center().x > frame[2]);
        assert_eq!(rect_distance_outside_rect(bounds, frame), 0.0);

        // Moving the node so its left edge clears the frame by GROUP_DETACH_DISTANCE + 1 -> exits.
        let outside = bounds.translate(Vec2::new(5.0 + GROUP_DETACH_DISTANCE + 1.0, 0.0));
        assert!(rect_distance_outside_rect(outside, frame) > GROUP_DETACH_DISTANCE);
        // Just inside the detach threshold -> still attached.
        let still_close = bounds.translate(Vec2::new(5.0 + GROUP_DETACH_DISTANCE - 1.0, 0.0));
        assert!(rect_distance_outside_rect(still_close, frame) < GROUP_DETACH_DISTANCE);
    }

    #[test]
    fn multi_selection_joins_and_leaves_frame_via_union_bounding_box() {
        let mut doc = GraphDocument::new("multi-sel");
        let mut top = node_of("translate", serde_json::json!({}));
        top.id = "top".into();
        top.x = 20.0;
        top.y = 140.0; // overlaps frame [0, 0, 220, 200]
        let mut bottom = node_of("look", serde_json::json!({}));
        bottom.id = "bottom".into();
        bottom.x = 20.0;
        bottom.y = 260.0; // below frame on its own
        doc.nodes.push(top);
        doc.nodes.push(bottom);

        let frame = [0.0, 0.0, 220.0, 200.0];
        let positions =
            (vec![("top".into(), 20.0, 140.0), ("bottom".into(), 20.0, 260.0)], Vec::new());
        let sel_box = selection_world_bounds(&doc, &positions).expect("selection bounds");
        // Union box spans both nodes and touches the frame -> whole selection enters together.
        assert_eq!(rect_distance_outside_rect(sel_box, frame), 0.0);
        // Dragging both down until the top of the union box clears the frame by > GROUP_DETACH_DISTANCE -> whole selection leaves together.
        let far_positions = vec![
            ("top".into(), 20.0, f64::from(frame[3] + GROUP_DETACH_DISTANCE + 2.0)),
            ("bottom".into(), 20.0, f64::from(frame[3] + GROUP_DETACH_DISTANCE + 122.0)),
        ];
        let far_positions = (far_positions, Vec::new());
        let far_box = selection_world_bounds(&doc, &far_positions).expect("far bounds");
        assert!(rect_distance_outside_rect(far_box, frame) > GROUP_DETACH_DISTANCE);
    }

    #[test]
    fn nested_frames_paint_children_in_front_and_pad_parent_header_above_child() {
        let mut doc = GraphDocument::new("nested-frames");
        for (id, x, y) in [("a", 0.0, 0.0), ("b", 220.0, 120.0), ("c", 420.0, 260.0)] {
            let mut n = node_of("solid", serde_json::json!({}));
            n.id = id.into();
            n.x = x;
            n.y = y;
            doc.nodes.push(n);
        }
        // Deliberately insert deepest child first and outermost parent last to verify
        // paint order is driven by nesting depth rather than Vec insertion order.
        let leaf = nodecraft_session::NodeGroup {
            id: "leaf".into(),
            name: "Group 5".into(),
            color: "#7c3aed".into(),
            nodes: vec!["a".into()],
            notes: Vec::new(),
            x: 0.0,
            y: 0.0,
            width: 200.0,
            height: 150.0,
        };
        let mid = nodecraft_session::NodeGroup {
            id: "mid".into(),
            name: "Sub Assembly".into(),
            color: "#2563eb".into(),
            nodes: vec!["a".into(), "b".into()],
            notes: Vec::new(),
            x: 0.0,
            y: 0.0,
            width: 200.0,
            height: 150.0,
        };
        let root = nodecraft_session::NodeGroup {
            id: "root".into(),
            name: "Spinner Cone".into(),
            color: "#475569".into(),
            nodes: vec!["a".into(), "b".into(), "c".into()],
            notes: Vec::new(),
            x: 0.0,
            y: 0.0,
            width: 200.0,
            height: 150.0,
        };
        doc.groups.push(leaf.clone());
        doc.groups.push(mid.clone());
        doc.groups.push(root.clone());

        // Paint order must be outermost parent first (back) -> deepest child last (front).
        let paint_ids: Vec<&str> =
            groups_in_paint_order(&doc).iter().map(|g| g.id.as_str()).collect();
        assert_eq!(paint_ids, vec!["root", "mid", "leaf"]);

        let canvas = Rect::from_min_size(Pos2::new(20.0, 30.0), Vec2::new(1000.0, 800.0));
        let pan = Vec2::new(10.0, 15.0);
        let zoom = 1.25;
        let (root_outer, root_header) = group_rect(&root, &doc, canvas, pan, zoom);
        let (mid_outer, mid_header) = group_rect(&mid, &doc, canvas, pan, zoom);
        let (leaf_outer, leaf_header) = group_rect(&leaf, &doc, canvas, pan, zoom);

        // Each parent must strictly enclose its child with full header + padding clearance
        // so headers and titles can never overlap.
        assert!(root_outer.contains_rect(mid_outer));
        assert!(mid_outer.contains_rect(leaf_outer));
        assert!(!root_header.intersects(mid_outer));
        assert!(!mid_header.intersects(leaf_outer));
        assert!(!root_header.intersects(mid_header));
        assert!(!mid_header.intersects(leaf_header));
        assert!((mid_outer.min.y - root_header.max.y - GROUP_PAD_TOP * zoom).abs() < 1e-3);
        assert!((leaf_outer.min.y - mid_header.max.y - GROUP_PAD_TOP * zoom).abs() < 1e-3);
        assert!((mid_outer.min.x - root_outer.min.x - GROUP_PAD_X * zoom).abs() < 1e-3);
        assert!((leaf_outer.min.x - mid_outer.min.x - GROUP_PAD_X * zoom).abs() < 1e-3);
    }

    #[test]
    fn separate_overlapping_frames_clears_wide_multiport_nodes() {
        let mut doc = GraphDocument::new("frame-overlap");
        let mut hole = node_of("hole", serde_json::json!({ "style": "counterbore" }));
        hole.id = "hub_bolts".into();
        hole.x = 380.0;
        hole.y = 360.0;
        let mut blade = node_of("sweep", serde_json::json!({}));
        blade.id = "blade_sweep".into();
        blade.x = 580.0;
        blade.y = 360.0;
        doc.nodes.push(hole);
        doc.nodes.push(blade);
        doc.groups.push(nodecraft_session::NodeGroup {
            id: "f-hub".into(),
            name: "Hub & Bolt Flange".into(),
            color: "#3b82f6".into(),
            nodes: vec!["hub_bolts".into()],
            notes: Vec::new(),
            x: 0.0,
            y: 0.0,
            width: 200.0,
            height: 150.0,
        });
        doc.groups.push(nodecraft_session::NodeGroup {
            id: "f-blades".into(),
            name: "Main Impeller Blades".into(),
            color: "#0ea5e9".into(),
            nodes: vec!["blade_sweep".into()],
            notes: Vec::new(),
            x: 0.0,
            y: 0.0,
            width: 200.0,
            height: 150.0,
        });

        // Initially the wide `hole` card makes `f-hub` overlap `f-blades`.
        let before_hub = group_world_bounds(&doc.groups[0], &doc);
        let before_blades = group_world_bounds(&doc.groups[1], &doc);
        assert!(before_hub[2] > before_blades[0], "fixture should overlap before separation");

        let mut positions: HashMap<String, (f64, f64)> =
            doc.nodes.iter().map(|n| (n.id.clone(), (n.x, n.y))).collect();
        let notes = separate_overlapping_frames(&doc, &mut positions);
        assert!(notes.is_empty());
        for node in &mut doc.nodes {
            let (x, y) = positions[&node.id];
            node.x = x;
            node.y = y;
        }
        let after_hub = group_world_bounds(&doc.groups[0], &doc);
        let after_blades = group_world_bounds(&doc.groups[1], &doc);
        assert!(
            after_blades[0] >= after_hub[2] + GROUP_GAP - 1.0
                || after_blades[1] >= after_hub[3] + GROUP_GAP - 1.0,
            "frames must be separated by at least GROUP_GAP: hub={after_hub:?} blades={after_blades:?}"
        );
    }

    #[test]
    fn card_labels_icons_and_hit_tests_share_one_transform() {
        use notes::{NoteHit, lasso_notes, note_bounds, note_rect};

        let canvas = Rect::from_min_size(Pos2::new(17.0, 29.0), Vec2::new(640.0, 480.0));
        let pan = Vec2::new(3.5, -7.25);
        let zoom = 1.75;
        for (x, y) in [(0.0, 0.0), (123.5, 45.25), (-40.0, 200.0)] {
            let node = node_at(x, y);
            let graph = graph_rect(&node);
            let screen = node_rect(&node, canvas, pan, zoom);
            let expected = Rect::from_min_size(
                canvas.min + pan + graph.min.to_vec2() * zoom,
                graph.size() * zoom,
            );
            assert_eq!(screen, expected, "transform mismatch at ({x}, {y})");
        }

        let close = |a: Pos2, b: Pos2| (a - b).length() < 1e-2;
        for zoom in [0.25, 0.6, 1.0, 1.75, 4.0] {
            let editor = NodeEditor { pan, zoom, ..NodeEditor::default() };
            for ((x, y), collapsed) in [
                ((0.0, 0.0), false),
                ((123.5, 45.25), false),
                ((-40.0, 200.0), false),
                ((123.5, 45.25), true),
            ] {
                let note = nodecraft_session::CanvasNote {
                    x,
                    y,
                    collapsed,
                    text: "some text".into(),
                    ..nodecraft_session::CanvasNote::centred_at("note".into(), 0.0, 0.0)
                };
                let what = format!("({x}, {y}), zoom {zoom}, collapsed {collapsed}");
                let graph = note_bounds(&note);
                let card = note_rect(&note, canvas, pan, zoom);
                let node = node_rect(&node_at(x, y), canvas, pan, zoom);
                assert_eq!(card.min, node.min, "a note and a node share an origin: {what}");
                let map = |point: Pos2| canvas.min + pan + point.to_vec2() * zoom;
                assert!(close(card.max, map(graph.max)), "{what}");
                let text = notes::text_origin(card, zoom);
                assert!(close(text, map(graph.min + Vec2::splat(16.0))), "text: {what}");
                for corner in [graph.min, graph.max, graph.center()] {
                    let back = screen_to_graph(map(corner), canvas, pan, zoom);
                    assert!(close(back, corner), "inverse: {what}");
                }

                let list = [note];
                let hit = |point: Pos2| editor.note_at(&list, canvas, point).map(|(_, hit)| hit);
                assert_eq!(hit(card.center()), Some(NoteHit::Body), "{what}");
                // The hit zone ends a fixed distance outside the painted card.
                let band = notes::resize_band(card);
                for (side, out) in [
                    (card.left_center(), Vec2::LEFT),
                    (card.right_center(), Vec2::RIGHT),
                    (card.center_top(), Vec2::UP),
                    (card.center_bottom(), Vec2::DOWN),
                ] {
                    assert!(hit(side + out * (band - 0.05)).is_some(), "{what}, {out:?}");
                    assert!(hit(side + out * (band + 0.05)).is_none(), "{what}, {out:?}");
                }
                for side in [card.left_center(), card.right_center()] {
                    assert!(matches!(hit(side), Some(NoteHit::Edge(_))), "{what}");
                }
                for side in [card.center_top(), card.center_bottom()] {
                    let edge = matches!(hit(side), Some(NoteHit::Edge(_)));
                    assert_eq!(edge, !collapsed, "{what}");
                }

                let lasso = |rect: Rect| {
                    lasso_notes(&list, canvas, pan, zoom, rect, &HashSet::new(), false).len()
                };
                let corner = Rect::from_min_size(map(graph.max), Vec2::splat(20.0));
                assert_eq!(lasso(corner.translate(Vec2::splat(-1.0))), 1, "{what}");
                assert_eq!(lasso(corner.translate(Vec2::splat(1.0))), 0, "{what}");
            }
        }
    }

    #[test]
    fn lasso_grows_and_additive_lasso_toggles_existing_selection() {
        let canvas = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 800.0));
        let mut document = GraphDocument::new("lasso");
        document.nodes = vec![
            node_at(0.0, 0.0),
            nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: "b".into(),
                node_type: "translate".into(),
                values: Default::default(),
                suppressed: false,
                x: 300.0,
                y: 0.0,
            },
        ];
        let base: HashSet<String> = ["n".to_owned(), "b".to_owned()].into_iter().collect();
        let lasso = Rect::from_min_size(Pos2::ZERO, Vec2::new(250.0, 120.0));
        let plain = lasso_selection(&document, canvas, Vec2::ZERO, 1.0, lasso, &base, false);
        assert_eq!(plain, HashSet::from(["n".to_owned()]));
        let additive = lasso_selection(&document, canvas, Vec2::ZERO, 1.0, lasso, &base, true);
        assert_eq!(additive, HashSet::from(["b".to_owned()]));
        let wider = Rect::from_min_size(Pos2::ZERO, Vec2::new(540.0, 120.0));
        let growing = lasso_selection(&document, canvas, Vec2::ZERO, 1.0, wider, &base, false);
        assert_eq!(growing, HashSet::from(["n".to_owned(), "b".to_owned()]));
    }

    #[test]
    fn input_and_output_ports_are_wire_drag_targets() {
        let canvas = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let mut document = GraphDocument::new("ports");
        document.nodes = vec![node_at(80.0, 80.0)];
        let node = &document.nodes[0];
        let rect = node_rect(node, canvas, Vec2::ZERO, 1.0);
        let input = Pos2::new(port_x(rect, 0, node_inputs(node).len(), 1.0), rect.min.y);
        let output = Pos2::new(port_x(rect, 0, node_outputs(node).len(), 1.0), rect.max.y);
        let input_hit = port_at(&document, canvas, Vec2::ZERO, 1.0, input).expect("input hit");
        let output_hit = port_at(&document, canvas, Vec2::ZERO, 1.0, output).expect("output hit");
        assert!(input_hit.is_input);
        assert!(!output_hit.is_input);
        assert_eq!(input_hit.node_id, node.id);
        assert_eq!(output_hit.node_id, node.id);
        assert!(!port_compatible(&document, &input_hit, &output_hit));
    }

    #[test]
    fn impossible_cross_domain_port_routings_are_rejected() {
        let mut solid_a = node_of("solid", serde_json::json!({"primitiveType": "cylinder"}));
        solid_a.id = "solid_a".into();
        let mut solid_b = node_of("solid", serde_json::json!({"primitiveType": "cylinder"}));
        solid_b.id = "solid_b".into();
        let mut params = node_of(
            "parameters",
            serde_json::json!({
                "outputs": ["len", "pos"],
                "meta": { "len": { "kind": "float" }, "pos": { "kind": "xyz" } }
            }),
        );
        params.id = "params".into();
        let mut frame = node_of("frame", serde_json::json!({}));
        frame.id = "frame".into();
        let mut translate = node_of("translate", serde_json::json!({}));
        translate.id = "translate".into();
        let mut select_edges = node_of("selectedges", serde_json::json!({}));
        select_edges.id = "sel_edges".into();
        let mut select_faces = node_of("selectfaces", serde_json::json!({}));
        select_faces.id = "sel_faces".into();
        let mut fillet = node_of("fillet", serde_json::json!({}));
        fillet.id = "fillet".into();

        let mut document = GraphDocument::new("compat");
        document.nodes =
            vec![solid_a, solid_b, params, frame, translate, select_edges, select_faces, fillet];

        let out = |id: &str, port: &str| WirePort {
            node_id: id.into(),
            port: port.into(),
            is_input: false,
            position: Pos2::ZERO,
        };
        let inp = |id: &str, port: &str| WirePort {
            node_id: id.into(),
            port: port.into(),
            is_input: true,
            position: Pos2::ZERO,
        };

        // Impossible routings must be blocked:
        assert!(!port_compatible(&document, &out("solid_a", "shape"), &inp("solid_b", "radius")));
        assert!(!port_compatible(&document, &out("solid_a", "shape"), &inp("solid_b", "pos")));
        assert!(!port_compatible(&document, &out("solid_a", "shape"), &inp("solid_b", "frame")));
        assert!(!port_compatible(&document, &out("params", "len"), &inp("translate", "shape")));
        assert!(!port_compatible(&document, &out("params", "len"), &inp("solid_b", "frame")));
        assert!(!port_compatible(&document, &out("params", "len"), &inp("solid_b", "pos")));
        assert!(!port_compatible(&document, &out("sel_faces", "faces"), &inp("fillet", "edges")));

        // Valid routings must be allowed:
        assert!(port_compatible(&document, &out("solid_a", "shape"), &inp("translate", "shape")));
        assert!(port_compatible(&document, &out("params", "len"), &inp("solid_b", "radius")));
        assert!(port_compatible(&document, &out("params", "pos"), &inp("solid_b", "pos")));
        assert!(port_compatible(&document, &out("params", "pos"), &inp("translate", "rot")));
        assert!(port_compatible(&document, &out("frame", "plane"), &inp("solid_b", "frame")));
        assert!(port_compatible(&document, &out("sel_edges", "edges"), &inp("fillet", "edges")));

        // Convertible data mismatches offer auto-insert Convert, 3D -> PLANE offers
        // auto-insert Coordinate Frame, and impossible cross-domain stays None:
        assert_eq!(
            auto_insert_spec(&document, &out("params", "len"), &inp("solid_b", "pos")),
            Some(AutoInsertSpec::Convert { target_type: "xyz", swizzle: "xxx" })
        );
        assert_eq!(
            auto_insert_spec(&document, &out("params", "pos"), &inp("solid_b", "radius")),
            Some(AutoInsertSpec::Convert { target_type: "float", swizzle: "x" })
        );
        assert_eq!(
            auto_insert_spec(&document, &out("solid_a", "shape"), &inp("solid_b", "frame")),
            Some(AutoInsertSpec::Frame)
        );
        assert_eq!(
            auto_insert_spec(&document, &out("solid_a", "shape"), &inp("solid_b", "radius")),
            None
        );
        // 2D sketch -> PLANE is directly compatible (one unambiguous plane):
        let mut sketch = node_of("profile2d", serde_json::json!({}));
        sketch.id = "sketch".into();
        document.nodes.push(sketch);
        assert!(port_compatible(&document, &out("sketch", "sketch"), &inp("solid_b", "frame")));
    }

    #[test]
    fn shaking_reverses_into_a_disconnect_gesture() {
        let mut shake = ShakeDetector::default();
        let start = Instant::now();
        let mut fired = false;
        for step in 0..12 {
            let delta = Vec2::new(if step % 2 == 0 { 18.0 } else { -18.0 }, 0.0);
            fired |= shake.push(delta, start + Duration::from_millis(step * 20));
        }
        assert!(fired, "left/right reversals should trigger the shake gesture");
    }

    #[test]
    fn a_straight_drag_is_not_a_shake() {
        let mut shake = ShakeDetector::default();
        let start = Instant::now();
        for step in 0..20 {
            assert!(!shake.push(Vec2::new(12.0, 1.0), start + Duration::from_millis(step * 20)));
        }
    }

    #[test]
    fn graph_interface_nodes_have_only_their_own_side_ports() {
        let mut input = node_at(0.0, 0.0);
        input.node_type = "groupinput".into();
        input.values = serde_json::json!({"ports": ["shape", "shape2"]});
        assert!(node_inputs(&input).is_empty());
        assert_eq!(node_outputs(&input).as_ref(), &["shape", "shape2"]);

        let mut output = node_at(0.0, 0.0);
        output.node_type = "groupoutput".into();
        output.values = serde_json::json!({"ports": ["shape", "shape2"]});
        assert_eq!(node_inputs(&output).as_ref(), &["shape", "shape2"]);
        assert!(node_outputs(&output).is_empty());
    }

    #[test]
    fn graph_instance_cards_use_definition_interface_ports() {
        let mut node = node_at(0.0, 0.0);
        node.node_type = "graph".into();
        node.values = serde_json::json!({
            "name": "Rounded",
            "inputs": ["shape", "shape2"],
            "outputs": ["shape"]
        });
        assert_eq!(node_inputs(&node).as_ref(), &["shape", "shape2"]);
        assert_eq!(node_outputs(&node).as_ref(), &["shape"]);
        assert!(!inlet_is_data(&node, "shape2"));
        assert_eq!(node_title(&node.node_type), "Graph");
    }

    #[test]
    fn script_cards_expose_declared_geometry_ports_and_icon() {
        let mut node = node_at(0.0, 0.0);
        node.node_type = "script".into();
        node.values = serde_json::json!({
            "inputs": ["target", "item"],
            "outputs": ["shape"]
        });
        assert_eq!(node_inputs(&node).as_ref(), &["target", "item"]);
        assert_eq!(node_outputs(&node).as_ref(), &["shape"]);
        assert!(!inlet_is_data(&node, "target"));
        assert!(!inlet_is_data(&node, "item"));
        assert_eq!(icon_for(&node).0, "scripts");
        assert_eq!(
            icon_for(&node).1,
            include_bytes!("../../../../vendor/iconify-design/scripts.svg")
        );

        let mut generator = node_at(0.0, 0.0);
        generator.node_type = "script".into();
        generator.values = serde_json::json!({
            "inputs": [],
            "outputs": ["shape"]
        });
        assert!(node_inputs(&generator).is_empty());
        assert_eq!(node_outputs(&generator).as_ref(), &["shape"]);
    }

    /// The canvas had its own output table, and nodes such as Measure and Clearance offered ports
    /// there that the engine did not know, and the other way round.
    #[test]
    fn cards_offer_exactly_the_output_ports_of_the_contract() {
        let mut checked = 0;
        for row in nodecraft_node_contract::metadata_rows() {
            let Some(ports) = nodecraft_node_contract::output_ports(row.node_type) else {
                continue;
            };
            let mut node = node_at(0.0, 0.0);
            node.node_type = row.node_type.into();
            assert_eq!(node_outputs(&node).as_ref(), ports, "{}", row.node_type);
            for port in ports {
                let kind = nodecraft_node_contract::output_port_kind(row.node_type, port);
                let geometry = kind == Some(nodecraft_node_contract::OutputPortKind::Geometry);
                assert_eq!(outlet_is_data(&node, port), !geometry, "{}.{port}", row.node_type);
            }
            checked += 1;
        }
        assert!(checked > 80, "only {checked} nodes checked");
    }

    #[test]
    fn graph_port_count_invalidates_cached_card_geometry() {
        let mut node = node_at(0.0, 0.0);
        node.node_type = "group".into();
        node.values = serde_json::json!({
            "inputs": [{"port": "shape", "node": "in"}],
            "outputs": [{"port": "shape", "node": "out"}]
        });
        let mut document = GraphDocument::new("ports");
        document.nodes.push(node);
        let selected = HashSet::new();
        let selected_connections = HashSet::new();
        let before = geometry_key(
            &document,
            &selected,
            &selected_connections,
            &[],
            None,
            &crate::theme::CanvasTheme::default(),
        );
        document.nodes[0].values = serde_json::json!({
            "inputs": [{"port": "shape", "node": "in"}, {"port": "shape2", "node": "in"}],
            "outputs": [{"port": "shape", "node": "out"}]
        });
        let after = geometry_key(
            &document,
            &selected,
            &selected_connections,
            &[],
            None,
            &crate::theme::CanvasTheme::default(),
        );
        assert_ne!(before, after);
    }

    #[test]
    fn graph_instance_port_count_invalidates_cached_card_geometry() {
        let mut node = node_at(0.0, 0.0);
        node.node_type = "graph".into();
        node.values = serde_json::json!({
            "definition": "feature",
            "inputs": ["shape"],
            "outputs": ["shape"]
        });
        let mut document = GraphDocument::new("graph-ports");
        document.nodes.push(node);
        let selected = HashSet::new();
        let selected_connections = HashSet::new();
        let before = geometry_key(
            &document,
            &selected,
            &selected_connections,
            &[],
            None,
            &crate::theme::CanvasTheme::default(),
        );
        document.nodes[0].values = serde_json::json!({
            "definition": "feature",
            "inputs": ["shape", "shape2"],
            "outputs": ["shape"]
        });
        let after = geometry_key(
            &document,
            &selected,
            &selected_connections,
            &[],
            None,
            &crate::theme::CanvasTheme::default(),
        );
        assert_ne!(before, after);
    }

    #[test]
    fn graph_cards_expose_all_declared_body_ports() {
        let mut node = node_at(0.0, 0.0);
        node.node_type = "group".into();
        node.values = serde_json::json!({
            "inputs": [
                {"port": "shape", "node": "in"},
                {"port": "shape2", "node": "in2"}
            ],
            "outputs": [
                {"port": "shape", "node": "out"},
                {"port": "shape2", "node": "out2"},
                {"port": "shape3", "node": "out3"}
            ]
        });
        assert_eq!(node_inputs(&node).as_ref(), &["shape", "shape2"]);
        assert_eq!(node_outputs(&node).as_ref(), &["shape", "shape2", "shape3"]);
        assert!(!inlet_is_data(&node, "shape2"));
        assert_eq!(node_width(&node), 280.0);
    }

    #[test]
    fn cable_insertion_uses_the_first_geometry_inlet_and_outlet() {
        let primitive = node_at(0.0, 0.0);
        assert!(insertion_ports(&primitive).is_none());
        let mut translate = node_at(0.0, 0.0);
        translate.node_type = "translate".into();
        assert_eq!(insertion_ports(&translate), Some(("shape", "shape")));
        let mut boolean = node_at(0.0, 0.0);
        boolean.node_type = "boolean".into();
        assert_eq!(insertion_ports(&boolean), Some(("a", "shape")));
    }

    #[test]
    fn insertion_preview_shifts_downstream_nodes_and_clears() {
        let mut document = GraphDocument::new("preview");
        let mut source = node_at(0.0, 0.0);
        source.id = "a".into();
        let mut target = node_at(0.0, 200.0);
        target.id = "b".into();
        let mut inserted = node_at(0.0, 100.0);
        inserted.id = "c".into();
        document.nodes = vec![source, target, inserted];
        document.connections = vec![nodecraft_session::GraphConnection {
            from: "a".into(),
            to: "b".into(),
            input: "shape".into(),
            out: "shape".into(),
        }];
        let mut editor = NodeEditor::default();
        editor.insert_preview = Some(InsertPreview {
            candidate: InsertCandidate {
                node: "c".into(),
                connection: ConnectionKey::from_connection(&document.connections[0]),
                input: "shape".into(),
                out: "shape".into(),
            },
            progress: 1.0,
            target: 1.0,
            shift: 0.5,
            shift_target: 1.0,
            shift_from: 0.0,
            shift_started: 0.0,
            previous: None,
            previous_shift: 0.0,
            previous_from: 0.0,
            previous_started: 0.0,
            exit_since: None,
        });
        let preview = editor.preview_document(&document).expect("preview");
        let target = preview.nodes.iter().find(|node| node.id == "b").expect("target");
        assert!((target.y - (200.0 + f64::from(NODE_HEIGHT + 80.0) * 0.5)).abs() < 1.0e-6);
        assert_eq!(preview.connections.len(), 1);
        editor.insert_preview.as_mut().expect("preview").shift = 0.0;
        assert!(editor.preview_document(&document).is_none());
    }

    #[test]
    fn boolean_modes_select_their_own_icons() {
        for (mode, expected) in [
            ("union", "union"),
            ("intersect", "intersection"),
            ("subtract", "subtract"),
            ("subtract-a-b", "subtract"),
            ("subtract-reverse", "subtract-reverse"),
            ("subtract-b-a", "subtract-reverse"),
        ] {
            let mut node = node_at(0.0, 0.0);
            node.node_type = "boolean".into();
            node.values = serde_json::json!({ "mode": mode });
            assert_eq!(icon_for(&node).0, expected, "mode {mode}");
        }
    }

    #[test]
    fn graph_nodes_use_the_share_network_icon() {
        let mut node = node_at(0.0, 0.0);
        node.node_type = "graph".into();
        assert_eq!(icon_for(&node).0, "graph");
        assert_eq!(
            icon_for(&node).1,
            include_bytes!("../../../../vendor/iconify-design/nodes/share-network.svg")
        );
    }

    #[test]
    fn boolean_subtract_icons_are_tinted() {
        for source in [
            include_bytes!("../../../../vendor/icons/boolean/subtract-a-b.svg") as &[u8],
            include_bytes!("../../../../vendor/icons/boolean/subtract-b-a.svg") as &[u8],
        ] {
            let svg = colorized_icon_svg(source, [255, 0, 0, 255]);
            assert!(svg.contains("#ff0000"), "subtract icon was not tinted");
        }
    }

    #[test]
    fn combine_icon_uses_the_vendor_tint_colour() {
        let svg = colorized_icon_svg(
            include_bytes!("../../../../vendor/iconify-design/nodes/combine.svg"),
            [255, 0, 0, 255],
        );
        assert!(svg.contains("#ff0000"), "combine icon was not tinted");
    }

    #[test]
    fn circular_pattern_icon_keeps_its_mask_through_tinting_and_viewbox_scaling() {
        let source = include_bytes!("../../../../vendor/iconify-design/nodes/circular-pattern.svg");
        for colour in [[245, 245, 247, 255], [33, 33, 33, 255]] {
            let svg = colorized_icon_svg(source, colour);
            assert!(svg.contains(&hex_colour(colour)), "icon was not tinted for {colour:?}");
            assert!(svg.contains(r#"mask id=""#), "icon mask was removed");
            assert!(svg.contains(r##"stroke="#fff""##), "mask highlight was tinted");
            assert!(svg.contains(r##"fill="#555""##), "mask twotone fill was tinted");
            let image = egui_extras::image::load_svg_bytes_with_size(
                svg.as_bytes(),
                egui::SizeHint::Size { width: 128, height: 128, maintain_aspect_ratio: true },
                &Default::default(),
            )
            .expect("circular pattern icon renders");
            assert_eq!(image.size, [128, 128], "48x48 viewBox did not scale");
            assert!(image.pixels.iter().any(|pixel| pixel.a() > 0), "icon rendered blank");
            assert!(
                image.pixels.iter().any(|pixel| pixel.a() > 0 && pixel.a() < 255),
                "mask produced no translucent pixels"
            );
        }
    }

    #[test]
    fn primitive_icons_follow_the_selected_solid_type() {
        for (primitive, expected) in [
            ("box", "box"),
            ("sphere", "sphere"),
            ("cylinder", "cylinder"),
            ("torus", "torus"),
            ("cone", "cone"),
            ("pyramid", "pyramid"),
            ("partialSphere", "sphere"),
            ("partialTorus", "torus"),
            ("wedge", "wedge"),
        ] {
            assert_eq!(
                nodecraft_node_contract::primitive_metadata(primitive)
                    .expect("primitive metadata")
                    .icon,
                expected,
                "icon for {primitive}",
            );
        }
    }

    #[test]
    fn only_data_inlets_use_the_orange_port_colour() {
        let node = node_at(0.0, 0.0);
        assert!(inlet_is_data(&node, "x"));
        assert!(inlet_is_data(&node, "radius"));
        assert!(inlet_is_data(&node, "amount"));
        assert!(!inlet_is_data(&node, "shape"));
        assert!(!inlet_is_data(&node, "profile"));
        assert!(!inlet_is_data(&node, "a"));
        assert!(!inlet_is_data(&node, "bottom"));
        assert!(!outlet_is_data(&node, "shape"));
        assert!(nodecraft_node_contract::supports_suppress(&node.node_type));
        assert!(nodecraft_node_contract::supports_viewer_breakpoint(&node.node_type));

        for data_type in [
            "parameters",
            "valuelist",
            "range",
            "listop",
            "liststep",
            "listslice",
            "listcombine",
            "listdispatch",
            "math",
        ] {
            let mut data_node = node_at(0.0, 0.0);
            data_node.node_type = data_type.to_owned();
            assert!(
                !nodecraft_node_contract::supports_viewer_breakpoint(&data_node.node_type),
                "{data_type} should omit the 3D viewer eye button"
            );
            let expect_suppress = !matches!(data_type, "parameters" | "valuelist" | "range");
            assert_eq!(
                nodecraft_node_contract::supports_suppress(&data_node.node_type),
                expect_suppress,
                "{data_type} suppress/bypass opt-in mismatch"
            );
            for port in node_inputs(&data_node).iter() {
                assert!(inlet_is_data(&data_node, port), "{data_type} inlet {port} should be data");
            }
            for port in node_outputs(&data_node).iter() {
                assert!(
                    outlet_is_data(&data_node, port),
                    "{data_type} outlet {port} should be data"
                );
            }
        }
        let mut script = node_at(0.0, 0.0);
        script.node_type = "script".to_owned();
        script.values = serde_json::json!({
            "inputs": ["shape"],
            "controls": [
                { "key": "radius", "label": "Radius", "kind": "number", "default": 10.0 },
                { "key": "hollow", "label": "Hollow", "kind": "bool", "default": false }
            ]
        });
        assert_eq!(node_inputs(&script).as_ref(), &["shape", "radius", "hollow"]);
        assert!(!inlet_is_data(&script, "shape"));
        assert!(inlet_is_data(&script, "radius"));
        assert!(inlet_is_data(&script, "hollow"));
    }

    #[test]
    fn power_button_hit_is_a_round_minimum_area() {
        let center = Pos2::new(100.0, 100.0);
        assert!(round_button_hit(center, Pos2::new(100.0, 100.0), 0.01));
        assert!(round_button_hit(center, Pos2::new(108.0, 100.0), 0.01));
        assert!(!round_button_hit(center, Pos2::new(100.0, 113.0), 0.01));
        assert!(!round_button_hit(center, Pos2::new(113.0, 113.0), 0.01));
        assert_eq!(round_button_rect(center, 0.01).size(), Vec2::splat(22.0));
    }

    #[test]
    fn glow_key_ignores_camera_and_tracks_selection_and_warning_state() {
        use nodecraft_session::GraphDocument;
        let mut document = GraphDocument::new("glow-key");
        document.nodes = vec![node_at(10.0, 20.0)];
        let context = egui::Context::default();
        let mut editor = NodeEditor::default();
        editor.set_gpu_ready_for_test(true);
        editor.set_theme(crate::theme::CanvasTheme::default());
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 700.0));
        let selected = HashSet::new();
        let selected_connections = HashSet::new();
        let mut input = egui::RawInput::default();
        input.screen_rect = Some(viewport);
        let frame = |editor: &mut NodeEditor, selected: &HashSet<String>| {
            let mut output = context.run_ui(input.clone(), |ui| {
                editor.show(
                    ui.ctx(),
                    viewport,
                    &document,
                    selected,
                    &selected_connections,
                    None,
                    None,
                );
            });
            output.textures_delta.clear();
        };

        // First frame fits the document; the second establishes the idle key.
        frame(&mut editor, &selected);
        frame(&mut editor, &selected);
        let idle = editor.last_glow_key.expect("glow key");

        editor.zoom = 2.5;
        editor.pan += Vec2::new(40.0, -15.0);
        frame(&mut editor, &selected);
        assert_eq!(
            editor.last_glow_key,
            Some(idle),
            "pan/zoom must not change the glow instance bytes"
        );

        let mut selected_after = HashSet::new();
        selected_after.insert("n".to_string());
        frame(&mut editor, &selected_after);
        let selected_key = editor.last_glow_key.expect("selection glow key");
        assert_ne!(selected_key, idle, "selection must produce new glow instance bytes");

        editor.set_warning_nodes(HashSet::from(["n".to_string()]));
        frame(&mut editor, &selected_after);
        assert_ne!(
            editor.last_glow_key,
            Some(selected_key),
            "warning state must produce new glow instance bytes"
        );
    }

    #[test]
    fn suppression_invalidates_cached_shape_instances() {
        use nodecraft_session::{GraphDocument, GraphInterface};
        let mut node = nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "n".into(),
            node_type: "primitive".into(),
            values: Default::default(),
            suppressed: false,
            x: 10.0,
            y: 20.0,
        };
        let document = GraphDocument {
            schema_version: 1,
            id: "d".into(),
            root: nodecraft_session::GraphDefinition {
                id: "root".into(),
                name: "Root".into(),
                kind: "graph".into(),
                nodes: vec![node.clone()],
                connections: Vec::new(),
                interface: GraphInterface::default(),
                groups: Vec::new(),
                notes: Vec::new(),
            },
            definitions: Vec::new(),
            ingested_sources: Vec::new(),
        };
        let theme = crate::theme::CanvasTheme::default();
        let selected = HashSet::new();
        let first = geometry_key(&document, &selected, &HashSet::new(), &[], None, &theme);
        node.suppressed = true;
        let mut document = document;
        document.nodes[0] = node;
        let second = geometry_key(&document, &selected, &HashSet::new(), &[], None, &theme);
        assert_ne!(first, second);
    }

    #[test]
    fn button_centers_track_the_card_edges() {
        let card = Rect::from_min_size(Pos2::new(100.0, 200.0), Vec2::new(232.0, 104.0));
        let (left, right) = button_centers(card);
        assert_eq!(left, Pos2::new(100.0, 252.0));
        assert_eq!(right, Pos2::new(332.0, 252.0));
        assert_eq!(left.y, card.center().y);
        assert_eq!(right.y, card.center().y);
    }

    #[test]
    fn panel_screen_rect_tracks_the_last_viewport() {
        let mut editor = NodeEditor::default();
        assert!(editor.panel_screen_rect().is_none());
        editor.last_viewport =
            Some(Rect::from_min_size(Pos2::new(0.0, 50.0), Vec2::new(1200.0, 800.0)));
        let panel = editor.panel_screen_rect().expect("panel rect");
        assert!(panel.width() > 0.0);
        assert!(panel.min.y >= 50.0);
        assert!(panel.max.x <= 1200.0);
    }

    #[test]
    fn cable_hit_reconstructs_the_retained_gpu_wire_path() {
        let from = nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "a".into(),
            node_type: "translate".into(),
            values: Default::default(),
            suppressed: false,
            x: 10.0,
            y: 20.0,
        };
        let to = nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "b".into(),
            node_type: "translate".into(),
            values: Default::default(),
            suppressed: false,
            x: 300.0,
            y: 400.0,
        };
        let mut document = GraphDocument::new("cable-hit");
        document.nodes = vec![from.clone(), to.clone()];
        let connection = nodecraft_session::GraphConnection {
            from: "a".into(),
            to: "b".into(),
            input: "shape".into(),
            out: "shape".into(),
        };
        document.connections = vec![connection.clone()];
        let panel = Rect::from_min_size(Pos2::new(20.0, 30.0), Vec2::new(900.0, 600.0));
        let pan = Vec2::new(13.0, -7.0);
        let zoom = 1.5;
        let from_rect = graph_rect(&from);
        let to_rect = graph_rect(&to);
        let outputs = node_outputs(&from);
        let inputs = node_inputs(&to);
        let x0 = port_x(from_rect, port_index(&outputs, "shape"), outputs.len(), 1.0);
        let x1 = port_x(to_rect, port_index(&inputs, "shape"), inputs.len(), 1.0);
        // This is the same world-space path the retained GPU geometry builds.
        let world = crate::routing::route_nodes(
            from_rect,
            to_rect,
            x0,
            from_rect.max.y,
            x1,
            to_rect.min.y,
            1.0,
        );
        let map = |point: Pos2| panel_canvas(panel).min + pan + point.to_vec2() * zoom;
        let cursor = map(world.sample(0.5).0);
        assert_eq!(
            cable_hit(&document, panel, pan, zoom, cursor),
            Some(ConnectionKey::from_connection(&connection))
        );
        document.nodes.push(nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "c".into(),
            node_type: "primitive".into(),
            values: Default::default(),
            suppressed: false,
            x: 900.0,
            y: 100.0,
        });
        document.nodes.push(nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "d".into(),
            node_type: "translate".into(),
            values: Default::default(),
            suppressed: false,
            x: 900.0,
            y: 500.0,
        });
        document.connections.push(nodecraft_session::GraphConnection {
            from: "c".into(),
            to: "d".into(),
            input: "shape".into(),
            out: "shape".into(),
        });
        document.connections.push(nodecraft_session::GraphConnection {
            from: "missing".into(),
            to: "d".into(),
            input: "shape".into(),
            out: "shape".into(),
        });
        assert_eq!(
            cable_hit(&document, panel, pan, zoom, cursor),
            Some(ConnectionKey::from_connection(&connection)),
            "indexed lookup must keep the near cable and skip unrelated/dangling ones"
        );
    }

    #[test]
    fn insertion_target_holds_through_small_path_moves() {
        let from = nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "a".into(),
            node_type: "translate".into(),
            values: Default::default(),
            suppressed: false,
            x: 10.0,
            y: 20.0,
        };
        let to = nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "b".into(),
            node_type: "translate".into(),
            values: Default::default(),
            suppressed: false,
            x: 300.0,
            y: 400.0,
        };
        let mut document = GraphDocument::new("cable-hold");
        document.nodes = vec![from, to];
        document.connections = vec![nodecraft_session::GraphConnection {
            from: "a".into(),
            to: "b".into(),
            input: "shape".into(),
            out: "shape".into(),
        }];
        let panel = Rect::from_min_size(Pos2::new(20.0, 30.0), Vec2::new(900.0, 600.0));
        let pan = Vec2::new(13.0, -7.0);
        let zoom = 1.5;
        let (cursor, key, normal) = cable_midpoint(&document, panel, pan, zoom);
        assert_eq!(cable_hit(&document, panel, pan, zoom, cursor), Some(key.clone()));
        let slack = cursor + normal * 22.0;
        assert_eq!(cable_hit(&document, panel, pan, zoom, slack), None);
        assert_eq!(
            cable_hit_with_hold(&document, panel, pan, zoom, slack, Some(&key)),
            Some(key.clone())
        );
        let outside = cursor + normal * 40.0;
        assert_eq!(cable_hit_with_hold(&document, panel, pan, zoom, outside, Some(&key)), None);
        // Moving the target node moves the cubic. The retained target follows it.
        document.nodes[1].x += 80.0;
        let (moved, _, _) = cable_midpoint(&document, panel, pan, zoom);
        assert_eq!(cable_hit_with_hold(&document, panel, pan, zoom, moved, Some(&key)), Some(key));
    }

    #[test]
    fn headless_insertion_probe_uses_the_node_centre() {
        let node = node_at(100.0, 200.0);
        let panel = Rect::from_min_size(Pos2::new(20.0, 30.0), Vec2::new(900.0, 600.0));
        let pan = Vec2::new(7.0, 11.0);
        let zoom = 2.0;
        let centre = node_screen_center(&node, panel, pan, zoom);
        let expected = Pos2::new(20.0, 30.0 + CANVAS_TOP)
            + pan
            + Vec2::new(100.0, 200.0) * zoom
            + Vec2::new(node_width(&node), NODE_HEIGHT) * zoom * 0.5;
        assert_eq!(centre, expected);
        assert_eq!(insertion_probe(None, &node, panel, pan, zoom), expected);
        let outside = Pos2::new(1.0, 2.0);
        assert_eq!(insertion_probe(Some(outside), &node, panel, pan, zoom), outside);
    }

    #[test]
    fn fit_does_not_zoom_past_one_hundred_percent() {
        let canvas = Rect::from_min_max(Pos2::ZERO, Pos2::new(1000.0, 800.0));
        let small = Rect::from_min_max(Pos2::ZERO, Pos2::new(100.0, 80.0));
        let (_, zoom) = fitted_view(canvas, small);
        assert_eq!(zoom, 1.0);
    }

    #[test]
    fn newly_added_nodes_start_a_fade_in() {
        let mut editor = NodeEditor::default();
        let mut document = GraphDocument::new("fade");
        document.nodes.push(nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "a".into(),
            node_type: "primitive".into(),
            values: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        editor.update_node_fades(&document);
        assert!(editor.node_fades.is_empty(), "initial nodes do not animate");
        document.nodes.push(nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "b".into(),
            node_type: "chamfer".into(),
            values: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 200.0,
        });
        editor.update_node_fades(&document);
        assert!(editor.node_fades.contains_key("b"));
        assert!(editor.node_fade_alpha("b", Instant::now()) < 1.0);
    }

    #[test]
    fn ensure_visible_pans_a_below_view_node_into_view() {
        let canvas = Rect::from_min_max(Pos2::ZERO, Pos2::new(800.0, 600.0));
        let below = Rect::from_min_size(Pos2::new(100.0, 650.0), Vec2::new(180.0, 70.0));
        let delta = ensure_visible_delta(canvas, below, 24.0);
        assert!(delta.y < 0.0, "content should move up: {delta:?}");
        assert_eq!(delta.y, 576.0 - 720.0);
        assert_eq!(delta.x, 0.0);
    }

    #[test]
    fn zoom_percentage_uses_one_graph_unit_per_point_as_100() {
        assert_eq!(zoom_percent(1.0), 100);
        assert_eq!(zoom_percent(0.5), 50);
        assert_eq!(zoom_percent(2.0), 200);
        assert_eq!(zoom_percent(0.125), 13);
    }

    #[test]
    fn simple_cards_are_narrow_but_busy_cards_grow_for_ports() {
        let simple = node_of("shell", serde_json::json!({}));
        assert_eq!(node_width(&simple), NODE_MIN_WIDTH);
        let busy = node_of("vector", serde_json::json!({}));
        assert!(node_width(&busy) > node_width(&simple));
    }

    #[test]
    fn port_type_badge_identifies_data_and_geometry_types() {
        let translate = node_of("translate", serde_json::json!({}));
        assert_eq!(port_type_badge(&translate, "shape", true), "ANY");
        assert_eq!(port_type_badge(&translate, "axis", true), "AXIS");
        assert_eq!(port_type_badge(&translate, "pos", true), "XYZ");
        assert_eq!(port_type_badge(&translate, "rot", true), "XYZW");
        assert_eq!(port_type_badge(&translate, "shape", false), "ANY");

        let boolean = node_of("boolean", serde_json::json!({}));
        assert_eq!(port_type_badge(&boolean, "a", true), "ANY");
        assert_eq!(port_type_badge(&boolean, "b", true), "ANY");
        assert_eq!(port_type_badge(&boolean, "shape", false), "ANY");

        let part = node_of("part", serde_json::json!({}));
        assert_eq!(port_type_badge(&part, "shape", true), "ANY");
        assert_eq!(port_type_badge(&part, "quantity", true), "INT");

        let shell = node_of("shell", serde_json::json!({}));
        assert_eq!(port_type_badge(&shell, "shape", true), "3D");

        let extrude = node_of("extrude", serde_json::json!({}));
        assert_eq!(port_type_badge(&extrude, "frame", true), "PLANE");
        assert_eq!(port_type_badge(&extrude, "amount", true), "FLOAT");

        let params = node_of(
            "parameters",
            serde_json::json!({
                "outputs": ["len", "count", "uv", "pos", "rot"],
                "meta": {
                    "len": { "kind": "float" },
                    "count": { "kind": "int" },
                    "uv": { "kind": "xy" },
                    "pos": { "kind": "xyz" },
                    "rot": { "kind": "xyzw" }
                }
            }),
        );
        assert_eq!(port_type_badge(&params, "len", false), "FLOAT");
        assert_eq!(port_type_badge(&params, "count", false), "INT");
        assert_eq!(port_type_badge(&params, "uv", false), "XY");
        assert_eq!(port_type_badge(&params, "pos", false), "XYZ");
        assert_eq!(port_type_badge(&params, "rot", false), "XYZW");
    }

    #[test]
    fn new_nodes_have_dedicated_non_recycled_icons() {
        let pairs = [
            ("gear", "hardware"),
            ("weld", "fillet"),
            ("deform", "tubebend"),
            ("fabrication", "dfmcnc"),
            ("time", "range"),
            ("wave", "spline"),
            ("keyframe", "liststep"),
            ("sceneTransform", "translate"),
            ("animjoint", "joint"),
            ("note", "group"),
        ];
        let fallback = icon_bytes_by_name("__missing__");
        for (new_node, old_node) in pairs {
            let (new_name, new_bytes) = icon_for_tool(new_node, None, None);
            let (old_name, old_bytes) = icon_for_tool(old_node, None, None);
            assert_ne!(new_name, old_name, "{new_node} should not recycle {old_node}'s icon");
            assert_ne!(new_bytes, old_bytes, "{new_node} SVG bytes should differ from {old_node}");
            assert_ne!(new_bytes, fallback, "{new_node} should not fall back to box.svg");
        }
    }

    #[test]
    fn ports_clump_at_minimum_spacing_on_minimum_and_wide_cards() {
        // Few-port cards stay at NODE_MIN_WIDTH regardless of title length,
        // and clump their ports around the card center at PORT_SPACING.
        let frame = node_of("frame", serde_json::json!({}));
        assert_eq!(node_width(&frame), NODE_MIN_WIDTH);
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(node_width(&frame), NODE_HEIGHT));
        let count = node_input_count(&frame);
        assert_eq!(count, 3);
        let xs: Vec<f32> = (0..count).map(|i| port_x(rect, i, count, 1.0)).collect();
        assert!((xs[1] - rect.center().x).abs() < 1e-4);
        assert!((xs[1] - xs[0] - PORT_SPACING).abs() < 1e-4);
        assert!((xs[2] - xs[1] - PORT_SPACING).abs() < 1e-4);

        // Wide cards (e.g. group) with few ports also clump around center instead of stretching.
        let wide = Rect::from_min_size(Pos2::ZERO, Vec2::new(280.0, NODE_HEIGHT));
        let wide_xs: Vec<f32> = (0..2).map(|i| port_x(wide, i, 2, 1.0)).collect();
        assert!((wide_xs[1] - wide_xs[0] - PORT_SPACING).abs() < 1e-4);
        assert!(((wide_xs[0] + wide_xs[1]) * 0.5 - wide.center().x).abs() < 1e-4);

        // Many-port cards grow to fit every port at PORT_SPACING with edge insets.
        let profile = node_of("profile2d", serde_json::json!({}));
        let p_count = node_input_count(&profile);
        let p_width = node_width(&profile);
        assert!(p_width > NODE_MIN_WIDTH);
        let p_rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(p_width, NODE_HEIGHT));
        let p_xs: Vec<f32> = (0..p_count).map(|i| port_x(p_rect, i, p_count, 1.0)).collect();
        for pair in p_xs.windows(2) {
            assert!((pair[1] - pair[0] - PORT_SPACING).abs() < 1e-4);
        }
        assert!((p_xs[0] - (p_rect.min.x + PORT_EDGE_INSET)).abs() < 1e-4);
        assert!(((p_rect.max.x - PORT_EDGE_INSET) - *p_xs.last().unwrap()).abs() < 1e-4);
    }

    #[test]
    fn translate_exposes_every_declared_inlet() {
        let mut translate = node_at(0.0, 0.0);
        translate.node_type = "translate".into();
        let inputs = node_inputs(&translate);
        assert_eq!(inputs.as_ref(), &["shape", "axis", "pos", "rot"]);
        let width = node_width(&translate);
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, NODE_HEIGHT));
        let xs: Vec<f32> =
            (0..inputs.len()).map(|index| port_x(rect, index, inputs.len(), 1.0)).collect();
        assert!(xs.windows(2).all(|pair| pair[1] > pair[0]));
        assert!(xs.first().is_some_and(|x| *x > rect.min.x));
        assert!(xs.last().is_some_and(|x| *x < rect.max.x));
    }

    /// An input without a port cannot be wired by hand, and a wire that a document has there is
    /// drawn into another port.
    #[test]
    fn every_input_of_the_contract_has_a_port() {
        for row in nodecraft_node_contract::metadata_rows() {
            let Some(descriptor) = nodecraft_node_contract::descriptor(row.node_type) else {
                continue;
            };
            let values = match row.node_type {
                // Its ports are those of the graph it is in.
                "groupoutput" => continue,
                // It shows the inputs of its mode; this one has them all.
                "axis" => serde_json::json!({"mode": "two-planes"}),
                _ => serde_json::json!({}),
            };
            let node = node_of(row.node_type, values);
            let ports = node_inputs(&node);
            for input in descriptor.inputs {
                assert!(ports.contains(&input.name), "{}: no {} port", row.node_type, input.name);
            }
        }
    }

    #[test]
    fn contract_driven_node_inputs_expose_geometry_ports_and_numeric_fields() {
        let offsetfaces = node_of("offsetfaces", serde_json::json!({}));
        assert_eq!(node_inputs(&offsetfaces).as_ref(), &["shape", "distance"]);
        assert!(!inlet_is_data(&offsetfaces, "shape"));
        assert!(inlet_is_data(&offsetfaces, "distance"));

        let shell = node_of("shell", serde_json::json!({}));
        assert_eq!(node_inputs(&shell).as_ref(), &["shape", "thickness"]);

        let loft = node_of("loft", serde_json::json!({}));
        assert_eq!(node_inputs(&loft).as_ref(), &["bottom", "top", "sections", "rails", "ruled"]);

        let cylinder = node_of("solid", serde_json::json!({"primitiveType": "cylinder"}));
        assert_eq!(node_inputs(&cylinder).as_ref(), &["frame", "radius", "height", "pos"]);

        let torus = node_of("primitive", serde_json::json!({"primitiveType": "partialTorus"}));
        assert_eq!(
            node_inputs(&torus).as_ref(),
            &["frame", "majorRadius", "minorRadius", "startAngle", "endAngle", "pos"]
        );
    }

    fn node_of(node_type: &str, values: serde_json::Value) -> nodecraft_session::GraphNode {
        nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "n".into(),
            node_type: node_type.into(),
            values,
            suppressed: false,
            x: 0.0,
            y: 0.0,
        }
    }

    #[test]
    fn layout_menu_height_matches_mode_count() {
        let count = LayoutMode::ALL.len();
        let expected = count as f32 * LAYOUT_MENU_ROW_HEIGHT
            + count.saturating_sub(1) as f32 * LAYOUT_MENU_ROW_GAP
            + LAYOUT_MENU_PADDING * 2.0;
        assert_eq!(layout_menu_height(count), expected);
        assert_eq!(layout_menu_height(2), 70.0);
    }

    #[test]
    fn lasso_selection_does_not_activate_port_tags() {
        let mut editor = NodeEditor::default();
        assert!(editor.allow_idle_port_hover(false));
        editor.lasso = Some((Pos2::new(10.0, 10.0), Pos2::new(120.0, 120.0)));
        assert!(
            !editor.allow_idle_port_hover(false),
            "port tags must not activate while lasso selecting"
        );
        editor.lasso = None;
        assert!(editor.allow_idle_port_hover(false));
    }

    /// Every node names its ports the same way, only while one is hovered: Loft once wrote
    /// its own over the wires all the time.
    #[test]
    fn no_node_writes_its_port_names_until_one_is_hovered() {
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        for row in nodecraft_node_contract::metadata_rows() {
            let node = node_of(row.node_type, serde_json::json!({}));
            let mut names: Vec<String> = node_inputs(&node).iter().map(|n| (*n).into()).collect();
            names.extend(node_outputs(&node).iter().map(|n| (*n).into()));
            let title = node_title(&node.node_type).to_uppercase();
            let mut doc = GraphDocument::new("ports");
            doc.nodes.push(nodecraft_session::GraphNode { x: 300.0, y: 300.0, ..node });
            let mut editor = NodeEditor::default();
            let ctx = egui::Context::default();
            let mut texts = Vec::new();
            for _ in 0..2 {
                let input = egui::RawInput { screen_rect: Some(screen), ..Default::default() };
                let mut out = ctx.run_ui(input, |ui| {
                    let (nodes, wires) = (HashSet::new(), HashSet::new());
                    editor.show(ui.ctx(), screen, &doc, &nodes, &wires, None, None);
                });
                out.textures_delta.clear();
                texts = Vec::new();
                for clipped in &out.shapes {
                    if let egui::Shape::Text(text) = &clipped.shape {
                        texts.push(text.galley.text().to_owned());
                    }
                }
            }
            assert!(texts.contains(&title), "{}: the card is not drawn", row.node_type);
            for name in names {
                assert!(!texts.contains(&name), "{}: {name} is written", row.node_type);
            }
        }
    }

    /// Pin the card metadata map before it moves into the contract table. The
    /// expected values are the ones this file produced before the move, so the
    /// same assertions prove the move behaviour-unchanged.
    #[test]
    fn card_icon_and_label_map_is_pinned() {
        let cases = [
            ("sketch", serde_json::json!({}), "sketch", "Sketch"),
            ("spline", serde_json::json!({}), "spline", "Spline"),
            ("extrude", serde_json::json!({}), "extrude", "Extrude"),
            ("loft", serde_json::json!({}), "loft", "Loft"),
            ("chamfer", serde_json::json!({}), "chamfer", "Chamfer"),
            ("fillet", serde_json::json!({}), "fillet", "Fillet"),
            ("look", serde_json::json!({}), "look", "Look"),
            ("shell", serde_json::json!({}), "shell", "Shell"),
            ("offsetfaces", serde_json::json!({}), "offsetfaces", "Offset Faces"),
            ("translate", serde_json::json!({}), "translate", "Transform"),
            ("mirror", serde_json::json!({}), "mirror", "Mirror"),
            ("combine", serde_json::json!({}), "combine", "Combine to Part"),
            ("graph", serde_json::json!({}), "graph", "Graph"),
            ("group", serde_json::json!({}), "group", "Graph"),
            ("groupinput", serde_json::json!({}), "box", "Graph Input"),
            ("groupoutput", serde_json::json!({}), "box", "Graph Output"),
            ("scatter", serde_json::json!({}), "scatter", "Scatter"),
            ("circularpattern", serde_json::json!({}), "circular-pattern", "Circular Pattern"),
            ("exporter", serde_json::json!({}), "export", "Export STEP"),
            ("stepimporter", serde_json::json!({}), "import", "Import STEP"),
            ("linkedpart", serde_json::json!({}), "linked", "Linked Part"),
            ("time", serde_json::json!({}), "time", "Time"),
            ("sceneTransform", serde_json::json!({}), "scenetransform", "Animate Transform"),
            ("box", serde_json::json!({}), "box", "Box"),
            ("cylinder", serde_json::json!({}), "cylinder", "Cylinder"),
            ("cone", serde_json::json!({}), "cone", "Cone"),
            ("sphere", serde_json::json!({}), "sphere", "Sphere"),
            ("torus", serde_json::json!({}), "torus", "Torus"),
            ("wedge", serde_json::json!({}), "wedge", "Wedge"),
            ("boolean", serde_json::json!({}), "union", "Boolean"),
            ("boolean", serde_json::json!({"mode": "subtract"}), "subtract", "Boolean"),
            (
                "boolean",
                serde_json::json!({"mode": "subtract-reverse"}),
                "subtract-reverse",
                "Boolean",
            ),
            ("boolean", serde_json::json!({"mode": "intersect"}), "intersection", "Boolean"),
            ("fuse", serde_json::json!({"op": "intersect"}), "intersection", "Boolean"),
        ];
        for (node_type, values, icon, label) in cases {
            let node = node_of(node_type, values.clone());
            assert_eq!(icon_for(&node).0, icon, "{node_type} {values} icon");
            assert_eq!(node_title(node_type), label, "{node_type} label");
        }
        for (kind, icon) in [
            ("box", "box"),
            ("sphere", "sphere"),
            ("cylinder", "cylinder"),
            ("cone", "cone"),
            ("torus", "torus"),
            ("pyramid", "pyramid"),
            ("wedge", "wedge"),
            ("partialSphere", "sphere"),
            ("partialTorus", "torus"),
        ] {
            for node_type in ["solid", "primitive"] {
                let node = node_of(node_type, serde_json::json!({"primitiveType": kind}));
                assert_eq!(icon_for(&node).0, icon, "{node_type} {kind} icon");
                assert_eq!(node_title(node_type), "Solid", "{node_type} {kind} label");
            }
        }
    }

    #[test]
    fn panel_resize_helper_updates_width_on_drag() {
        let context = egui::Context::default();
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(1400.0, 900.0));
        let mut editor = NodeEditor::default();
        let initial_panel = editor.panel_rect(viewport);
        let start_width = initial_panel.width();
        let edge_pos = Pos2::new(initial_panel.max.x, initial_panel.center().y);
        let drag_start_pos = Pos2::new(initial_panel.max.x + 10.0, initial_panel.center().y);
        let drag_pos = Pos2::new(drag_start_pos.x + 80.0, initial_panel.center().y);

        let run_step = |editor: &mut NodeEditor, events: Vec<egui::Event>| -> bool {
            let mut input = egui::RawInput::default();
            input.screen_rect = Some(viewport);
            input.events = events;
            let mut active = false;
            let mut out = context.run_ui(input, |ui| {
                let panel = editor.panel_rect(viewport);
                active = editor.interact_panel_resize(ui, viewport, panel);
            });
            out.textures_delta.clear();
            active
        };

        // Prime widget geometry and press on the right-edge resize strip.
        assert!(!run_step(&mut editor, Vec::new()));
        assert!(run_step(
            &mut editor,
            vec![
                egui::Event::PointerMoved(edge_pos),
                egui::Event::PointerButton {
                    pos: edge_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: Default::default(),
                },
            ]
        ));
        // Move past egui's click-vs-drag threshold to start the drag, then drag right by 80px.
        assert!(run_step(&mut editor, vec![egui::Event::PointerMoved(drag_start_pos)]));
        assert!(run_step(&mut editor, vec![egui::Event::PointerMoved(drag_pos)]));
        assert!(editor.is_resizing());
        assert!((editor.width - (start_width + 80.0)).abs() < 1.0e-3);
        assert!((editor.panel_rect(viewport).width() - (start_width + 80.0)).abs() < 1.0e-3);

        // Release pointer and ensure drag state resets while keeping the resized width.
        assert!(run_step(
            &mut editor,
            vec![egui::Event::PointerButton {
                pos: drag_pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: Default::default(),
            }]
        ));
        assert!(editor.resize_start.is_none());
        assert!((editor.width - (start_width + 80.0)).abs() < 1.0e-3);
    }

    #[test]
    fn frame_title_right_fade_ramps_smoothly_across_right_margin() {
        assert_eq!(frame_title_right_fade(50.0, 100.0, 140.0), 1.0);
        assert_eq!(frame_title_right_fade(100.0, 100.0, 140.0), 1.0);
        assert!((frame_title_right_fade(120.0, 100.0, 140.0) - 0.5).abs() < 1.0e-6);
        assert_eq!(frame_title_right_fade(140.0, 100.0, 140.0), 0.0);
        assert_eq!(frame_title_right_fade(180.0, 100.0, 140.0), 0.0);
    }

    #[test]
    fn upstream_lineage_walks_diamond_boolean_graph_and_is_cycle_safe() {
        let mut document = GraphDocument::new("lineage-test");
        for (id, x, y) in [
            ("root", 0.0, 0.0),
            ("left", -120.0, 140.0),
            ("right", 120.0, 140.0),
            ("aux", 300.0, 140.0),
            ("bool", 0.0, 300.0),
            ("downstream", 0.0, 460.0),
            ("unrelated", 600.0, 0.0),
        ] {
            document.nodes.push(nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: id.into(),
                node_type: "translate".into(),
                values: Default::default(),
                suppressed: false,
                x,
                y,
            });
        }
        for (from, to) in [
            ("root", "left"),
            ("root", "right"),
            ("left", "bool"),
            ("right", "bool"),
            ("aux", "bool"),
            ("bool", "downstream"),
        ] {
            document.connections.push(nodecraft_session::GraphConnection {
                from: from.into(),
                to: to.into(),
                input: "shape".into(),
                out: "shape".into(),
            });
        }

        let expected: HashSet<String> =
            ["root", "left", "right", "aux", "bool"].into_iter().map(str::to_owned).collect();
        assert_eq!(upstream_lineage(&document, "bool"), expected);
        assert!(upstream_lineage(&document, "missing").is_empty());

        // Introduce a cycle back to root and verify traversal still terminates cleanly.
        document.connections.push(nodecraft_session::GraphConnection {
            from: "bool".into(),
            to: "root".into(),
            input: "shape".into(),
            out: "shape".into(),
        });
        assert_eq!(upstream_lineage(&document, "bool"), expected);
    }

    #[test]
    fn traced_lineage_and_hover_preview_update_state_and_highlight_cables_and_cards() {
        let mut document = GraphDocument::new("trace-visuals");
        for (id, x, y) in
            [("a", 0.0, 0.0), ("b", 0.0, 200.0), ("c", 400.0, 0.0), ("d", 400.0, 200.0)]
        {
            document.nodes.push(nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: id.into(),
                node_type: "translate".into(),
                values: Default::default(),
                suppressed: false,
                x,
                y,
            });
        }
        for (from, to) in [("a", "b"), ("c", "d")] {
            document.connections.push(nodecraft_session::GraphConnection {
                from: from.into(),
                to: to.into(),
                input: "shape".into(),
                out: "shape".into(),
            });
        }

        let mut editor = NodeEditor::default();
        editor.geometry_key = Some(42);
        let lineage = upstream_lineage(&document, "b");
        editor.set_traced_lineage(Some("b".into()), lineage.clone());
        assert_eq!(editor.traced_primary.as_deref(), Some("b"));
        assert_eq!(editor.traced_lineage, lineage);
        assert!(editor.geometry_key.is_none(), "setting traced lineage must invalidate geometry");

        editor.geometry_key = Some(99);
        editor.set_hover_preview_node(Some("c".into()));
        assert_eq!(editor.hover_preview_node.as_deref(), Some("c"));
        assert_eq!(
            editor.geometry_key,
            Some(99),
            "setting hover preview must not invalidate card/cable geometry"
        );

        let theme = crate::theme::CanvasTheme::default();
        let trace = editor.trace_state();
        let ordered = ordered_cable_connections(&document, &HashSet::new(), &HashSet::new(), trace);
        assert_eq!(
            ordered,
            vec![1, 0],
            "traced cable a->b should paint on top of unrelated cable c->d"
        );

        let cables = build_cables_for(
            CableRouting::J,
            &document,
            &HashSet::new(),
            &HashSet::new(),
            &theme,
            trace,
        );
        assert_eq!(cables.len(), 2);
        assert_eq!(cables[0].core, theme.f32(theme.cable));
        assert_eq!(cables[1].core, theme.f32(theme.cable_selected));

        let shapes = build_shape_instances(
            &document,
            &HashSet::new(),
            &[],
            None,
            &theme,
            &HashMap::new(),
            trace,
        );
        let card_shapes: Vec<&ShapeInstance> =
            shapes.iter().filter(|shape| shape.kind == 0.0).collect();
        assert_eq!(card_shapes.len(), 4);
        let highlight_rgba = theme.f32(theme.highlight);
        let border_rgba = theme.f32(theme.card_border);
        // a = lineage, b = primary, c = hover_preview, d = none
        assert_eq!(card_shapes[0].stroke, highlight_rgba);
        assert_eq!(card_shapes[0].stroke_width, 2.5);
        assert_eq!(card_shapes[1].stroke, highlight_rgba);
        assert_eq!(card_shapes[1].stroke_width, 3.2);
        assert_eq!(card_shapes[2].stroke, highlight_rgba);
        assert_eq!(card_shapes[2].stroke_width, 3.2);
        assert_eq!(card_shapes[3].stroke, border_rgba);
        assert_eq!(card_shapes[3].stroke_width, 2.0);

        editor.geometry_key = Some(7);
        editor.clear_traced_lineage();
        assert!(editor.traced_primary.is_none());
        assert!(editor.traced_lineage.is_empty());
        assert!(editor.geometry_key.is_none());
    }

    #[test]
    fn focus_node_smoothly_pans_without_changing_zoom() {
        let mut document = GraphDocument::new("focus-test");
        let target_node = nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "target".into(),
            node_type: "translate".into(),
            values: Default::default(),
            suppressed: false,
            x: 640.0,
            y: 420.0,
        };
        document.nodes.push(target_node.clone());

        let mut editor = NodeEditor::default();
        editor.zoom = 1.35;
        editor.pan = Vec2::new(10.0, 20.0);

        // Before the first frame establishes a viewport, focus_node queues the target.
        editor.focus_node("target", &document);
        assert_eq!(editor.pending_focus_node.as_deref(), Some("target"));
        assert_eq!(editor.zoom, 1.35);

        // Once a viewport is known, focus_node starts a smooth pan animation that
        // centers the node in the visible canvas without changing zoom.
        let viewport = Rect::from_min_size(Pos2::new(0.0, 40.0), Vec2::new(1280.0, 800.0));
        editor.last_viewport = Some(viewport);
        editor.focus_node("target", &document);
        assert!(editor.pending_focus_node.is_none());
        assert_eq!(editor.zoom, 1.35);
        assert!(editor.view_animation.is_none());
        let anim = editor.pan_animation.as_ref().expect("focus_node must start a pan animation");
        assert_eq!(anim.start_pan, Vec2::new(10.0, 20.0));

        let canvas = editor.visible_graph_rect(viewport);
        let centered_rect = node_rect(&target_node, canvas, anim.target_pan, editor.zoom);
        assert!((centered_rect.center().x - canvas.center().x).abs() < 1.0e-3);
        assert!((centered_rect.center().y - canvas.center().y).abs() < 1.0e-3);

        // Focusing a non-existent node is a clean no-op.
        let before_target = anim.target_pan;
        editor.focus_node("nonexistent", &document);
        assert_eq!(editor.zoom, 1.35);
        assert_eq!(editor.pan_animation.as_ref().unwrap().target_pan, before_target);
    }

    #[test]
    fn scatter_mirror_and_circularpattern_use_contract_geometry_ports() {
        let make = |node_type: &str| nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: node_type.into(),
            node_type: node_type.into(),
            values: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };

        let scatter = make("scatter");
        let scatter_ports = node_inputs(&scatter);
        assert_eq!(&scatter_ports[..2], &["shape", "points"]);
        assert!(!inlet_is_data(&scatter, "shape"));
        assert!(!inlet_is_data(&scatter, "points"));
        assert!(inlet_is_data(&scatter, "count"));

        let mirror = make("mirror");
        let mirror_ports = node_inputs(&mirror);
        assert_eq!(&mirror_ports[..2], &["shape", "plane"]);
        assert!(!inlet_is_data(&mirror, "plane"));

        let pattern = make("circularpattern");
        let pattern_ports = node_inputs(&pattern);
        assert_eq!(&pattern_ports[..2], &["shape", "axis"]);
        assert!(!inlet_is_data(&pattern, "axis"));
    }

    #[test]
    fn data_cables_use_orange_theme_colors() {
        let mut document = GraphDocument::new("data-cables");
        document.nodes = vec![
            nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: "params".into(),
                node_type: "parameters".into(),
                x: 0.0,
                y: 0.0,
                suppressed: false,
                values: serde_json::json!({ "entries": { "r": 12.0 } }),
            },
            nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: "cyl".into(),
                node_type: "solid".into(),
                x: 0.0,
                y: 160.0,
                suppressed: false,
                values: serde_json::json!({ "primitiveType": "cylinder" }),
            },
            nodecraft_session::GraphNode {
                expressions: Default::default(),
                id: "move".into(),
                node_type: "translate".into(),
                x: 0.0,
                y: 320.0,
                suppressed: false,
                values: serde_json::json!({}),
            },
        ];
        document.connections = vec![
            nodecraft_session::GraphConnection {
                from: "params".into(),
                out: "r".into(),
                to: "cyl".into(),
                input: "radius".into(),
            },
            nodecraft_session::GraphConnection {
                from: "cyl".into(),
                out: "shape".into(),
                to: "move".into(),
                input: "shape".into(),
            },
        ];

        let theme = crate::theme::CanvasTheme::default();
        let unselected = build_cables(&document, &HashSet::new(), &HashSet::new(), &theme);
        assert_eq!(unselected.len(), 2);
        assert_eq!(unselected[0].core, theme.f32(theme.data_cable));
        assert_eq!(unselected[1].core, theme.f32(theme.cable));

        let selected_nodes = HashSet::from(["cyl".to_owned()]);
        let highlighted = build_cables(&document, &selected_nodes, &HashSet::new(), &theme);
        assert_eq!(highlighted.len(), 2);
        assert_eq!(highlighted[0].core, theme.f32(theme.data_cable_selected));
        assert_eq!(highlighted[1].core, theme.f32(theme.cable_selected));
    }

    #[test]
    fn dragging_node_over_pointer_blocker_keeps_node_locked_during_autoscroll() {
        let mut editor = NodeEditor::default();
        let mut doc = GraphDocument::new("drag-over-dock");
        doc.nodes.push(nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "n1".into(),
            node_type: "solid".into(),
            x: 200.0,
            y: 200.0,
            suppressed: false,
            values: serde_json::json!({"primitiveType": "box"}),
        });
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let panel = editor.panel_rect(screen);
        let canvas = panel_canvas(panel);
        // Simulate the left tool dock sitting right inside the left autoscroll margin.
        let dock_blocker = Rect::from_min_size(
            Pos2::new(panel.min.x + 12.0, panel.min.y + 80.0),
            Vec2::new(56.0, 420.0),
        );
        editor.set_pointer_blockers(vec![dock_blocker]);

        let start_pointer = Pos2::new(panel.min.x + 240.0, panel.min.y + 200.0);
        let dock_pointer = dock_blocker.center();
        editor.node_drag = Some(NodeDrag {
            primary: Some("n1".to_owned()),
            ids: vec!["n1".to_owned()],
            notes: Vec::new(),
            gesture: 1,
            last_pointer: start_pointer,
            shake: ShakeDetector::default(),
        });

        let pan_before = editor.pan;
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(screen),
            events: vec![
                egui::Event::PointerMoved(dock_pointer),
                egui::Event::PointerButton {
                    pos: dock_pointer,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: Default::default(),
                },
            ],
            ..Default::default()
        };
        let mut emitted = Vec::new();
        let mut out = ctx.run_ui(input, |ui| {
            emitted = editor.show(
                ui.ctx(),
                screen,
                &doc,
                &HashSet::from(["n1".to_owned()]),
                &HashSet::new(),
                None,
                None,
            );
        });
        out.textures_delta.clear();
        let pan_after = editor.pan;
        assert!(
            pan_after != pan_before,
            "dragging over the left tool dock should still trigger edge autoscroll (canvas={canvas:?})"
        );
        let moved = emitted.iter().find_map(|action| match action {
            NodeEditorAction::MoveNodes { positions, .. } => Some(positions.clone()),
            _ => None,
        });
        assert!(
            moved.is_some(),
            "MoveNodes must NOT be cleared by pointer_blockers while a node drag is active"
        );
    }

    #[test]
    fn unconnectable_wire_targets_flag_invalid_for_same_direction_self_and_cycles() {
        let mut doc = GraphDocument::new("wire-validity");
        doc.nodes.push(nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "a".to_owned(),
            node_type: "primitive".to_owned(),
            values: serde_json::json!({"primitiveType": "box"}),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        doc.nodes.push(nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "b".to_owned(),
            node_type: "translate".to_owned(),
            values: serde_json::json!({}),
            suppressed: false,
            x: 0.0,
            y: 200.0,
        });
        doc.nodes.push(nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "c".to_owned(),
            node_type: "translate".to_owned(),
            values: serde_json::json!({}),
            suppressed: false,
            x: 0.0,
            y: 400.0,
        });
        doc.connections.push(nodecraft_session::GraphConnection {
            from: "a".to_owned(),
            to: "b".to_owned(),
            out: "shape".to_owned(),
            input: "shape".to_owned(),
        });
        doc.connections.push(nodecraft_session::GraphConnection {
            from: "b".to_owned(),
            to: "c".to_owned(),
            out: "shape".to_owned(),
            input: "shape".to_owned(),
        });

        let a_out = WirePort {
            node_id: "a".into(),
            port: "shape".into(),
            is_input: false,
            position: Pos2::ZERO,
        };
        let b_in = WirePort {
            node_id: "b".into(),
            port: "shape".into(),
            is_input: true,
            position: Pos2::ZERO,
        };
        let b_out = WirePort {
            node_id: "b".into(),
            port: "shape".into(),
            is_input: false,
            position: Pos2::ZERO,
        };
        let c_out = WirePort {
            node_id: "c".into(),
            port: "shape".into(),
            is_input: false,
            position: Pos2::ZERO,
        };

        // Output -> output (same direction) must flag Invalid.
        assert_eq!(wire_drop_outcome(&doc, &a_out, &b_out), WireDropOutcome::Invalid);
        // Self-loop (same node) must flag Invalid.
        assert_eq!(wire_drop_outcome(&doc, &b_out, &b_in), WireDropOutcome::Invalid);
        // Cycle (downstream c.out -> upstream b.in) must flag Invalid.
        assert_eq!(wire_drop_outcome(&doc, &c_out, &b_in), WireDropOutcome::Invalid);
        // Forward valid connection (a.out -> c.in) must succeed.
        let c_in = WirePort {
            node_id: "c".into(),
            port: "shape".into(),
            is_input: true,
            position: Pos2::ZERO,
        };
        assert_eq!(wire_drop_outcome(&doc, &a_out, &c_in), WireDropOutcome::Direct);
    }

    #[test]
    fn dragged_wire_origin_tracks_canvas_pan_and_zoom() {
        let mut doc = GraphDocument::new("wire-pan");
        doc.nodes.push(nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: "n1".to_owned(),
            node_type: "primitive".to_owned(),
            values: serde_json::json!({"primitiveType": "box"}),
            suppressed: false,
            x: 120.0,
            y: 80.0,
        });
        let canvas = Rect::from_min_size(Pos2::new(40.0, 20.0), Vec2::new(1000.0, 700.0));
        let pan0 = Vec2::new(10.0, 20.0);
        let zoom0 = 1.0;

        let rect0 = node_rect(&doc.nodes[0], canvas, pan0, zoom0);
        let out_pos0 = Pos2::new(port_x(rect0, 0, 1, zoom0), rect0.max.y);
        let origin = port_at(&doc, canvas, pan0, zoom0, out_pos0).expect("origin port");
        assert_eq!(port_screen_position(&doc, &origin, canvas, pan0, zoom0), out_pos0);

        // Pan and zoom the canvas while holding the wire drag: origin must track the
        // live port position, not the stale drag-start snapshot in `origin.position`.
        let pan1 = Vec2::new(-180.0, 95.0);
        let zoom1 = 1.5;
        let live_pos = port_screen_position(&doc, &origin, canvas, pan1, zoom1);
        let rect1 = node_rect(&doc.nodes[0], canvas, pan1, zoom1);
        let expected1 = Pos2::new(port_x(rect1, 0, 1, zoom1), rect1.max.y);
        assert_eq!(live_pos, expected1);
        assert_ne!(live_pos, origin.position);
    }

    #[test]
    fn parse_pan_grab_key_handles_space_letters_and_empty() {
        assert_eq!(parse_pan_grab_key("Space"), Some(egui::Key::Space));
        assert_eq!(parse_pan_grab_key("  spacebar "), Some(egui::Key::Space));
        assert_eq!(parse_pan_grab_key("H"), Some(egui::Key::H));
        assert_eq!(parse_pan_grab_key(""), None);
        assert_eq!(parse_pan_grab_key("   "), None);
    }

    #[test]
    fn spacebar_grab_pans_canvas_with_grab_hand_cursors() {
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let doc = GraphDocument::new("space-pan");
        let mut editor = NodeEditor::default();
        editor.set_maximized(true);
        let selected = HashSet::new();
        let selected_conns = HashSet::new();
        let run = |editor: &mut NodeEditor, events: Vec<egui::Event>| -> egui::CursorIcon {
            let mut out = ctx.run_ui(
                egui::RawInput { screen_rect: Some(screen), events, ..Default::default() },
                |ui| {
                    let _ = editor.show(ui, screen, &doc, &selected, &selected_conns, None, None);
                },
            );
            out.textures_delta.clear();
            out.platform_output.cursor_icon
        };

        // Settle initial view.
        run(&mut editor, vec![]);
        let before = editor.pan;
        let start = Pos2::new(400.0, 300.0);
        let end = Pos2::new(480.0, 350.0);

        // Hold Space over canvas -> open grab hand cursor.
        let cursor = run(
            &mut editor,
            vec![
                egui::Event::PointerMoved(start),
                egui::Event::Key {
                    key: egui::Key::Space,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        assert_eq!(cursor, egui::CursorIcon::Grab);

        // Press primary + drag while Space is held -> grabbing hand cursor, pans canvas, no lasso.
        let cursor = run(
            &mut editor,
            vec![egui::Event::PointerButton {
                pos: start,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            }],
        );
        assert_eq!(cursor, egui::CursorIcon::Grabbing);
        assert!(editor.lasso.is_none());

        let cursor = run(&mut editor, vec![egui::Event::PointerMoved(end)]);
        assert_eq!(cursor, egui::CursorIcon::Grabbing);
        assert!(editor.lasso.is_none());
        assert_eq!(editor.pan - before, end - start);

        // Release primary -> stops grabbing.
        run(
            &mut editor,
            vec![egui::Event::PointerButton {
                pos: end,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
        );
        assert!(!editor.pan_grabbing);
    }

    #[test]
    fn polymorphic_2d_boolean_scale_and_thicken_resolve_to_2d_sketch_output() {
        let make_node = |id: &str, node_type: &str| nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: id.to_owned(),
            node_type: node_type.to_owned(),
            values: serde_json::json!({}),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let mut doc = GraphDocument::new("polymorphic-2d");
        doc.nodes = vec![
            make_node("sk", "sketch"),
            make_node("sc", "scale"),
            make_node("bool", "boolean"),
            make_node("th", "thicken"),
            make_node("off", "offsetcurve"),
            make_node("sw", "sweep"),
            make_node("ext", "extrude"),
            make_node("fil", "fillet"),
            make_node("bx", "primitive"),
            make_node("bool3d", "boolean"),
            make_node("free_bool", "boolean"),
        ];
        doc.connections = vec![
            nodecraft_session::GraphConnection {
                from: "sk".into(),
                to: "sc".into(),
                out: "sketch".into(),
                input: "shape".into(),
            },
            nodecraft_session::GraphConnection {
                from: "sc".into(),
                to: "bool".into(),
                out: "shape".into(),
                input: "a".into(),
            },
            nodecraft_session::GraphConnection {
                from: "sk".into(),
                to: "bool".into(),
                out: "sketch".into(),
                input: "b".into(),
            },
            nodecraft_session::GraphConnection {
                from: "sk".into(),
                to: "th".into(),
                out: "sketch".into(),
                input: "shape".into(),
            },
            nodecraft_session::GraphConnection {
                from: "bx".into(),
                to: "bool3d".into(),
                out: "shape".into(),
                input: "a".into(),
            },
        ];

        let find = |id: &str| doc.nodes.iter().find(|n| n.id == id).unwrap();
        let port = |id: &str, name: &str, is_input: bool| WirePort {
            node_id: id.into(),
            port: name.into(),
            is_input,
            position: Pos2::ZERO,
        };

        // Sketch -> Scale -> Boolean resolves Scale, Boolean, and Thicken outputs to 2D sketch.
        assert_eq!(resolved_port_type(&doc, find("sc"), "shape", false), "2D");
        assert_eq!(resolved_port_type(&doc, find("bool"), "shape", false), "2D");
        assert_eq!(resolved_port_type(&doc, find("th"), "shape", false), "2D");
        assert_eq!(resolved_port_display_name("shape", "2D", false), "sketch");
        assert_eq!(resolved_port_type(&doc, find("bool"), "a", true), "2D");
        assert_eq!(resolved_port_type(&doc, find("bool"), "b", true), "2D");

        // 2D Boolean output connects cleanly to 2D-only and polymorphic targets, not 3D-only.
        let bool_out = port("bool", "shape", false);
        assert!(port_compatible(&doc, &bool_out, &port("off", "profile", true)));
        assert!(port_compatible(&doc, &bool_out, &port("sw", "profile", true)));
        assert!(port_compatible(&doc, &bool_out, &port("ext", "profile", true)));
        assert!(!port_compatible(&doc, &bool_out, &port("fil", "shape", true)));

        // 3D Boolean resolves to 3D output, constrains sibling input `b` to 3D (rejects 2D sketch),
        // connects to 3D-only Fillet, and rejects 2D-only Offset Curve.
        assert_eq!(resolved_port_type(&doc, find("bool3d"), "shape", false), "3D");
        assert_eq!(resolved_port_display_name("shape", "3D", false), "shape");
        assert_eq!(resolved_port_type(&doc, find("bool3d"), "b", true), "3D");
        let bool3d_out = port("bool3d", "shape", false);
        assert!(port_compatible(&doc, &bool3d_out, &port("fil", "shape", true)));
        assert!(!port_compatible(&doc, &bool3d_out, &port("off", "profile", true)));
        assert!(!port_compatible(&doc, &port("sk", "sketch", false), &port("bool3d", "b", true)));

        // Unconnected Boolean stays polymorphic ("ANY") and can pre-wire to 2D or 3D targets.
        assert_eq!(resolved_port_type(&doc, find("free_bool"), "shape", false), "ANY");
        let free_out = port("free_bool", "shape", false);
        assert!(port_compatible(&doc, &free_out, &port("off", "profile", true)));
        assert!(port_compatible(&doc, &free_out, &port("fil", "shape", true)));
    }
}
