//! Interactive in-canvas 2D Engineering Drawing editor.
//!
//! Renders the structured [`DrawingSheet`] produced by the `drawing` node
//! directly inside the node-editor pane (mirroring the embedded script editor),
//! using a single [`SheetTransform`] for sheet geometry, projected views,
//! hit testing, endpoint snapping, and annotations.

use std::collections::BTreeMap;

use eframe::egui;
use nodecraft_engine::{DrawingSheet, DrawingUserDimension, DrawingUserNote, DrawingViewData};

/// Active interactive tool in the 2D Drawing dock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DrawingTool {
    /// Select and drag orthographic/isometric views or annotations.
    #[default]
    SelectMove,
    /// Pan the drawing sheet.
    Pan,
    /// Place a point-to-point linear dimension in millimetres.
    Dimension,
    /// Place a leader callout note on the sheet.
    Note,
}

impl DrawingTool {
    pub const ALL: [Self; 4] = [Self::SelectMove, Self::Pan, Self::Dimension, Self::Note];

    pub const fn label(self) -> &'static str {
        match self {
            Self::SelectMove => "Select / Move View",
            Self::Pan => "Pan Sheet",
            Self::Dimension => "Linear Dimension",
            Self::Note => "Callout Note",
        }
    }

    pub const fn shortcut_hint(self) -> &'static str {
        match self {
            Self::SelectMove => "V — Drag views to reposition, click annotations to select",
            Self::Pan => "H — Drag to pan sheet, scroll to zoom",
            Self::Dimension => "D — Click two points (snaps to endpoints) to measure",
            Self::Note => "N — Click anchor point, then click label position",
        }
    }
}

#[derive(Clone, Debug)]
struct ViewDrag {
    view_id: String,
    start_sheet: [f64; 2],
    live_delta: [f64; 2],
}

/// Persistent UI state for the active 2D Drawing editor session.
#[derive(Clone, Debug)]
pub struct DrawingEditorState {
    pub node_id: String,
    pub display_name: String,
    pub active_tool: DrawingTool,
    /// Pan offset in screen pixels relative to the centered sheet.
    pub pan: egui::Vec2,
    /// Scale factor (screen pixels per sheet pixel).
    pub zoom: f32,
    /// Auto-fit the sheet to the canvas rect on next paint.
    pub fit_requested: bool,
    pub show_frames: bool,
    pub show_auto_dims: bool,
    pub show_hidden_lines: bool,
    pub selected_view: Option<String>,
    pub selected_dim: Option<usize>,
    pub selected_note: Option<usize>,
    dragging_view: Option<ViewDrag>,
    pending_dim_p1: Option<[f64; 2]>,
    pending_note_anchor: Option<[f64; 2]>,
    editing_note: Option<usize>,
    editing_note_buf: String,
    editing_note_focus: bool,
}

impl DrawingEditorState {
    pub fn open(node_id: String, display_name: String) -> Self {
        Self {
            node_id,
            display_name,
            active_tool: DrawingTool::SelectMove,
            pan: egui::Vec2::ZERO,
            zoom: 0.75,
            fit_requested: true,
            show_frames: true,
            show_auto_dims: true,
            show_hidden_lines: false,
            selected_view: None,
            selected_dim: None,
            selected_note: None,
            dragging_view: None,
            pending_dim_p1: None,
            pending_note_anchor: None,
            editing_note: None,
            editing_note_buf: String::new(),
            editing_note_focus: false,
        }
    }

    pub fn request_fit(&mut self) {
        self.fit_requested = true;
    }

    pub fn set_tool(&mut self, tool: DrawingTool) {
        self.active_tool = tool;
        self.pending_dim_p1 = None;
        self.pending_note_anchor = None;
        self.dragging_view = None;
    }

    pub fn cancel_pending_interaction(&mut self) -> bool {
        if self.editing_note.is_some() {
            self.editing_note = None;
            return true;
        }
        if self.pending_dim_p1.is_some()
            || self.pending_note_anchor.is_some()
            || self.dragging_view.is_some()
        {
            self.pending_dim_p1 = None;
            self.pending_note_anchor = None;
            self.dragging_view = None;
            return true;
        }
        false
    }
}

/// Mutations requested by the 2D Drawing editor on a frame.
#[derive(Clone, Debug, Default)]
pub struct DrawingEditorOutput {
    pub view_offsets_changed: Option<BTreeMap<String, [f64; 2]>>,
    pub user_dimensions_changed: Option<Vec<DrawingUserDimension>>,
    pub user_notes_changed: Option<Vec<DrawingUserNote>>,
    pub export_svg_requested: bool,
    pub close_requested: bool,
}

/// Single transform mapping between sheet coordinates `(0..sheet.width, 0..sheet.height)`
/// and screen coordinates inside the node canvas panel.
#[derive(Clone, Copy, Debug)]
pub struct SheetTransform {
    origin: egui::Pos2,
    scale: f32,
}

impl SheetTransform {
    pub fn from_panel(
        panel: egui::Rect,
        sheet_w: f64,
        sheet_h: f64,
        pan: egui::Vec2,
        zoom: f32,
    ) -> Self {
        let scale = zoom.clamp(0.15, 8.0);
        let size = egui::vec2(sheet_w as f32 * scale, sheet_h as f32 * scale);
        let center = panel.center() + pan;
        let origin = center - size * 0.5;
        Self { origin, scale }
    }

    pub fn sheet_to_screen(self, p: [f64; 2]) -> egui::Pos2 {
        egui::pos2(
            self.origin.x + p[0] as f32 * self.scale,
            self.origin.y + p[1] as f32 * self.scale,
        )
    }

    pub fn screen_to_sheet(self, p: egui::Pos2) -> [f64; 2] {
        [((p.x - self.origin.x) / self.scale) as f64, ((p.y - self.origin.y) / self.scale) as f64]
    }

    pub fn rect_to_screen(self, x: f64, y: f64, w: f64, h: f64) -> egui::Rect {
        egui::Rect::from_min_max(self.sheet_to_screen([x, y]), self.sheet_to_screen([x + w, y + h]))
    }

    pub fn scale(self) -> f32 {
        self.scale
    }

    /// Font size locked strictly to the sheet-to-screen scale (no floor/ceiling
    /// clamp that would cause text to drift relative to sheet geometry).
    pub fn font_size(self, sheet_px: f32) -> f32 {
        (sheet_px * self.scale).max(1.0)
    }
}

fn fit_zoom(panel: egui::Rect, sheet_w: f64, sheet_h: f64) -> f32 {
    let margin_x = 96.0;
    let margin_y = 84.0;
    let avail_w = (panel.width() - margin_x).max(120.0);
    let avail_h = (panel.height() - margin_y).max(120.0);
    ((avail_w / sheet_w.max(1.0) as f32).min(avail_h / sheet_h.max(1.0) as f32)).clamp(0.15, 4.0)
}

/// Snap a sheet-space cursor position to the nearest projected geometry endpoint
/// within `snap_radius_px` screen pixels.
fn snap_to_sheet_endpoint(
    sheet: &DrawingSheet,
    cursor_sheet: [f64; 2],
    scale: f32,
    snap_radius_px: f32,
) -> Option<[f64; 2]> {
    let max_dist_sheet = (snap_radius_px / scale.max(0.05)) as f64;
    let mut best_dist_sq = max_dist_sheet * max_dist_sheet;
    let mut best = None;
    for view in &sheet.views {
        // Quick reject by padded viewport bounds.
        if cursor_sheet[0] < view.x - max_dist_sheet
            || cursor_sheet[0] > view.x + view.w + max_dist_sheet
            || cursor_sheet[1] < view.y - max_dist_sheet
            || cursor_sheet[1] > view.y + view.h + max_dist_sheet
        {
            continue;
        }
        for seg in &view.segments {
            for pt in [[seg[0], seg[1]], [seg[2], seg[3]]] {
                let dx = pt[0] - cursor_sheet[0];
                let dy = pt[1] - cursor_sheet[1];
                let d2 = dx * dx + dy * dy;
                if d2 < best_dist_sq {
                    best_dist_sq = d2;
                    best = Some(pt);
                }
            }
        }
    }
    best
}

fn hit_test_view(sheet: &DrawingSheet, pt: [f64; 2]) -> Option<&DrawingViewData> {
    // Iterate in reverse so later/topmost views win overlap.
    sheet
        .views
        .iter()
        .rev()
        .find(|v| pt[0] >= v.x && pt[0] <= v.x + v.w && pt[1] >= v.y && pt[1] <= v.y + v.h)
}

fn hit_test_user_dim(sheet: &DrawingSheet, pt: [f64; 2], tol: f64) -> Option<usize> {
    for (idx, dim) in sheet.user_dimensions.iter().enumerate().rev() {
        let dx = dim.p2[0] - dim.p1[0];
        let dy = dim.p2[1] - dim.p1[1];
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1.0e-3 {
            continue;
        }
        let nx = -dy / len;
        let ny = dx / len;
        let d1 = [dim.p1[0] + nx * dim.offset, dim.p1[1] + ny * dim.offset];
        let d2 = [dim.p2[0] + nx * dim.offset, dim.p2[1] + ny * dim.offset];
        let mx = 0.5 * (d1[0] + d2[0]);
        let my = 0.5 * (d1[1] + d2[1]);
        if (pt[0] - mx).hypot(pt[1] - my) <= tol.max(18.0) {
            return Some(idx);
        }
    }
    None
}

fn hit_test_user_note(sheet: &DrawingSheet, pt: [f64; 2], tol: f64) -> Option<usize> {
    for (idx, note) in sheet.user_notes.iter().enumerate().rev() {
        if (pt[0] - note.pos[0]).hypot(pt[1] - note.pos[1]) <= tol.max(24.0)
            || (pt[0] - note.anchor[0]).hypot(pt[1] - note.anchor[1]) <= tol.max(12.0)
        {
            return Some(idx);
        }
    }
    None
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

fn draw_dashed_rect(
    painter: &egui::Painter,
    rect: egui::Rect,
    stroke: egui::Stroke,
    dash: f32,
    gap: f32,
) {
    let edges = [
        (rect.left_top(), rect.right_top()),
        (rect.right_top(), rect.right_bottom()),
        (rect.right_bottom(), rect.left_bottom()),
        (rect.left_bottom(), rect.left_top()),
    ];
    let step = (dash + gap).max(2.0);
    for (a, b) in edges {
        let delta = b - a;
        let len = delta.length();
        if len < 0.5 {
            continue;
        }
        let dir = delta / len;
        let mut t = 0.0;
        while t < len {
            let t1 = (t + dash).min(len);
            painter.line_segment([a + dir * t, a + dir * t1], stroke);
            t += step;
        }
    }
}

/// Render the interactive 2D Drawing editor inside `panel_rect`.
pub fn show(
    ui: &mut egui::Ui,
    panel_rect: egui::Rect,
    state: &mut DrawingEditorState,
    sheet: Option<&DrawingSheet>,
) -> DrawingEditorOutput {
    let mut output = DrawingEditorOutput::default();
    let theme = crate::theme::get();

    // Reserve top strip for the shared breadcrumb bar (y = panel.min.y..+34)
    // and bottom strip for the info / export bar (y = panel.max.y - 38..max.y).
    let canvas_rect = egui::Rect::from_min_max(
        egui::pos2(panel_rect.min.x, panel_rect.min.y + 34.0),
        egui::pos2(panel_rect.max.x, (panel_rect.max.y - 38.0).max(panel_rect.min.y + 80.0)),
    );

    // Keyboard shortcuts when no text box has focus.
    if !ui.ctx().egui_wants_keyboard_input() {
        ui.ctx().input(|input| {
            if input.key_pressed(egui::Key::V) {
                state.set_tool(DrawingTool::SelectMove);
            } else if input.key_pressed(egui::Key::H) {
                state.set_tool(DrawingTool::Pan);
            } else if input.key_pressed(egui::Key::D) {
                state.set_tool(DrawingTool::Dimension);
            } else if input.key_pressed(egui::Key::N) {
                state.set_tool(DrawingTool::Note);
            } else if input.key_pressed(egui::Key::F) {
                state.request_fit();
            } else if input.key_pressed(egui::Key::Escape) {
                if !state.cancel_pending_interaction() {
                    output.close_requested = true;
                }
            } else if (input.key_pressed(egui::Key::Delete)
                || input.key_pressed(egui::Key::Backspace))
                && let Some(sheet) = sheet
            {
                if let Some(dim_idx) = state.selected_dim
                    && dim_idx < sheet.user_dimensions.len()
                {
                    let mut dims = sheet.user_dimensions.clone();
                    dims.remove(dim_idx);
                    state.selected_dim = None;
                    output.user_dimensions_changed = Some(dims);
                } else if let Some(note_idx) = state.selected_note
                    && note_idx < sheet.user_notes.len()
                {
                    let mut notes = sheet.user_notes.clone();
                    notes.remove(note_idx);
                    state.selected_note = None;
                    output.user_notes_changed = Some(notes);
                }
            }
        });
    }

    let Some(sheet) = sheet else {
        let painter = ui.painter_at(canvas_rect);
        painter.text(
            canvas_rect.center(),
            egui::Align2::CENTER_CENTER,
            "Connect a 3D shape to this 2D Drawing node to generate orthographic views.",
            egui::FontId::proportional(13.0),
            theme.color(theme.muted),
        );
        return output;
    };

    if state.fit_requested {
        state.zoom = fit_zoom(canvas_rect, sheet.width, sheet.height);
        state.pan = egui::Vec2::ZERO;
        state.fit_requested = false;
    }

    let response = ui.allocate_rect(canvas_rect, egui::Sense::click_and_drag());
    let space_down = ui.ctx().input(|i| i.key_down(egui::Key::Space));
    let middle_drag = ui.ctx().input(|i| i.pointer.middle_down());

    // Handle zoom toward pointer via scroll wheel / pinch.
    if response.hovered() {
        let (scroll_delta, zoom_delta, pointer_pos) =
            ui.ctx().input(|i| (i.smooth_scroll_delta, i.zoom_delta(), i.pointer.hover_pos()));
        if (zoom_delta - 1.0).abs() > 1.0e-4 {
            let old_xform = SheetTransform::from_panel(
                canvas_rect,
                sheet.width,
                sheet.height,
                state.pan,
                state.zoom,
            );
            let anchor = pointer_pos.unwrap_or_else(|| canvas_rect.center());
            let before = old_xform.screen_to_sheet(anchor);
            state.zoom = (state.zoom * zoom_delta).clamp(0.15, 8.0);
            let new_xform = SheetTransform::from_panel(
                canvas_rect,
                sheet.width,
                sheet.height,
                state.pan,
                state.zoom,
            );
            let after = new_xform.sheet_to_screen(before);
            state.pan += anchor - after;
        } else if scroll_delta.length_sq() > 0.0 {
            let cmd = ui.ctx().input(|i| i.modifiers.command || i.modifiers.ctrl);
            if cmd {
                let factor = (1.0 + scroll_delta.y * 0.004).clamp(0.7, 1.4);
                let old_xform = SheetTransform::from_panel(
                    canvas_rect,
                    sheet.width,
                    sheet.height,
                    state.pan,
                    state.zoom,
                );
                let anchor = pointer_pos.unwrap_or_else(|| canvas_rect.center());
                let before = old_xform.screen_to_sheet(anchor);
                state.zoom = (state.zoom * factor).clamp(0.15, 8.0);
                let new_xform = SheetTransform::from_panel(
                    canvas_rect,
                    sheet.width,
                    sheet.height,
                    state.pan,
                    state.zoom,
                );
                let after = new_xform.sheet_to_screen(before);
                state.pan += anchor - after;
            } else {
                state.pan += scroll_delta;
            }
        }
    }

    let xform =
        SheetTransform::from_panel(canvas_rect, sheet.width, sheet.height, state.pan, state.zoom);

    let hover_pos = response.hover_pos();
    let hover_sheet = hover_pos.map(|p| xform.screen_to_sheet(p));
    let snapped_sheet = if matches!(state.active_tool, DrawingTool::Dimension | DrawingTool::Note) {
        hover_sheet.and_then(|pt| snap_to_sheet_endpoint(sheet, pt, xform.scale(), 12.0))
    } else {
        None
    };

    // Pan interaction (Pan tool, middle-drag, or Space+drag).
    let is_panning = (state.active_tool == DrawingTool::Pan && response.dragged())
        || (middle_drag && response.dragged())
        || (space_down && response.dragged());
    if is_panning {
        state.pan += response.drag_delta();
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    } else if state.active_tool == DrawingTool::Pan || space_down {
        if response.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
        }
    } else {
        match state.active_tool {
            DrawingTool::SelectMove => {
                if response.drag_started_by(egui::PointerButton::Primary)
                    && let Some(pos) = response.interact_pointer_pos()
                {
                    let pt = xform.screen_to_sheet(pos);
                    if let Some(view) = hit_test_view(sheet, pt) {
                        state.selected_view = Some(view.id.clone());
                        state.selected_dim = None;
                        state.selected_note = None;
                        state.dragging_view = Some(ViewDrag {
                            view_id: view.id.clone(),
                            start_sheet: pt,
                            live_delta: [0.0, 0.0],
                        });
                    }
                }
                if response.dragged_by(egui::PointerButton::Primary)
                    && let Some(drag) = state.dragging_view.as_mut()
                    && let Some(pos) = response.interact_pointer_pos()
                {
                    let pt = xform.screen_to_sheet(pos);
                    drag.live_delta = [pt[0] - drag.start_sheet[0], pt[1] - drag.start_sheet[1]];
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                }
                if response.drag_stopped_by(egui::PointerButton::Primary)
                    && let Some(drag) = state.dragging_view.take()
                {
                    if drag.live_delta[0].hypot(drag.live_delta[1]) > 0.5 {
                        let mut offsets = BTreeMap::new();
                        for view in &sheet.views {
                            let mut off = view.offset;
                            if view.id == drag.view_id {
                                off[0] = (off[0] + drag.live_delta[0]).round();
                                off[1] = (off[1] + drag.live_delta[1]).round();
                            }
                            if off[0].abs() > 0.01 || off[1].abs() > 0.01 {
                                offsets.insert(view.id.clone(), off);
                            }
                        }
                        output.view_offsets_changed = Some(offsets);
                    }
                }
                if response.clicked_by(egui::PointerButton::Primary)
                    && let Some(pos) = response.interact_pointer_pos()
                {
                    let pt = xform.screen_to_sheet(pos);
                    let tol = (14.0 / xform.scale()) as f64;
                    if let Some(note_idx) = hit_test_user_note(sheet, pt, tol) {
                        state.selected_note = Some(note_idx);
                        state.selected_dim = None;
                        state.selected_view = None;
                    } else if let Some(dim_idx) = hit_test_user_dim(sheet, pt, tol) {
                        state.selected_dim = Some(dim_idx);
                        state.selected_note = None;
                        state.selected_view = None;
                    } else if let Some(view) = hit_test_view(sheet, pt) {
                        state.selected_view = Some(view.id.clone());
                        state.selected_dim = None;
                        state.selected_note = None;
                    } else {
                        state.selected_view = None;
                        state.selected_dim = None;
                        state.selected_note = None;
                    }
                }
                if response.double_clicked_by(egui::PointerButton::Primary)
                    && let Some(pos) = response.interact_pointer_pos()
                {
                    let pt = xform.screen_to_sheet(pos);
                    let tol = (16.0 / xform.scale()) as f64;
                    if let Some(note_idx) = hit_test_user_note(sheet, pt, tol) {
                        state.editing_note = Some(note_idx);
                        state.editing_note_buf = sheet.user_notes[note_idx].text.clone();
                        state.editing_note_focus = true;
                    }
                }
                if state.dragging_view.is_none()
                    && let Some(pt) = hover_sheet
                    && hit_test_view(sheet, pt).is_some()
                {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Move);
                }
            }
            DrawingTool::Dimension => {
                if response.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                }
                if response.clicked_by(egui::PointerButton::Primary)
                    && let Some(pos) = response.interact_pointer_pos()
                {
                    let pt = snapped_sheet.unwrap_or_else(|| xform.screen_to_sheet(pos));
                    if let Some(p1) = state.pending_dim_p1.take() {
                        if (pt[0] - p1[0]).hypot(pt[1] - p1[1]) > 1.0 {
                            let mut dims = sheet.user_dimensions.clone();
                            dims.push(DrawingUserDimension {
                                p1,
                                p2: pt,
                                offset: 22.0,
                                label: String::new(),
                            });
                            state.selected_dim = Some(dims.len() - 1);
                            output.user_dimensions_changed = Some(dims);
                        }
                    } else {
                        state.pending_dim_p1 = Some(pt);
                    }
                }
            }
            DrawingTool::Note => {
                if response.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                }
                if response.clicked_by(egui::PointerButton::Primary)
                    && let Some(pos) = response.interact_pointer_pos()
                {
                    let pt = snapped_sheet.unwrap_or_else(|| xform.screen_to_sheet(pos));
                    if let Some(anchor) = state.pending_note_anchor.take() {
                        let mut notes = sheet.user_notes.clone();
                        let idx = notes.len();
                        notes.push(DrawingUserNote { anchor, pos: pt, text: "NOTE".to_owned() });
                        state.selected_note = Some(idx);
                        state.editing_note = Some(idx);
                        state.editing_note_buf = "NOTE".to_owned();
                        state.editing_note_focus = true;
                        output.user_notes_changed = Some(notes);
                    } else {
                        state.pending_note_anchor = Some(pt);
                    }
                }
            }
            DrawingTool::Pan => {}
        }
    }

    // Paint the engineering sheet using the single SheetTransform.
    let painter = ui.painter_at(canvas_rect);
    let sheet_rect = xform.rect_to_screen(0.0, 0.0, sheet.width, sheet.height);

    // Subtle drop shadow + crisp white engineering paper.
    let shadow_rect = sheet_rect.translate(egui::vec2(0.0, 4.0)).expand(2.0);
    painter.rect_filled(shadow_rect, 3.0, egui::Color32::from_black_alpha(70));
    painter.rect_filled(sheet_rect, 1.5, egui::Color32::WHITE);

    // Outer & inner engineering borders (matching drawing.rs SVG).
    let outer_rect = xform.rect_to_screen(14.0, 14.0, sheet.width - 28.0, sheet.height - 28.0);
    let inner_rect = xform.rect_to_screen(22.0, 22.0, sheet.width - 44.0, sheet.height - 44.0);
    let ink_dark = egui::Color32::from_rgb(15, 23, 42);
    let ink_mid = egui::Color32::from_rgb(51, 65, 85);
    let dim_blue = egui::Color32::from_rgb(37, 99, 235);
    let dim_ext = egui::Color32::from_rgb(148, 163, 184);
    let frame_col = egui::Color32::from_rgb(203, 213, 225);
    let accent = theme.color(theme.accent);

    painter.rect_stroke(
        outer_rect,
        0.0,
        egui::Stroke::new((2.0 * xform.scale()).clamp(1.0, 3.0), ink_dark),
        egui::StrokeKind::Middle,
    );
    painter.rect_stroke(
        inner_rect,
        0.0,
        egui::Stroke::new((1.0 * xform.scale()).clamp(0.75, 2.0), ink_mid),
        egui::StrokeKind::Middle,
    );

    // Render each projected view.
    let hovered_view_id = if state.active_tool == DrawingTool::SelectMove {
        hover_sheet.and_then(|pt| hit_test_view(sheet, pt)).map(|v| v.id.as_str())
    } else {
        None
    };

    for view in &sheet.views {
        let drag_delta = state
            .dragging_view
            .as_ref()
            .filter(|d| d.view_id == view.id)
            .map(|d| d.live_delta)
            .unwrap_or([0.0, 0.0]);
        let vx = view.x + drag_delta[0];
        let vy = view.y + drag_delta[1];
        let vp_rect = xform.rect_to_screen(vx, vy, view.w, view.h);
        let is_selected = state.selected_view.as_deref() == Some(view.id.as_str());
        let is_hovered = hovered_view_id == Some(view.id.as_str());

        if state.show_frames || is_selected || is_hovered {
            let stroke = if is_selected {
                egui::Stroke::new(1.5, accent)
            } else if is_hovered {
                egui::Stroke::new(1.2, theme.with_alpha(theme.accent, 180))
            } else {
                egui::Stroke::new(0.8, frame_col)
            };
            draw_dashed_rect(&painter, vp_rect, stroke, 5.0, 3.5);
        }

        let vp_painter = painter.with_clip_rect(vp_rect.intersect(canvas_rect));
        let label_pos = xform.sheet_to_screen([vx + 10.0, vy + 14.0]);
        let label_size = xform.font_size(11.5);
        vp_painter.text(
            label_pos,
            egui::Align2::LEFT_CENTER,
            &view.label,
            egui::FontId::proportional(label_size),
            if is_selected { accent } else { ink_mid },
        );

        if state.show_hidden_lines && !view.hidden_segments.is_empty() {
            let hidden_stroke = egui::Stroke::new(
                (0.9 * xform.scale()).clamp(0.65, 1.6),
                egui::Color32::from_rgb(148, 163, 184),
            );
            let dash = (5.0 * xform.scale()).clamp(3.0, 9.0);
            let gap = (3.5 * xform.scale()).clamp(2.0, 6.0);
            let step = (dash + gap).max(2.0);
            for seg in &view.hidden_segments {
                let a = xform.sheet_to_screen([seg[0] + drag_delta[0], seg[1] + drag_delta[1]]);
                let b = xform.sheet_to_screen([seg[2] + drag_delta[0], seg[3] + drag_delta[1]]);
                let delta = b - a;
                let len = delta.length();
                if len < 0.5 {
                    continue;
                }
                let dir = delta / len;
                let mut t = 0.0;
                while t < len {
                    let t1 = (t + dash).min(len);
                    vp_painter.line_segment([a + dir * t, a + dir * t1], hidden_stroke);
                    t += step;
                }
            }
        }

        let edge_stroke = egui::Stroke::new((1.25 * xform.scale()).clamp(0.8, 2.5), ink_dark);
        for seg in &view.segments {
            let a = xform.sheet_to_screen([seg[0] + drag_delta[0], seg[1] + drag_delta[1]]);
            let b = xform.sheet_to_screen([seg[2] + drag_delta[0], seg[3] + drag_delta[1]]);
            vp_painter.line_segment([a, b], edge_stroke);
        }

        if state.show_auto_dims
            && let Some(dim) = &view.auto_dim
        {
            let left = dim.left + drag_delta[0];
            let right = dim.right + drag_delta[0];
            let top = dim.top + drag_delta[1];
            let bottom = dim.bottom + drag_delta[1];
            let dim_stroke = egui::Stroke::new((0.95 * xform.scale()).clamp(0.7, 2.0), dim_blue);
            let ext_stroke = egui::Stroke::new((0.75 * xform.scale()).clamp(0.6, 1.5), dim_ext);
            let dim_font = egui::FontId::monospace(xform.font_size(10.5));

            // Horizontal overall dimension.
            let dim_y = (bottom + 18.0).min(vy + view.h - 14.0);
            vp_painter.line_segment(
                [xform.sheet_to_screen([left, bottom]), xform.sheet_to_screen([left, dim_y + 4.0])],
                ext_stroke,
            );
            vp_painter.line_segment(
                [
                    xform.sheet_to_screen([right, bottom]),
                    xform.sheet_to_screen([right, dim_y + 4.0]),
                ],
                ext_stroke,
            );
            vp_painter.line_segment(
                [xform.sheet_to_screen([left, dim_y]), xform.sheet_to_screen([right, dim_y])],
                dim_stroke,
            );
            vp_painter.line_segment(
                [
                    xform.sheet_to_screen([left, dim_y - 3.5]),
                    xform.sheet_to_screen([left, dim_y + 3.5]),
                ],
                dim_stroke,
            );
            vp_painter.line_segment(
                [
                    xform.sheet_to_screen([right, dim_y - 3.5]),
                    xform.sheet_to_screen([right, dim_y + 3.5]),
                ],
                dim_stroke,
            );
            vp_painter.text(
                xform.sheet_to_screen([0.5 * (left + right), dim_y + 10.0]),
                egui::Align2::CENTER_CENTER,
                format!("{:.1} mm", dim.dim_h_mm),
                dim_font.clone(),
                dim_blue,
            );

            // Vertical overall dimension.
            let dim_x = (right + 18.0).min(vx + view.w - 42.0);
            vp_painter.line_segment(
                [xform.sheet_to_screen([right, top]), xform.sheet_to_screen([dim_x + 4.0, top])],
                ext_stroke,
            );
            vp_painter.line_segment(
                [
                    xform.sheet_to_screen([right, bottom]),
                    xform.sheet_to_screen([dim_x + 4.0, bottom]),
                ],
                ext_stroke,
            );
            vp_painter.line_segment(
                [xform.sheet_to_screen([dim_x, top]), xform.sheet_to_screen([dim_x, bottom])],
                dim_stroke,
            );
            vp_painter.line_segment(
                [
                    xform.sheet_to_screen([dim_x - 3.5, top]),
                    xform.sheet_to_screen([dim_x + 3.5, top]),
                ],
                dim_stroke,
            );
            vp_painter.line_segment(
                [
                    xform.sheet_to_screen([dim_x - 3.5, bottom]),
                    xform.sheet_to_screen([dim_x + 3.5, bottom]),
                ],
                dim_stroke,
            );
            vp_painter.text(
                xform.sheet_to_screen([dim_x + 6.0, 0.5 * (top + bottom)]),
                egui::Align2::LEFT_CENTER,
                format!("{:.1} mm", dim.dim_v_mm),
                dim_font,
                dim_blue,
            );
        }
    }

    // Render user-placed linear dimensions.
    let dim_font = egui::FontId::monospace(xform.font_size(10.5));
    for (idx, dim) in sheet.user_dimensions.iter().enumerate() {
        let selected = state.selected_dim == Some(idx);
        let col = if selected { accent } else { dim_blue };
        let dx = dim.p2[0] - dim.p1[0];
        let dy = dim.p2[1] - dim.p1[1];
        let len_px = dx.hypot(dy);
        if len_px < 1.0e-3 {
            continue;
        }
        let nx = -dy / len_px;
        let ny = dx / len_px;
        let d1 = [dim.p1[0] + nx * dim.offset, dim.p1[1] + ny * dim.offset];
        let d2 = [dim.p2[0] + nx * dim.offset, dim.p2[1] + ny * dim.offset];
        let ext_s = egui::Stroke::new(0.8, dim_ext);
        let line_s = egui::Stroke::new(if selected { 1.6 } else { 1.0 }, col);
        painter.line_segment([xform.sheet_to_screen(dim.p1), xform.sheet_to_screen(d1)], ext_s);
        painter.line_segment([xform.sheet_to_screen(dim.p2), xform.sheet_to_screen(d2)], ext_s);
        painter.line_segment([xform.sheet_to_screen(d1), xform.sheet_to_screen(d2)], line_s);
        let label = if dim.label.trim().is_empty() {
            let mm = if sheet.px_per_mm > 1.0e-6 { len_px / sheet.px_per_mm } else { len_px };
            format!("{mm:.1} mm")
        } else {
            dim.label.clone()
        };
        let mid = xform.sheet_to_screen([0.5 * (d1[0] + d2[0]), 0.5 * (d1[1] + d2[1]) - 6.0]);
        painter.text(mid, egui::Align2::CENTER_CENTER, label, dim_font.clone(), col);
    }

    // Live rubber-band preview while placing a user dimension.
    if let Some(p1) = state.pending_dim_p1
        && let Some(raw) = hover_sheet
    {
        let p2 = snapped_sheet.unwrap_or(raw);
        let len_px = (p2[0] - p1[0]).hypot(p2[1] - p1[1]);
        let mm = if sheet.px_per_mm > 1.0e-6 { len_px / sheet.px_per_mm } else { len_px };
        let s1 = xform.sheet_to_screen(p1);
        let s2 = xform.sheet_to_screen(p2);
        painter.line_segment([s1, s2], egui::Stroke::new(1.2, accent));
        painter.circle_filled(s1, 3.0, accent);
        painter.circle_filled(s2, 3.0, accent);
        let mid = egui::pos2(0.5 * (s1.x + s2.x), 0.5 * (s1.y + s2.y) - 10.0);
        painter.text(
            mid,
            egui::Align2::CENTER_CENTER,
            format!("{mm:.1} mm"),
            dim_font.clone(),
            accent,
        );
    }

    // Render user-placed callout notes.
    let note_font = egui::FontId::proportional(xform.font_size(11.0));
    for (idx, note) in sheet.user_notes.iter().enumerate() {
        let selected = state.selected_note == Some(idx);
        let col = if selected { accent } else { ink_dark };
        let sa = xform.sheet_to_screen(note.anchor);
        let sp = xform.sheet_to_screen(note.pos);
        painter.line_segment([sa, sp], egui::Stroke::new(if selected { 1.5 } else { 1.0 }, col));
        painter.circle_filled(sa, 2.8, col);
        if state.editing_note != Some(idx) {
            painter.text(
                sp + egui::vec2(4.0, -4.0),
                egui::Align2::LEFT_BOTTOM,
                &note.text,
                note_font.clone(),
                col,
            );
        }
    }

    // Live leader preview while placing a callout note.
    if let Some(anchor) = state.pending_note_anchor
        && let Some(raw) = hover_sheet
    {
        let s1 = xform.sheet_to_screen(anchor);
        let s2 = xform.sheet_to_screen(raw);
        painter.line_segment([s1, s2], egui::Stroke::new(1.2, accent));
        painter.circle_filled(s1, 3.0, accent);
    }

    // Endpoint snap reticle.
    if let Some(snap_pt) = snapped_sheet {
        let sp = xform.sheet_to_screen(snap_pt);
        painter.circle_stroke(sp, 5.5, egui::Stroke::new(1.5, accent));
    }

    // Engineering title block (bottom-right, matching drawing.rs SVG coordinates).
    let tb_x = 736.0;
    let tb_y = 656.0;
    let tb_w = 340.0;
    let tb_h = 100.0;
    let tb_rect = xform.rect_to_screen(tb_x, tb_y, tb_w, tb_h);
    painter.rect_filled(tb_rect, 0.0, egui::Color32::from_rgb(248, 250, 252));
    painter.rect_stroke(
        tb_rect,
        0.0,
        egui::Stroke::new((1.4 * xform.scale()).clamp(0.9, 2.2), ink_dark),
        egui::StrokeKind::Middle,
    );
    let div_stroke = egui::Stroke::new(
        (0.9 * xform.scale()).clamp(0.6, 1.5),
        egui::Color32::from_rgb(71, 85, 105),
    );
    let r1 = tb_y + 38.0;
    let r2 = tb_y + 69.0;
    let c1 = tb_x + 215.0;
    painter.line_segment(
        [xform.sheet_to_screen([tb_x, r1]), xform.sheet_to_screen([tb_x + tb_w, r1])],
        div_stroke,
    );
    painter.line_segment(
        [xform.sheet_to_screen([tb_x, r2]), xform.sheet_to_screen([tb_x + tb_w, r2])],
        div_stroke,
    );
    painter.line_segment(
        [xform.sheet_to_screen([c1, r1]), xform.sheet_to_screen([c1, tb_y + tb_h])],
        div_stroke,
    );

    let cap_font = egui::FontId::proportional(xform.font_size(8.5));
    let title_font = egui::FontId::proportional(xform.font_size(13.5));
    let meta_font = egui::FontId::monospace(xform.font_size(10.0));
    let cap_col = egui::Color32::from_rgb(100, 116, 139);
    let tx = tb_x + 10.0;
    let c1x = tb_x + 225.0;
    let proj_str = match sheet.views_mode.as_str() {
        "ortho4" => "ORTHO 4-VIEW",
        "ortho3" => "ORTHO 3-VIEW",
        "top" => "TOP VIEW",
        "front" => "FRONT VIEW",
        _ => "ORTHOGRAPHIC",
    };

    let tb_clip = painter.with_clip_rect(tb_rect.intersect(canvas_rect));
    let left_col_clip = painter.with_clip_rect(
        xform.rect_to_screen(tb_x, r1, c1 - tb_x - 4.0, tb_h - 38.0).intersect(canvas_rect),
    );
    let right_col_clip = painter.with_clip_rect(
        xform.rect_to_screen(c1, r1, tb_x + tb_w - c1 - 4.0, tb_h - 38.0).intersect(canvas_rect),
    );

    tb_clip.text(
        xform.sheet_to_screen([tx, tb_y + 10.0]),
        egui::Align2::LEFT_CENTER,
        "TITLE",
        cap_font.clone(),
        cap_col,
    );
    tb_clip.text(
        xform.sheet_to_screen([tx, tb_y + 26.0]),
        egui::Align2::LEFT_CENTER,
        &sheet.title,
        title_font,
        ink_dark,
    );
    left_col_clip.text(
        xform.sheet_to_screen([tx, tb_y + 47.0]),
        egui::Align2::LEFT_CENTER,
        "OVERALL (W × D × H)",
        cap_font.clone(),
        cap_col,
    );
    left_col_clip.text(
        xform.sheet_to_screen([tx, tb_y + 60.0]),
        egui::Align2::LEFT_CENTER,
        format!("{:.1} × {:.1} × {:.1} mm", sheet.size_mm[0], sheet.size_mm[1], sheet.size_mm[2]),
        meta_font.clone(),
        ink_mid,
    );
    right_col_clip.text(
        xform.sheet_to_screen([c1x, tb_y + 47.0]),
        egui::Align2::LEFT_CENTER,
        "SCALE",
        cap_font.clone(),
        cap_col,
    );
    right_col_clip.text(
        xform.sheet_to_screen([c1x, tb_y + 60.0]),
        egui::Align2::LEFT_CENTER,
        format_scale_label(sheet.user_scale),
        meta_font.clone(),
        ink_mid,
    );
    left_col_clip.text(
        xform.sheet_to_screen([tx, tb_y + 78.0]),
        egui::Align2::LEFT_CENTER,
        "PROJECTION",
        cap_font.clone(),
        cap_col,
    );
    left_col_clip.text(
        xform.sheet_to_screen([tx, tb_y + 91.0]),
        egui::Align2::LEFT_CENTER,
        proj_str,
        meta_font.clone(),
        ink_mid,
    );
    right_col_clip.text(
        xform.sheet_to_screen([c1x, tb_y + 78.0]),
        egui::Align2::LEFT_CENTER,
        "EDGES",
        cap_font,
        cap_col,
    );
    right_col_clip.text(
        xform.sheet_to_screen([c1x, tb_y + 91.0]),
        egui::Align2::LEFT_CENTER,
        format!("{}", sheet.edge_count),
        meta_font,
        ink_mid,
    );

    // Inline editor for a newly-placed or double-clicked callout note.
    if let Some(note_idx) = state.editing_note {
        if let Some(note) = sheet.user_notes.get(note_idx) {
            let screen_pos = xform.sheet_to_screen(note.pos) + egui::vec2(4.0, -24.0);
            let area_id = egui::Id::new("drawing-note-inline-edit");
            egui::Area::new(area_id).order(egui::Order::Tooltip).fixed_pos(screen_pos).show(
                ui.ctx(),
                |ui| {
                    let edit = ui.add(
                        egui::TextEdit::singleline(&mut state.editing_note_buf)
                            .desired_width(140.0),
                    );
                    if state.editing_note_focus {
                        edit.request_focus();
                        state.editing_note_focus = false;
                    }
                    let commit = edit.lost_focus() || ui.input(|i| i.key_pressed(egui::Key::Enter));
                    if commit {
                        let mut notes = sheet.user_notes.clone();
                        let trimmed = state.editing_note_buf.trim();
                        if trimmed.is_empty() {
                            notes.remove(note_idx);
                            state.selected_note = None;
                        } else {
                            notes[note_idx].text = trimmed.to_owned();
                        }
                        output.user_notes_changed = Some(notes);
                        state.editing_note = None;
                    }
                },
            );
        } else {
            state.editing_note = None;
        }
    }

    // Bottom info & export bar centered at the bottom of the drawing panel so
    // it never collides with the top breadcrumb.
    let hud_pos = egui::pos2(panel_rect.center().x, panel_rect.max.y - 8.0);
    egui::Area::new(egui::Id::new("drawing-editor-hud"))
        .order(egui::Order::Foreground)
        .fixed_pos(hud_pos)
        .pivot(egui::Align2::CENTER_BOTTOM)
        .show(ui.ctx(), |ui| {
            ui.set_max_width((panel_rect.width() - 24.0).max(200.0));
            egui::Frame::new()
                .fill(theme.with_alpha(theme.panel, 232))
                .stroke(egui::Stroke::new(1.0, theme.color(theme.border)))
                .corner_radius(egui::CornerRadius::same(8))
                .inner_margin(egui::Margin::symmetric(10, 4))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.label(
                            egui::RichText::new(state.active_tool.shortcut_hint())
                                .size(11.0)
                                .color(theme.color(theme.muted)),
                        );
                        ui.label(
                            egui::RichText::new(format!("{:.0}%", state.zoom * 100.0))
                                .size(11.0)
                                .monospace()
                                .color(theme.color(theme.text)),
                        );
                        if ui.small_button("Fit").clicked() {
                            state.request_fit();
                        }
                        if ui
                            .selectable_label(state.show_hidden_lines, "Hidden")
                            .on_hover_text("Toggle dashed hidden lines (HLR)")
                            .clicked()
                        {
                            state.show_hidden_lines = !state.show_hidden_lines;
                        }
                        if ui.small_button("Export SVG").clicked() {
                            output.export_svg_requested = true;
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
    fn sheet_transform_round_trips_coordinates() {
        let panel = egui::Rect::from_min_size(egui::pos2(100.0, 50.0), egui::vec2(1200.0, 800.0));
        let xform = SheetTransform::from_panel(panel, 1100.0, 780.0, egui::vec2(24.0, -18.0), 0.85);
        let sheet_pt = [412.5, 295.25];
        let screen_pt = xform.sheet_to_screen(sheet_pt);
        let back = xform.screen_to_sheet(screen_pt);
        assert!((back[0] - sheet_pt[0]).abs() < 1e-3);
        assert!((back[1] - sheet_pt[1]).abs() < 1e-3);
    }

    #[test]
    fn font_size_scales_strictly_with_sheet_transform() {
        let panel = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1000.0, 700.0));
        let half = SheetTransform::from_panel(panel, 1100.0, 780.0, egui::Vec2::ZERO, 0.5);
        let double = SheetTransform::from_panel(panel, 1100.0, 780.0, egui::Vec2::ZERO, 2.0);
        assert!((half.font_size(10.0) - 5.0).abs() < 1e-5);
        assert!((double.font_size(10.0) - 20.0).abs() < 1e-5);
    }

    #[test]
    fn endpoint_snap_finds_nearest_projected_vertex() {
        let sheet = DrawingSheet {
            width: 1100.0,
            height: 780.0,
            views: vec![DrawingViewData {
                id: "front".to_owned(),
                label: "FRONT".to_owned(),
                x: 40.0,
                y: 390.0,
                w: 495.0,
                h: 335.0,
                offset: [0.0, 0.0],
                segments: vec![[100.0, 450.0, 220.0, 450.0]],
                hidden_segments: Vec::new(),
                auto_dim: None,
            }],
            ..Default::default()
        };
        let snapped = snap_to_sheet_endpoint(&sheet, [103.0, 447.5], 1.0, 12.0);
        assert_eq!(snapped, Some([100.0, 450.0]));
        assert_eq!(snap_to_sheet_endpoint(&sheet, [300.0, 600.0], 1.0, 12.0), None);
    }
}
