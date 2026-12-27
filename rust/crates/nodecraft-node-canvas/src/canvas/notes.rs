//! Note cards: geometry, hit testing, resizing, in-place editing and painting.
//!
//! Notes are drawn over cards and cables and are opaque, so the note on top is
//! always the one the pointer reaches. [`note_bounds`] is the card as shown,
//! open or collapsed, and [`graph_to_screen`] is the only way to the screen.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use egui::{Color32, PointerButton, Pos2, Rect, Sense, Stroke, Vec2};
use nodecraft_session::{CanvasNote, GraphDocument};

use super::{NODE_CORNER_RADIUS, NodeDrag, NodeEditor, NodeEditorAction, ShakeDetector};
use super::{graph_to_screen, lasso_hits, screen_to_graph};
use crate::note_text::{self, NoteColors, NoteLayout};

/// Space between a note's edge and its text, in graph units.
const NOTE_PADDING: f32 = 16.0;
/// Narrowest a note can be dragged, in graph units.
const NOTE_MIN_WIDTH: f64 = 96.0;
/// Size of the open/collapse button and its distance from the right edge, in
/// graph units. Matches the frame header edit button so both icons share one size.
const TOGGLE_SIZE: f32 = super::HEADER_ACTION_BUTTON_SIZE;
const TOGGLE_INSET: f32 = 8.0;
/// Grab distance either side of a note's edge, in screen points.
const RESIZE_BAND: f32 = 6.0;
/// Text smaller than this on screen is too small to type into, so opening a
/// note for editing first moves the view closer.
const MIN_EDIT_TEXT: f32 = 9.0;
const PLACEHOLDER: &str = "Double-click to write";

/// The edges a resize drag moves. A corner moves two.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct NoteEdges {
    left: bool,
    right: bool,
    top: bool,
    bottom: bool,
}

impl NoteEdges {
    fn cursor(self) -> egui::CursorIcon {
        match (self.left || self.right, self.top || self.bottom) {
            (true, true) if self.left == self.top => egui::CursorIcon::ResizeNwSe,
            (true, true) => egui::CursorIcon::ResizeNeSw,
            (true, false) => egui::CursorIcon::ResizeHorizontal,
            _ => egui::CursorIcon::ResizeVertical,
        }
    }
}

/// Part of a note under the pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NoteHit {
    Body,
    Toggle,
    Edge(NoteEdges),
}

/// The note the primary button went down on. It keeps the pointer until the
/// button is released, however small the card or the part that was pressed.
pub(super) struct NotePress {
    id: String,
    hit: NoteHit,
}

pub(super) struct NoteResize {
    /// The note as it was when the drag began. Sizes are always derived from
    /// it, so text that needed more height gives it back when widened again.
    start: CanvasNote,
    edges: NoteEdges,
    gesture: u64,
}

pub(super) struct NoteEdit {
    id: String,
    gesture: u64,
    opened: bool,
    /// Give the text field keyboard focus once it has been shown this frame.
    take_focus: bool,
    /// Height of the raw markdown while it is being typed, in graph units.
    source_height: f32,
}

/// A note's card as shown, in graph units. A collapsed card keeps the note's
/// position and width and is one title line tall.
#[must_use]
pub fn note_bounds(note: &CanvasNote) -> Rect {
    let height =
        if note.collapsed { title_height(note) + 2.0 * NOTE_PADDING } else { note.height as f32 };
    Rect::from_min_size(
        Pos2::new(note.x as f32, note.y as f32),
        Vec2::new(note.width as f32, height),
    )
}

/// A note's card on screen.
pub(super) fn note_rect(note: &CanvasNote, canvas: Rect, pan: Vec2, zoom: f32) -> Rect {
    graph_to_screen(note_bounds(note), canvas, pan, zoom)
}

fn title_height(note: &CanvasNote) -> f32 {
    note_text::title_height(note.text_size.graph_units())
}

/// The open/collapse button in graph units, level with a collapsed note's
/// title. It does not move when the note opens or collapses.
fn toggle_bounds(note: &CanvasNote) -> Rect {
    let corner = note_bounds(note).right_top();
    Rect::from_center_size(
        corner
            + Vec2::new(-TOGGLE_INSET - TOGGLE_SIZE * 0.5, NOTE_PADDING + title_height(note) * 0.5),
        Vec2::splat(TOGGLE_SIZE),
    )
}

/// Width of a note's text column, in graph units.
fn column_width(note_width: f32) -> f32 {
    (note_width - NOTE_PADDING - TOGGLE_INSET - TOGGLE_SIZE).max(1.0)
}

/// How far a card's resize band reaches either side of its edge. On a card only
/// a few points across, most of it is left for moving.
pub(super) fn resize_band(card: Rect) -> f32 {
    RESIZE_BAND.min(card.width().min(card.height()) * 0.2)
}

/// The part of a note at `pointer`, from its card and button on screen.
fn note_hit(card: Rect, toggle: Rect, collapsed: bool, pointer: Pos2) -> Option<NoteHit> {
    let band = resize_band(card);
    if !card.expand(band).contains(pointer) {
        return None;
    }
    if toggle.contains(pointer) {
        return Some(NoteHit::Toggle);
    }
    let edges = NoteEdges {
        left: pointer.x <= card.min.x + band,
        right: pointer.x >= card.max.x - band,
        top: !collapsed && pointer.y <= card.min.y + band,
        bottom: !collapsed && pointer.y >= card.max.y - band,
    };
    Some(if edges == NoteEdges::default() { NoteHit::Body } else { NoteHit::Edge(edges) })
}

pub(super) fn lasso_notes(
    notes: &[CanvasNote],
    canvas: Rect,
    pan: Vec2,
    zoom: f32,
    lasso: Rect,
    base: &HashSet<String>,
    additive: bool,
) -> HashSet<String> {
    let rects = notes.iter().map(|note| (note.id.as_str(), note_rect(note, canvas, pan, zoom)));
    lasso_hits(rects, lasso, base, additive)
}

/// `start` with `edges` moved by `delta` graph units. The opposite edges stay
/// put, and the note is never made shorter than `text_height(column width)`.
/// The size is always that of the open note, also when it is collapsed.
fn resized(
    start: &CanvasNote,
    edges: NoteEdges,
    delta: Vec2,
    text_height: impl Fn(f32) -> f32,
) -> CanvasNote {
    let (dx, dy) = (f64::from(delta.x), f64::from(delta.y));
    let (mut width, mut height) = (start.width, start.height);
    if edges.left || edges.right {
        width = (width + if edges.left { -dx } else { dx }).max(NOTE_MIN_WIDTH);
    }
    if edges.top || edges.bottom {
        height += if edges.top { -dy } else { dy };
    }
    let column = column_width(width as f32);
    height = height.max(f64::from(text_height(column) + 2.0 * NOTE_PADDING));
    CanvasNote {
        x: if edges.left { start.x + start.width - width } else { start.x },
        y: if edges.top { start.y + start.height - height } else { start.y },
        width,
        height,
        ..start.clone()
    }
}

/// The markdown a note shows: its own text, or a hint while it is empty.
fn shown_source(note: &CanvasNote) -> &str {
    if note.text.trim().is_empty() { PLACEHOLDER } else { &note.text }
}

/// What the note's card shows: all of its text, or its title when collapsed.
fn lay_out(ctx: &egui::Context, note: &CanvasNote) -> NoteLayout {
    let source = shown_source(note);
    let size = note.text_size.graph_units();
    let column = column_width(note.width as f32);
    if !note.collapsed {
        return NoteLayout::new(ctx, source, size, column);
    }
    let title = note_text::title(source);
    // Text that is only a rule or an empty code block has no title.
    let title = if title.is_empty() { source.trim() } else { &title };
    NoteLayout::title(ctx, title, size, column)
}

/// Height of the open note's text in a column `width` graph units wide.
fn text_height(ctx: &egui::Context, note: &CanvasNote, width: f32) -> f32 {
    NoteLayout::new(ctx, shown_source(note), note.text_size.graph_units(), width).height()
}

/// Grow `note` if its text no longer fits. Call after changing its text, text
/// size or width; it never shrinks a note the author made taller. On a collapsed
/// note this keeps the height it will open to large enough. Needs egui's fonts,
/// so call it while a frame is running.
#[must_use]
pub fn note_fitted_to_text(ctx: &egui::Context, note: CanvasNote) -> CanvasNote {
    resized(&note, NoteEdges::default(), Vec2::ZERO, |width| text_height(ctx, &note, width))
}

/// Open or collapse `note`.
fn toggled(ctx: &egui::Context, note: &CanvasNote) -> CanvasNote {
    note_fitted_to_text(ctx, CanvasNote { collapsed: !note.collapsed, ..note.clone() })
}

/// Laid-out text of each note, rebuilt only when something it depends on changes.
#[derive(Default)]
pub(super) struct NoteLayouts(HashMap<String, (CanvasNote, u32, Arc<NoteLayout>)>);

impl NoteLayouts {
    fn get(&mut self, ctx: &egui::Context, note: &CanvasNote) -> Arc<NoteLayout> {
        let scale = ctx.pixels_per_point().to_bits();
        if let Some((laid_out, at_scale, layout)) = self.0.get(&note.id)
            && *at_scale == scale
            && laid_out.text == note.text
            && laid_out.text_size == note.text_size
            && laid_out.width == note.width
            && laid_out.collapsed == note.collapsed
        {
            return layout.clone();
        }
        let layout = Arc::new(lay_out(ctx, note));
        self.0.insert(note.id.clone(), (note.clone(), scale, layout.clone()));
        layout
    }

    fn retain(&mut self, notes: &[CanvasNote]) {
        if self.0.len() > notes.len() {
            self.0.retain(|id, _| notes.iter().any(|note| &note.id == id));
        }
    }
}

/// Screen regions the note layer works in for one frame.
#[derive(Clone, Copy)]
pub(super) struct NoteView {
    pub(super) panel: Rect,
    pub(super) canvas: Rect,
    /// Pan snapped to physical pixels, which everything is painted with.
    pub(super) draw_pan: Vec2,
    /// The pointer, unless another layer or gesture owns it.
    pub(super) pointer: Option<Pos2>,
    /// The primary button went down on the canvas this frame.
    pub(super) pressed: bool,
}

impl NodeEditor {
    pub fn set_selected_notes(&mut self, notes: HashSet<String>) {
        self.selected_notes = notes;
    }

    /// Open a note for typing, from the next frame on. The document passed to
    /// that frame must already hold it. All typing until it closes is one undo
    /// step, and so is opening it first if it is collapsed.
    pub fn edit_note(&mut self, id: &str) {
        self.note_edit = Some(NoteEdit {
            id: id.to_owned(),
            gesture: self.next_gesture(),
            opened: false,
            take_focus: false,
            source_height: 0.0,
        });
    }

    /// Identity of one drag or typing session. Everything it changes shares the
    /// id, so it undoes as a single step however long it takes.
    pub fn next_gesture(&mut self) -> u64 {
        self.gesture_serial += 1;
        self.gesture_serial
    }

    fn is_editing(&self, note: &CanvasNote) -> bool {
        self.note_edit.as_ref().is_some_and(|edit| edit.opened && edit.id == note.id)
    }

    /// [`note_bounds`], stretched while the note is being edited: its markdown
    /// source can be taller than the finished text, and all of it has to show.
    /// Only the finished text's size is saved.
    fn card_bounds(&self, note: &CanvasNote) -> Rect {
        let mut card = note_bounds(note);
        if let Some(edit) = self.note_edit.as_ref().filter(|_| self.is_editing(note)) {
            card.max.y = card.max.y.max(card.min.y + edit.source_height + 2.0 * NOTE_PADDING);
        }
        card
    }

    /// Notes back to front. The one being edited is on top, so nothing covers
    /// its text field.
    fn stacked_notes<'a>(&self, notes: &'a [CanvasNote]) -> Vec<&'a CanvasNote> {
        let mut stacked: Vec<&CanvasNote> = notes.iter().collect();
        stacked.sort_by_key(|note| self.is_editing(note));
        stacked
    }

    /// The front-most note at `pointer`, and which part of it.
    pub(super) fn note_at<'a>(
        &self,
        notes: &'a [CanvasNote],
        canvas: Rect,
        pointer: Pos2,
    ) -> Option<(&'a CanvasNote, NoteHit)> {
        self.stacked_notes(notes).into_iter().rev().find_map(|note| {
            let card = graph_to_screen(self.card_bounds(note), canvas, self.pan, self.zoom);
            let toggle = graph_to_screen(toggle_bounds(note), canvas, self.pan, self.zoom);
            note_hit(card, toggle, note.collapsed, pointer).map(|hit| (note, hit))
        })
    }

    /// Bring the open editor in line with the document. Runs before anything is
    /// hit tested or painted, so the whole frame agrees on the card's size.
    pub(super) fn sync_note_edit(
        &mut self,
        ctx: &egui::Context,
        document: &GraphDocument,
        actions: &mut Vec<NodeEditorAction>,
    ) {
        let Some(mut edit) = self.note_edit.take() else { return };
        let Some(note) = document.notes.iter().find(|note| note.id == edit.id) else { return };
        if note.collapsed {
            // Collapsing an open editor closes it. A note that is still to be
            // edited opens first, and its editor follows once the document has it.
            if !edit.opened {
                let note = toggled(ctx, note);
                actions.push(NodeEditorAction::SetNote { note, gesture: edit.gesture });
                ctx.request_repaint();
                self.note_edit = Some(edit);
            }
            return;
        }
        if !edit.opened {
            edit.opened = true;
            edit.take_focus = true;
            if note.text_size.graph_units() * self.zoom < MIN_EDIT_TEXT {
                let card = note_bounds(note);
                self.animate_to_roi_with_max_zoom(
                    card.expand(card.size().max_elem() * 0.5),
                    Some(1.0),
                    Duration::from_millis(260),
                );
            }
            let mut state = egui::text_edit::TextEditState::default();
            let end = egui::text::CCursor::new(note.text.chars().count());
            state.cursor.set_char_range(Some(egui::text::CCursorRange::one(end)));
            state.store(ctx, editor_id(note));
        }
        let galley = ctx.fonts_mut(|fonts| {
            fonts.layout(
                note.text.clone(),
                editor_font(note, self.zoom),
                Color32::WHITE,
                column_width(note.width as f32) * self.zoom,
            )
        });
        edit.source_height = galley.size().y / self.zoom;
        self.note_edit = Some(edit);
    }

    pub(super) fn show_notes(
        &mut self,
        ui: &mut egui::Ui,
        document: &GraphDocument,
        selected_nodes: &HashSet<String>,
        view: NoteView,
        actions: &mut Vec<NodeEditorAction>,
    ) {
        self.note_layouts.retain(&document.notes);
        let hovered = self.note_pointer(ui, document, selected_nodes, view, actions);
        // Pressing anything on the canvas but the open card itself ends the
        // edit, so the keyboard goes to what was pressed.
        if view.pressed
            && self.note_edit.as_ref().is_some_and(|edit| {
                !hovered.as_ref().is_some_and(|(id, hit)| id == &edit.id && *hit != NoteHit::Toggle)
            })
        {
            self.note_edit = None;
        }
        self.resize_note(ui, document, view.canvas, actions);
        if !ui.input(|input| input.pointer.primary_down()) {
            self.note_press = None;
            self.note_resize = None;
        }

        let painter = ui.painter().with_clip_rect(view.panel);
        let colors = NoteColors::from_theme(&self.theme);
        for note in self.stacked_notes(&document.notes) {
            let to_screen =
                |graph: Rect| graph_to_screen(graph, view.canvas, view.draw_pan, self.zoom);
            let card = to_screen(self.card_bounds(note));
            let toggle = to_screen(toggle_bounds(note));
            let hit = hovered.as_ref().filter(|(id, _)| id == &note.id).map(|(_, hit)| *hit);
            let editing = self.is_editing(note);
            // An open text field runs on while it is scrolled out of view: egui
            // takes the focus from a field that is not shown.
            if !editing && !card.intersects(view.panel) {
                continue;
            }
            self.paint_note_card(&painter, note, card);
            if editing {
                self.show_note_editor(ui, note, card, view.panel, actions);
            } else {
                let colors = if note.text.trim().is_empty() {
                    NoteColors { text: colors.muted, ..colors }
                } else {
                    colors
                };
                let inside = painter.with_clip_rect(card.intersect(view.panel));
                let origin = text_origin(card, self.zoom);
                self.note_layouts.get(ui.ctx(), note).paint(&inside, origin, self.zoom, &colors);
            }
            if note.collapsed || hit.is_some() || self.selected_notes.contains(&note.id) {
                let hot = hit == Some(NoteHit::Toggle);
                self.paint_note_toggle(ui.ctx(), &painter, note, toggle, hot);
            }
        }
    }

    fn paint_note_card(&self, painter: &egui::Painter, note: &CanvasNote, card: Rect) {
        let selected = self.selected_notes.contains(&note.id);
        let border = if selected {
            Stroke::new(2.0, self.theme.color(self.theme.accent))
        } else {
            Stroke::new(1.0, self.theme.color(self.theme.card_border))
        };
        painter.add(crate::squircle::shape(
            card,
            NODE_CORNER_RADIUS * self.zoom,
            // Nothing under a note reacts, so nothing may show through it.
            self.theme.color(self.theme.control).to_opaque(),
            border,
        ));
    }

    /// A chevron pointing down on a collapsed note and up on an open one.
    fn paint_note_toggle(
        &mut self,
        ctx: &egui::Context,
        painter: &egui::Painter,
        note: &CanvasNote,
        toggle: Rect,
        hot: bool,
    ) {
        if hot {
            let fill = self.theme.with_alpha(self.theme.highlight, 26);
            painter.circle_filled(toggle.center(), toggle.width() * 0.5, fill);
        }
        let texture = self.icon_texture(
            ctx,
            "note-toggle",
            include_bytes!("../../../../../vendor/fluent/chevron_down.svg"),
            self.theme.text,
        );
        let (top, bottom) = if note.collapsed { (0.0, 1.0) } else { (1.0, 0.0) };
        let icon_rect = super::header_action_icon_rect(toggle, self.zoom);
        if icon_rect.is_positive() {
            painter.image(
                texture.id(),
                icon_rect,
                Rect::from_min_max(Pos2::new(0.0, top), Pos2::new(1.0, bottom)),
                Color32::from_white_alpha(if hot { 255 } else { 150 }),
            );
        }
    }

    /// Select, move, resize, open or edit the note under the pointer. Returns
    /// that note and the part of it the pointer is on.
    fn note_pointer(
        &mut self,
        ui: &egui::Ui,
        document: &GraphDocument,
        selected_nodes: &HashSet<String>,
        view: NoteView,
        actions: &mut Vec<NodeEditorAction>,
    ) -> Option<(String, NoteHit)> {
        let (note, hit) = match &self.note_press {
            Some(press) => (document.notes.iter().find(|note| note.id == press.id)?, press.hit),
            None => self.note_at(&document.notes, view.canvas, view.pointer?)?,
        };
        let editing = self.is_editing(note);
        let card = graph_to_screen(self.card_bounds(note), view.canvas, self.pan, self.zoom);
        let response = ui.interact(
            card.expand(resize_band(card)).intersect(view.panel),
            egui::Id::new(("canvas-note", &note.id)),
            Sense::click_and_drag(),
        );
        self.pan_by_drag(&response);
        if response.is_pointer_button_down_on() && ui.input(|input| input.pointer.primary_pressed())
        {
            self.note_press = Some(NotePress { id: note.id.clone(), hit });
        }
        // The text field gives up the keyboard when its margin or an edge is
        // clicked, but those are still part of the open card.
        if editing
            && hit != NoteHit::Toggle
            && ui.input(|input| input.pointer.any_pressed() || input.pointer.any_released())
            && let Some(edit) = &mut self.note_edit
        {
            edit.take_focus = true;
        }
        if response.hovered() {
            match hit {
                NoteHit::Edge(edges) => ui.ctx().set_cursor_icon(edges.cursor()),
                NoteHit::Toggle => ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand),
                NoteHit::Body => {}
            }
        }

        let additive = ui.input(|input| input.modifiers.command || input.modifiers.shift);
        if response.drag_started_by(PointerButton::Primary) {
            match hit {
                NoteHit::Edge(edges) => {
                    let gesture = self.next_gesture();
                    self.note_resize = Some(NoteResize { start: note.clone(), edges, gesture });
                }
                NoteHit::Body if !editing => {
                    if !self.selected_notes.contains(&note.id) {
                        actions
                            .push(NodeEditorAction::SelectNote { id: note.id.clone(), additive });
                    }
                    self.node_drag = response
                        .interact_pointer_pos()
                        .map(|pointer| self.note_drag(note, document, selected_nodes, pointer));
                }
                NoteHit::Toggle | NoteHit::Body => {}
            }
        }
        if response.clicked() {
            if hit == NoteHit::Toggle || (note.collapsed && response.double_clicked()) {
                let note = toggled(ui.ctx(), note);
                actions.push(NodeEditorAction::SetNote { note, gesture: self.next_gesture() });
            } else if !editing && response.double_clicked() {
                self.edit_note(&note.id);
            }
            if hit != NoteHit::Toggle && !editing {
                actions.push(NodeEditorAction::SelectNote { id: note.id.clone(), additive });
            }
        }
        Some((note.id.clone(), hit))
    }

    /// Move `note`, together with everything selected if it is selected itself.
    fn note_drag(
        &mut self,
        note: &CanvasNote,
        document: &GraphDocument,
        selected_nodes: &HashSet<String>,
        pointer: Pos2,
    ) -> NodeDrag {
        let selected = self.selected_notes.contains(&note.id);
        let nodes = document.nodes.iter().filter(|node| selected_nodes.contains(&node.id));
        NodeDrag {
            primary: None,
            ids: if selected { nodes.map(|node| node.id.clone()).collect() } else { Vec::new() },
            notes: if selected {
                self.selected_notes.iter().cloned().collect()
            } else {
                vec![note.id.clone()]
            },
            gesture: self.next_gesture(),
            last_pointer: pointer,
            shake: ShakeDetector::default(),
        }
    }

    fn resize_note(
        &mut self,
        ui: &egui::Ui,
        document: &GraphDocument,
        canvas: Rect,
        actions: &mut Vec<NodeEditorAction>,
    ) {
        let (Some(resize), Some(pointer)) = (&self.note_resize, ui.ctx().pointer_latest_pos())
        else {
            return;
        };
        let Some(note) = document.notes.iter().find(|note| note.id == resize.start.id) else {
            self.note_resize = None;
            return;
        };
        ui.ctx().set_cursor_icon(resize.edges.cursor());
        // The dragged edge follows the pointer. Everything but the size comes
        // from the document, so a resize never brings back older text.
        let card = note_bounds(&resize.start);
        let edge = Pos2::new(
            if resize.edges.left { card.min.x } else { card.max.x },
            if resize.edges.top { card.min.y } else { card.max.y },
        );
        let start = CanvasNote {
            x: resize.start.x,
            y: resize.start.y,
            width: resize.start.width,
            height: resize.start.height,
            ..note.clone()
        };
        let delta = screen_to_graph(pointer, canvas, self.pan, self.zoom) - edge;
        let resized =
            resized(&start, resize.edges, delta, |width| text_height(ui.ctx(), note, width));
        if resized != *note {
            let gesture = resize.gesture;
            actions.push(NodeEditorAction::SetNote { note: resized, gesture });
        }
    }

    fn show_note_editor(
        &mut self,
        ui: &mut egui::Ui,
        note: &CanvasNote,
        card: Rect,
        panel: Rect,
        actions: &mut Vec<NodeEditorAction>,
    ) {
        let Some(edit) = &mut self.note_edit else { return };
        let id = editor_id(note);
        let pad = NOTE_PADDING * self.zoom;
        let text_box = Rect::from_min_size(
            text_origin(card, self.zoom),
            Vec2::new(column_width(note.width as f32) * self.zoom, card.height() - 2.0 * pad),
        );
        // A child that takes no space in the panel: otherwise a note reaching
        // past the panel would widen it over the 3D view and block it.
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(text_box));
        child.set_clip_rect(card.intersect(panel));
        let mut text = note.text.clone();
        egui::TextEdit::multiline(&mut text)
            .id(id)
            .frame(egui::Frame::NONE)
            .margin(egui::Margin::ZERO)
            .background_color(Color32::TRANSPARENT)
            .desired_rows(1)
            .desired_width(text_box.width())
            .min_size(text_box.size())
            .font(editor_font(note, self.zoom))
            .text_color(self.theme.color(self.theme.text))
            .lock_focus(true)
            .show(&mut child);
        if text != note.text {
            let note = note_fitted_to_text(ui.ctx(), CanvasNote { text, ..note.clone() });
            actions.push(NodeEditorAction::SetNote { note, gesture: edit.gesture });
        }
        if std::mem::take(&mut edit.take_focus) {
            ui.memory_mut(|memory| memory.request_focus(id));
        }
        // Escape or a click outside the canvas takes the focus and ends the edit.
        if !ui.memory(|memory| memory.has_focus(id)) {
            self.note_edit = None;
        }
    }
}

/// Top-left corner of the text on a card, both on screen.
pub(super) fn text_origin(card: Rect, zoom: f32) -> Pos2 {
    card.min + Vec2::splat(NOTE_PADDING * zoom)
}

fn editor_id(note: &CanvasNote) -> egui::Id {
    egui::Id::new(("canvas-note-text", &note.id))
}

fn editor_font(note: &CanvasNote, zoom: f32) -> egui::FontId {
    egui::FontId::proportional(note.text_size.graph_units() * zoom)
}

#[cfg(test)]
mod tests {
    use super::super::{
        GROUP_GAP, GROUP_HEADER_HEIGHT, GROUP_PAD_BOTTOM, GROUP_PAD_TOP, GROUP_PAD_X, document_roi,
        fitted_view, group_edit_button_rect, group_rect, group_world_bounds, groups_in_paint_order,
        node_bounds, node_minimap_rect, panel_canvas, separate_overlapping_frames,
    };
    use super::*;
    use egui::{Event, Key, Modifiers};
    use nodecraft_session::NodeGroup;

    const LONG: &str = "A note about the bracket that is long enough to wrap over several lines \
        when the card is made narrow, so its height depends on its width.";

    fn note(id: &str, x: f64, y: f64) -> CanvasNote {
        let base = CanvasNote::centred_at(id.into(), 0.0, 0.0);
        CanvasNote { x, y, height: 150.0, text: LONG.into(), ..base }
    }

    fn node(id: &str, x: f64, y: f64) -> nodecraft_session::GraphNode {
        nodecraft_session::GraphNode {
            id: id.into(),
            node_type: "solid".into(),
            values: serde_json::json!({"primitiveType": "box"}),
            expressions: Default::default(),
            suppressed: false,
            x,
            y,
        }
    }

    fn frame(id: &str, nodes: &[&str], notes: &[&str]) -> NodeGroup {
        let names = |ids: &[&str]| ids.iter().map(|id| (*id).to_owned()).collect();
        NodeGroup {
            id: id.into(),
            name: id.into(),
            color: "#3b82f6".into(),
            nodes: names(nodes),
            notes: names(notes),
            x: 60.0,
            y: 60.0,
            width: 260.0,
            height: 180.0,
        }
    }

    fn ids<const N: usize>(ids: [&str; N]) -> HashSet<String> {
        ids.into_iter().map(str::to_owned).collect()
    }

    fn button(pos: Pos2, button: PointerButton, pressed: bool) -> Event {
        Event::PointerButton { pos, button, pressed, modifiers: Modifiers::NONE }
    }

    /// Runs the canvas with real input events and applies its actions the way
    /// the app does.
    struct Host {
        ctx: egui::Context,
        editor: NodeEditor,
        document: GraphDocument,
        nodes: HashSet<String>,
        notes: HashSet<String>,
        modifiers: Modifiers,
        time: f64,
        output: egui::FullOutput,
    }

    impl Host {
        const SCREEN: Rect = Rect { min: Pos2::ZERO, max: Pos2 { x: 1280.0, y: 800.0 } };

        fn new(nodes: Vec<nodecraft_session::GraphNode>, notes: Vec<CanvasNote>) -> Self {
            let mut document = GraphDocument::new("notes");
            document.nodes = nodes;
            document.notes = notes;
            let mut host = Self {
                ctx: egui::Context::default(),
                editor: NodeEditor::default(),
                document,
                nodes: HashSet::new(),
                notes: HashSet::new(),
                modifiers: Modifiers::NONE,
                time: 0.0,
                output: egui::FullOutput::default(),
            };
            host.editor.set_panel_width(780.0);
            // The first frame fits the view to the document. Let the panel fade in.
            host.frame(vec![]);
            host.time += 1.0;
            host.editor.pan = Vec2::new(20.0, 20.0);
            host.editor.zoom = 1.0;
            host.frame(vec![]);
            host
        }

        fn frame(&mut self, mut events: Vec<Event>) -> Vec<NodeEditorAction> {
            events.insert(0, Event::ModifiersChanged(self.modifiers));
            self.time += 1.0 / 60.0;
            let input = egui::RawInput {
                screen_rect: Some(Self::SCREEN),
                time: Some(self.time),
                events,
                ..Default::default()
            };
            self.editor.set_selected_notes(self.notes.clone());
            let mut actions = Vec::new();
            self.output = self.ctx.run_ui(input, |ui| {
                actions = self.editor.show(
                    ui.ctx(),
                    Self::SCREEN,
                    &self.document,
                    &self.nodes,
                    &HashSet::new(),
                    None,
                    None,
                );
            });
            self.output.textures_delta.clear();
            actions.iter().for_each(|action| self.apply(action));
            actions
        }

        fn apply(&mut self, action: &NodeEditorAction) {
            match action {
                NodeEditorAction::SetNote { note, .. } => {
                    *self.note_mut(&note.id) = note.clone();
                }
                NodeEditorAction::MoveNodes { positions, notes, .. } => {
                    for (id, x, y) in notes {
                        (self.note_mut(id).x, self.note_mut(id).y) = (*x, *y);
                    }
                    for (id, x, y) in positions {
                        let node = self.document.nodes.iter_mut().find(|node| &node.id == id);
                        let node = node.expect("moved node exists");
                        (node.x, node.y) = (*x, *y);
                    }
                }
                NodeEditorAction::SelectNote { id, additive } => {
                    if !additive {
                        self.nodes.clear();
                        self.notes.clear();
                    }
                    if !self.notes.remove(id) {
                        self.notes.insert(id.clone());
                    }
                }
                NodeEditorAction::SetLassoSelection { nodes, notes, .. } => {
                    self.nodes = nodes.clone();
                    self.notes = notes.clone();
                }
                NodeEditorAction::Deselect => {
                    self.nodes.clear();
                    self.notes.clear();
                }
                NodeEditorAction::MoveGroup { id, x, y, .. } => {
                    (self.frame_mut(id).x, self.frame_mut(id).y) = (*x, *y);
                }
                NodeEditorAction::AddNodesToGroup { group_id, nodes, notes, .. } => {
                    self.frame_mut(group_id).nodes.extend(nodes.iter().cloned());
                    self.frame_mut(group_id).notes.extend(notes.iter().cloned());
                }
                NodeEditorAction::RemoveNodesFromGroup { group_id, nodes, notes, .. } => {
                    self.frame_mut(group_id).nodes.retain(|id| !nodes.contains(id));
                    self.frame_mut(group_id).notes.retain(|id| !notes.contains(id));
                }
                _ => {}
            }
        }

        fn frame_mut(&mut self, id: &str) -> &mut NodeGroup {
            self.document.groups.iter_mut().find(|group| group.id == id).expect("frame exists")
        }

        fn members(&self, id: &str) -> (Vec<&str>, Vec<&str>) {
            let group = self.document.groups.iter().find(|group| group.id == id).expect("frame");
            let names = |ids: &'_ [String]| -> Vec<&'static str> {
                ids.iter().map(|id| &*Box::leak(id.clone().into_boxed_str())).collect()
            };
            (names(&group.nodes), names(&group.notes))
        }

        /// A Frame's outer box and header on screen, once it stops animating.
        fn frame_rects(&self, id: &str) -> (Rect, Rect) {
            let group = self.document.groups.iter().find(|group| group.id == id).expect("frame");
            let (pan, zoom) = (self.editor.pan, self.editor.zoom);
            group_rect(group, &self.document, self.canvas(), pan, zoom)
        }

        fn note_mut(&mut self, id: &str) -> &mut CanvasNote {
            self.document.notes.iter_mut().find(|note| note.id == id).expect("note exists")
        }

        fn note(&self, id: &str) -> &CanvasNote {
            self.document.notes.iter().find(|note| note.id == id).expect("note exists")
        }

        fn canvas(&self) -> Rect {
            panel_canvas(self.editor.panel_rect(Self::SCREEN))
        }

        fn card(&self, id: &str) -> Rect {
            let bounds = self.editor.card_bounds(self.note(id));
            graph_to_screen(bounds, self.canvas(), self.editor.pan, self.editor.zoom)
        }

        fn toggle(&self, id: &str) -> Pos2 {
            let bounds = toggle_bounds(self.note(id));
            graph_to_screen(bounds, self.canvas(), self.editor.pan, self.editor.zoom).center()
        }

        fn hover(&mut self, pos: Pos2) {
            self.frame(vec![Event::PointerMoved(pos)]);
            self.frame(vec![]);
        }

        fn press(&mut self, pos: Pos2) -> Vec<NodeEditorAction> {
            self.hover(pos);
            self.frame(vec![button(pos, PointerButton::Primary, true)])
        }

        fn release(&mut self, pos: Pos2) -> Vec<NodeEditorAction> {
            self.frame(vec![button(pos, PointerButton::Primary, false)])
        }

        fn click(&mut self, pos: Pos2) -> Vec<NodeEditorAction> {
            let mut actions = self.press(pos);
            actions.extend(self.release(pos));
            actions
        }

        fn double_click(&mut self, pos: Pos2) -> Vec<NodeEditorAction> {
            self.time += 5.0;
            let mut actions = self.click(pos);
            actions.extend(self.click(pos));
            actions.extend(self.frame(vec![]));
            actions
        }

        /// Press at `from`, move by `delta` in a few steps, and release.
        fn drag(&mut self, from: Pos2, delta: Vec2) -> Vec<NodeEditorAction> {
            self.drag_in_steps(from, delta, 5)
        }

        fn drag_in_steps(
            &mut self,
            from: Pos2,
            delta: Vec2,
            steps: usize,
        ) -> Vec<NodeEditorAction> {
            let mut actions = self.press(from);
            for step in 1..=steps {
                let at = from + delta * (step as f32 / steps as f32);
                actions.extend(self.frame(vec![Event::PointerMoved(at)]));
            }
            actions.extend(self.release(from + delta));
            actions.extend(self.frame(vec![]));
            actions
        }

        fn type_text(&mut self, text: &str) -> Vec<NodeEditorAction> {
            text.chars()
                .flat_map(|character| self.frame(vec![Event::Text(character.to_string())]))
                .collect()
        }

        fn key(&mut self, key: Key) -> Vec<NodeEditorAction> {
            let event = |pressed| Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers: Modifiers::NONE,
            };
            self.frame(vec![event(true), event(false)])
        }

        fn editing(&self) -> Option<&str> {
            self.editor.note_edit.as_ref().map(|edit| edit.id.as_str())
        }

        /// Where text containing `needle` was painted last frame.
        fn painted(&self, needle: &str) -> Option<Pos2> {
            self.output.shapes.iter().find_map(|clipped| match &clipped.shape {
                egui::Shape::Text(text) if text.galley.text().contains(needle) => Some(text.pos),
                _ => None,
            })
        }
    }

    fn gestures(actions: &[NodeEditorAction]) -> HashSet<u64> {
        actions
            .iter()
            .filter_map(|action| match action {
                NodeEditorAction::SetNote { gesture, .. }
                | NodeEditorAction::MoveNodes { gesture, .. }
                | NodeEditorAction::MoveGroup { gesture, .. }
                | NodeEditorAction::AddNodesToGroup { gesture, .. }
                | NodeEditorAction::RemoveNodesFromGroup { gesture, .. } => Some(*gesture),
                _ => None,
            })
            .collect()
    }

    fn selects(actions: &[NodeEditorAction]) -> bool {
        actions.iter().any(|action| matches!(action, NodeEditorAction::SelectNote { .. }))
    }

    const EDGES: [(f32, f32); 8] = [
        (-1.0, 0.0),
        (1.0, 0.0),
        (0.0, -1.0),
        (0.0, 1.0),
        (-1.0, -1.0),
        (1.0, -1.0),
        (-1.0, 1.0),
        (1.0, 1.0),
    ];

    fn edges(side: (f32, f32)) -> NoteEdges {
        NoteEdges {
            left: side.0 < 0.0,
            right: side.0 > 0.0,
            top: side.1 < 0.0,
            bottom: side.1 > 0.0,
        }
    }

    fn assert_opposite_edges_fixed(before: &CanvasNote, after: &CanvasNote, moved: NoteEdges) {
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-3, "{moved:?}: {a} != {b}");
        if moved.left {
            near(after.x + after.width, before.x + before.width);
        } else {
            near(after.x, before.x);
        }
        if moved.top {
            near(after.y + after.height, before.y + before.height);
        } else {
            near(after.y, before.y);
        }
    }

    #[test]
    fn resizing_any_edge_keeps_the_opposite_one_and_fits_the_text() {
        // Text whose area stays the same however it wraps.
        let text_height = |column: f32| 12_000.0 / column;
        let start = CanvasNote { width: 300.0, height: 200.0, ..note("n", 40.0, 60.0) };
        for side in EDGES {
            let edges = edges(side);
            for amount in [-1000.0, -120.0, -10.0, 0.0, 35.0, 400.0] {
                let delta = Vec2::new(side.0 * amount, side.1 * amount);
                let after = resized(&start, edges, delta, text_height);
                assert_opposite_edges_fixed(&start, &after, edges);
                assert!(after.width >= NOTE_MIN_WIDTH);
                let needs = text_height(column_width(after.width as f32)) + 2.0 * NOTE_PADDING;
                assert!(after.height as f32 >= needs - 1e-3, "{edges:?} {amount}: {after:?}");
                if side.0 != 0.0 {
                    let wanted = (300.0 + f64::from(amount)).max(NOTE_MIN_WIDTH);
                    assert_eq!(after.width, wanted);
                }
            }
        }
        let narrow = resized(&start, edges((1.0, 0.0)), Vec2::new(-200.0, 0.0), text_height);
        assert!(narrow.height > start.height, "narrower text needs more height");
        let back = resized(&start, edges((1.0, 0.0)), Vec2::ZERO, text_height);
        assert_eq!(back, start, "widening again gives the height back");
    }

    #[test]
    fn dragging_each_edge_resizes_with_one_gesture() {
        for side in EDGES {
            let mut host = Host::new(vec![], vec![note("n", 60.0, 60.0)]);
            let start = host.note("n").clone();
            let card = host.card("n");
            let half = card.size() * 0.5;
            // Beside the button, which sits on the right edge's upper half.
            let from = card.center() + Vec2::new(side.0 * half.x, side.1 * half.y);
            let actions = host.drag(from, Vec2::new(side.0, side.1) * 40.0);
            let after = host.note("n").clone();
            let moved = edges(side);
            assert_opposite_edges_fixed(&start, &after, moved);
            let grown = |edge: bool| if edge { 40.0 } else { 0.0 };
            assert_eq!(after.width, start.width + grown(side.0 != 0.0), "{moved:?}");
            assert_eq!(after.height, start.height + grown(side.1 != 0.0), "{moved:?}");
            assert_eq!(gestures(&actions).len(), 1, "{moved:?} is one undo step");
            assert!(host.editor.lasso.is_none() && host.editor.note_press.is_none());
        }
    }

    #[test]
    fn narrowing_and_widening_in_one_drag_gives_the_height_back() {
        let mut host = Host::new(vec![], vec![note("n", 60.0, 60.0)]);
        let start = host.note("n").clone();
        let from = host.card("n").right_center();
        host.press(from);
        host.frame(vec![Event::PointerMoved(from - Vec2::new(150.0, 0.0))]);
        host.frame(vec![Event::PointerMoved(from - Vec2::new(1000.0, 0.0))]);
        let narrow = host.note("n").clone();
        assert_eq!(narrow.width, NOTE_MIN_WIDTH);
        assert!(narrow.height > start.height, "{narrow:?}");
        host.frame(vec![Event::PointerMoved(from + Vec2::new(20.0, 0.0))]);
        host.release(from + Vec2::new(20.0, 0.0));
        let wide = host.note("n");
        assert_eq!((wide.width, wide.height), (start.width + 20.0, start.height));
    }

    #[test]
    fn a_click_or_double_click_on_an_edge_never_resizes() {
        let mut host = Host::new(vec![], vec![note("n", 60.0, 60.0)]);
        let start = host.note("n").clone();
        let edge = host.card("n").right_center();
        host.press(edge);
        host.frame(vec![Event::PointerMoved(edge + Vec2::new(2.0, 1.0))]);
        let actions = host.release(edge + Vec2::new(2.0, 1.0));
        assert!(selects(&actions));
        host.double_click(edge);
        assert_eq!(host.note("n"), &start);
    }

    #[test]
    fn the_front_note_gets_the_pointer() {
        let notes = [note("back", 0.0, 0.0), note("front", 100.0, 50.0)];
        let canvas = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let mut editor = NodeEditor { pan: Vec2::ZERO, zoom: 1.0, ..NodeEditor::default() };
        let at = |editor: &NodeEditor, x: f32, y: f32| {
            editor.note_at(&notes, canvas, Pos2::new(x, y)).map(|(note, _)| note.id.clone())
        };
        assert_eq!(at(&editor, 150.0, 90.0).as_deref(), Some("front"));
        assert_eq!(at(&editor, 50.0, 90.0).as_deref(), Some("back"));
        assert_eq!(at(&editor, 700.0, 500.0), None);
        // The note being typed in is raised, so nothing covers its text field.
        editor.edit_note("back");
        editor.note_edit.as_mut().expect("editing").opened = true;
        assert_eq!(at(&editor, 150.0, 90.0).as_deref(), Some("back"));
    }

    #[test]
    fn additive_lasso_toggles_notes() {
        let mut host = Host::new(vec![], vec![note("a", 60.0, 60.0), note("b", 60.0, 300.0)]);
        host.notes = ids(["a"]);
        let (a, b) = (host.card("a"), host.card("b"));
        host.modifiers = Modifiers::SHIFT;
        let from = a.left_top() - Vec2::splat(20.0);
        host.drag(from, b.center() - from);
        assert_eq!(host.notes, ids(["b"]), "a was selected and toggles off, b toggles on");
        host.modifiers = Modifiers::NONE;
        host.drag(from, b.center() - from);
        assert_eq!(host.notes, ids(["a", "b"]));
    }

    #[test]
    fn lasso_fit_and_minimap_use_the_card_as_shown() {
        let open = CanvasNote { height: 900.0, ..note("n", 60.0, 60.0) };
        let collapsed = CanvasNote { collapsed: true, ..open.clone() };
        let below_title = Rect::from_min_size(Pos2::new(100.0, 400.0), Vec2::splat(50.0));
        for (note, reaches) in [(&open, true), (&collapsed, false)] {
            let bounds = note_bounds(note);
            let notes = std::slice::from_ref(note);
            let hits =
                lasso_notes(notes, Rect::ZERO, Vec2::ZERO, 1.0, below_title, &ids([]), false);
            assert_eq!(!hits.is_empty(), reaches);

            // A document with notes and no nodes still fits and has a minimap.
            let host = Host::new(vec![], vec![note.clone()]);
            assert_eq!(document_roi(&host.document), Some(bounds));
            let mini = node_minimap_rect(host.editor.panel_rect(Host::SCREEN));
            let marks: Vec<Rect> = host
                .output
                .shapes
                .iter()
                .filter(|clipped| {
                    let stroke = host.editor.theme.color(host.editor.theme.minimap_node);
                    matches!(&clipped.shape, egui::Shape::Path(path)
                        if path.stroke == egui::epaint::PathStroke::new(1.0, stroke))
                })
                .map(|clipped| clipped.shape.visual_bounding_rect().shrink(0.5))
                .collect();
            let [mark] = marks[..] else { panic!("one mark per note: {marks:?}") };
            assert!(mini.contains_rect(mark));
            let (shown, wanted) = (mark.aspect_ratio(), bounds.aspect_ratio());
            assert!((shown / wanted - 1.0).abs() < 0.1, "{shown} should be {wanted}");
        }
    }

    #[test]
    fn small_minimap_marks_keep_the_shape_of_a_card() {
        let title = CanvasNote { collapsed: true, ..note("n", 60.0, 60.0) };
        let mut host = Host::new(vec![node("box", 60.0, 260.0)], vec![title]);
        host.editor.zoom = 0.2;
        host.frame(vec![]);

        let mini = node_minimap_rect(host.editor.panel_rect(Host::SCREEN));
        let colour = host.editor.theme.color(host.editor.theme.minimap_node);
        let outline = egui::epaint::PathStroke::new(1.0, colour);
        let marks: Vec<&egui::epaint::PathShape> = host
            .output
            .shapes
            .iter()
            .filter_map(|clipped| match &clipped.shape {
                egui::Shape::Path(path) if path.fill == colour || path.stroke == outline => {
                    Some(path)
                }
                _ => None,
            })
            .filter(|path| mini.contains_rect(Rect::from_points(&path.points)))
            .collect();
        assert_eq!(marks.len(), 2, "one mark for the node and one for the note");
        for path in marks {
            let rect = Rect::from_points(&path.points);
            assert!(rect.height() < 5.0, "only a small mark can turn into a pill: {rect:?}");
            let side = path.points.iter().filter(|point| (point.x - rect.min.x).abs() < 1.0e-3);
            let straight = Rect::from_points(&side.copied().collect::<Vec<_>>()).height();
            assert!(straight >= rect.height() * 0.45, "{straight} of {}", rect.height());
        }
    }

    #[test]
    fn the_first_frame_fits_a_document_with_only_notes() {
        let mut host = Host::new(vec![], vec![note("n", 5000.0, 5000.0)]);
        host.editor.request_fit();
        host.frame(vec![]);
        let roi = document_roi(&host.document).expect("notes give a view");
        let (pan, zoom) = fitted_view(host.canvas(), roi);
        assert_eq!((host.editor.pan, host.editor.zoom), (pan, zoom));
        assert!(host.canvas().contains_rect(host.card("n")));
    }

    #[test]
    fn dragging_a_note_moves_it_with_one_gesture() {
        let mut host = Host::new(vec![], vec![note("n", 60.0, 60.0), note("still", 60.0, 300.0)]);
        let from = host.card("n").center();
        let first = host.drag(from, Vec2::new(120.0, 50.0));
        assert_eq!(host.notes, ids(["n"]), "dragging an unselected note selects it");
        assert_eq!(gestures(&first).len(), 1);
        let moved = host.note("n").clone();
        assert!(moved.x > 150.0 && moved.y > 90.0, "{moved:?}");
        assert_eq!((host.note("still").x, host.note("still").y), (60.0, 300.0));
        let second = host.drag(host.card("n").center(), Vec2::new(30.0, 0.0));
        assert!(gestures(&first).is_disjoint(&gestures(&second)), "a new drag is a new step");
    }

    #[test]
    fn a_selection_of_notes_and_nodes_moves_together_from_either() {
        for grab_note in [true, false] {
            let mut host = Host::new(vec![node("box", 60.0, 260.0)], vec![note("n", 60.0, 60.0)]);
            host.nodes = ids(["box"]);
            host.notes = ids(["n"]);
            let from = if grab_note {
                host.card("n").center()
            } else {
                host.card("n").min + Vec2::new(50.0, 250.0)
            };
            let actions = host.drag(from, Vec2::new(80.0, 0.0));
            let (dx, node_dx) = (host.note("n").x - 60.0, host.document.nodes[0].x - 60.0);
            assert!(dx > 50.0, "grab_note {grab_note}: moved by {dx}");
            assert!((dx - node_dx).abs() < 1e-3, "{dx} and {node_dx}");
            assert_eq!(gestures(&actions).len(), 1);
            assert_eq!((host.nodes.len(), host.notes.len()), (1, 1), "selection is kept");
        }
    }

    /// Far zoomed out a card is only a few points tall, less than the distance
    /// egui waits for before it reports a drag.
    #[test]
    fn a_tiny_note_can_still_be_dragged() {
        let mut host = Host::new(vec![], vec![note("n", 1000.0, 1000.0)]);
        host.editor.zoom = 0.1;
        host.frame(vec![]);
        let from = host.card("n").center();
        host.press(from);
        host.frame(vec![Event::PointerMoved(from + Vec2::new(0.0, 60.0))]);
        host.frame(vec![Event::PointerMoved(from + Vec2::new(0.0, 80.0))]);
        host.release(from + Vec2::new(0.0, 80.0));
        assert!(host.note("n").y > 1150.0, "{:?}", host.note("n"));
    }

    #[test]
    fn a_note_shields_what_is_under_it() {
        // The node and its ports lie wholly under the note.
        let cover = CanvasNote { width: 400.0, height: 400.0, ..note("n", 60.0, 60.0) };
        let mut host = Host::new(vec![node("box", 200.0, 200.0)], vec![cover]);
        host.nodes = ids(["box"]);
        let under = graph_to_screen(
            super::super::graph_rect(&host.document.nodes[0]),
            host.canvas(),
            host.editor.pan,
            host.editor.zoom,
        );
        for at in [under.center(), under.center_bottom()] {
            let actions = host.press(at);
            assert!(host.editor.wire_drag.is_none() && host.editor.lasso.is_none());
            assert!(actions.is_empty(), "{actions:?}");
            let actions = host.release(at);
            assert!(matches!(actions[..], [NodeEditorAction::SelectNote { .. }]), "{actions:?}");
        }
        let empty = host.canvas().left_bottom() + Vec2::new(30.0, -30.0);
        let actions = host.click(empty);
        assert!(actions.iter().any(|action| matches!(action, NodeEditorAction::Deselect)));
        assert!(host.notes.is_empty());
    }

    #[test]
    fn a_wire_connects_to_a_port_in_view_but_not_to_one_under_a_note() {
        for covered in [false, true] {
            let mut target = node("move", 60.0, 400.0);
            target.node_type = "translate".into();
            let cover = CanvasNote { width: 300.0, ..note("n", 40.0, 330.0) };
            let notes = if covered { vec![cover] } else { vec![] };
            let mut host = Host::new(vec![node("box", 60.0, 60.0), target], notes);
            let card = |index: usize| {
                let bounds = super::super::graph_rect(&host.document.nodes[index]);
                graph_to_screen(bounds, host.canvas(), host.editor.pan, host.editor.zoom)
            };
            let inputs = super::super::node_inputs(&host.document.nodes[1]).len();
            let from = card(0).center_bottom();
            let to = Pos2::new(super::super::port_x(card(1), 0, inputs, 1.0), card(1).min.y);
            let actions = host.drag(from, to - from);
            let connects =
                actions.iter().any(|action| matches!(action, NodeEditorAction::Connect { .. }));
            assert_eq!(connects, !covered, "{actions:?}");
        }
    }

    #[test]
    fn a_node_drag_that_runs_onto_a_note_still_starts() {
        let mut host = Host::new(vec![node("box", 60.0, 60.0)], vec![note("n", 120.0, 60.0)]);
        // Just clear of the note, on the part of the node that shows.
        let from = host.card("n").left_center() - Vec2::new(9.0, 0.0);
        host.press(from);
        for step in 1..=20 {
            host.frame(vec![Event::PointerMoved(from + Vec2::new(4.0 * step as f32, 0.0))]);
        }
        host.release(from + Vec2::new(80.0, 0.0));
        assert!(host.document.nodes[0].x > 100.0, "{:?}", host.document.nodes[0].x);
        assert_eq!(host.note("n").x, 120.0);
    }

    #[test]
    fn typing_edits_the_markdown_with_one_gesture_and_grows_the_card() {
        let short = CanvasNote { text: "one".into(), height: 60.0, ..note("n", 60.0, 60.0) };
        let mut host = Host::new(vec![], vec![short]);
        host.double_click(host.card("n").center());
        assert_eq!(host.editing(), Some("n"));
        let mut actions = host.type_text(" **two**");
        assert_eq!(host.note("n").text, "one **two**", "typing continues at the end");
        for _ in 0..4 {
            actions.extend(host.key(Key::Enter));
            actions.extend(host.type_text("x"));
        }
        assert_eq!(gestures(&actions).len(), 1, "a typing session is one undo step");
        let note = host.note("n").clone();
        assert!(note.height > 100.0, "{note:?}");
        assert_eq!((note.x, note.y, note.width), (60.0, 60.0, 280.0));

        host.key(Key::Escape);
        assert_eq!(host.editing(), None);
        assert!(host.type_text("ignored").is_empty());
        host.editor.edit_note("n");
        host.frame(vec![]);
        let next = host.type_text("!");
        assert_eq!(host.note("n").text, format!("{}!", note.text));
        assert!(gestures(&actions).is_disjoint(&gestures(&next)), "a new session is a new step");
    }

    #[test]
    fn text_stays_in_place_when_the_note_opens_for_editing() {
        let mut host = Host::new(vec![], vec![note("n", 60.0, 60.0)]);
        host.editor.pan = Vec2::new(33.3, 41.7);
        host.editor.zoom = 1.3;
        host.frame(vec![]);
        let shown = host.painted("A note about").expect("shown text");
        host.editor.edit_note("n");
        host.frame(vec![]);
        host.frame(vec![]);
        let edited = host.painted("A note about").expect("edited text");
        let origin = text_origin(host.card("n"), 1.3);
        // Painting snaps the pan to whole pixels; hit testing does not.
        for at in [shown, edited] {
            assert!((at - origin).length() < 1.0, "{at:?} should be at {origin:?}");
        }
        assert!((shown - edited).length() < 0.05, "{shown:?} moved to {edited:?}");
    }

    #[test]
    fn an_open_editor_closes_only_on_a_press_outside_its_card() {
        let mut host = Host::new(vec![], vec![note("n", 200.0, 60.0)]);
        host.editor.edit_note("n");
        host.frame(vec![]);
        let card = host.card("n");
        // Inside the text, in the margin beside it, and on an edge.
        for at in [card.center(), card.min + Vec2::new(60.0, 10.0), card.center_bottom()] {
            let actions = host.click(at);
            assert_eq!(host.editing(), Some("n"), "{at:?}");
            assert!(actions.is_empty(), "{actions:?}");
        }
        host.type_text("?");
        assert!(host.note("n").text.contains('?'), "still has the keyboard");
        // A drag that starts in the open editor selects text; it moves nothing.
        host.drag(card.center(), Vec2::new(60.0, 20.0));
        assert_eq!((host.note("n").x, host.note("n").y), (200.0, 60.0));
        assert_eq!(host.editing(), Some("n"));
        // Pressing the canvas is enough, so a lasso does not leave it open.
        host.press(host.canvas().left_bottom() + Vec2::new(30.0, -30.0));
        assert_eq!(host.editing(), None);
    }

    /// The raw markdown of this note is much taller than the finished text.
    #[test]
    fn the_stretched_card_of_an_open_editor_is_all_note() {
        let text = "[a](https://example.com/a/very/long/link/that/wraps/over/many/lines/in/a/note)";
        let text = [text; 6].join(" ");
        let mut host = Host::new(vec![], vec![CanvasNote { text, ..note("n", 60.0, 60.0) }]);
        let closed = host.card("n");
        host.editor.edit_note("n");
        host.frame(vec![]);
        host.frame(vec![]);
        let open = host.card("n");
        assert!(open.max.y > closed.max.y + 60.0, "{open:?} against {closed:?}");
        let below = Pos2::new(open.center().x, open.max.y - 30.0);
        let actions = host.click(below);
        assert!(actions.is_empty() && host.editor.lasso.is_none(), "{actions:?}");
        assert_eq!(host.editing(), Some("n"));
        // The stretched edge follows the pointer, also once the edit has ended.
        let target = open.center_bottom() + Vec2::new(0.0, 25.0);
        host.drag(open.center_bottom(), Vec2::new(0.0, 25.0));
        assert_eq!(host.editing(), Some("n"));
        assert!((host.card("n").max.y - target.y).abs() < 0.01);
        host.key(Key::Escape);
        assert_eq!(host.editing(), None);
        assert!((host.card("n").max.y - target.y).abs() < 0.01);
    }

    #[test]
    fn pan_and_zoom_work_over_a_note_and_its_editor() {
        let mut host = Host::new(vec![], vec![note("n", 60.0, 60.0)]);
        let at = host.card("n").center();
        for editing in [false, true] {
            if editing {
                host.editor.edit_note("n");
                host.frame(vec![]);
            }
            host.hover(at);
            let before = host.editor.view_state();
            let wheel = |unit, delta, phase| Event::MouseWheel {
                unit,
                delta,
                phase,
                modifiers: Modifiers::NONE,
            };
            host.frame(vec![
                wheel(egui::MouseWheelUnit::Point, Vec2::ZERO, egui::TouchPhase::Start),
                wheel(egui::MouseWheelUnit::Point, Vec2::new(7.0, 9.0), egui::TouchPhase::Move),
                wheel(egui::MouseWheelUnit::Point, Vec2::ZERO, egui::TouchPhase::End),
            ]);
            assert_eq!(host.editor.pan - before.0, Vec2::new(7.0, 9.0));
            host.frame(vec![wheel(
                egui::MouseWheelUnit::Line,
                Vec2::new(0.0, 30.0),
                egui::TouchPhase::Move,
            )]);
            assert!(host.editor.zoom > before.1);
            (host.editor.pan, host.editor.zoom) = before;
            assert_eq!(host.editing().is_some(), editing);
        }
        host.key(Key::Escape);
        let before = host.editor.pan;
        host.hover(at);
        host.frame(vec![button(at, PointerButton::Middle, true)]);
        host.frame(vec![Event::PointerMoved(at + Vec2::new(40.0, 0.0))]);
        host.frame(vec![Event::PointerMoved(at + Vec2::new(60.0, 0.0))]);
        host.frame(vec![button(at + Vec2::new(60.0, 0.0), PointerButton::Middle, false)]);
        assert!(host.editor.pan.x > before.x + 15.0, "middle-drag pans over a note");
        assert_eq!(host.note("n").x, 60.0);
    }

    #[test]
    fn a_note_reaching_past_the_panel_does_not_block_what_is_beside_it() {
        let mut host = Host::new(vec![], vec![note("n", 60.0, 60.0)]);
        let panel = host.editor.panel_rect(Host::SCREEN);
        host.editor.pan.x = panel.width() - 160.0;
        host.editor.edit_note("n");
        host.frame(vec![]);
        host.frame(vec![]);
        let card = host.card("n");
        assert!(card.max.x > panel.max.x + 60.0, "{card:?} must reach past {panel:?}");
        let beside = Pos2::new(panel.max.x + 40.0, card.center().y);
        let editor = egui::LayerId::new(egui::Order::Foreground, egui::Id::new("node-editor"));
        assert_ne!(host.ctx.layer_id_at(beside), Some(editor));
        host.click(beside);
        assert_eq!(host.editing(), None);
        assert!(host.notes.is_empty());
    }

    #[test]
    fn chrome_over_a_note_wins_the_press() {
        let mut host = Host::new(vec![], vec![note("n", 0.0, 0.0)]);
        let mini = node_minimap_rect(host.editor.panel_rect(Host::SCREEN));
        // Put the note's middle under the minimap.
        host.editor.pan += mini.center() - host.card("n").center();
        host.frame(vec![]);
        let before = host.note("n").clone();
        assert!(!selects(&host.click(mini.center())));
        host.drag(host.card("n").center(), Vec2::new(20.0, 0.0));
        assert_eq!(host.note("n"), &before);

        let mut host = Host::new(vec![], vec![note("n", 60.0, 60.0)]);
        host.editor.set_pointer_blockers(vec![host.card("n").shrink(30.0)]);
        let actions = host.double_click(host.card("n").center());
        assert!(actions.is_empty(), "{actions:?}");
        assert_eq!(host.editing(), None);
    }

    #[test]
    fn a_note_removed_while_held_or_edited_is_let_go() {
        let mut host = Host::new(vec![], vec![note("n", 60.0, 60.0)]);
        let edge = host.card("n").right_center();
        host.press(edge);
        host.frame(vec![Event::PointerMoved(edge + Vec2::new(30.0, 0.0))]);
        host.document.notes.clear();
        let actions = host.frame(vec![Event::PointerMoved(edge + Vec2::new(60.0, 0.0))]);
        assert!(actions.is_empty(), "{actions:?}");
        host.release(edge);
        assert!(host.editor.note_press.is_none() && host.editor.note_resize.is_none());
        host.editor.edit_note("n");
        host.frame(vec![]);
        assert_eq!(host.editing(), None);
    }

    #[test]
    fn collapsing_and_reopening_restores_the_exact_size() {
        let start = CanvasNote { width: 301.1, height: 222.2, ..note("n", 60.0, 60.0) };
        let mut host = Host::new(vec![], vec![start.clone()]);
        let toggle = host.toggle("n");
        let closing = host.click(toggle);
        let collapsed = host.note("n").clone();
        assert_eq!(collapsed, CanvasNote { collapsed: true, ..start.clone() });
        let line = note_text::title_height(16.0);
        let size = Vec2::new(301.1, line + 2.0 * NOTE_PADDING);
        assert!((note_bounds(&collapsed).size() - size).length() < 1e-3);
        assert_eq!(note_bounds(&collapsed).min, note_bounds(&start).min);

        assert_eq!(host.toggle("n"), toggle, "the button stays under the pointer");
        let opening = host.click(toggle);
        assert_eq!(host.note("n"), &start);
        assert_eq!((gestures(&closing).len(), gestures(&opening).len()), (1, 1));
        assert!(gestures(&closing).is_disjoint(&gestures(&opening)), "two undo steps");
        assert!(!selects(&closing) && host.editing().is_none());
    }

    #[test]
    fn the_button_never_moves_resizes_or_edits() {
        for zoom in [0.3, 1.0, 2.0] {
            for collapsed in [false, true] {
                let start = CanvasNote { collapsed, ..note("n", 60.0, 60.0) };
                let mut host = Host::new(vec![], vec![start.clone()]);
                host.editor.zoom = zoom;
                host.frame(vec![]);
                let what = format!("zoom {zoom}, collapsed {collapsed}");
                let actions = host.drag(host.toggle("n"), Vec2::new(-60.0, 60.0));
                assert_eq!(host.note("n"), &start, "{what}: {actions:?}");
                assert!(host.editor.lasso.is_none());
                let actions = host.double_click(host.toggle("n"));
                assert_eq!(host.editing(), None, "{what}");
                assert_eq!(host.note("n"), &start, "{what}: two presses, back where it was");
                assert_eq!(gestures(&actions).len(), 2, "{what}");
            }
        }
    }

    #[test]
    fn double_click_opens_a_collapsed_note_and_a_second_one_edits_it() {
        let start = CanvasNote { collapsed: true, ..note("n", 60.0, 60.0) };
        let mut host = Host::new(vec![], vec![start.clone()]);
        let title = host.card("n").center();
        let actions = host.double_click(title);
        assert_eq!(host.note("n"), &CanvasNote { collapsed: false, ..start.clone() });
        assert_eq!(host.editing(), None, "the first one opens it to read");
        assert_eq!(gestures(&actions).len(), 1);
        host.double_click(title);
        assert_eq!(host.editing(), Some("n"));
    }

    #[test]
    fn edit_note_opens_a_collapsed_note_and_then_edits_it() {
        let mut host =
            Host::new(vec![], vec![CanvasNote { collapsed: true, ..note("n", 60.0, 60.0) }]);
        host.editor.edit_note("n");
        let mut actions = host.frame(vec![]);
        assert!(!host.note("n").collapsed);
        host.frame(vec![]);
        actions.extend(host.type_text("!"));
        assert_eq!(host.note("n").text, format!("{LONG}!"));
        assert_eq!(gestures(&actions).len(), 1);
        // Collapsing it from the button ends the edit.
        host.click(host.toggle("n"));
        assert!(host.note("n").collapsed);
        assert_eq!(host.editing(), None);
    }

    #[test]
    fn a_collapsed_note_resizes_only_sideways_and_keeps_room_for_its_text() {
        let start = CanvasNote { collapsed: true, ..note("n", 200.0, 60.0) };
        for side in [(0.0, -1.0), (0.0, 1.0)] {
            let mut host = Host::new(vec![], vec![start.clone()]);
            let card = host.card("n");
            let from = card.center() + Vec2::new(0.0, side.1 * card.height() * 0.5);
            host.drag(from, Vec2::new(0.0, side.1 * 30.0));
            let after = host.note("n");
            assert_eq!((after.width, after.height), (start.width, start.height));
            assert_ne!(after.y, start.y, "its top and bottom move it instead");
        }
        for side in [(-1.0, 0.0), (1.0, 0.0)] {
            let mut host = Host::new(vec![], vec![start.clone()]);
            let card = host.card("n");
            let from = card.center() + Vec2::new(side.0 * card.width() * 0.5, 0.0);
            host.drag(from, Vec2::new(side.0 * -400.0, 0.0));
            let after = host.note("n").clone();
            assert!(after.collapsed);
            assert_eq!(after.width, NOTE_MIN_WIDTH);
            assert_opposite_edges_fixed(&start, &after, edges(side));
            assert_eq!(note_bounds(&after).height(), note_bounds(&start).height());
            let ctx = host.ctx.clone();
            let mut needs = 0.0;
            let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                needs = text_height(ui.ctx(), &after, column_width(after.width as f32));
            });
            output.textures_delta.clear();
            assert!(after.height as f32 >= needs + 2.0 * NOTE_PADDING - 1e-3);
            assert!(after.height > start.height);
        }
    }

    #[test]
    fn a_collapsed_card_shows_its_title_and_nothing_else() {
        let text = "# Bracket\n\nsecond paragraph";
        let open = CanvasNote { text: text.into(), ..note("n", 60.0, 60.0) };
        let host = Host::new(vec![], vec![open.clone()]);
        assert!(host.painted("Bracket").is_some() && host.painted("second").is_some());

        let host = Host::new(vec![], vec![CanvasNote { collapsed: true, ..open.clone() }]);
        assert!(host.painted("second").is_none());
        let title = host.painted("Bracket").expect("title");
        let toggle = host.toggle("n");
        assert!((title.x - text_origin(host.card("n"), 1.0).x).abs() < 1.0);
        assert!(host.card("n").contains(title) && host.card("n").contains(toggle));

        let empty = CanvasNote { text: " ".into(), collapsed: true, ..open };
        let host = Host::new(vec![], vec![empty]);
        assert!(host.painted(PLACEHOLDER).is_some());
    }

    /// The app joins everything with one id into one undo step, however long ago
    /// it happened, so an id that came back would merge unrelated changes.
    #[test]
    fn every_drag_resize_edit_and_toggle_has_its_own_gesture() {
        let mut host = Host::new(vec![node("box", 60.0, 300.0)], vec![note("n", 60.0, 60.0)]);
        let mut seen = HashSet::new();
        for round in 0..2 {
            let node = host.card("n").left_top() + Vec2::new(50.0, 290.0);
            let mut steps = vec![host.drag(node, Vec2::new(0.0, 20.0))];
            steps.push(host.drag(host.card("n").center(), Vec2::new(0.0, 12.0)));
            steps.push(host.drag(host.card("n").right_center(), Vec2::new(20.0, 0.0)));
            steps.push(host.click(host.toggle("n")));
            steps.push(host.click(host.toggle("n")));
            host.editor.edit_note("n");
            host.frame(vec![]);
            steps.push(host.type_text("ab"));
            for (index, actions) in steps.iter().enumerate() {
                let used = gestures(actions);
                assert_eq!(used.len(), 1, "round {round}, step {index}: {actions:?}");
                assert!(seen.is_disjoint(&used), "round {round}, step {index} reuses {used:?}");
                seen.extend(used);
            }
            // Switching tabs resets the interaction but keeps the editor.
            host.editor.reset_interaction();
            host.frame(vec![]);
        }
    }

    #[test]
    fn a_translucent_theme_still_gives_opaque_notes() {
        let mut host = Host::new(vec![], vec![note("n", 60.0, 60.0)]);
        let theme = crate::theme::CanvasTheme { control: [45, 45, 47, 60], ..Default::default() };
        host.editor.set_theme(theme);
        host.frame(vec![]);
        let card = host.card("n");
        let fill = host.output.shapes.iter().find_map(|clipped| match &clipped.shape {
            egui::Shape::Path(path) if Rect::from_points(&path.points) == card => Some(path.fill),
            _ => None,
        });
        assert_eq!(fill.expect("the card is painted").a(), 255);
    }

    #[test]
    fn painted_text_follows_every_change_to_the_note() {
        let rows = |host: &Host| {
            let texts = host.output.shapes.iter().filter_map(|clipped| match &clipped.shape {
                egui::Shape::Text(text) => Some((text.galley.text().to_owned(), text.pos)),
                _ => None,
            });
            texts.collect::<Vec<_>>()
        };
        let start = note("n", 60.0, 60.0);
        let mut host = Host::new(vec![], vec![start.clone()]);
        for changed in [
            CanvasNote { text: "other words".into(), ..start.clone() },
            CanvasNote { width: 180.0, ..start.clone() },
            CanvasNote { collapsed: true, ..start.clone() },
            CanvasNote { text_size: nodecraft_session::NoteTextSize::Large, ..start.clone() },
        ] {
            *host.note_mut("n") = start.clone();
            host.frame(vec![]);
            let before = rows(&host);
            *host.note_mut("n") = changed.clone();
            host.frame(vec![]);
            assert_ne!(rows(&host), before, "{changed:?}");
            assert_eq!(rows(&host), rows(&Host::new(vec![], vec![changed.clone()])), "{changed:?}");
        }
    }

    #[test]
    fn text_never_reaches_the_button() {
        for width in [96.0, 180.0, 280.0, 900.0] {
            for collapsed in [false, true] {
                let note = CanvasNote { width, collapsed, ..note("n", 60.0, 60.0) };
                let text_right = 60.0 + NOTE_PADDING + column_width(width as f32);
                assert!(text_right <= toggle_bounds(&note).min.x + 1e-3);
                assert!(note_bounds(&note).contains_rect(toggle_bounds(&note)));
            }
        }
    }

    #[test]
    fn note_toggle_icon_matches_frame_edit_icon_size() {
        let zoom = 1.0;
        let canvas = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let note = CanvasNote { collapsed: true, ..note("n", 60.0, 60.0) };
        let toggle = graph_to_screen(toggle_bounds(&note), canvas, Vec2::ZERO, zoom);
        let toggle_icon = crate::canvas::header_action_icon_rect(toggle, zoom);

        let header = Rect::from_min_size(Pos2::ZERO, Vec2::new(300.0, 52.0));
        let edit = crate::canvas::group_edit_button_rect(header, zoom);
        let edit_icon = crate::canvas::header_action_icon_rect(edit, zoom);

        assert!(
            (toggle_icon.height() - edit_icon.height()).abs() < 1e-3,
            "toggle icon height {} != edit icon height {}",
            toggle_icon.height(),
            edit_icon.height()
        );
    }

    #[test]
    fn a_frame_encloses_its_notes_as_shown() {
        let near = |a: f32, b: f32| assert!((a - b).abs() < 1e-2, "{a} != {b}");
        for nodes in [vec![], vec![node("a", 80.0, 90.0)]] {
            let members: Vec<&str> = nodes.iter().map(|node| node.id.as_str()).collect();
            let group = frame("f", &members, &["n"]);
            let mut host = Host::new(nodes, vec![note("n", 60.0, 160.0)]);
            host.document.groups = vec![group];
            host.editor.zoom = 0.8;

            let encloses_note = |host: &Host| {
                let ((outer, header), card) = (host.frame_rects("f"), host.card("n"));
                near(
                    outer.min.x,
                    card.min.x.min(outer.min.x + GROUP_PAD_X * 0.8) - GROUP_PAD_X * 0.8,
                );
                near(outer.max.x, card.max.x + GROUP_PAD_X * 0.8);
                near(outer.max.y, card.max.y + GROUP_PAD_BOTTOM * 0.8);
                near(header.height(), GROUP_HEADER_HEIGHT * 0.8);
                if host.document.nodes.is_empty() {
                    near(header.max.y + GROUP_PAD_TOP * 0.8, card.min.y);
                } else {
                    let (canvas, pan) = (host.canvas(), host.editor.pan);
                    let node = node_bounds(&host.document.nodes[0], canvas, pan, 0.8);
                    assert!(outer.contains_rect(node));
                }
                outer.height()
            };
            let start = encloses_note(&host);
            host.click(host.toggle("n"));
            let collapsed = encloses_note(&host);
            assert!(collapsed < start);
            host.click(host.toggle("n"));
            assert_eq!(encloses_note(&host), start);
            host.drag(host.card("n").right_bottom(), Vec2::splat(60.0));
            let resized = encloses_note(&host);
            assert!(resized > start);
            host.double_click(host.card("n").center());
            assert_eq!(host.editing(), Some("n"));
            host.frame(vec![Event::Paste("line\n\n".repeat(30))]);
            host.key(Key::Escape);
            assert!(encloses_note(&host) > resized, "typing past the end grows the Frame too");
        }
    }

    #[test]
    fn dragging_a_frame_moves_its_notes_in_the_same_gesture() {
        let delta = Vec2::new(90.0, 50.0);
        let moves = [
            (frame("f", &["a"], &["n"]), 90.0, 90.0),
            (frame("f", &[], &["n"]), 0.0, 90.0),
            (frame("f", &["a"], &[]), 90.0, 0.0),
            // Members that no longer exist do not hold an empty Frame in place.
            (frame("f", &["gone"], &["gone"]), 0.0, 0.0),
        ];
        for (group, node_dx, note_dx) in moves {
            let mut host = Host::new(vec![node("a", 80.0, 90.0)], vec![note("n", 60.0, 170.0)]);
            host.document.groups = vec![group];
            host.frame(vec![]);
            let (before, start) = (host.document.clone(), host.frame_rects("f"));
            let grab = start.1.left_center() + Vec2::new(12.0, 0.0);
            let actions = host.drag(grab, delta);
            let after = &host.document;
            assert_eq!(after.nodes[0].x - before.nodes[0].x, node_dx);
            assert_eq!(after.notes[0].x - before.notes[0].x, note_dx);
            assert!((host.frame_rects("f").0.min - start.0.min - delta).length() < 1e-2);
            assert_eq!(gestures(&actions).len(), 1, "one drag is one undo step");
        }
    }

    #[test]
    fn a_note_joins_and_leaves_the_edited_frame_as_a_node_does() {
        // What is dragged, and what that carries along.
        for (nodes, notes) in [(vec![], vec!["n"]), (vec!["b"], vec![]), (vec!["b"], vec!["n"])] {
            let mut host = Host::new(
                vec![node("a", 250.0, 60.0), node("b", 250.0, 420.0)],
                vec![note("n", 450.0, 420.0)],
            );
            host.document.groups = vec![frame("f", &["a"], &[]), frame("other", &[], &[])];
            host.document.groups[1].x = 5000.0;
            host.nodes = nodes.iter().map(|id| (*id).to_owned()).collect();
            host.notes = notes.iter().map(|id| (*id).to_owned()).collect();
            host.frame(vec![]);
            let grab = |host: &Host| {
                if notes.is_empty() {
                    let bounds =
                        node_bounds(&host.document.nodes[1], host.canvas(), host.editor.pan, 1.0);
                    bounds.center()
                } else {
                    host.card("n").center()
                }
            };
            let drag = |host: &mut Host, delta: Vec2| {
                let from = grab(host);
                host.drag_in_steps(from, delta, 30)
            };
            // Up to where the selection just reaches the Frame.
            let up = Vec2::new(0.0, -250.0);

            // Without edit mode nothing joins.
            drag(&mut host, up);
            assert_eq!(host.members("f"), (vec!["a"], vec![]));
            drag(&mut host, -up);

            host.editor.set_editing_group(Some("f"));
            let actions = drag(&mut host, up);
            let mut joined = vec!["a"];
            joined.extend(&nodes);
            assert_eq!(host.members("f"), (joined, notes.clone()));
            assert_eq!(gestures(&actions).len(), 1, "moving in and joining is one undo step");

            // A short pull stays inside; a long one leaves.
            drag(&mut host, Vec2::new(0.0, 20.0));
            assert_eq!(host.members("f").1, notes);
            let actions = drag(&mut host, -up);
            assert_eq!(host.members("f"), (vec!["a"], vec![]));
            assert_eq!(gestures(&actions).len(), 1);
            assert_eq!(host.members("other"), (vec![], vec![]));
        }
    }

    #[test]
    fn a_frame_nested_through_a_note_is_enclosed_and_in_front() {
        let mut document = GraphDocument::new("nested");
        document.nodes = vec![node("a", 0.0, 0.0)];
        document.notes = vec![note("n", 0.0, 200.0), note("a", 500.0, 0.0)];
        let order = |document: &GraphDocument| -> Vec<String> {
            groups_in_paint_order(document).iter().map(|group| group.id.clone()).collect()
        };
        document.groups = vec![frame("inner", &[], &["n"]), frame("outer", &["a"], &["n"])];
        assert_eq!(order(&document), ["outer", "inner"]);
        let [inner, outer] =
            [0, 1].map(|index| group_world_bounds(&document.groups[index], &document));
        assert_eq!(outer[0], inner[0] - GROUP_PAD_X);
        assert_eq!(outer[3], inner[3] + GROUP_PAD_BOTTOM);
        // The note called "a" is not the node called "a".
        document.groups = vec![frame("inner", &[], &["a"]), frame("outer", &["a"], &["n"])];
        assert_eq!(order(&document), ["inner", "outer"]);
    }

    #[test]
    fn a_new_layout_carries_frame_notes_and_keeps_frames_clear_of_them() {
        let mut document = GraphDocument::new("layout");
        document.nodes =
            vec![node("a", 1000.0, 1000.0), node("b", 1000.0, 1200.0), node("c", 3000.0, 1000.0)];
        document.notes = vec![
            note("above", 1010.0, 800.0),
            note("right", 1400.0, 1050.0),
            note("inner", 700.0, 1200.0),
            note("alone", 4000.0, 0.0),
            note("free", 20.0, 30.0),
        ];
        document.groups = vec![
            frame("outer", &["a", "b"], &["above", "right", "inner"]),
            frame("inner", &["b"], &["inner"]),
            frame("next", &["c"], &[]),
            frame("notes", &[], &["alone"]),
        ];
        let placed = |document: &GraphDocument, positions: &HashMap<String, (f64, f64)>| {
            let (mut document, mut positions) = (document.clone(), positions.clone());
            let notes = separate_overlapping_frames(&document, &mut positions);
            for node in &mut document.nodes {
                (node.x, node.y) = positions[&node.id];
            }
            for note in &mut document.notes {
                (note.x, note.y) = notes.get(&note.id).copied().unwrap_or((note.x, note.y));
            }
            document
        };
        let positions = |list: [(&str, f64, f64); 3]| -> HashMap<String, (f64, f64)> {
            list.into_iter().map(|(id, x, y)| (id.to_owned(), (x, y))).collect()
        };
        // The nodes of "outer" now sit side by side, and "next" where the note was.
        let after =
            placed(&document, &positions([("a", 0.0, 0.0), ("b", 300.0, 0.0), ("c", 600.0, 0.0)]));

        let offset = |document: &GraphDocument, note: usize, node: usize| {
            let (note, node) = (&document.notes[note], &document.nodes[node]);
            (note.x - node.x, note.y - node.y)
        };
        assert_eq!(offset(&after, 0, 0), offset(&document, 0, 0), "above the first node");
        let right_edge = |document: &GraphDocument| {
            let cards = document.nodes[..2].iter();
            let cards = cards.map(|node| node_bounds(node, Rect::ZERO, Vec2::ZERO, 1.0).max.x);
            document.notes[1].x as f32 - cards.fold(f32::NEG_INFINITY, f32::max)
        };
        assert!(
            (right_edge(&after) - right_edge(&document)).abs() < 1e-2,
            "still beside the nodes"
        );
        assert_eq!(
            offset(&after, 2, 1),
            offset(&document, 2, 1),
            "with the innermost Frame's node"
        );
        assert_eq!(after.notes[4], document.notes[4], "a note in no Frame stays");

        let bounds = [0, 2, 3].map(|index| group_world_bounds(&after.groups[index], &after));
        for (index, a) in bounds.iter().enumerate() {
            for b in &bounds[index + 1..] {
                let gap = |low: usize| (b[low] - a[low + 2]).max(a[low] - b[low + 2]);
                assert!(gap(0).max(gap(1)) >= GROUP_GAP - 1.0, "{a:?} and {b:?} are apart");
            }
        }

        // The same layout again changes nothing.
        let same: HashMap<_, _> =
            after.nodes.iter().map(|node| (node.id.clone(), (node.x, node.y))).collect();
        assert_eq!(placed(&after, &same), after);
    }

    #[test]
    fn a_frame_reacts_to_the_pointer_where_only_its_note_reaches() {
        let mut host = Host::new(vec![node("a", 60.0, 90.0)], vec![note("n", 60.0, 300.0)]);
        host.document.groups = vec![frame("f", &["a"], &["n"])];
        host.frame(vec![]);
        let (outer, header) = host.frame_rects("f");
        let below_note = Pos2::new(host.card("n").center().x, outer.max.y - 8.0);
        let selects_frame = |actions: Vec<NodeEditorAction>| {
            actions.iter().any(|action| matches!(action, NodeEditorAction::SelectGroup { .. }))
        };
        assert!(selects_frame(host.click(below_note)));
        assert!(!selects_frame(host.click(host.card("n").center())), "the note itself is a note");
        let edit = group_edit_button_rect(header, host.editor.zoom).center();
        let actions = host.click(edit);
        assert!(actions.iter().any(|action| matches!(action, NodeEditorAction::EditGroup { .. })));
    }
}
