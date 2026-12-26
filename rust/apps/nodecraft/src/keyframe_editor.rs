//! Interactive Vezér-style Multi-Layer Keyframe Timeline & Curve Editor.
//!
//! Opens inside the node-editor pane when double-clicking any `keyframe` node
//! (mirroring the 2D Drawing and Bill of Materials views). Each layer has its
//! own independent clip timebase (`start`, `duration`, `loopMode`, `easing`),
//! acts as a named output port on the `keyframe` node, and can be collapsed
//! via its flippy triangle (`▸` diamond strip) or expanded (`▾` full curve).

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};

use crate::animation::{
    AnimLoopMode, KeyframeLayerSpec, eval_keyframe_layer, format_keyframes, parse_keyframes,
};

/// Summary of another `keyframe` node in the active document for quick switching.
#[derive(Clone, Debug)]
pub struct KeyframeChannelItem {
    pub node_id: String,
    pub label: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DragKind {
    /// Dragging keyframe diamond `(layer_idx, key_idx)`.
    Key {
        layer: usize,
        key: usize,
    },
    /// Dragging a layer's clip block horizontally to shift `layer.start`.
    ClipMove {
        layer: usize,
    },
    /// Dragging a layer's right edge to trim `layer.duration`.
    ClipTrimRight {
        layer: usize,
    },
    /// Dragging a layer's left edge to trim `layer.start` and `layer.duration`.
    ClipTrimLeft {
        layer: usize,
    },
    /// Dragging the bottom horizontal scrollbar thumb.
    HScrollThumb,
    /// Dragging the left/right zoom handles of the horizontal scrollbar thumb.
    HScrollLeft,
    HScrollRight,
    /// Dragging the vertical divider between the left track headers and timeline lanes.
    HeaderResize,
}

/// Persistent UI state for the active Keyframe Editor session.
#[derive(Clone, Debug)]
pub struct KeyframeEditorState {
    pub node_id: String,
    pub display_name: String,
    /// Resizable width of the left track-header column in logical pixels.
    pub header_width: f32,
    /// Visible master-timeline window `[t_min, t_max]` in seconds.
    pub t_min: f64,
    pub t_max: f64,
    /// Full scrollable master-timeline bounds `[scroll_t_min, scroll_t_max]`.
    pub scroll_t_min: f64,
    pub scroll_t_max: f64,
    pub view_fitted: bool,
    /// Active layer index.
    pub selected_layer: usize,
    /// Currently selected keyframe `(layer_idx, key_idx)`.
    pub selected_key: Option<(usize, usize)>,
    drag: Option<DragKind>,
    drag_anchor_t: f64,
    drag_orig_start: f64,
    drag_orig_dur: f64,
    drag_orig_tmin: f64,
    drag_orig_tmax: f64,
    pub scrubbing_ruler: bool,
}

impl KeyframeEditorState {
    pub fn open(node_id: String, display_name: String) -> Self {
        Self {
            node_id,
            display_name,
            header_width: TRACK_HEADER_W,
            t_min: -0.25,
            t_max: 8.5,
            scroll_t_min: -2.0,
            scroll_t_max: 16.0,
            view_fitted: false,
            selected_layer: 0,
            selected_key: None,
            drag: None,
            drag_anchor_t: 0.0,
            drag_orig_start: 0.0,
            drag_orig_dur: 5.0,
            drag_orig_tmin: 0.0,
            drag_orig_tmax: 8.0,
            scrubbing_ruler: false,
        }
    }

    pub fn fit_to_layers(&mut self, layers: &[KeyframeLayerSpec], duration_sec: f64) {
        let mut t_lo = 0.0_f64;
        let mut t_hi = duration_sec.max(1.0);
        for layer in layers {
            let keys = parse_keyframes(&layer.keyframes);
            let dur = layer.effective_duration(&keys);
            t_lo = t_lo.min(layer.start);
            t_hi = t_hi.max(layer.start + dur);
        }
        let span = (t_hi - t_lo).max(1.0);
        self.t_min = t_lo - span * 0.05;
        self.t_max = t_hi + span * 0.10;
        self.scroll_t_min = (t_lo - span * 0.5).min(-2.0);
        self.scroll_t_max = (t_hi + span * 1.0).max(duration_sec * 1.5);
        self.view_fitted = true;
    }
}

/// Live data passed into [`show_keyframe_editor`] for the active `keyframe` node.
pub struct KeyframeEditorInput<'a> {
    pub layers: &'a [KeyframeLayerSpec],
    pub current_time: f64,
    pub duration_sec: f64,
    pub channels: &'a [KeyframeChannelItem],
}

/// Actions emitted by [`show_keyframe_editor`] back to `NodeCraftApp`.
#[derive(Default)]
pub struct KeyframeEditorOutput {
    /// Updated full list of layers (persisted into `values["layers"]` and `values["outputs"]`).
    pub updated_layers: Option<Vec<KeyframeLayerSpec>>,
    /// Any layer port renames `(old_name, new_name)` so outgoing cables can be rewired cleanly.
    pub renamed_layers: Vec<(String, String)>,
    /// Any removed layer port names so outgoing cables can be disconnected cleanly.
    pub removed_layers: Vec<String>,
    pub seek_time: Option<f64>,
    pub switch_channel: Option<String>,
    pub close_requested: bool,
}

const EASING_OPTIONS: [(&str, &str); 5] = [
    ("smoothstep", "Smoothstep"),
    ("linear", "Linear"),
    ("ease_in", "Ease In"),
    ("ease_out", "Ease Out"),
    ("step", "Step"),
];

const LOOP_OPTIONS: [(&str, &str); 3] =
    [("once", "Once"), ("loop", "Loop"), ("pingpong", "Ping-Pong")];

const LAYER_COLORS: [Color32; 6] = [
    Color32::from_rgb(59, 130, 246), // blue
    Color32::from_rgb(16, 185, 129), // emerald
    Color32::from_rgb(245, 158, 11), // amber
    Color32::from_rgb(236, 72, 153), // pink
    Color32::from_rgb(139, 92, 246), // violet
    Color32::from_rgb(6, 182, 212),  // cyan
];

const TRACK_HEADER_W: f32 = 196.0;
const TRACK_HEADER_MIN_W: f32 = 112.0;
const TRACK_HEADER_MAX_W: f32 = 340.0;
const COLLAPSED_ROW_H: f32 = 36.0;
const EXPANDED_ROW_H: f32 = 164.0;
const CLIP_BAR_H: f32 = 16.0;
const RULER_H: f32 = 24.0;
const HSCROLL_H: f32 = 16.0;

/// Render the Vezér-style Multi-Layer Keyframe Timeline Editor inside `panel_rect`.
pub fn show_keyframe_editor(
    ui: &mut egui::Ui,
    panel_rect: Rect,
    state: &mut KeyframeEditorState,
    input: KeyframeEditorInput<'_>,
) -> KeyframeEditorOutput {
    let mut out = KeyframeEditorOutput::default();
    let theme = crate::theme::get();

    let mut layers: Vec<KeyframeLayerSpec> = input.layers.to_vec();
    if layers.is_empty() {
        layers.push(default_layer("value", input.duration_sec.max(5.0)));
    }
    if !state.view_fitted {
        state.fit_to_layers(&layers, input.duration_sec);
    }
    if state.selected_layer >= layers.len() {
        state.selected_layer = layers.len() - 1;
    }

    let mut dirty = false;

    // Leave top room for the shared breadcrumb bar (mirrors bom_editor / drawing_editor).
    let inner = Rect::from_min_max(
        Pos2::new(panel_rect.min.x + 16.0, panel_rect.min.y + 42.0),
        Pos2::new(panel_rect.max.x - 14.0, panel_rect.max.y - 12.0),
    );
    if !inner.is_positive() {
        return out;
    }

    ui.scope_builder(egui::UiBuilder::new().max_rect(inner), |ui| {
        ui.set_clip_rect(inner);

        // 1. Node switcher strip when the graph has multiple keyframe nodes.
        if input.channels.len() > 1 {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                ui.label(
                    egui::RichText::new("Nodes:")
                        .size(11.5)
                        .color(theme.color(theme.muted)),
                );
                for ch in input.channels {
                    let active = ch.node_id == state.node_id;
                    let fill = if active {
                        theme.color(theme.accent)
                    } else {
                        theme.with_alpha(theme.control, 210)
                    };
                    let fg = if active { Color32::WHITE } else { theme.color(theme.text) };
                    let btn = egui::Button::new(egui::RichText::new(&ch.label).size(11.5).color(fg))
                        .fill(fill)
                        .corner_radius(6.0);
                    if ui.add(btn).clicked() && !active {
                        out.switch_channel = Some(ch.node_id.clone());
                    }
                }
            });
            ui.add_space(6.0);
        }

        // 2. Top toolbar: + Add Layer, + Add Key, Delete Key, Fit, Done.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;

            if ui.button("+ Add Layer").clicked() {
                let name = unique_layer_name(&layers, "layer");
                layers.push(default_layer(&name, input.duration_sec.max(5.0)));
                state.selected_layer = layers.len() - 1;
                state.selected_key = None;
                dirty = true;
            }

            if ui.button("+ Add Key").clicked() {
                let li = state.selected_layer.min(layers.len() - 1);
                let layer = &mut layers[li];
                let mut keys = parse_keyframes(&layer.keyframes);
                let dur = layer.effective_duration(&keys);
                let mode = AnimLoopMode::from_str(&layer.loop_mode);
                let v = if keys.is_empty() {
                    0.0
                } else {
                    eval_keyframe_layer(&keys, layer.start, dur, input.current_time, &layer.easing, mode)
                };
                let local_t = (input.current_time - layer.start).max(0.0);
                let ki = insert_key(&mut keys, local_t, v);
                if local_t > layer.duration && layer.duration > 0.0 {
                    layer.duration = local_t;
                }
                layer.keyframes = format_keyframes(&keys);
                state.selected_key = Some((li, ki));
                dirty = true;
            }

            let can_del_key = state.selected_key.is_some_and(|(li, ki)| {
                layers.get(li).is_some_and(|l| {
                    let ks = parse_keyframes(&l.keyframes);
                    ki < ks.len() && ks.len() > 1
                })
            });
            if ui.add_enabled(can_del_key, egui::Button::new("Delete Key")).clicked()
                && let Some((li, ki)) = state.selected_key
                && let Some(layer) = layers.get_mut(li)
            {
                let mut keys = parse_keyframes(&layer.keyframes);
                if ki < keys.len() && keys.len() > 1 {
                    keys.remove(ki);
                    layer.keyframes = format_keyframes(&keys);
                    state.selected_key = Some((li, ki.min(keys.len() - 1)));
                    dirty = true;
                }
            }

            if ui.button("Fit").clicked() {
                state.fit_to_layers(&layers, input.duration_sec);
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Done").clicked() {
                    out.close_requested = true;
                }
            });
        });

        ui.add_space(6.0);

        // Ensure scrollable range encompasses visible window + all layer clips.
        for layer in &layers {
            let keys = parse_keyframes(&layer.keyframes);
            let dur = layer.effective_duration(&keys);
            state.scroll_t_min = state.scroll_t_min.min(layer.start - 1.0);
            state.scroll_t_max = state.scroll_t_max.max(layer.start + dur + 2.0);
        }
        state.scroll_t_min = state.scroll_t_min.min(state.t_min);
        state.scroll_t_max = state.scroll_t_max.max(state.t_max);

        // Compute outer frame for pinned ruler + vertical scroll area + bottom h-scrollbar.
        let bottom_inspector_h = 34.0_f32;
        let avail = ui.available_rect_before_wrap();
        let timeline_outer = Rect::from_min_max(
            avail.min,
            Pos2::new(avail.max.x, (avail.max.y - bottom_inspector_h - 6.0).max(avail.min.y + 140.0)),
        );
        ui.allocate_rect(timeline_outer, Sense::hover());

        let border_col = theme.color(theme.border);
        let bg = theme.with_alpha(theme.window, 235);
        ui.painter().rect(
            timeline_outer,
            8.0,
            bg,
            Stroke::new(1.0, border_col),
            egui::StrokeKind::Inside,
        );

        let vscroll_reserve = 14.0_f32;
        let max_hdr_w = (timeline_outer.width() - vscroll_reserve - 90.0)
            .clamp(TRACK_HEADER_MIN_W, TRACK_HEADER_MAX_W);
        state.header_width = state.header_width.clamp(TRACK_HEADER_MIN_W, max_hdr_w);
        let header_w = state.header_width;
        let lane_x_min = timeline_outer.min.x + header_w;
        let lane_x_max = (timeline_outer.max.x - vscroll_reserve).max(lane_x_min + 60.0);

        // Draggable vertical divider between left track-header panel and timeline lanes.
        let divider_rect = Rect::from_center_size(
            Pos2::new(lane_x_min, timeline_outer.center().y),
            Vec2::new(8.0, timeline_outer.height()),
        );
        let div_resp = ui.interact(divider_rect, egui::Id::new("kf-header-divider"), Sense::drag());
        if div_resp.hovered() || state.drag == Some(DragKind::HeaderResize) {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        if div_resp.drag_started() {
            state.drag = Some(DragKind::HeaderResize);
        }
        if state.drag == Some(DragKind::HeaderResize) {
            if ui.input(|i| i.pointer.primary_down()) {
                if let Some(pos) = ui.ctx().pointer_interact_pos() {
                    state.header_width = (pos.x - timeline_outer.min.x).clamp(TRACK_HEADER_MIN_W, max_hdr_w);
                }
            } else {
                state.drag = None;
            }
        }

        // Shared horizontal time mapping (aligned across ruler, every layer, and bottom scrollbar).
        let t_min_snap = state.t_min;
        let t_max_snap = state.t_max;
        let t_span = (t_max_snap - t_min_snap).max(1e-4);
        let lane_w = (lane_x_max - lane_x_min).max(1.0);
        let t_to_x = |t: f64| -> f32 { lane_x_min + (((t - t_min_snap) / t_span) as f32) * lane_w };
        let x_to_t = |x: f32| -> f64 { t_min_snap + (((x - lane_x_min) / lane_w) as f64) * t_span };

        // 3. Pinned Master Time Ruler.
        let ruler_full = Rect::from_min_max(
            timeline_outer.min,
            Pos2::new(timeline_outer.max.x, timeline_outer.min.y + RULER_H),
        );
        let ruler_lane = Rect::from_min_max(
            Pos2::new(lane_x_min, timeline_outer.min.y),
            Pos2::new(lane_x_max, timeline_outer.min.y + RULER_H),
        );
        let header_corner = Rect::from_min_max(
            timeline_outer.min,
            Pos2::new(lane_x_min, timeline_outer.min.y + RULER_H),
        );

        let rp = ui.painter().with_clip_rect(timeline_outer);
        rp.rect_filled(ruler_full, 0.0, theme.with_alpha(theme.control, 225));
        rp.text(
            Pos2::new(header_corner.min.x + 10.0, header_corner.center().y),
            egui::Align2::LEFT_CENTER,
            format!("Layers ({})", layers.len()),
            egui::FontId::proportional(11.5),
            theme.color(theme.muted),
        );
        rp.line_segment(
            [Pos2::new(timeline_outer.min.x, ruler_full.max.y), Pos2::new(timeline_outer.max.x, ruler_full.max.y)],
            Stroke::new(1.0, border_col),
        );
        let divider_col = if div_resp.hovered() || state.drag == Some(DragKind::HeaderResize) {
            theme.color(theme.accent)
        } else {
            border_col
        };
        rp.line_segment(
            [Pos2::new(lane_x_min, timeline_outer.min.y), Pos2::new(lane_x_min, timeline_outer.max.y)],
            Stroke::new(1.5, divider_col),
        );

        let label_col = theme.color(theme.muted);
        let t_step = nice_step(t_span, (lane_w / 76.0).max(2.0) as f64);
        let mut t_tick = (t_min_snap / t_step).floor() * t_step;
        while t_tick <= t_max_snap + t_step * 0.5 {
            let x = t_to_x(t_tick);
            if x >= lane_x_min - 1.0 && x <= lane_x_max + 1.0 {
                rp.line_segment(
                    [Pos2::new(x, ruler_lane.max.y - 5.0), Pos2::new(x, ruler_lane.max.y)],
                    Stroke::new(1.0, border_col),
                );
                rp.text(
                    Pos2::new(x + 3.0, ruler_lane.center().y),
                    egui::Align2::LEFT_CENTER,
                    format_time_tick(t_tick),
                    egui::FontId::monospace(10.5),
                    label_col,
                );
            }
            t_tick += t_step;
        }

        // Playhead triangle on ruler.
        let play_col = Color32::from_rgb(245, 158, 11);
        let play_x = t_to_x(input.current_time);
        if play_x >= lane_x_min && play_x <= lane_x_max {
            rp.add(egui::Shape::convex_polygon(
                vec![
                    Pos2::new(play_x - 5.5, ruler_lane.max.y - 9.0),
                    Pos2::new(play_x + 5.5, ruler_lane.max.y - 9.0),
                    Pos2::new(play_x, ruler_lane.max.y - 1.0),
                ],
                play_col,
                Stroke::NONE,
            ));
        }

        // Ruler scrub interaction.
        let ruler_resp = ui.interact(ruler_lane, egui::Id::new("kf-ruler"), Sense::click_and_drag());
        if ruler_resp.drag_started() || ruler_resp.clicked() {
            state.scrubbing_ruler = true;
        }
        if state.scrubbing_ruler {
            if let Some(pos) = ui.ctx().pointer_interact_pos() {
                let t = x_to_t(pos.x).max(0.0);
                out.seek_time = Some(t);
            }
            if !ui.input(|i| i.pointer.primary_down()) {
                state.scrubbing_ruler = false;
            }
        }

        // 4. Vertical Scroll Area for Layer Rows (right scrollbar always visible when needed).
        let layers_area = Rect::from_min_max(
            Pos2::new(timeline_outer.min.x + 1.0, ruler_full.max.y + 1.0),
            Pos2::new(timeline_outer.max.x - 1.0, timeline_outer.max.y - HSCROLL_H - 2.0),
        );

        let mut remove_idx: Option<usize> = None;
        let can_remove_layer = layers.len() > 1;
        let pointer_hover = ui.ctx().pointer_hover_pos();

        // Scroll-wheel zoom over the timeline lane.
        if let Some(p) = pointer_hover
            && layers_area.contains(p)
            && p.x >= lane_x_min
            && p.x <= lane_x_max
        {
            let h_scroll = ui.input(|i| i.smooth_scroll_delta.x);
            let v_scroll = ui.input(|i| i.smooth_scroll_delta.y);
            let ctrl_or_cmd = ui.input(|i| i.modifiers.command || i.modifiers.ctrl);
            if h_scroll.abs() > 0.1 {
                let dt = -(h_scroll as f64) / lane_w as f64 * t_span;
                state.t_min += dt;
                state.t_max += dt;
            } else if ctrl_or_cmd && v_scroll.abs() > 0.1 {
                let factor = (-v_scroll as f64 * 0.003).exp().clamp(0.7, 1.4);
                let anchor_t = x_to_t(p.x);
                state.t_min = anchor_t + (state.t_min - anchor_t) * factor;
                state.t_max = anchor_t + (state.t_max - anchor_t) * factor;
            }
        }

        ui.scope_builder(egui::UiBuilder::new().max_rect(layers_area), |ui| {
            egui::ScrollArea::vertical()
                .id_salt("kf-layers-vscroll")
                .auto_shrink([false, false])
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded)
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing = Vec2::ZERO;
                    let row_w = (layers_area.width() - vscroll_reserve).max(header_w + 60.0);

                    for li in 0..layers.len() {
                        let color = LAYER_COLORS[li % LAYER_COLORS.len()];
                        let ghost_color = color.gamma_multiply(0.32);
                        let is_sel_layer = state.selected_layer == li;
                        let collapsed = layers[li].collapsed;
                        let row_h = if collapsed { COLLAPSED_ROW_H } else { EXPANDED_ROW_H };

                        // Reserve an isolated vertical slot of exact height `row_h` so child
                        // widgets in the left header never reset the ScrollArea cursor and
                        // adjacent layer curves can never overlap each other.
                        ui.allocate_ui(Vec2::new(row_w, row_h), |ui| {
                            ui.set_min_size(Vec2::new(row_w, row_h));
                            let row_rect = Rect::from_min_size(ui.min_rect().min, Vec2::new(row_w, row_h));
                            let header_rect = Rect::from_min_max(
                                row_rect.min,
                                Pos2::new(lane_x_min, row_rect.max.y),
                            );
                            let lane_rect = Rect::from_min_max(
                                Pos2::new(lane_x_min, row_rect.min.y),
                                Pos2::new(lane_x_max, row_rect.max.y),
                            );

                            // Row background + bottom separator.
                            let row_bg = if is_sel_layer {
                                theme.with_alpha(theme.control, 95)
                            } else if li % 2 == 1 {
                                Color32::from_rgba_unmultiplied(255, 255, 255, 5)
                            } else {
                                Color32::TRANSPARENT
                            };
                            ui.painter().rect_filled(row_rect, 0.0, row_bg);
                            ui.painter().line_segment(
                                [Pos2::new(row_rect.min.x, row_rect.max.y), Pos2::new(row_rect.max.x, row_rect.max.y)],
                                Stroke::new(1.0, theme.with_alpha(theme.border, 130)),
                            );
                            ui.painter().line_segment(
                                [Pos2::new(lane_x_min, row_rect.min.y), Pos2::new(lane_x_min, row_rect.max.y)],
                                Stroke::new(1.0, border_col),
                            );

                            // --- Left Track Header ---
                            let hdr_inner = header_rect.shrink2(Vec2::new(8.0, 6.0));
                            let hdr_w = hdr_inner.width().max(40.0);
                            ui.scope_builder(egui::UiBuilder::new().max_rect(hdr_inner), |ui| {
                                ui.set_clip_rect(hdr_inner);
                                ui.spacing_mut().interact_size.y = 22.0;

                                // Row 1: Flippy chevron + color dot + squishable name TextEdit + × button.
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 5.0;
                                    let (chev_rect, chev_resp) =
                                        ui.allocate_exact_size(Vec2::new(16.0, 22.0), Sense::click());
                                    let chev_col = if chev_resp.hovered() {
                                        theme.color(theme.text)
                                    } else {
                                        theme.color(theme.muted)
                                    };
                                    draw_flippy_chevron(
                                        ui.painter(),
                                        chev_rect.center(),
                                        layers[li].collapsed,
                                        chev_col,
                                    );
                                    if chev_resp
                                        .on_hover_text(if layers[li].collapsed {
                                            "Expand curve"
                                        } else {
                                            "Collapse to diamonds"
                                        })
                                        .clicked()
                                    {
                                        layers[li].collapsed = !layers[li].collapsed;
                                        dirty = true;
                                    }

                                    let (dot_r, _) =
                                        ui.allocate_exact_size(Vec2::new(8.0, 22.0), Sense::hover());
                                    ui.painter().circle_filled(dot_r.center(), 4.0, color);

                                    let name_w = (hdr_w - 16.0 - 8.0 - 18.0 - 18.0).max(28.0);
                                    let old_name = layers[li].name.clone();
                                    let mut edit_name = old_name.clone();
                                    let te = egui::TextEdit::singleline(&mut edit_name)
                                        .desired_width(name_w)
                                        .font(egui::FontId::proportional(11.5));
                                    let te_resp = ui.add_sized(Vec2::new(name_w, 22.0), te);
                                    if te_resp.gained_focus() {
                                        state.selected_layer = li;
                                    }
                                    if te_resp.changed() {
                                        let sanitized = sanitize_port_name(&edit_name);
                                        if !sanitized.is_empty() && sanitized != old_name {
                                            layers[li].name = sanitized.clone();
                                            out.renamed_layers.push((old_name, sanitized));
                                            dirty = true;
                                        }
                                    }

                                    if ui
                                        .add_enabled(
                                            can_remove_layer,
                                            egui::Button::new(
                                                egui::RichText::new("×")
                                                    .size(14.0)
                                                    .color(theme.color(theme.muted)),
                                            )
                                            .frame(false)
                                            .min_size(Vec2::new(18.0, 22.0)),
                                        )
                                        .on_hover_text("Remove layer & disconnect its cables")
                                        .clicked()
                                    {
                                        remove_idx = Some(li);
                                    }
                                });

                                if !layers[li].collapsed {
                                    ui.add_space(6.0);
                                    // Row 2: Easing & Loop ComboBoxes in a 2-column Grid for exact vertical alignment.
                                    let half_w = ((hdr_w - 6.0) * 0.5).max(40.0);
                                    egui::Grid::new(("kf-layer-combos", li))
                                        .num_columns(2)
                                        .spacing([6.0, 6.0])
                                        .min_col_width(half_w)
                                        .show(ui, |ui| {
                                            let easing_lbl = EASING_OPTIONS
                                                .iter()
                                                .find(|(k, _)| *k == layers[li].easing)
                                                .map_or(layers[li].easing.as_str(), |(_, l)| *l);
                                            egui::ComboBox::from_id_salt(("kf-layer-ease", li))
                                                .selected_text(egui::RichText::new(easing_lbl).size(10.5))
                                                .width(half_w)
                                                .show_ui(ui, |ui| {
                                                    for (val, label) in EASING_OPTIONS {
                                                        if ui
                                                            .selectable_label(
                                                                layers[li].easing == val,
                                                                label,
                                                            )
                                                            .clicked()
                                                        {
                                                            layers[li].easing = val.to_owned();
                                                            dirty = true;
                                                        }
                                                    }
                                                });

                                            let loop_lbl = LOOP_OPTIONS
                                                .iter()
                                                .find(|(k, _)| *k == layers[li].loop_mode)
                                                .map_or(layers[li].loop_mode.as_str(), |(_, l)| *l);
                                            egui::ComboBox::from_id_salt(("kf-layer-loop", li))
                                                .selected_text(egui::RichText::new(loop_lbl).size(10.5))
                                                .width(half_w)
                                                .show_ui(ui, |ui| {
                                                    for (val, label) in LOOP_OPTIONS {
                                                        if ui
                                                            .selectable_label(
                                                                layers[li].loop_mode == val,
                                                                label,
                                                            )
                                                            .clicked()
                                                        {
                                                            layers[li].loop_mode = val.to_owned();
                                                            dirty = true;
                                                        }
                                                    }
                                                });
                                            ui.end_row();

                                            // Row 3: Start & Duration aligned cleanly to the same 2 columns.
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 4.0;
                                                ui.label(
                                                    egui::RichText::new("Start")
                                                        .size(10.5)
                                                        .color(theme.color(theme.muted)),
                                                );
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(&mut layers[li].start)
                                                            .speed(0.05)
                                                            .range(0.0..=3600.0)
                                                            .fixed_decimals(2)
                                                            .suffix("s"),
                                                    )
                                                    .changed()
                                                {
                                                    dirty = true;
                                                }
                                            });
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 4.0;
                                                ui.label(
                                                    egui::RichText::new("Dur")
                                                        .size(10.5)
                                                        .color(theme.color(theme.muted)),
                                                );
                                                let keys_tmp = parse_keyframes(&layers[li].keyframes);
                                                let mut dur_edit =
                                                    layers[li].effective_duration(&keys_tmp);
                                                if ui
                                                    .add(
                                                        egui::DragValue::new(&mut dur_edit)
                                                            .speed(0.05)
                                                            .range(0.1..=3600.0)
                                                            .fixed_decimals(2)
                                                            .suffix("s"),
                                                    )
                                                    .changed()
                                                {
                                                    layers[li].duration = dur_edit.max(0.1);
                                                    dirty = true;
                                                }
                                            });
                                            ui.end_row();
                                        });
                                }
                            });

                        // --- Right Timeline Lane ---
                        let mut keys = parse_keyframes(&layers[li].keyframes);
                        let start = layers[li].start;
                        let dur = layers[li].effective_duration(&keys);
                        let end = start + dur;
                        let loop_mode = AnimLoopMode::from_str(&layers[li].loop_mode);

                        let lane_painter = ui.painter().with_clip_rect(lane_rect);

                        // Vertical time grid lines inside lane.
                        let grid_col = theme.with_alpha(theme.border, 70);
                        let mut gt = (t_min_snap / t_step).floor() * t_step;
                        while gt <= t_max_snap + t_step * 0.5 {
                            let gx = t_to_x(gt);
                            if gx >= lane_rect.min.x && gx <= lane_rect.max.x {
                                lane_painter.line_segment(
                                    [Pos2::new(gx, lane_rect.min.y), Pos2::new(gx, lane_rect.max.y)],
                                    Stroke::new(1.0, grid_col),
                                );
                            }
                            gt += t_step;
                        }

                        // Shade non-keyframed regions outside clip `[start, end]`.
                        let x_start = t_to_x(start).clamp(lane_rect.min.x, lane_rect.max.x);
                        let x_end = t_to_x(end).clamp(lane_rect.min.x, lane_rect.max.x);
                        let shade = Color32::from_rgba_unmultiplied(0, 0, 0, 42);
                        if x_start > lane_rect.min.x {
                            lane_painter.rect_filled(
                                Rect::from_min_max(lane_rect.min, Pos2::new(x_start, lane_rect.max.y)),
                                0.0,
                                shade,
                            );
                        }
                        if x_end < lane_rect.max.x {
                            lane_painter.rect_filled(
                                Rect::from_min_max(Pos2::new(x_end, lane_rect.min.y), lane_rect.max),
                                0.0,
                                shade,
                            );
                        }

                        // Vezér media-block clip bar spanning `[start, end]`.
                        let clip_bar_rect = Rect::from_min_max(
                            Pos2::new(t_to_x(start), lane_rect.min.y + 2.0),
                            Pos2::new(t_to_x(end), lane_rect.min.y + 2.0 + CLIP_BAR_H),
                        );
                        let clip_visible = clip_bar_rect.intersect(lane_rect);
                        if clip_visible.is_positive() {
                            lane_painter.rect(
                                clip_visible,
                                4.0,
                                color.gamma_multiply(0.26),
                                Stroke::new(1.0, color.gamma_multiply(0.75)),
                                egui::StrokeKind::Inside,
                            );
                            if clip_visible.width() > 36.0 {
                                lane_painter.text(
                                    Pos2::new(clip_visible.min.x + 6.0, clip_visible.center().y),
                                    egui::Align2::LEFT_CENTER,
                                    format!("{} ({dur:.1}s)", layers[li].name),
                                    egui::FontId::proportional(10.0),
                                    theme.color(theme.text),
                                );
                            }
                        }

                        // Clip block move & trim handles.
                        let clip_left_handle = Rect::from_center_size(
                            Pos2::new(t_to_x(start), clip_bar_rect.center().y),
                            Vec2::new(8.0, CLIP_BAR_H),
                        )
                        .intersect(lane_rect);
                        let clip_right_handle = Rect::from_center_size(
                            Pos2::new(t_to_x(end), clip_bar_rect.center().y),
                            Vec2::new(8.0, CLIP_BAR_H),
                        )
                        .intersect(lane_rect);
                        let clip_move_resp = ui.interact(
                            clip_visible,
                            egui::Id::new(("kf-clip-move", li)),
                            Sense::click_and_drag(),
                        );
                        let left_trim_resp = ui.interact(
                            clip_left_handle,
                            egui::Id::new(("kf-clip-trim-l", li)),
                            Sense::drag(),
                        );
                        let right_trim_resp = ui.interact(
                            clip_right_handle,
                            egui::Id::new(("kf-clip-trim-r", li)),
                            Sense::drag(),
                        );
                        if left_trim_resp.hovered() || right_trim_resp.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                        } else if clip_move_resp.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                        }
                        if left_trim_resp.drag_started()
                            && let Some(pos) = left_trim_resp.interact_pointer_pos()
                        {
                            state.selected_layer = li;
                            state.drag = Some(DragKind::ClipTrimLeft { layer: li });
                            state.drag_anchor_t = x_to_t(pos.x);
                            state.drag_orig_start = start;
                            state.drag_orig_dur = dur;
                        } else if right_trim_resp.drag_started()
                            && let Some(pos) = right_trim_resp.interact_pointer_pos()
                        {
                            state.selected_layer = li;
                            state.drag = Some(DragKind::ClipTrimRight { layer: li });
                            state.drag_anchor_t = x_to_t(pos.x);
                            state.drag_orig_start = start;
                            state.drag_orig_dur = dur;
                        } else if clip_move_resp.drag_started()
                            && let Some(pos) = clip_move_resp.interact_pointer_pos()
                        {
                            state.selected_layer = li;
                            state.drag = Some(DragKind::ClipMove { layer: li });
                            state.drag_anchor_t = x_to_t(pos.x);
                            state.drag_orig_start = start;
                            state.drag_orig_dur = dur;
                        } else if clip_move_resp.clicked() {
                            state.selected_layer = li;
                        }

                        // Curve / Diamond region inside the lane (below clip bar when expanded).
                        let plot_rect = if collapsed {
                            Rect::from_min_max(
                                Pos2::new(lane_rect.min.x, lane_rect.min.y + CLIP_BAR_H + 1.0),
                                Pos2::new(lane_rect.max.x, lane_rect.max.y - 2.0),
                            )
                        } else {
                            Rect::from_min_max(
                                Pos2::new(lane_rect.min.x, lane_rect.min.y + CLIP_BAR_H + 5.0),
                                Pos2::new(lane_rect.max.x, lane_rect.max.y - 6.0),
                            )
                        };

                        // Per-layer auto value range for expanded curves.
                        let (v_min, v_max) = layer_value_bounds(&keys);
                        let v_span = (v_max - v_min).max(1e-4);
                        let v_to_y = |v: f64| -> f32 {
                            if collapsed {
                                plot_rect.center().y
                            } else {
                                let ny = ((v - v_min) / v_span) as f32;
                                plot_rect.max.y - ny * plot_rect.height()
                            }
                        };
                        let y_to_v = |y: f32| -> f64 {
                            let ny = ((plot_rect.max.y - y) / plot_rect.height().max(1.0)) as f64;
                            v_min + ny * v_span
                        };

                        if !collapsed {
                            // Subtle horizontal value ticks inside expanded lane.
                            let v_step = nice_step(v_span, 3.0);
                            let mut vt = (v_min / v_step).floor() * v_step;
                            while vt <= v_max + v_step * 0.5 {
                                let vy = v_to_y(vt);
                                if vy >= plot_rect.min.y + 4.0 && vy <= plot_rect.max.y - 4.0 {
                                    lane_painter.line_segment(
                                        [Pos2::new(plot_rect.min.x, vy), Pos2::new(plot_rect.max.x, vy)],
                                        Stroke::new(1.0, grid_col),
                                    );
                                    lane_painter.text(
                                        Pos2::new(plot_rect.min.x + 4.0, vy - 2.0),
                                        egui::Align2::LEFT_BOTTOM,
                                        format_axis_num(vt),
                                        egui::FontId::monospace(9.5),
                                        theme.with_alpha(theme.muted, 175),
                                    );
                                }
                                vt += v_step;
                            }

                            // Sample curve: semi-transparent outside [start, end], solid inside [start, end].
                            let sample_span = |a: f64, b: f64, stroke: Stroke| {
                                if b <= a + 1e-9 || keys.is_empty() {
                                    return;
                                }
                                let px_w = ((b - a) / t_span) * lane_w as f64;
                                let steps = (px_w * 0.6).round().clamp(12.0, 280.0) as usize;
                                let mut pts = Vec::with_capacity(steps + 1);
                                for s in 0..=steps {
                                    let t = a + (b - a) * (s as f64 / steps as f64);
                                    let v = eval_keyframe_layer(
                                        &keys,
                                        start,
                                        dur,
                                        t,
                                        &layers[li].easing,
                                        loop_mode,
                                    );
                                    pts.push(Pos2::new(t_to_x(t), v_to_y(v)));
                                }
                                lane_painter.add(egui::Shape::line(pts, stroke));
                            };

                            if t_min_snap < start {
                                sample_span(t_min_snap, start.min(t_max_snap), Stroke::new(1.7, ghost_color));
                            }
                            if t_max_snap > end {
                                sample_span(end.max(t_min_snap), t_max_snap, Stroke::new(1.7, ghost_color));
                            }
                            let auth_a = start.max(t_min_snap);
                            let auth_b = end.min(t_max_snap);
                            if auth_b > auth_a {
                                sample_span(auth_a, auth_b, Stroke::new(2.2, color));
                            }
                        } else if !keys.is_empty() {
                            // Collapsed strip: subtle baseline + semi-transparent looped ghost diamonds.
                            let cy = plot_rect.center().y;
                            lane_painter.line_segment(
                                [Pos2::new(lane_rect.min.x, cy), Pos2::new(lane_rect.max.x, cy)],
                                Stroke::new(1.0, ghost_color),
                            );
                            if x_end > x_start {
                                lane_painter.line_segment(
                                    [Pos2::new(x_start, cy), Pos2::new(x_end, cy)],
                                    Stroke::new(2.0, color.gamma_multiply(0.75)),
                                );
                            }
                            if loop_mode != AnimLoopMode::Once && dur > 1e-4 {
                                let k_min = ((t_min_snap - start) / dur).floor() as i32;
                                let k_max = ((t_max_snap - start) / dur).ceil() as i32;
                                for rep in k_min.max(-32)..=k_max.min(32) {
                                    if rep == 0 {
                                        continue;
                                    }
                                    for &(kt, _) in &keys {
                                        let local = if loop_mode == AnimLoopMode::PingPong && rep.rem_euclid(2) == 1 {
                                            dur - kt
                                        } else {
                                            kt
                                        };
                                        let gt = start + rep as f64 * dur + local;
                                        let gx = t_to_x(gt);
                                        if gx >= lane_rect.min.x - 6.0 && gx <= lane_rect.max.x + 6.0 {
                                            draw_diamond(&lane_painter, Pos2::new(gx, cy), 4.0, ghost_color, Stroke::NONE);
                                        }
                                    }
                                }
                            }
                        }

                        // Keyframe diamond hit-testing & interaction in this lane.
                        let plot_resp = ui.interact(
                            plot_rect,
                            egui::Id::new(("kf-lane-plot", li)),
                            Sense::click_and_drag(),
                        );
                        let hovered_key = pointer_hover
                            .filter(|p| plot_rect.expand(6.0).contains(*p))
                            .and_then(|p| {
                                keys.iter()
                                    .enumerate()
                                    .filter_map(|(ki, &(kt, kv))| {
                                        let kp = Pos2::new(t_to_x(start + kt), v_to_y(kv));
                                        let d = kp.distance(p);
                                        (d <= 10.0).then_some((ki, d))
                                    })
                                    .min_by(|a, b| a.1.total_cmp(&b.1))
                                    .map(|(ki, _)| ki)
                            });

                        if plot_resp.drag_started_by(egui::PointerButton::Primary) {
                            state.selected_layer = li;
                            if let Some(ki) = hovered_key {
                                state.selected_key = Some((li, ki));
                                state.drag = Some(DragKind::Key { layer: li, key: ki });
                            }
                        } else if plot_resp.clicked() {
                            state.selected_layer = li;
                            state.selected_key = hovered_key.map(|ki| (li, ki));
                        } else if plot_resp.double_clicked()
                            && hovered_key.is_none()
                            && let Some(pos) = plot_resp.interact_pointer_pos()
                        {
                            state.selected_layer = li;
                            let local_t = (x_to_t(pos.x) - start).max(0.0);
                            let v = if collapsed {
                                eval_keyframe_layer(
                                    &keys,
                                    start,
                                    dur,
                                    start + local_t,
                                    &layers[li].easing,
                                    loop_mode,
                                )
                            } else {
                                y_to_v(pos.y)
                            };
                            let ki = insert_key(&mut keys, local_t, v);
                            if local_t > layers[li].duration && layers[li].duration > 0.0 {
                                layers[li].duration = local_t;
                            }
                            layers[li].keyframes = format_keyframes(&keys);
                            state.selected_key = Some((li, ki));
                            dirty = true;
                        }

                        // Handle active drag targeting this layer.
                        if let Some(drag) = state.drag {
                            if ui.input(|i| i.pointer.primary_down()) {
                                if let Some(pos) = ui.ctx().pointer_interact_pos() {
                                    match drag {
                                        DragKind::Key { layer: dli, key: dki } if dli == li && dki < keys.len() => {
                                            let new_t = ((x_to_t(pos.x) - start).max(0.0) * 100.0).round() / 100.0;
                                            let new_v = if collapsed {
                                                keys[dki].1
                                            } else {
                                                (y_to_v(pos.y) * 10.0).round() / 10.0
                                            };
                                            keys[dki] = (new_t, new_v);
                                            let mut idx = dki;
                                            while idx > 0 && keys[idx].0 < keys[idx - 1].0 {
                                                keys.swap(idx, idx - 1);
                                                idx -= 1;
                                            }
                                            while idx + 1 < keys.len() && keys[idx].0 > keys[idx + 1].0 {
                                                keys.swap(idx, idx + 1);
                                                idx += 1;
                                            }
                                            layers[li].keyframes = format_keyframes(&keys);
                                            state.drag = Some(DragKind::Key { layer: li, key: idx });
                                            state.selected_key = Some((li, idx));
                                            dirty = true;
                                        }
                                        DragKind::ClipMove { layer: dli } if dli == li => {
                                            let dt = x_to_t(pos.x) - state.drag_anchor_t;
                                            layers[li].start = ((state.drag_orig_start + dt).max(0.0) * 100.0).round() / 100.0;
                                            dirty = true;
                                        }
                                        DragKind::ClipTrimRight { layer: dli } if dli == li => {
                                            let dt = x_to_t(pos.x) - state.drag_anchor_t;
                                            layers[li].duration = ((state.drag_orig_dur + dt).max(0.1) * 100.0).round() / 100.0;
                                            dirty = true;
                                        }
                                        DragKind::ClipTrimLeft { layer: dli } if dli == li => {
                                            let dt = x_to_t(pos.x) - state.drag_anchor_t;
                                            let max_shift = state.drag_orig_dur - 0.1;
                                            let clamped_dt = dt.clamp(-state.drag_orig_start, max_shift);
                                            layers[li].start = ((state.drag_orig_start + clamped_dt) * 100.0).round() / 100.0;
                                            layers[li].duration = ((state.drag_orig_dur - clamped_dt).max(0.1) * 100.0).round() / 100.0;
                                            dirty = true;
                                        }
                                        _ => {}
                                    }
                                }
                            } else if matches!(
                                drag,
                                DragKind::Key { layer: dli, .. }
                                    | DragKind::ClipMove { layer: dli }
                                    | DragKind::ClipTrimLeft { layer: dli }
                                    | DragKind::ClipTrimRight { layer: dli }
                                    if dli == li
                            ) {
                                state.drag = None;
                            }
                        } else if plot_resp.dragged_by(egui::PointerButton::Middle)
                            || plot_resp.dragged_by(egui::PointerButton::Secondary)
                        {
                            let dt = -(plot_resp.drag_delta().x as f64) / lane_w as f64 * t_span;
                            state.t_min += dt;
                            state.t_max += dt;
                        }

                        // Paint authored keyframe diamonds.
                        for (ki, &(kt, kv)) in keys.iter().enumerate() {
                            let kp = Pos2::new(t_to_x(start + kt), v_to_y(kv));
                            if !lane_rect.expand(10.0).contains(kp) {
                                continue;
                            }
                            let selected = state.selected_key == Some((li, ki));
                            let hovered = hovered_key == Some(ki);
                            let r = if collapsed {
                                if selected { 6.5 } else { 5.2 }
                            } else if selected {
                                8.0
                            } else if hovered {
                                7.0
                            } else {
                                6.0
                            };
                            let fill = if selected {
                                play_col
                            } else if hovered {
                                Color32::WHITE
                            } else {
                                color
                            };
                            draw_diamond(
                                &lane_painter,
                                kp,
                                r,
                                fill,
                                Stroke::new(1.3, Color32::from_rgba_unmultiplied(15, 18, 24, 220)),
                            );
                            if (selected || hovered) && !collapsed {
                                lane_painter.text(
                                    Pos2::new(kp.x + 9.0, kp.y - 9.0),
                                    egui::Align2::LEFT_BOTTOM,
                                    format!("{:.2}s, {:.1}", start + kt, kv),
                                    egui::FontId::monospace(10.0),
                                    theme.color(theme.text),
                                );
                            }
                        }

                        // Live playhead line + dot across this layer.
                        if play_x >= lane_rect.min.x && play_x <= lane_rect.max.x {
                            lane_painter.line_segment(
                                [Pos2::new(play_x, lane_rect.min.y), Pos2::new(play_x, lane_rect.max.y)],
                                Stroke::new(1.5, play_col),
                            );
                            if !collapsed && !keys.is_empty() {
                                let live_v = eval_keyframe_layer(
                                    &keys,
                                    start,
                                    dur,
                                    input.current_time,
                                    &layers[li].easing,
                                    loop_mode,
                                );
                                lane_painter.circle_filled(Pos2::new(play_x, v_to_y(live_v)), 3.8, play_col);
                            }
                        }
                        }); // end ui.allocate_ui(row_w, row_h)
                    }
                });
        });

        // Keyboard delete for selected keyframe.
        if !ui.ctx().egui_wants_keyboard_input()
            && ui.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace))
            && let Some((li, ki)) = state.selected_key
            && let Some(layer) = layers.get_mut(li)
        {
            let mut keys = parse_keyframes(&layer.keyframes);
            if ki < keys.len() && keys.len() > 1 {
                keys.remove(ki);
                layer.keyframes = format_keyframes(&keys);
                state.selected_key = Some((li, ki.min(keys.len() - 1)));
                dirty = true;
            }
        }

        // Apply deferred layer removal (and report port name so cables are safely disconnected).
        if let Some(rm_idx) = remove_idx
            && rm_idx < layers.len()
            && layers.len() > 1
        {
            let removed = layers.remove(rm_idx);
            out.removed_layers.push(removed.name);
            state.selected_layer = state.selected_layer.min(layers.len() - 1);
            state.selected_key = None;
            state.drag = None;
            dirty = true;
        }

        // 5. Pinned Bottom Horizontal Scrollbar (pan + zoom handles).
        let hscroll_track = Rect::from_min_max(
            Pos2::new(lane_x_min, timeline_outer.max.y - HSCROLL_H - 1.0),
            Pos2::new(lane_x_max, timeline_outer.max.y - 2.0),
        );
        let hp = ui.painter().with_clip_rect(timeline_outer);
        hp.line_segment(
            [Pos2::new(timeline_outer.min.x, hscroll_track.min.y - 1.0), Pos2::new(timeline_outer.max.x, hscroll_track.min.y - 1.0)],
            Stroke::new(1.0, border_col),
        );
        hp.rect_filled(hscroll_track, 4.0, theme.with_alpha(theme.control, 180));

        let full_span = (state.scroll_t_max - state.scroll_t_min).max(1e-3);
        let frac_l = ((state.t_min - state.scroll_t_min) / full_span).clamp(0.0, 1.0) as f32;
        let frac_r = ((state.t_max - state.scroll_t_min) / full_span).clamp(0.0, 1.0) as f32;
        let thumb_min_x = hscroll_track.min.x + frac_l * hscroll_track.width();
        let thumb_max_x = (hscroll_track.min.x + frac_r * hscroll_track.width()).max(thumb_min_x + 22.0).min(hscroll_track.max.x);
        let thumb_rect = Rect::from_min_max(
            Pos2::new(thumb_min_x, hscroll_track.min.y + 2.0),
            Pos2::new(thumb_max_x, hscroll_track.max.y - 2.0),
        );
        let thumb_l_handle = Rect::from_min_max(
            thumb_rect.min,
            Pos2::new((thumb_rect.min.x + 7.0).min(thumb_rect.center().x), thumb_rect.max.y),
        );
        let thumb_r_handle = Rect::from_min_max(
            Pos2::new((thumb_rect.max.x - 7.0).max(thumb_rect.center().x), thumb_rect.min.y),
            thumb_rect.max,
        );

        let track_resp = ui.interact(hscroll_track, egui::Id::new("kf-hscroll-track"), Sense::click_and_drag());
        let hl_resp = ui.interact(thumb_l_handle, egui::Id::new("kf-hscroll-l"), Sense::drag());
        let hr_resp = ui.interact(thumb_r_handle, egui::Id::new("kf-hscroll-r"), Sense::drag());
        let thumb_resp = ui.interact(thumb_rect, egui::Id::new("kf-hscroll-thumb"), Sense::drag());

        let thumb_hot = thumb_resp.hovered() || hl_resp.hovered() || hr_resp.hovered();
        hp.rect_filled(
            thumb_rect,
            4.0,
            if thumb_hot {
                theme.color(theme.accent)
            } else {
                theme.with_alpha(theme.muted, 175)
            },
        );
        if hl_resp.hovered() || hr_resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }

        if hl_resp.drag_started()
            && let Some(pos) = hl_resp.interact_pointer_pos()
        {
            state.drag = Some(DragKind::HScrollLeft);
            state.drag_anchor_t = pos.x as f64;
            state.drag_orig_tmin = state.t_min;
            state.drag_orig_tmax = state.t_max;
        } else if hr_resp.drag_started()
            && let Some(pos) = hr_resp.interact_pointer_pos()
        {
            state.drag = Some(DragKind::HScrollRight);
            state.drag_anchor_t = pos.x as f64;
            state.drag_orig_tmin = state.t_min;
            state.drag_orig_tmax = state.t_max;
        } else if thumb_resp.drag_started()
            && let Some(pos) = thumb_resp.interact_pointer_pos()
        {
            state.drag = Some(DragKind::HScrollThumb);
            state.drag_anchor_t = pos.x as f64;
            state.drag_orig_tmin = state.t_min;
            state.drag_orig_tmax = state.t_max;
        } else if track_resp.clicked()
            && !thumb_rect.contains(track_resp.interact_pointer_pos().unwrap_or(Pos2::ZERO))
            && let Some(pos) = track_resp.interact_pointer_pos()
        {
            let frac = ((pos.x - hscroll_track.min.x) / hscroll_track.width().max(1.0)) as f64;
            let center_t = state.scroll_t_min + frac * full_span;
            let half = (state.t_max - state.t_min) * 0.5;
            state.t_min = center_t - half;
            state.t_max = center_t + half;
        }

        if let Some(drag) = state.drag {
            if ui.input(|i| i.pointer.primary_down()) {
                if let Some(pos) = ui.ctx().pointer_interact_pos() {
                    let dx_t = ((pos.x as f64 - state.drag_anchor_t) / hscroll_track.width().max(1.0) as f64) * full_span;
                    match drag {
                        DragKind::HScrollThumb => {
                            state.t_min = state.drag_orig_tmin + dx_t;
                            state.t_max = state.drag_orig_tmax + dx_t;
                        }
                        DragKind::HScrollLeft => {
                            state.t_min = (state.drag_orig_tmin + dx_t).min(state.drag_orig_tmax - 0.25);
                        }
                        DragKind::HScrollRight => {
                            state.t_max = (state.drag_orig_tmax + dx_t).max(state.drag_orig_tmin + 0.25);
                        }
                        _ => {}
                    }
                }
            } else if matches!(drag, DragKind::HScrollThumb | DragKind::HScrollLeft | DragKind::HScrollRight) {
                state.drag = None;
            }
        }

        ui.add_space(6.0);

        // 6. Bottom Precision Inspector for Selected Keyframe.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            if let Some((li, ki)) = state.selected_key
                && let Some(layer) = layers.get_mut(li)
            {
                let mut keys = parse_keyframes(&layer.keyframes);
                if ki < keys.len() {
                    let (mut local_t, mut val) = keys[ki];
                    ui.label(
                        egui::RichText::new(format!("{} · Key #{}", layer.name, ki + 1))
                            .size(11.5)
                            .strong()
                            .color(theme.color(theme.text)),
                    );
                    ui.label(egui::RichText::new("local t:").size(11.5).color(theme.color(theme.muted)));
                    let tc = ui
                        .add(
                            egui::DragValue::new(&mut local_t)
                                .speed(0.05)
                                .range(0.0..=3600.0)
                                .fixed_decimals(2)
                                .suffix("s"),
                        )
                        .changed();
                    ui.label(egui::RichText::new("val:").size(11.5).color(theme.color(theme.muted)));
                    let vc = ui
                        .add(egui::DragValue::new(&mut val).speed(0.5).fixed_decimals(2))
                        .changed();
                    if tc || vc {
                        keys[ki] = (local_t.max(0.0), val);
                        let mut new_idx = ki;
                        while new_idx > 0 && keys[new_idx].0 < keys[new_idx - 1].0 {
                            keys.swap(new_idx, new_idx - 1);
                            new_idx -= 1;
                        }
                        while new_idx + 1 < keys.len() && keys[new_idx].0 > keys[new_idx + 1].0 {
                            keys.swap(new_idx, new_idx + 1);
                            new_idx += 1;
                        }
                        layer.keyframes = format_keyframes(&keys);
                        state.selected_key = Some((li, new_idx));
                        dirty = true;
                    }
                }
            } else {
                ui.label(
                    egui::RichText::new(
                        "Click chevron to collapse · Drag divider to resize · Drag clip bar to shift · Drag edges to trim · Double-click lane to add key",
                    )
                    .size(11.0)
                    .color(theme.color(theme.muted)),
                );
            }
        });
    });

    if dirty {
        out.updated_layers = Some(layers);
    }

    out
}

fn default_layer(name: &str, duration: f64) -> KeyframeLayerSpec {
    let dur = duration.max(1.0);
    KeyframeLayerSpec {
        name: name.to_owned(),
        start: 0.0,
        duration: dur,
        keyframes: format!("0:0, {dur:.1}:100"),
        easing: "smoothstep".to_owned(),
        loop_mode: "once".to_owned(),
        collapsed: false,
    }
}

fn unique_layer_name(layers: &[KeyframeLayerSpec], base: &str) -> String {
    let mut n = layers.len() + 1;
    loop {
        let candidate = format!("{base}_{n}");
        if !layers.iter().any(|l| l.name == candidate) {
            return candidate;
        }
        n += 1;
    }
}

fn sanitize_port_name(raw: &str) -> String {
    raw.trim().chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect()
}

fn layer_value_bounds(keys: &[(f64, f64)]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &(_, v) in keys {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !lo.is_finite() || !hi.is_finite() {
        return (-10.0, 110.0);
    }
    let span = (hi - lo).max(10.0);
    (lo - span * 0.18, hi + span * 0.18)
}

fn draw_flippy_chevron(painter: &egui::Painter, center: Pos2, collapsed: bool, color: Color32) {
    let stroke = Stroke::new(1.6, color);
    let pts = if collapsed {
        // Right-pointing chevron `>`
        vec![
            Pos2::new(center.x - 2.5, center.y - 4.0),
            Pos2::new(center.x + 2.5, center.y),
            Pos2::new(center.x - 2.5, center.y + 4.0),
        ]
    } else {
        // Down-pointing chevron `v`
        vec![
            Pos2::new(center.x - 4.0, center.y - 2.5),
            Pos2::new(center.x, center.y + 2.5),
            Pos2::new(center.x + 4.0, center.y - 2.5),
        ]
    };
    painter.add(egui::Shape::line(pts, stroke));
}

fn draw_diamond(painter: &egui::Painter, p: Pos2, r: f32, fill: Color32, stroke: Stroke) {
    painter.add(egui::Shape::convex_polygon(
        vec![
            Pos2::new(p.x, p.y - r),
            Pos2::new(p.x + r, p.y),
            Pos2::new(p.x, p.y + r),
            Pos2::new(p.x - r, p.y),
        ],
        fill,
        stroke,
    ));
}

fn insert_key(keys: &mut Vec<(f64, f64)>, t: f64, v: f64) -> usize {
    let t = (t.max(0.0) * 100.0).round() / 100.0;
    let v = (v * 100.0).round() / 100.0;
    let pos = keys.partition_point(|&(kt, _)| kt < t);
    keys.insert(pos, (t, v));
    pos
}

fn nice_step(span: f64, target_ticks: f64) -> f64 {
    let raw = (span / target_ticks.max(1.0)).max(1e-6);
    let exp = raw.log10().floor();
    let mag = 10.0_f64.powf(exp);
    let frac = raw / mag;
    let nice = if frac < 1.5 {
        1.0
    } else if frac < 3.5 {
        2.0
    } else if frac < 7.5 {
        5.0
    } else {
        10.0
    };
    nice * mag
}

fn format_axis_num(v: f64) -> String {
    if v.abs() < 1e-6 {
        "0".to_owned()
    } else if (v - v.round()).abs() < 1e-4 {
        format!("{:.0}", v)
    } else {
        format!("{:.1}", v)
    }
}

fn format_time_tick(t: f64) -> String {
    if t.abs() < 1e-6 {
        "0s".to_owned()
    } else if (t - t.round()).abs() < 1e-4 {
        format!("{:.0}s", t)
    } else if ((t * 10.0) - (t * 10.0).round()).abs() < 1e-4 {
        format!("{:.1}s", t)
    } else {
        format!("{:.2}s", t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::{eval_keyframes, resolve_keyframe_layers};

    #[test]
    fn roundtrip_format_and_parse_keyframes() {
        let raw = "0:190, 2.8:190, 4.1:110, 5.4:-64, 8.0:-64";
        let keys = parse_keyframes(raw);
        assert_eq!(keys.len(), 5);
        let formatted = format_keyframes(&keys);
        let reparsed = parse_keyframes(&formatted);
        assert_eq!(keys, reparsed);
    }

    #[test]
    fn insert_key_maintains_sorted_time_order() {
        let mut keys = parse_keyframes("0:0, 4:100");
        let idx = insert_key(&mut keys, 2.25, 55.5);
        assert_eq!(idx, 1);
        assert_eq!(keys, vec![(0.0, 0.0), (2.25, 55.5), (4.0, 100.0)]);
    }

    #[test]
    fn once_loop_mode_resolves_and_clamps_outside_authored_span() {
        let vals = serde_json::json!({ "loopMode": "once" });
        let resolved =
            nodecraft_node_contract::resolve_choice_value("keyframe", &vals, "loopMode").unwrap();
        assert_eq!(resolved, "once");
        let keys = parse_keyframes("0:190, 8:-64");
        let mode = AnimLoopMode::from_str(resolved);
        assert_eq!(eval_keyframes(&keys, -5.0, "linear", mode), 190.0);
        assert_eq!(eval_keyframes(&keys, 12.0, "linear", mode), -64.0);
    }

    #[test]
    fn vezer_layers_evaluate_independent_start_duration_and_loop() {
        let vals = serde_json::json!({
            "layers": [
                { "name": "lift", "start": 2.0, "duration": 4.0, "keyframes": "0:0, 4:100", "easing": "linear", "loopMode": "once" },
                { "name": "pulse", "start": 0.0, "duration": 2.0, "keyframes": "0:0, 2:10", "easing": "linear", "loopMode": "loop" }
            ]
        });
        let layers = resolve_keyframe_layers(&vals);
        assert_eq!(layers.len(), 2);
        let lift_keys = parse_keyframes(&layers[0].keyframes);
        let pulse_keys = parse_keyframes(&layers[1].keyframes);
        // At master t=1.0: lift hasn't started (clamped at 0), pulse is halfway (5.0).
        assert!(
            (eval_keyframe_layer(&lift_keys, 2.0, 4.0, 1.0, "linear", AnimLoopMode::Once) - 0.0)
                .abs()
                < 1e-6
        );
        assert!(
            (eval_keyframe_layer(&pulse_keys, 0.0, 2.0, 1.0, "linear", AnimLoopMode::Loop) - 5.0)
                .abs()
                < 1e-6
        );
        // At master t=4.0: lift is halfway (50.0), pulse wrapped to 0.0.
        assert!(
            (eval_keyframe_layer(&lift_keys, 2.0, 4.0, 4.0, "linear", AnimLoopMode::Once) - 50.0)
                .abs()
                < 1e-6
        );
        assert!(
            (eval_keyframe_layer(&pulse_keys, 0.0, 2.0, 4.0, "linear", AnimLoopMode::Loop) - 0.0)
                .abs()
                < 1e-6
        );
    }
}
