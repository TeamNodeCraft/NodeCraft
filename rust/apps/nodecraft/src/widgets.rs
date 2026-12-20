//! Shared macOS-style controls.

use egui::{Response, Sense, Ui, Vec2};

/// The macOS switch's intrinsic size. Inspector rows reserve exactly this much
/// width for it so the label can use the rest of the row.
pub const SWITCH_SIZE: Vec2 = Vec2::new(34.0, 18.0);

/// A macOS-style switch: a pill track with a sliding knob.
///
/// When its `Ui` is disabled (inside `ui.add_enabled_ui(false, ..)`), the switch
/// paints a muted track/knob and ignores clicks. This is the one disabled look
/// every switch row uses.
pub fn switch(ui: &mut Ui, value: &mut bool) -> Response {
    let theme = crate::theme::get();
    let enabled = ui.is_enabled();
    let (rect, mut response) = ui.allocate_exact_size(SWITCH_SIZE, Sense::click());
    if enabled {
        response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
        if response.clicked() {
            *value = !*value;
            response.mark_changed();
        }
    }
    let t = if *value { 1.0 } else { 0.0 };
    let (track, knob) = if enabled {
        (
            theme.color(theme.control).lerp_to_gamma(theme.color(theme.accent), t),
            theme.color(theme.text).lerp_to_gamma(theme.color(theme.control), t * 0.25),
        )
    } else {
        (theme.with_alpha(theme.control, 110), theme.with_alpha(theme.muted, 150))
    };
    ui.painter().rect_filled(rect, rect.height() * 0.5, track);
    let radius = rect.height() * 0.5 - 2.0;
    let center = egui::Pos2::new(
        rect.left() + radius + 2.0 + (rect.width() - 2.0 * radius - 4.0) * t,
        rect.center().y,
    );
    ui.painter().circle_filled(center, radius, knob);
    response
}

/// A settings row with a label on the left and a switch on the right.
pub fn switch_row(ui: &mut Ui, label: impl Into<egui::WidgetText>, value: &mut bool) -> Response {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| switch(ui, value))
            .inner
    })
    .inner
}

/// Maximum number of options rendered directly inside a choice popup before
/// wrapping in a vertical scroll area. Keeps short choice lists sized to their
/// exact content with zero spurious scrollbars.
const CHOICE_SCROLL_THRESHOLD: usize = 10;

/// Themed dropdown choice selector backed by `egui::Popup::menu`.
///
/// Unlike `egui::ComboBox`, which always wraps its popup in a `ScrollArea`
/// whose 64 px `min_scrolled_height` can trap short menus in a spurious
/// scrollbar, this renders short option lists directly and only adds a
/// `ScrollArea` when `item_count > CHOICE_SCROLL_THRESHOLD`.
pub fn choice_dropdown(
    ui: &mut Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    selected_text: impl Into<egui::WidgetText>,
    width: f32,
    item_count: usize,
    add_contents: impl FnOnce(&mut Ui),
) -> Response {
    let button_id = ui.make_persistent_id(egui::Id::new(id_salt));
    let popup_id = button_id.with("popup");
    let is_open = egui::Popup::is_id_open(ui.ctx(), popup_id);

    let pad = ui.spacing().button_padding;
    let icon_size = Vec2::splat(ui.spacing().icon_width);
    let icon_spacing = ui.spacing().icon_spacing;
    let height = ui.spacing().interact_size.y.max(icon_size.y + 2.0 * pad.y);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
    let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);

    if ui.is_rect_visible(rect) {
        let visuals =
            if is_open { &ui.visuals().widgets.open } else { ui.style().interact(&response) };
        let frame_rect = rect.expand(visuals.expansion);
        ui.painter().rect(
            frame_rect,
            visuals.corner_radius,
            visuals.bg_fill,
            visuals.bg_stroke,
            egui::StrokeKind::Inside,
        );

        let inner_rect = rect.shrink2(pad);
        let icon_rect = egui::Align2::RIGHT_CENTER.align_size_within_rect(icon_size, inner_rect);
        let center = icon_rect.center();
        let half_w = (icon_rect.width() * 0.32).max(3.0);
        let half_h = (icon_rect.height() * 0.22).max(2.0);
        ui.painter().add(egui::Shape::convex_polygon(
            vec![
                egui::pos2(center.x - half_w, center.y - half_h * 0.5),
                egui::pos2(center.x + half_w, center.y - half_h * 0.5),
                egui::pos2(center.x, center.y + half_h),
            ],
            visuals.fg_stroke.color,
            egui::Stroke::NONE,
        ));

        let text_max_w = (inner_rect.width() - icon_size.x - icon_spacing).max(0.0);
        let galley = selected_text.into().into_galley(
            ui,
            Some(egui::TextWrapMode::Truncate),
            text_max_w,
            egui::TextStyle::Button,
        );
        let text_pos = egui::pos2(inner_rect.left(), inner_rect.center().y - galley.size().y * 0.5);
        ui.painter().galley(text_pos, galley, visuals.text_color());
    }

    egui::Popup::menu(&response)
        .id(popup_id)
        .width(rect.width())
        .style(egui::style::StyleModifier::from(crate::theme::menu_style))
        .show(|ui| {
            ui.set_min_width(ui.available_width());
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            if item_count > CHOICE_SCROLL_THRESHOLD {
                egui::ScrollArea::vertical()
                    .max_height(260.0)
                    .min_scrolled_height(260.0)
                    .show(ui, add_contents);
            } else {
                add_contents(ui);
            }
        });

    response
}

/// Per-context state for cursor-locked number scrubbing across all `DragValue`
/// widgets. Stored in `egui::Context` temp data so every drag number box shares
/// one lock/unlock lifecycle and `sync_locked_number_drag` guarantees the cursor
/// is always restored even if a widget disappears mid-drag.
#[derive(Clone, Default)]
struct LockedDragState {
    active_id: Option<egui::Id>,
    seen_this_frame: bool,
    precise_value: Option<f64>,
}

const LOCKED_DRAG_STATE_ID: &str = "nodecraft-locked-number-drag";

/// Lock and hide the OS cursor while a `DragValue` is being dragged, so the
/// user can scrub the number indefinitely without the cursor moving across the
/// screen. When the cursor is locked on macOS (`CursorGrab::Locked`), window
/// pointer coordinates stop changing (`response.drag_delta() == Vec2::ZERO`)
/// and relative motion arrives in `input.pointer.motion()` (`Event::MouseMoved`);
/// this helper applies that raw motion to `value` and marks `response` changed.
pub fn locked_number_drag(
    ui: &Ui,
    response: &mut Response,
    value: &mut f64,
    speed: f64,
    decimals: usize,
    min: Option<f64>,
    max: Option<f64>,
) {
    let state_id = egui::Id::new(LOCKED_DRAG_STATE_ID);
    let ctx = ui.ctx();
    let mut state = ctx.data_mut(|d| d.get_temp::<LockedDragState>(state_id)).unwrap_or_default();

    if response.dragged() {
        let starting = state.active_id != Some(response.id);
        if starting {
            state.active_id = Some(response.id);
            state.precise_value = Some(*value);
            ctx.send_viewport_cmd(egui::ViewportCommand::CursorGrab(egui::CursorGrab::Locked));
            ctx.send_viewport_cmd(egui::ViewportCommand::CursorVisible(false));
        }
        state.seen_this_frame = true;
        ctx.set_cursor_icon(egui::CursorIcon::None);

        if response.drag_delta() != Vec2::ZERO {
            // Un-locked frame (e.g. first frame before CursorGrab takes effect
            // or platforms where the OS cursor still moves): egui::DragValue
            // already applied drag_delta to `value`.
            state.precise_value = Some(*value);
        } else if let Some(motion) = ui.input(|i| i.pointer.motion()) {
            let delta_points = motion.x - motion.y;
            if delta_points != 0.0 {
                let slow = ui.input(|i| i.modifiers.shift);
                let eff_speed = if slow { speed / 10.0 } else { speed };
                let mut next =
                    state.precise_value.unwrap_or(*value) + delta_points as f64 * eff_speed;
                if let Some(lo) = min {
                    next = next.max(lo);
                }
                if let Some(hi) = max {
                    next = next.min(hi);
                }
                state.precise_value = Some(next);
                let factor = 10_f64.powi(decimals.min(6) as i32);
                let mut rounded = (next * factor).round() / factor;
                if let Some(lo) = min {
                    rounded = rounded.max(lo);
                }
                if let Some(hi) = max {
                    rounded = rounded.min(hi);
                }
                if (rounded - *value).abs() > 0.0 {
                    *value = rounded;
                    response.mark_changed();
                }
            }
        }
    } else if state.active_id == Some(response.id) {
        state.active_id = None;
        state.seen_this_frame = false;
        state.precise_value = None;
        ctx.send_viewport_cmd(egui::ViewportCommand::CursorGrab(egui::CursorGrab::None));
        ctx.send_viewport_cmd(egui::ViewportCommand::CursorVisible(true));
    }

    ctx.data_mut(|d| d.insert_temp(state_id, state));
}

/// End-of-frame safety guard for `locked_number_drag`: if the active drag widget
/// disappeared (e.g. a popup closed or tab switched while dragging), release
/// the cursor lock and show the cursor again immediately.
pub fn sync_locked_number_drag(ctx: &egui::Context) {
    let state_id = egui::Id::new(LOCKED_DRAG_STATE_ID);
    let mut state = ctx.data_mut(|d| d.get_temp::<LockedDragState>(state_id)).unwrap_or_default();
    if state.active_id.is_some() && !state.seen_this_frame {
        state.active_id = None;
        state.precise_value = None;
        ctx.send_viewport_cmd(egui::ViewportCommand::CursorGrab(egui::CursorGrab::None));
        ctx.send_viewport_cmd(egui::ViewportCommand::CursorVisible(true));
    }
    state.seen_this_frame = false;
    ctx.data_mut(|d| d.insert_temp(state_id, state));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_choice_dropdown_opens_full_height_without_scrollbars() {
        let ctx = egui::Context::default();
        let options = ["XY", "XZ", "YZ"];
        let mut selected = "XZ".to_owned();
        let mut button_rect = egui::Rect::NOTHING;
        let mut popup_rect = None;

        // Frame 1: lay out the closed dropdown button.
        let mut frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(400.0, 300.0),
                )),
                ..Default::default()
            },
            |ui| {
                let label = selected.clone();
                button_rect =
                    choice_dropdown(ui, "test-plane", label, 102.0, options.len(), |ui| {
                        for opt in options {
                            let _ = ui.selectable_value(&mut selected, opt.to_owned(), opt);
                        }
                    })
                    .rect;
            },
        );
        frame.textures_delta.clear();

        // Frame 2: click the button to open the popup.
        let click = button_rect.center();
        let mut frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(400.0, 300.0),
                )),
                events: vec![
                    egui::Event::PointerMoved(click),
                    egui::Event::PointerButton {
                        pos: click,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                    egui::Event::PointerButton {
                        pos: click,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                let label = selected.clone();
                let _ = choice_dropdown(ui, "test-plane", label, 102.0, options.len(), |ui| {
                    for opt in options {
                        let _ = ui.selectable_value(&mut selected, opt.to_owned(), opt);
                    }
                    popup_rect = Some(ui.min_rect());
                });
            },
        );
        frame.textures_delta.clear();

        // Frame 3: popup settles to exact content height (> 64 px for 3 menu rows).
        let mut frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(400.0, 300.0),
                )),
                ..Default::default()
            },
            |ui| {
                let label = selected.clone();
                let _ = choice_dropdown(ui, "test-plane", label, 102.0, options.len(), |ui| {
                    for opt in options {
                        let _ = ui.selectable_value(&mut selected, opt.to_owned(), opt);
                    }
                    popup_rect = Some(ui.min_rect());
                });
            },
        );
        frame.textures_delta.clear();

        let rect = popup_rect.expect("popup should be open after clicking dropdown");
        assert!(
            rect.height() >= 70.0,
            "3-option popup should fit all rows without clamping to 64 px: {rect:?}"
        );
    }

    #[test]
    fn locked_number_drag_hides_cursor_and_applies_raw_mouse_motion() {
        let ctx = egui::Context::default();
        let mut value = 10.0_f64;
        let mut drag_rect = egui::Rect::NOTHING;

        // Frame 1: render DragValue.
        let mut frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(300.0, 200.0),
                )),
                ..Default::default()
            },
            |ui| {
                let mut resp = ui.add(egui::DragValue::new(&mut value).speed(0.5));
                locked_number_drag(ui, &mut resp, &mut value, 0.5, 2, Some(0.0), Some(100.0));
                drag_rect = resp.rect;
            },
        );
        frame.textures_delta.clear();

        // Frame 2: press down on the DragValue.
        let start = drag_rect.center();
        let mut frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(300.0, 200.0),
                )),
                events: vec![
                    egui::Event::PointerMoved(start),
                    egui::Event::PointerButton {
                        pos: start,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                let mut resp = ui.add(egui::DragValue::new(&mut value).speed(0.5));
                locked_number_drag(ui, &mut resp, &mut value, 0.5, 2, Some(0.0), Some(100.0));
            },
        );
        frame.textures_delta.clear();

        // Frame 3: drag past egui's click threshold; should lock & hide cursor.
        let moved = start + egui::vec2(8.0, 0.0);
        let mut frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(300.0, 200.0),
                )),
                events: vec![egui::Event::PointerMoved(moved)],
                ..Default::default()
            },
            |ui| {
                let mut resp = ui.add(egui::DragValue::new(&mut value).speed(0.5));
                locked_number_drag(ui, &mut resp, &mut value, 0.5, 2, Some(0.0), Some(100.0));
            },
        );
        let cmds = &frame.viewport_output[&egui::ViewportId::ROOT].commands;
        assert!(cmds.contains(&egui::ViewportCommand::CursorGrab(egui::CursorGrab::Locked)));
        assert!(cmds.contains(&egui::ViewportCommand::CursorVisible(false)));
        frame.textures_delta.clear();

        // Frame 3: cursor stays stationary (no PointerMoved), raw MouseMoved arrives.
        let before = value;
        let mut changed = false;
        let mut frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(300.0, 200.0),
                )),
                events: vec![egui::Event::MouseMoved(egui::vec2(10.0, 0.0))],
                ..Default::default()
            },
            |ui| {
                let mut resp = ui.add(egui::DragValue::new(&mut value).speed(0.5));
                locked_number_drag(ui, &mut resp, &mut value, 0.5, 2, Some(0.0), Some(100.0));
                changed = resp.changed();
            },
        );
        frame.textures_delta.clear();
        assert!(changed, "raw mouse motion while locked should mark DragValue changed");
        assert!(
            (value - (before + 5.0)).abs() < 1e-6,
            "expected +5.0 from 10 px * 0.5 speed, got {value} (before {before})"
        );

        // Frame 4: release pointer; should unlock & restore cursor visibility.
        let mut frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(300.0, 200.0),
                )),
                events: vec![egui::Event::PointerButton {
                    pos: moved,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                }],
                ..Default::default()
            },
            |ui| {
                let mut resp = ui.add(egui::DragValue::new(&mut value).speed(0.5));
                locked_number_drag(ui, &mut resp, &mut value, 0.5, 2, Some(0.0), Some(100.0));
            },
        );
        let cmds = &frame.viewport_output[&egui::ViewportId::ROOT].commands;
        assert!(cmds.contains(&egui::ViewportCommand::CursorGrab(egui::CursorGrab::None)));
        assert!(cmds.contains(&egui::ViewportCommand::CursorVisible(true)));
        frame.textures_delta.clear();
    }
}
