//! Trackpad vs. mouse-wheel gesture routing shared by the node editor and 3D viewport.
//!
//! Mirrors SolidCraft's `navigation.rs` (`immediate_wheel` + `wheel_points`):
//! - Mouse wheels report `Line` or `Page` deltas, OR bare `Point` `Move` events
//!   (without `TouchPhase::Start`/`End` — e.g. high-resolution / smooth-scroll
//!   plugged-in mice on macOS). Vertical motion zooms directly without needing
//!   Ctrl; bare horizontal `Point` motion (thumb wheel) pans sideways.
//! - Trackpad two-finger scrolls on macOS/Linux arrive bracketed by
//!   `TouchPhase::Start` … `TouchPhase::Move` … `TouchPhase::End`/`Cancel`
//!   (including macOS momentum coasts) and pan (or orbit with Shift).
//! - On Windows, winit sends `Point` deltas only for precision touchpads (without
//!   phases) and `Line` deltas for mouse wheels, so every `Point` delta pans.
//! - Pinch and Ctrl+scroll are exposed by egui as `input.zoom_delta()`.
//! - `Line` and `Page` wheel deltas are converted to points via egui's
//!   `InputOptions::line_scroll_speed` and viewport height so
//!   `wheel_zoom_factor()` operates on consistent point units.

use egui::{Pos2, Vec2};

#[derive(Default, Clone, Debug)]
pub struct TrackpadGesture {
    /// Two-finger trackpad movement (or mouse horizontal thumb wheel), in points.
    pub pan: Vec2,
    /// Mouse-wheel vertical zoom movement, in points (scaled from lines/pages
    /// to match egui, or bare unbracketed point moves from a plugged-in mouse).
    pub wheel: Vec2,
    /// Pinch/ctrl-scroll zoom factor (1.0 = no zoom).
    pub zoom: f32,
    pub shift: bool,
    pub pointer: Option<Pos2>,
}

#[derive(Clone, Debug)]
struct WheelBracketState {
    in_trackpad_gesture: bool,
    bracketed: bool,
    last_pass_nr: u64,
    cached: TrackpadGesture,
}

impl Default for WheelBracketState {
    fn default() -> Self {
        Self {
            in_trackpad_gesture: false,
            bracketed: false,
            last_pass_nr: u64::MAX,
            cached: TrackpadGesture::default(),
        }
    }
}

impl TrackpadGesture {
    /// Exponential zoom rate per point of wheel scroll (matches SolidCraft's
    /// `navigation.rs`: `(-scroll * 0.0015).exp()` after converting lines to points).
    pub const WHEEL_ZOOM_RATE: f32 = 0.0015;

    pub fn read(ctx: &egui::Context) -> Self {
        let state_id = egui::Id::new("nodecraft_trackpad_wheel_bracket_state");
        let pass_nr = ctx.cumulative_pass_nr();
        let mut state =
            ctx.data_mut(|d| d.get_temp_mut_or_default::<WheelBracketState>(state_id).clone());
        if state.last_pass_nr == pass_nr {
            return state.cached;
        }

        let input_options = ctx.options(|o| o.input_options);
        let line_scroll_speed = input_options.line_scroll_speed;
        let zoom_modifier = input_options.zoom_modifier;

        let gesture = ctx.input(|input| {
            let page_height = input.viewport_rect().height();
            let mut pan = Vec2::ZERO;
            let mut wheel = Vec2::ZERO;
            for event in &input.events {
                let egui::Event::MouseWheel { unit, delta, phase, modifiers } = event else {
                    continue;
                };
                let point = matches!(unit, egui::MouseWheelUnit::Point);
                let closes = matches!(phase, egui::TouchPhase::End | egui::TouchPhase::Cancel);
                // Ctrl+scroll is handled by egui's `zoom_delta()`; still allow
                // a closing phase to terminate an open trackpad bracket.
                if !closes && modifiers.matches_any(zoom_modifier) {
                    continue;
                }
                match phase {
                    egui::TouchPhase::Start => {
                        if point {
                            state.in_trackpad_gesture = true;
                        }
                        state.bracketed = point;
                        if *delta == Vec2::ZERO {
                            continue;
                        }
                    }
                    egui::TouchPhase::End | egui::TouchPhase::Cancel => {
                        if point {
                            state.in_trackpad_gesture = false;
                        }
                        state.bracketed = false;
                        continue;
                    }
                    egui::TouchPhase::Move if !point => {
                        // Lines or pages come from a mouse wheel, which never
                        // sends an End; close any open trackpad bracket.
                        state.in_trackpad_gesture = false;
                        state.bracketed = false;
                    }
                    egui::TouchPhase::Move => {}
                }

                let points = match unit {
                    egui::MouseWheelUnit::Point => *delta,
                    egui::MouseWheelUnit::Line => *delta * line_scroll_speed,
                    egui::MouseWheelUnit::Page => *delta * page_height,
                };
                if !points.is_finite() {
                    continue;
                }

                // On Windows, winit sends `Point` only for precision touchpads
                // (without Start/End phases), so treat all `Point` deltas as pan.
                // On macOS/Linux, trackpads bracket `Point` scrolls with Start/End
                // while plugged-in smooth-scroll mice send bare `Point` `Move`s.
                let is_trackpad_point =
                    point && (cfg!(target_os = "windows") || state.in_trackpad_gesture);
                if is_trackpad_point {
                    pan += points;
                } else if point {
                    // Bare Point Move = plugged-in mouse wheel: vertical zooms,
                    // horizontal (thumb wheel) pans sideways (matches SolidCraft).
                    wheel.y += points.y;
                    pan.x += -points.x;
                } else {
                    wheel += points;
                }
            }

            if !input.is_scrolling() && !state.bracketed {
                state.in_trackpad_gesture = false;
            }

            Self {
                pan,
                wheel,
                zoom: input.zoom_delta(),
                shift: input.modifiers.shift,
                pointer: input.pointer.latest_pos(),
            }
        });

        state.last_pass_nr = pass_nr;
        state.cached = gesture.clone();
        ctx.data_mut(|d| d.insert_temp(state_id, state));
        gesture
    }

    /// Multiplicative zoom factor for vertical wheel motion (> 1.0 zooms in,
    /// < 1.0 zooms out). Callers that adjust camera distance rather than scale
    /// (such as the 3D viewport) pass `1.0 / f64::from(gesture.wheel_zoom_factor())`.
    pub fn wheel_zoom_factor(&self) -> f32 {
        (self.wheel.y * Self::WHEEL_ZOOM_RATE).exp()
    }

    pub fn has_navigation(&self) -> bool {
        self.pan != Vec2::ZERO || self.wheel != Vec2::ZERO || (self.zoom - 1.0).abs() > f32::EPSILON
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wheel_event(
        unit: egui::MouseWheelUnit,
        delta: Vec2,
        phase: egui::TouchPhase,
    ) -> egui::Event {
        egui::Event::MouseWheel { unit, delta, phase, modifiers: egui::Modifiers::NONE }
    }

    fn run_events(
        ctx: &egui::Context,
        events: Vec<egui::Event>,
        screen: egui::Rect,
    ) -> TrackpadGesture {
        let raw = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
        let mut gesture = TrackpadGesture::default();
        let mut out = ctx.run_ui(raw, |ui| {
            gesture = TrackpadGesture::read(ui.ctx());
        });
        out.textures_delta.clear();
        gesture
    }

    #[test]
    fn line_wheel_converts_lines_to_points_for_zoom() {
        let ctx = egui::Context::default();
        let line_scroll_speed = ctx.options(|o| o.input_options.line_scroll_speed);
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(1280.0, 800.0));
        let gesture = run_events(
            &ctx,
            vec![wheel_event(
                egui::MouseWheelUnit::Line,
                Vec2::new(0.0, 1.0),
                egui::TouchPhase::Move,
            )],
            screen,
        );
        assert!(line_scroll_speed >= 20.0, "egui line_scroll_speed should be in points");
        assert!((gesture.wheel.y - line_scroll_speed).abs() < 1e-4);
        assert_eq!(gesture.pan, Vec2::ZERO);
        let expected = (line_scroll_speed * TrackpadGesture::WHEEL_ZOOM_RATE).exp();
        assert!((gesture.wheel_zoom_factor() - expected).abs() < 1e-5);
        assert!(gesture.wheel_zoom_factor() > 1.04);
    }

    #[test]
    fn page_wheel_converts_pages_to_points_using_viewport_height() {
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(1280.0, 800.0));
        let gesture = run_events(
            &ctx,
            vec![wheel_event(
                egui::MouseWheelUnit::Page,
                Vec2::new(0.0, 0.25),
                egui::TouchPhase::Move,
            )],
            screen,
        );
        assert!((gesture.wheel.y - 200.0).abs() < 1e-3);
        assert_eq!(gesture.pan, Vec2::ZERO);
    }

    #[test]
    fn bracketed_trackpad_point_scroll_pans_and_bare_mouse_point_zooms() {
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(1280.0, 800.0));

        // 1. Trackpad two-finger scroll: Start -> Move -> End pans.
        let pan_gesture = run_events(
            &ctx,
            vec![
                wheel_event(egui::MouseWheelUnit::Point, Vec2::ZERO, egui::TouchPhase::Start),
                wheel_event(
                    egui::MouseWheelUnit::Point,
                    Vec2::new(12.0, -6.0),
                    egui::TouchPhase::Move,
                ),
            ],
            screen,
        );
        assert_eq!(pan_gesture.pan, Vec2::new(12.0, -6.0));
        assert_eq!(pan_gesture.wheel, Vec2::ZERO);

        // Next frame still inside the open trackpad bracket continues panning.
        let pan_next = run_events(
            &ctx,
            vec![wheel_event(
                egui::MouseWheelUnit::Point,
                Vec2::new(4.0, 3.0),
                egui::TouchPhase::Move,
            )],
            screen,
        );
        assert_eq!(pan_next.pan, Vec2::new(4.0, 3.0));
        assert_eq!(pan_next.wheel, Vec2::ZERO);

        // End closes the trackpad bracket.
        let end_gesture = run_events(
            &ctx,
            vec![wheel_event(egui::MouseWheelUnit::Point, Vec2::ZERO, egui::TouchPhase::End)],
            screen,
        );
        assert_eq!(end_gesture.pan, Vec2::ZERO);
        assert_eq!(end_gesture.wheel, Vec2::ZERO);

        // 2. Plugged-in mouse wheel sending bare Point Move (no Start):
        //    vertical zooms, horizontal thumb-wheel pans sideways (on non-Windows).
        if !cfg!(target_os = "windows") {
            let mouse_gesture = run_events(
                &ctx,
                vec![wheel_event(
                    egui::MouseWheelUnit::Point,
                    Vec2::new(5.0, 40.0),
                    egui::TouchPhase::Move,
                )],
                screen,
            );
            assert!((mouse_gesture.wheel.y - 40.0).abs() < 1e-4);
            assert!(mouse_gesture.wheel_zoom_factor() > 1.04);
            assert_eq!(mouse_gesture.pan, Vec2::new(-5.0, 0.0));
        }
    }

    #[test]
    fn reading_twice_in_same_pass_returns_cached_gesture() {
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(1280.0, 800.0));
        let raw = egui::RawInput {
            screen_rect: Some(screen),
            events: vec![
                wheel_event(egui::MouseWheelUnit::Point, Vec2::ZERO, egui::TouchPhase::Start),
                wheel_event(
                    egui::MouseWheelUnit::Point,
                    Vec2::new(8.0, 2.0),
                    egui::TouchPhase::Move,
                ),
                wheel_event(egui::MouseWheelUnit::Point, Vec2::ZERO, egui::TouchPhase::End),
            ],
            ..Default::default()
        };
        let mut first = TrackpadGesture::default();
        let mut second = TrackpadGesture::default();
        let mut out = ctx.run_ui(raw, |ui| {
            first = TrackpadGesture::read(ui.ctx());
            second = TrackpadGesture::read(ui.ctx());
        });
        out.textures_delta.clear();
        assert_eq!(first.pan, Vec2::new(8.0, 2.0));
        assert_eq!(second.pan, Vec2::new(8.0, 2.0));
    }
}
