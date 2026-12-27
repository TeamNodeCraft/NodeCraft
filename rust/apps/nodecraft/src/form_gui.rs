//! Interactive 3D SubD/Form cage editor GUI (`Form Edit Mode`).
//!
//! All cage topology, soft-selection, symmetry, extrusion, creasing,
//! subdivision, edge-loop, and ray-hit operations are owned by
//! `nodecraft_engine::form::FormCageData`. This module owns only the 3D
//! viewport overlay, gizmos, floating dock, inspector palette, and pointer
//! interaction.

use std::collections::{BTreeMap, BTreeSet};

use crate::hover::HoverMap;
use crate::ui_shape;
use egui::{Color32, Pos2, Rect, Stroke, Vec2 as EVec2};
use nodecraft_dock::{DockItem, DockMetrics, paint_background};
use nodecraft_engine::form::{FormCageData, SoftFalloff, build_base_cage_from_values};
use solidcore_record::Vec3;
use solidcraft_geom::Vec3Geom;
use solidcraft_viewport::Camera;

/// Maximum screen distance (px) to pick a cage control vertex.
const VERTEX_PICK_RADIUS_PX: f32 = 10.0;
/// Maximum screen distance (px) to pick a cage edge.
const EDGE_PICK_RADIUS_PX: f32 = 8.0;
/// Screen length (px) of the 3-axis Grab gizmo arrows and Extrude normal arrow.
const GIZMO_ARROW_LEN_PX: f64 = 78.0;
/// Screen radius (px) of the center free-move ring on the Grab gizmo.
const GIZMO_CENTER_RADIUS_PX: f32 = 10.5;
/// Hit tolerance (px) for gizmo axis shafts/heads.
const GIZMO_AXIS_HIT_PX: f32 = 9.0;
/// Minimum pointer travel (px) before a press upgrades into a drag / marquee.
const DRAG_THRESHOLD_PX: f32 = 3.0;
/// Screen radius (px) of the Rotate tool preview ring.
const ROTATE_RING_RADIUS_PX: f64 = 58.0;

/// Action emitted by [`FormGui`] back to `NodeCraftApp`.
#[derive(Clone, Debug, PartialEq)]
pub enum FormEditAction {
    /// Persist the edited [`FormCageData`] JSON onto the `form` node's `"cage"` field.
    SetCage(serde_json::Value),
    /// Clear the authored `"cage"` override (`null`) to restore the procedural primitive.
    ResetCage,
    /// Exit Form Edit Mode (triggered by `Esc` when nothing is selected).
    Exit,
}

/// Active sub-element selection granularity in Form Edit Mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormSelMode {
    Vertex,
    Edge,
    Face,
}

impl FormSelMode {
    const ALL: [Self; 3] = [Self::Vertex, Self::Edge, Self::Face];

    fn label(self) -> &'static str {
        match self {
            Self::Vertex => "Vertex (1)",
            Self::Edge => "Edge (2)",
            Self::Face => "Face (3)",
        }
    }

    fn short_label(self) -> &'static str {
        match self {
            Self::Vertex => "Vertex",
            Self::Edge => "Edge",
            Self::Face => "Face",
        }
    }

    fn icon(self) -> (&'static str, &'static [u8]) {
        match self {
            Self::Vertex => (
                "form-sel-vertex",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><path fill="none" stroke="#212121" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.4" opacity=".45" d="M5.5 7.5h13v11h-13z"/><circle cx="5.5" cy="7.5" r="2.1" fill="#212121"/><circle cx="18.5" cy="7.5" r="3.1" fill="#212121"/><circle cx="5.5" cy="18.5" r="2.1" fill="#212121"/><circle cx="18.5" cy="18.5" r="2.1" fill="#212121"/></svg>"##,
            ),
            Self::Edge => (
                "form-sel-edge",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><path fill="none" stroke="#212121" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.3" opacity=".38" d="M5.5 6.5h13v11h-13z"/><path fill="none" stroke="#212121" stroke-linecap="round" stroke-width="2.8" d="M5.5 6.5l13 11"/><circle cx="5.5" cy="6.5" r="2.0" fill="#212121"/><circle cx="18.5" cy="17.5" r="2.0" fill="#212121"/></svg>"##,
            ),
            Self::Face => (
                "form-sel-face",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><polygon points="12,3.5 20,8 12,12.5 4,8" fill="#212121" opacity=".32" stroke="#212121" stroke-linejoin="round" stroke-width="1.8"/><path fill="none" stroke="#212121" stroke-linejoin="round" stroke-width="1.4" opacity=".55" d="M4 8v8l8 4.5 8-4.5V8M12 12.5v8"/></svg>"##,
            ),
        }
    }
}

/// Active transform / sculpting tool in Form Edit Mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormTool {
    Grab,
    Scale,
    Rotate,
    Extrude,
    Crease,
}

impl FormTool {
    const ALL: [Self; 5] = [Self::Grab, Self::Scale, Self::Rotate, Self::Extrude, Self::Crease];

    fn label(self) -> &'static str {
        match self {
            Self::Grab => "Grab / Move (G)",
            Self::Scale => "Scale (S)",
            Self::Rotate => "Rotate (R)",
            Self::Extrude => "Extrude Faces (E)",
            Self::Crease => "Crease Edge (C)",
        }
    }

    fn short_label(self) -> &'static str {
        match self {
            Self::Grab => "Grab",
            Self::Scale => "Scale",
            Self::Rotate => "Rotate",
            Self::Extrude => "Extrude",
            Self::Crease => "Crease",
        }
    }

    fn icon(self) -> (&'static str, &'static [u8]) {
        match self {
            Self::Grab => (
                "form-tool-grab",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><path fill="none" stroke="#212121" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" d="M12 3.5v17M3.5 12h17M9.5 6L12 3.5 14.5 6M9.5 18L12 20.5 14.5 18M6 9.5L3.5 12 6 14.5M18 9.5L20.5 12 18 14.5"/></svg>"##,
            ),
            Self::Scale => (
                "form-tool-scale",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><rect x="4" y="11" width="9" height="9" rx="1.6" fill="#212121" opacity=".22" stroke="#212121" stroke-width="1.6"/><path fill="none" stroke="#212121" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" d="M13 11l7-7M15 4h5v5"/></svg>"##,
            ),
            Self::Rotate => (
                "form-tool-rotate",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><path fill="none" stroke="#212121" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3M19.5 4.5v3.8h-3.8"/><circle cx="12" cy="12" r="1.8" fill="#212121"/></svg>"##,
            ),
            Self::Extrude => (
                "form-tool-extrude",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><polygon points="5,15.5 12,12 19,15.5 12,19" fill="#212121" opacity=".2" stroke="#212121" stroke-linejoin="round" stroke-width="1.5"/><path fill="none" stroke="#212121" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8" d="M12 15V4.5M8.8 7.7L12 4.5l3.2 3.2"/></svg>"##,
            ),
            Self::Crease => (
                "form-tool-crease",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><path fill="none" stroke="#212121" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.6" opacity=".45" d="M3.5 17.5L12 6.5l8.5 11"/><path fill="none" stroke="#212121" stroke-linecap="round" stroke-linejoin="round" stroke-width="2.4" d="M12 5.5v13"/><circle cx="12" cy="5.5" r="2.0" fill="#212121"/></svg>"##,
            ),
        }
    }
}

/// Optional world-axis constraint while dragging in `Grab` or `Rotate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisLock {
    X,
    Y,
    Z,
}

impl AxisLock {
    const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    fn dir(self) -> [f64; 3] {
        match self {
            Self::X => [1.0, 0.0, 0.0],
            Self::Y => [0.0, 1.0, 0.0],
            Self::Z => [0.0, 0.0, 1.0],
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }

    fn color(self, theme: &crate::theme::Theme) -> Color32 {
        match self {
            Self::X => theme.color(theme.axis_x),
            Self::Y => theme.color(theme.axis_y),
            Self::Z => theme.color(theme.axis_z),
        }
    }
}

/// Single shared world <-> screen transform path for cage rendering, hit
/// testing, gizmos, and marquee mapping.
#[derive(Clone, Copy)]
struct FormProj {
    viewport: Rect,
    camera: Camera,
    lens_shift: [f32; 2],
}

impl FormProj {
    fn new(viewport: Rect, camera: &Camera, lens_shift: [f32; 2]) -> Self {
        Self { viewport, camera: *camera, lens_shift }
    }

    /// Project a 3D world point to `(screen_pos, camera_depth)` where smaller
    /// depth is closer to the camera eye.
    fn project(&self, p: [f64; 3]) -> Option<(Pos2, f64)> {
        let w = f64::from(self.viewport.width()).max(1.0);
        let h = f64::from(self.viewport.height()).max(1.0);
        let pt = Vec3::new(p[0], p[1], p[2]);
        let (x, y, _) = self.camera.to_screen(pt, w, h, self.camera.distance.max(1.0))?;
        let screen = self.viewport.min
            + EVec2::new(
                x as f32 + self.lens_shift[0] * self.viewport.width() * 0.5,
                y as f32 - self.lens_shift[1] * self.viewport.height() * 0.5,
            );
        let eye = self.camera.eye();
        let fwd = (self.camera.target - eye).normalized().unwrap_or(Vec3::new(0.0, 0.0, -1.0));
        let depth = (pt - eye).dot(fwd);
        Some((screen, depth))
    }

    /// Unproject a screen pointer position to a world ray `(origin, unit_dir)`.
    fn ray(&self, pointer: Pos2) -> ([f64; 3], [f64; 3]) {
        let w = f64::from(self.viewport.width()).max(1.0);
        let h = f64::from(self.viewport.height()).max(1.0);
        let x =
            f64::from(pointer.x - self.viewport.min.x) - f64::from(self.lens_shift[0]) * w * 0.5;
        let y =
            f64::from(pointer.y - self.viewport.min.y) + f64::from(self.lens_shift[1]) * h * 0.5;
        let (origin, dir) = self.camera.ray(x, y, w, h);
        ([origin.x, origin.y, origin.z], [dir.x, dir.y, dir.z])
    }

    fn view_dir(&self) -> [f64; 3] {
        let eye = self.camera.eye();
        let fwd = (self.camera.target - eye).normalized().unwrap_or(Vec3::new(0.0, 0.0, -1.0));
        [fwd.x, fwd.y, fwd.z]
    }

    fn mm_per_px(&self, center: [f64; 3]) -> Option<f64> {
        let (s0, _) = self.project(center)?;
        let (_, rd) = self.ray(s0);
        let view = Vec3::new(rd[0], rd[1], rd[2]);
        let u = view.any_perp().normalized()?;
        let (s1, _) = self.project([center[0] + u.x, center[1] + u.y, center[2] + u.z])?;
        let px = f64::from(s0.distance(s1));
        (px > 1.0e-6).then(|| 1.0 / px)
    }

    /// Intersection of the pointer ray with plane `(origin, normal)`.
    fn on_plane(&self, pointer: Pos2, origin: [f64; 3], normal: [f64; 3]) -> Option<[f64; 3]> {
        let (ro, rd) = self.ray(pointer);
        let den = dot3(rd, normal);
        if den.abs() < 1.0e-9 {
            return None;
        }
        let t = dot3(sub3(origin, ro), normal) / den;
        Some(add3(ro, scale3(rd, t)))
    }

    /// Closest parameter `t` along line `origin + dir * t` to the pointer ray.
    fn along_axis(&self, pointer: Pos2, origin: [f64; 3], dir: [f64; 3]) -> Option<f64> {
        let (ro, r) = self.ray(pointer);
        let d = normalize3(dir)?;
        let w0 = sub3(origin, ro);
        let b = dot3(d, r);
        let dd = dot3(d, w0);
        let e = dot3(r, w0);
        let den = 1.0 - b * b;
        if den.abs() < 1.0e-6 {
            return None;
        }
        Some((b * e - dd) / den)
    }
}

/// What a pointer press hit on the active gizmo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GizmoHit {
    Axis(AxisLock),
    Center,
    ExtrudeNormal,
}

/// Active interactive viewport drag session.
enum FormDrag {
    Grab {
        base_points: Vec<[f64; 3]>,
        weights: BTreeMap<usize, f64>,
        centroid: [f64; 3],
        axis_lock: Option<AxisLock>,
        start_pointer: Pos2,
        start_plane_pt: [f64; 3],
        start_axis_t: [Option<f64>; 3],
        view_normal: [f64; 3],
        current_delta: [f64; 3],
        moved: bool,
        /// Optional pending click-deselect target if user released without dragging.
        clicked_already_selected: bool,
    },
    Scale {
        base_points: Vec<[f64; 3]>,
        weights: BTreeMap<usize, f64>,
        centroid: [f64; 3],
        centroid_screen: Pos2,
        start_pointer: Pos2,
        current_factor: f64,
        moved: bool,
    },
    Rotate {
        base_points: Vec<[f64; 3]>,
        weights: BTreeMap<usize, f64>,
        centroid: [f64; 3],
        centroid_screen: Pos2,
        axis_lock: Option<AxisLock>,
        view_axis: [f64; 3],
        start_pointer: Pos2,
        last_screen_angle: Option<f64>,
        accum_angle_rad: f64,
        moved: bool,
    },
    Extrude {
        base_cage: FormCageData,
        base_faces: Vec<usize>,
        origin: [f64; 3],
        normal: [f64; 3],
        start_pointer: Pos2,
        start_t: Option<f64>,
        mm_per_px: f64,
        current_distance: f64,
        moved: bool,
    },
}

/// Interactive 3D SubD/Form cage editor state.
pub struct FormGui {
    active_node: Option<String>,
    cage: FormCageData,
    synced_cage: FormCageData,
    synced_values: Option<serde_json::Value>,
    sel_mode: FormSelMode,
    tool: FormTool,
    selected_verts: BTreeSet<usize>,
    selected_edges: BTreeSet<[usize; 2]>,
    selected_faces: BTreeSet<usize>,
    /// Soft selection enabled flag (default `true`).
    soft_select: bool,
    /// Soft selection radius in mm (`1.0..=200.0`, default `25.0`).
    soft_radius: f64,
    /// Soft selection falloff curve.
    soft_falloff: SoftFalloff,
    /// Default Inspector face extrude distance in mm (`default 10.0`).
    extrude_distance: f64,
    /// Crease sharpness (`0.0..=10.0`, default `5.0`).
    crease_sharpness: f64,
    drag: Option<FormDrag>,
    marquee: Option<(Pos2, Pos2)>,
    hovered_vert: Option<usize>,
    hovered_edge: Option<[usize; 2]>,
    hovered_face: Option<usize>,
    hovered_gizmo: Option<GizmoHit>,
    dock_measured_height: f32,
}

impl Default for FormGui {
    fn default() -> Self {
        Self {
            active_node: None,
            cage: FormCageData::default(),
            synced_cage: FormCageData::default(),
            synced_values: None,
            sel_mode: FormSelMode::Vertex,
            tool: FormTool::Grab,
            selected_verts: BTreeSet::new(),
            selected_edges: BTreeSet::new(),
            selected_faces: BTreeSet::new(),
            soft_select: true,
            soft_radius: 25.0,
            soft_falloff: SoftFalloff::Smooth,
            extrude_distance: 10.0,
            crease_sharpness: 5.0,
            drag: None,
            marquee: None,
            hovered_vert: None,
            hovered_edge: None,
            hovered_face: None,
            hovered_gizmo: None,
            dock_measured_height: 0.0,
        }
    }
}

impl FormGui {
    /// Load [`FormCageData`] from `values` via `build_base_cage_from_values`
    /// when switching nodes or when the node's external JSON changed, without
    /// clobbering an active drag or clearing selection on our own commits.
    pub fn sync(&mut self, node_id: &str, values: &serde_json::Value) {
        let same_node = self.active_node.as_deref() == Some(node_id);
        if same_node && self.drag.is_some() {
            return;
        }
        if same_node && self.synced_values.as_ref() == Some(values) {
            return;
        }
        let Ok((loaded, _is_open)) = build_base_cage_from_values(values, &[]) else {
            return;
        };
        if same_node && (self.synced_cage == loaded || self.cage == loaded) {
            self.synced_cage = loaded;
            self.synced_values = Some(values.clone());
            return;
        }
        let topology_changed = !same_node
            || self.cage.points.len() != loaded.points.len()
            || self.cage.faces.len() != loaded.faces.len();
        self.active_node = Some(node_id.to_owned());
        self.cage = loaded.clone();
        self.synced_cage = loaded;
        self.synced_values = Some(values.clone());
        if topology_changed {
            self.clear_selection();
            self.drag = None;
            self.marquee = None;
        } else {
            self.prune_selection();
        }
    }

    /// Render the interactive 3D Form Edit Mode overlay, floating dock, gizmos,
    /// and handle primary-button + hotkey input.
    ///
    /// Never intercepts RMB, MMB, Shift+MMB, trackpad gestures, or scroll wheel
    /// so 3D viewport camera orbit/pan/zoom stay uninterrupted.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        full_viewport: Rect,
        work_viewport: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        blockers: &[Rect],
    ) -> Option<FormEditAction> {
        if work_viewport.width() < 120.0 || work_viewport.height() < 120.0 {
            return None;
        }
        let theme = crate::theme::get();
        let proj = FormProj::new(full_viewport, camera, lens_shift);

        let mut palette_rects = blockers.to_vec();
        let mut action = self.paint_dock(ctx, work_viewport, &theme, &mut palette_rects);

        if action.is_none() {
            action = self.handle_input(ctx, work_viewport, &proj, &palette_rects);
        }

        self.paint_cage_overlay(ctx, work_viewport, &proj, &theme);
        self.paint_gizmo(ctx, work_viewport, &proj, &theme);
        self.paint_marquee(ctx, work_viewport, &theme);
        self.paint_hint_pill(ctx, work_viewport, &theme);
        self.paint_drag_hud(ctx, work_viewport, &theme);

        action
    }

    /// Subtle translucent cage wireframe drawn when a `Form` node is selected
    /// outside Form Edit Mode.
    pub fn show_selection_preview(
        &self,
        ctx: &egui::Context,
        full_viewport: Rect,
        work_viewport: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
    ) {
        if work_viewport.width() < 40.0
            || work_viewport.height() < 40.0
            || self.cage.points.is_empty()
        {
            return;
        }
        let theme = crate::theme::get();
        let proj = FormProj::new(full_viewport, camera, lens_shift);
        let mut painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Middle,
            egui::Id::new("form-selection-preview"),
        ));
        painter.set_clip_rect(work_viewport);

        let projected: Vec<Option<(Pos2, f64)>> =
            self.cage.points.iter().map(|&p| proj.project(p)).collect();
        let smooth_stroke = Stroke::new(1.15, theme.with_alpha(theme.highlight, 96));
        let crease_stroke = Stroke::new(1.9, Color32::from_rgba_unmultiplied(232, 121, 249, 145));

        for edge in self.cage.edges() {
            if let (Some((pa, _)), Some((pb, _))) = (
                projected.get(edge[0]).copied().flatten(),
                projected.get(edge[1]).copied().flatten(),
            ) {
                let stroke = if self.cage.edge_sharpness(edge) > 1.0e-6 {
                    crease_stroke
                } else {
                    smooth_stroke
                };
                painter.line_segment([pa, pb], stroke);
            }
        }
        let dot_color = theme.with_alpha(theme.highlight, 125);
        for item in projected.into_iter().flatten() {
            painter.circle_filled(item.0, 2.0, dot_color);
        }
    }

    /// Inspector palette shown while editing a `Form` node.
    pub fn show_palette(&mut self, ui: &mut egui::Ui) -> Option<FormEditAction> {
        let theme = crate::theme::get();
        let mut action: Option<FormEditAction> = None;

        ui.label(
            egui::RichText::new("FORM EDIT")
                .size(10.0)
                .strong()
                .color(theme.with_alpha(theme.muted, 210)),
        );
        ui.add_space(4.0);

        // Header stats card.
        egui::Frame::new()
            .fill(theme.with_alpha(theme.control, 120))
            .stroke(Stroke::new(1.0, theme.with_alpha(theme.border, 180)))
            .corner_radius(egui::CornerRadius::same(8))
            .inner_margin(egui::Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                let stats = [
                    ("Vertices", self.cage.points.len()),
                    ("Faces", self.cage.faces.len()),
                    ("Creases", self.cage.creases.len()),
                    ("Selected", self.selection_count()),
                ];
                let col_w = ((ui.available_width() - 12.0) / 4.0).max(36.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    for (label, count) in stats {
                        ui.allocate_ui_with_layout(
                            EVec2::new(col_w, 30.0),
                            egui::Layout::top_down(egui::Align::Center),
                            |ui| {
                                ui.label(
                                    egui::RichText::new(count.to_string())
                                        .size(13.0)
                                        .strong()
                                        .monospace()
                                        .color(theme.color(theme.text)),
                                );
                                ui.label(
                                    egui::RichText::new(label)
                                        .size(9.5)
                                        .color(theme.color(theme.muted)),
                                );
                            },
                        );
                    }
                });
            });

        ui.add_space(10.0);

        // Soft Selection controls (macOS switch, radius drag, falloff buttons).
        crate::widgets::switch_row(ui, "Soft Selection", &mut self.soft_select);
        ui.add_space(4.0);
        ui.add_enabled_ui(self.soft_select, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Radius").size(11.5).color(theme.color(theme.muted)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let mut drag = ui.add(
                        egui::DragValue::new(&mut self.soft_radius)
                            .range(1.0..=200.0)
                            .speed(0.5)
                            .fixed_decimals(1)
                            .suffix(" mm"),
                    );
                    crate::widgets::locked_number_drag(
                        ui,
                        &mut drag,
                        &mut self.soft_radius,
                        0.5,
                        1,
                        Some(1.0),
                        Some(200.0),
                    );
                });
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Falloff").size(11.5).color(theme.color(theme.muted)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    for falloff in SoftFalloff::ALL.into_iter().rev() {
                        let active = self.soft_falloff == falloff;
                        let fill = if active {
                            theme.color(theme.accent)
                        } else {
                            theme.with_alpha(theme.control, 210)
                        };
                        let text = if active { Color32::WHITE } else { theme.color(theme.text) };
                        if ui_shape::button(
                            ui,
                            falloff.label(),
                            54.0,
                            24.0,
                            fill,
                            Stroke::new(1.0, theme.with_alpha(theme.border, 190)),
                            text,
                        )
                        .clicked()
                        {
                            self.soft_falloff = falloff;
                        }
                    }
                });
            });
        });

        ui.add_space(10.0);

        // Extrude Faces controls.
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Extrude").size(11.5).color(theme.color(theme.muted)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let mut drag = ui.add(
                    egui::DragValue::new(&mut self.extrude_distance)
                        .range(-500.0..=500.0)
                        .speed(0.5)
                        .fixed_decimals(1)
                        .suffix(" mm"),
                );
                crate::widgets::locked_number_drag(
                    ui,
                    &mut drag,
                    &mut self.extrude_distance,
                    0.5,
                    1,
                    Some(-500.0),
                    Some(500.0),
                );
            });
        });
        ui.add_space(4.0);
        let can_extrude = !self.selected_faces.is_empty();
        ui.add_enabled_ui(can_extrude, |ui| {
            if ui_shape::button(
                ui,
                "Extrude Faces",
                ui.available_width(),
                28.0,
                if can_extrude {
                    theme.with_alpha(theme.control, 225)
                } else {
                    theme.with_alpha(theme.control, 100)
                },
                Stroke::new(1.0, theme.with_alpha(theme.border, 200)),
                if can_extrude { theme.color(theme.text) } else { theme.color(theme.muted) },
            )
            .clicked()
                && let Some(act) = self.extrude_selected_faces(self.extrude_distance)
            {
                action = Some(act);
            }
        });

        ui.add_space(10.0);

        // Crease / Uncrease controls.
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Crease").size(11.5).color(theme.color(theme.muted)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let mut drag = ui.add(
                    egui::DragValue::new(&mut self.crease_sharpness)
                        .range(0.0..=10.0)
                        .speed(0.1)
                        .fixed_decimals(1),
                );
                crate::widgets::locked_number_drag(
                    ui,
                    &mut drag,
                    &mut self.crease_sharpness,
                    0.1,
                    1,
                    Some(0.0),
                    Some(10.0),
                );
            });
        });
        ui.add_space(4.0);
        let can_crease = !self.selected_target_edges().is_empty();
        ui.add_enabled_ui(can_crease, |ui| {
            ui.horizontal(|ui| {
                let half_w = ((ui.available_width() - 6.0) * 0.5).max(60.0);
                let fill = if can_crease {
                    theme.with_alpha(theme.control, 225)
                } else {
                    theme.with_alpha(theme.control, 100)
                };
                let text =
                    if can_crease { theme.color(theme.text) } else { theme.color(theme.muted) };
                if ui_shape::button(
                    ui,
                    "Apply Crease",
                    half_w,
                    28.0,
                    fill,
                    Stroke::new(1.0, theme.with_alpha(theme.border, 200)),
                    text,
                )
                .clicked()
                    && let Some(act) = self.apply_crease(self.crease_sharpness)
                {
                    action = Some(act);
                }
                if ui_shape::button(
                    ui,
                    "Uncrease",
                    ui.available_width(),
                    28.0,
                    fill,
                    Stroke::new(1.0, theme.with_alpha(theme.border, 200)),
                    text,
                )
                .clicked()
                    && let Some(act) = self.apply_crease(0.0)
                {
                    action = Some(act);
                }
            });
        });

        ui.add_space(10.0);

        // Subdivide Cage button.
        if ui_shape::button(
            ui,
            "Subdivide Cage",
            ui.available_width(),
            28.0,
            theme.with_alpha(theme.control, 225),
            Stroke::new(1.0, theme.with_alpha(theme.border, 200)),
            theme.color(theme.text),
        )
        .clicked()
            && let Some(act) = self.subdivide_cage()
        {
            action = Some(act);
        }

        ui.add_space(8.0);

        // Reset to Primitive button.
        let danger = Color32::from_rgb(245, 132, 122);
        if ui_shape::button(
            ui,
            "Reset to Primitive",
            ui.available_width(),
            28.0,
            Color32::from_rgba_unmultiplied(80, 28, 26, 95),
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(245, 132, 122, 130)),
            danger,
        )
        .clicked()
        {
            self.clear_selection();
            self.drag = None;
            self.marquee = None;
            action = Some(FormEditAction::ResetCage);
        }

        action
    }

    // ---------------------------------------------------------------------
    // Floating vertical pill dock
    // ---------------------------------------------------------------------

    fn paint_dock(
        &mut self,
        ctx: &egui::Context,
        work_viewport: Rect,
        theme: &crate::theme::Theme,
        palette_rects: &mut Vec<Rect>,
    ) -> Option<FormEditAction> {
        let mut action: Option<FormEditAction> = None;
        let metrics = DockMetrics::DEFAULT;
        let style = crate::app::tool_dock_style(theme);
        let row_count = FormSelMode::ALL.len() + FormTool::ALL.len();
        let estimated_height = metrics.dock_length(row_count) + 11.0;
        let height = if self.dock_measured_height > 0.0 {
            self.dock_measured_height
        } else {
            estimated_height
        };
        let edge = metrics.edge_offset;
        let dock_top = (work_viewport.center().y - height * 0.5).clamp(
            work_viewport.top() + edge,
            (work_viewport.bottom() - height - edge).max(work_viewport.top() + edge),
        );
        let dock_origin = Pos2::new(work_viewport.left(), dock_top);

        let dock_content = egui::Area::new(egui::Id::new("form-tool-dock"))
            .order(egui::Order::Tooltip)
            .fixed_pos(dock_origin + metrics.content_offset())
            .show(ctx, |ui| {
                ui.set_width(metrics.width);
                ui.spacing_mut().item_spacing = EVec2::ZERO;
                for (index, mode) in FormSelMode::ALL.iter().enumerate() {
                    let (name, source) = mode.icon();
                    let response = nodecraft_dock::icon_button(
                        ui,
                        metrics,
                        style,
                        DockItem::new(mode.label(), name, source).active(self.sel_mode == *mode),
                    );
                    if response.clicked() {
                        self.set_sel_mode(*mode);
                    }
                    if index + 1 < FormSelMode::ALL.len() {
                        ui.add_space(metrics.gap);
                    }
                }
                // Subtle horizontal divider between selection modes and tools.
                let (sep_rect, _) =
                    ui.allocate_exact_size(EVec2::new(metrics.width, 11.0), egui::Sense::hover());
                let sep_y = sep_rect.center().y;
                ui.painter().line_segment(
                    [
                        Pos2::new(sep_rect.left() + 10.0, sep_y),
                        Pos2::new(sep_rect.right() - 10.0, sep_y),
                    ],
                    Stroke::new(1.0, style.border),
                );
                for (index, tool) in FormTool::ALL.iter().enumerate() {
                    let (name, source) = tool.icon();
                    let response = nodecraft_dock::icon_button(
                        ui,
                        metrics,
                        style,
                        DockItem::new(tool.label(), name, source).active(self.tool == *tool),
                    );
                    if response.clicked() {
                        self.tool = *tool;
                        if *tool == FormTool::Crease
                            && !self.selected_target_edges().is_empty()
                            && let Some(act) = self.apply_crease(self.crease_sharpness)
                        {
                            action = Some(act);
                        }
                    }
                    if index + 1 < FormTool::ALL.len() {
                        ui.add_space(metrics.gap);
                    }
                }
            });

        let dock_rect = nodecraft_dock::background_rect(dock_content.response.rect, metrics);
        let dock_painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("form-tool-dock-background"),
        ));
        paint_background(&dock_painter, dock_rect, metrics, style);
        if (self.dock_measured_height - dock_rect.height()).abs() > 0.5 {
            self.dock_measured_height = dock_rect.height();
            ctx.request_repaint();
        }
        palette_rects.push(dock_rect);
        action
    }

    // ---------------------------------------------------------------------
    // Input handling (primary button & hotkeys only — camera nav stays free)
    // ---------------------------------------------------------------------

    fn handle_input(
        &mut self,
        ctx: &egui::Context,
        work_viewport: Rect,
        proj: &FormProj,
        blockers: &[Rect],
    ) -> Option<FormEditAction> {
        let typing = ctx.egui_wants_keyboard_input();
        let modifiers = ctx.input(|i| i.modifiers);
        let no_cmd = !modifiers.command && !modifiers.ctrl && !modifiers.alt;

        // Keyboard shortcuts (only when no text widget wants keyboard input).
        if !typing {
            if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                return self.handle_escape();
            }
            if no_cmd {
                if self.drag.is_some() {
                    let axis_pressed = ctx.input(|i| {
                        if i.key_pressed(egui::Key::X) {
                            Some(AxisLock::X)
                        } else if i.key_pressed(egui::Key::Y) {
                            Some(AxisLock::Y)
                        } else if i.key_pressed(egui::Key::Z) {
                            Some(AxisLock::Z)
                        } else {
                            None
                        }
                    });
                    if let Some(axis) = axis_pressed {
                        self.toggle_drag_axis(axis);
                        if let Some(pointer) = ctx.pointer_latest_pos() {
                            self.update_drag(pointer, proj);
                        }
                        ctx.request_repaint();
                    }
                } else {
                    if ctx.input(|i| i.key_pressed(egui::Key::Num1)) {
                        self.set_sel_mode(FormSelMode::Vertex);
                    } else if ctx.input(|i| i.key_pressed(egui::Key::Num2)) {
                        self.set_sel_mode(FormSelMode::Edge);
                    } else if ctx.input(|i| i.key_pressed(egui::Key::Num3)) {
                        self.set_sel_mode(FormSelMode::Face);
                    } else if ctx.input(|i| i.key_pressed(egui::Key::G)) {
                        self.tool = FormTool::Grab;
                    } else if ctx.input(|i| i.key_pressed(egui::Key::S)) {
                        self.tool = FormTool::Scale;
                    } else if ctx.input(|i| i.key_pressed(egui::Key::R)) {
                        self.tool = FormTool::Rotate;
                    } else if ctx.input(|i| i.key_pressed(egui::Key::E)) {
                        self.tool = FormTool::Extrude;
                    } else if ctx.input(|i| i.key_pressed(egui::Key::C)) {
                        self.tool = FormTool::Crease;
                        if !self.selected_target_edges().is_empty() {
                            let sharpness =
                                if modifiers.shift { 0.0 } else { self.crease_sharpness };
                            if let Some(act) = self.apply_crease(sharpness) {
                                return Some(act);
                            }
                        }
                    }
                }
            }
        }

        let pointer_pos = ctx.pointer_latest_pos();
        let hover = HoverMap::new(work_viewport, blockers, pointer_pos);
        let primary_pressed = ctx.input(|i| i.pointer.primary_pressed());
        let primary_down = ctx.input(|i| i.pointer.primary_down());
        let primary_released = ctx.input(|i| i.pointer.primary_released());
        let primary_double =
            ctx.input(|i| i.pointer.button_double_clicked(egui::PointerButton::Primary));

        // Update hover state when not actively dragging or marqueeing.
        self.hovered_vert = None;
        self.hovered_edge = None;
        self.hovered_face = None;
        self.hovered_gizmo = None;

        let Some(pointer) = pointer_pos else {
            if self.drag.is_some() && !primary_down {
                return self.finish_drag();
            }
            if !primary_down {
                self.marquee = None;
            }
            return None;
        };

        // Continue or finish an active transform drag.
        if self.drag.is_some() {
            if primary_down {
                self.update_drag(pointer, proj);
                ctx.request_repaint();
                return None;
            }
            return self.finish_drag();
        }

        // Continue or finish an active marquee box selection.
        if let Some((start, _)) = self.marquee {
            if primary_down {
                self.marquee = Some((start, pointer));
                ctx.request_repaint();
                return None;
            }
            let rect = Rect::from_two_pos(start, pointer);
            self.marquee = None;
            if start.distance(pointer) >= DRAG_THRESHOLD_PX {
                self.apply_marquee_selection(rect, proj, modifiers.shift);
            } else if !modifiers.shift {
                self.clear_selection();
            }
            ctx.request_repaint();
            return None;
        }

        if !hover.over_viewport() {
            return None;
        }

        // Hover hit testing (gizmo takes priority over cage sub-elements).
        self.hovered_gizmo = self.hit_gizmo(pointer, proj);
        if self.hovered_gizmo.is_none() {
            match self.sel_mode {
                FormSelMode::Vertex => self.hovered_vert = self.pick_vertex(pointer, proj),
                FormSelMode::Edge => self.hovered_edge = self.pick_edge(pointer, proj),
                FormSelMode::Face => self.hovered_face = self.pick_face(pointer, proj),
            }
        }

        if self.hovered_gizmo.is_some() {
            ctx.set_cursor_icon(egui::CursorIcon::Grab);
        } else if self.hovered_vert.is_some()
            || self.hovered_edge.is_some()
            || self.hovered_face.is_some()
        {
            ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
        }

        // Double-click in Edge mode selects the full topological edge loop.
        if primary_double && self.sel_mode == FormSelMode::Edge {
            if let Some(edge) = self.pick_edge(pointer, proj) {
                self.select_edge_loop_from(edge, modifiers.shift);
                ctx.request_repaint();
                return None;
            }
        }

        if !primary_pressed {
            if primary_released {
                self.marquee = None;
            }
            return None;
        }

        // 1. Check gizmo hit first.
        if let Some(gizmo_hit) = self.hovered_gizmo {
            match gizmo_hit {
                GizmoHit::Axis(axis) => {
                    self.start_grab_drag(pointer, proj, Some(axis), false);
                    return None;
                }
                GizmoHit::Center => {
                    self.start_grab_drag(pointer, proj, None, false);
                    return None;
                }
                GizmoHit::ExtrudeNormal => {
                    self.start_extrude_drag(pointer, proj);
                    return None;
                }
            }
        }

        // 2. Active Scale / Rotate / Extrude viewport direct-drag when selection exists.
        if !modifiers.shift {
            match self.tool {
                FormTool::Scale if !self.active_seed_vertices().is_empty() => {
                    // Only start direct scale drag if not clicking an unselected element.
                    if self.hit_unselected_element(pointer, proj).is_none() {
                        self.start_scale_drag(pointer, proj);
                        return None;
                    }
                }
                FormTool::Rotate if !self.active_seed_vertices().is_empty() => {
                    if self.hit_unselected_element(pointer, proj).is_none() {
                        self.start_rotate_drag(pointer, proj);
                        return None;
                    }
                }
                FormTool::Extrude if !self.selected_faces.is_empty() => {
                    if self.hit_unselected_element(pointer, proj).is_none() {
                        self.start_extrude_drag(pointer, proj);
                        return None;
                    }
                }
                _ => {}
            }
        }

        // 3. Crease tool click on an edge directly toggles its crease sharpness.
        if self.tool == FormTool::Crease && self.sel_mode == FormSelMode::Edge {
            if let Some(edge) = self.hovered_edge {
                self.select_edge(edge, modifiers.shift);
                let next_sharpness = if self.cage.edge_sharpness(edge) > 1.0e-6 {
                    0.0
                } else {
                    self.crease_sharpness
                };
                return self.apply_crease(next_sharpness);
            }
        }

        // 4. Sub-element selection (and direct Grab drag on selected elements).
        match self.sel_mode {
            FormSelMode::Vertex => {
                if let Some(vid) = self.hovered_vert {
                    let was_selected = self.selected_verts.contains(&vid);
                    if !was_selected || modifiers.shift {
                        self.select_vertex(vid, modifiers.shift);
                    }
                    if self.tool == FormTool::Grab
                        && !modifiers.shift
                        && self.selected_verts.contains(&vid)
                    {
                        self.start_grab_drag(pointer, proj, None, was_selected);
                    }
                } else {
                    self.marquee = Some((pointer, pointer));
                }
            }
            FormSelMode::Edge => {
                if let Some(edge) = self.hovered_edge {
                    let was_selected = self.selected_edges.contains(&edge);
                    if !was_selected || modifiers.shift {
                        self.select_edge(edge, modifiers.shift);
                    }
                    if self.tool == FormTool::Grab
                        && !modifiers.shift
                        && self.selected_edges.contains(&edge)
                    {
                        self.start_grab_drag(pointer, proj, None, was_selected);
                    }
                } else {
                    self.marquee = Some((pointer, pointer));
                }
            }
            FormSelMode::Face => {
                if let Some(fid) = self.hovered_face {
                    let was_selected = self.selected_faces.contains(&fid);
                    if !was_selected || modifiers.shift {
                        self.select_face(fid, modifiers.shift);
                    }
                    if self.tool == FormTool::Grab
                        && !modifiers.shift
                        && self.selected_faces.contains(&fid)
                    {
                        self.start_grab_drag(pointer, proj, None, was_selected);
                    }
                } else {
                    self.marquee = Some((pointer, pointer));
                }
            }
        }

        ctx.request_repaint();
        None
    }

    fn hit_unselected_element(&self, pointer: Pos2, proj: &FormProj) -> Option<()> {
        match self.sel_mode {
            FormSelMode::Vertex => self
                .pick_vertex(pointer, proj)
                .filter(|v| !self.selected_verts.contains(v))
                .map(|_| ()),
            FormSelMode::Edge => self
                .pick_edge(pointer, proj)
                .filter(|e| !self.selected_edges.contains(e))
                .map(|_| ()),
            FormSelMode::Face => self
                .pick_face(pointer, proj)
                .filter(|f| !self.selected_faces.contains(f))
                .map(|_| ()),
        }
    }

    // ---------------------------------------------------------------------
    // Selection helpers
    // ---------------------------------------------------------------------

    pub fn set_sel_mode(&mut self, mode: FormSelMode) {
        if self.sel_mode != mode {
            self.sel_mode = mode;
            self.clear_selection();
        }
    }

    fn clear_selection(&mut self) {
        self.selected_verts.clear();
        self.selected_edges.clear();
        self.selected_faces.clear();
    }

    fn prune_selection(&mut self) {
        let nv = self.cage.points.len();
        let nf = self.cage.faces.len();
        self.selected_verts.retain(|&v| v < nv);
        self.selected_edges.retain(|&[a, b]| a < nv && b < nv);
        self.selected_faces.retain(|&f| f < nf);
    }

    fn selection_count(&self) -> usize {
        match self.sel_mode {
            FormSelMode::Vertex => self.selected_verts.len(),
            FormSelMode::Edge => self.selected_edges.len(),
            FormSelMode::Face => self.selected_faces.len(),
        }
    }

    fn has_any_selection(&self) -> bool {
        !self.selected_verts.is_empty()
            || !self.selected_edges.is_empty()
            || !self.selected_faces.is_empty()
    }

    fn select_vertex(&mut self, vid: usize, additive: bool) {
        if vid >= self.cage.points.len() {
            return;
        }
        if additive {
            if !self.selected_verts.insert(vid) {
                self.selected_verts.remove(&vid);
            }
        } else {
            self.selected_verts.clear();
            self.selected_verts.insert(vid);
        }
    }

    fn select_edge(&mut self, edge: [usize; 2], additive: bool) {
        let key = canonical_edge(edge[0], edge[1]);
        if key[1] >= self.cage.points.len() {
            return;
        }
        if additive {
            if !self.selected_edges.insert(key) {
                self.selected_edges.remove(&key);
            }
        } else {
            self.selected_edges.clear();
            self.selected_edges.insert(key);
        }
    }

    fn select_edge_loop_from(&mut self, seed_edge: [usize; 2], additive: bool) {
        let loop_edges = self.cage.select_edge_loop(seed_edge);
        if !additive {
            self.selected_edges.clear();
        }
        for e in loop_edges {
            self.selected_edges.insert(canonical_edge(e[0], e[1]));
        }
    }

    fn select_face(&mut self, fid: usize, additive: bool) {
        if fid >= self.cage.faces.len() {
            return;
        }
        if additive {
            if !self.selected_faces.insert(fid) {
                self.selected_faces.remove(&fid);
            }
        } else {
            self.selected_faces.clear();
            self.selected_faces.insert(fid);
        }
    }

    fn apply_marquee_selection(&mut self, rect: Rect, proj: &FormProj, additive: bool) {
        match self.sel_mode {
            FormSelMode::Vertex => {
                if !additive {
                    self.selected_verts.clear();
                }
                for (vid, &p) in self.cage.points.iter().enumerate() {
                    if let Some((screen, _)) = proj.project(p)
                        && rect.contains(screen)
                    {
                        self.selected_verts.insert(vid);
                    }
                }
            }
            FormSelMode::Edge => {
                if !additive {
                    self.selected_edges.clear();
                }
                for edge in self.cage.edges() {
                    if let (Some((pa, _)), Some((pb, _))) = (
                        self.cage.points.get(edge[0]).and_then(|&p| proj.project(p)),
                        self.cage.points.get(edge[1]).and_then(|&p| proj.project(p)),
                    ) {
                        let mid = Pos2::new((pa.x + pb.x) * 0.5, (pa.y + pb.y) * 0.5);
                        if rect.contains(mid) || (rect.contains(pa) && rect.contains(pb)) {
                            self.selected_edges.insert(edge);
                        }
                    }
                }
            }
            FormSelMode::Face => {
                if !additive {
                    self.selected_faces.clear();
                }
                for fi in 0..self.cage.faces.len() {
                    if let Some(center) = self.cage.face_center(fi)
                        && let Some((screen, _)) = proj.project(center)
                        && rect.contains(screen)
                    {
                        self.selected_faces.insert(fi);
                    }
                }
            }
        }
    }

    /// Seed vertex indices derived from the current Vertex / Edge / Face selection.
    fn active_seed_vertices(&self) -> Vec<usize> {
        let mut verts = BTreeSet::new();
        let nv = self.cage.points.len();
        match self.sel_mode {
            FormSelMode::Vertex => {
                for &v in &self.selected_verts {
                    if v < nv {
                        verts.insert(v);
                    }
                }
            }
            FormSelMode::Edge => {
                for &[a, b] in &self.selected_edges {
                    if a < nv {
                        verts.insert(a);
                    }
                    if b < nv {
                        verts.insert(b);
                    }
                }
            }
            FormSelMode::Face => {
                for &fi in &self.selected_faces {
                    if let Some(face) = self.cage.faces.get(fi) {
                        for &v in face {
                            if v < nv {
                                verts.insert(v);
                            }
                        }
                    }
                }
            }
        }
        verts.into_iter().collect()
    }

    /// Target edges for `Crease` / `Uncrease`: either selected edges or the
    /// boundary edges of selected faces (falling back to all edges of selected
    /// faces if the selection forms a closed shell).
    fn selected_target_edges(&self) -> Vec<[usize; 2]> {
        if !self.selected_edges.is_empty() {
            return self.selected_edges.iter().copied().collect();
        }
        if self.selected_faces.is_empty() {
            return Vec::new();
        }
        let mut edge_counts: BTreeMap<[usize; 2], usize> = BTreeMap::new();
        for &fi in &self.selected_faces {
            if let Some(face) = self.cage.faces.get(fi) {
                for i in 0..face.len() {
                    let e = canonical_edge(face[i], face[(i + 1) % face.len()]);
                    *edge_counts.entry(e).or_insert(0) += 1;
                }
            }
        }
        let boundary: Vec<[usize; 2]> =
            edge_counts.iter().filter_map(|(&e, &c)| (c == 1).then_some(e)).collect();
        if boundary.is_empty() { edge_counts.into_keys().collect() } else { boundary }
    }

    fn compute_soft_weights(&self, seeds: &[usize]) -> BTreeMap<usize, f64> {
        let radius = if self.soft_select { self.soft_radius } else { 0.0 };
        self.cage.soft_selection_weights(seeds, radius, self.soft_falloff)
    }

    fn selected_faces_center_and_normal(&self) -> Option<([f64; 3], [f64; 3])> {
        if self.selected_faces.is_empty() {
            return None;
        }
        let mut center_sum = [0.0; 3];
        let mut normal_sum = [0.0; 3];
        let mut count = 0.0;
        for &fi in &self.selected_faces {
            if let Some(c) = self.cage.face_center(fi) {
                center_sum = add3(center_sum, c);
                count += 1.0;
            }
            if let Some(n) = self.cage.face_normal(fi) {
                normal_sum = add3(normal_sum, n);
            }
        }
        if count <= 0.0 {
            return None;
        }
        let center = scale3(center_sum, 1.0 / count);
        let normal = normalize3(normal_sum).unwrap_or([0.0, 0.0, 1.0]);
        Some((center, normal))
    }

    // ---------------------------------------------------------------------
    // Hit testing (single shared FormProj)
    // ---------------------------------------------------------------------

    fn pick_vertex(&self, pointer: Pos2, proj: &FormProj) -> Option<usize> {
        let mut best: Option<(usize, f64, f32)> = None;
        for (vid, &p) in self.cage.points.iter().enumerate() {
            let Some((screen, depth)) = proj.project(p) else { continue };
            let dist = screen.distance(pointer);
            if dist <= VERTEX_PICK_RADIUS_PX {
                let better = best.is_none_or(|(_, bd, bpx)| {
                    depth < bd - 1.0e-3 || ((depth - bd).abs() <= 1.0e-3 && dist < bpx)
                });
                if better {
                    best = Some((vid, depth, dist));
                }
            }
        }
        best.map(|(vid, _, _)| vid)
    }

    fn pick_edge(&self, pointer: Pos2, proj: &FormProj) -> Option<[usize; 2]> {
        let mut best: Option<([usize; 2], f64, f32)> = None;
        for edge in self.cage.edges() {
            let (Some(&pa_w), Some(&pb_w)) =
                (self.cage.points.get(edge[0]), self.cage.points.get(edge[1]))
            else {
                continue;
            };
            let (Some((pa, da)), Some((pb, db))) = (proj.project(pa_w), proj.project(pb_w)) else {
                continue;
            };
            let (dist, t) = seg_dist_param(pointer, pa, pb);
            if dist <= EDGE_PICK_RADIUS_PX {
                let depth = da * (1.0 - f64::from(t)) + db * f64::from(t);
                let better = best.is_none_or(|(_, bd, bpx)| {
                    depth < bd - 1.0e-3 || ((depth - bd).abs() <= 1.0e-3 && dist < bpx)
                });
                if better {
                    best = Some((edge, depth, dist));
                }
            }
        }
        best.map(|(edge, _, _)| edge)
    }

    fn pick_face(&self, pointer: Pos2, proj: &FormProj) -> Option<usize> {
        let (origin, dir) = proj.ray(pointer);
        self.cage.ray_hit_face(origin, dir).map(|(fi, _)| fi)
    }

    fn hit_gizmo(&self, pointer: Pos2, proj: &FormProj) -> Option<GizmoHit> {
        match self.tool {
            FormTool::Grab => {
                let seeds = self.active_seed_vertices();
                let centroid = self.cage.selection_centroid(&seeds)?;
                let (center_screen, _) = proj.project(centroid)?;
                if center_screen.distance(pointer) <= GIZMO_CENTER_RADIUS_PX {
                    return Some(GizmoHit::Center);
                }
                let scale = proj.mm_per_px(centroid)? * GIZMO_ARROW_LEN_PX;
                let mut best: Option<(AxisLock, f32)> = None;
                for axis in AxisLock::ALL {
                    let start = add3(centroid, scale3(axis.dir(), scale * 0.16));
                    let tip = add3(centroid, scale3(axis.dir(), scale));
                    if let (Some((sa, _)), Some((sb, _))) = (proj.project(start), proj.project(tip))
                    {
                        let (dist, _) = seg_dist_param(pointer, sa, sb);
                        if dist <= GIZMO_AXIS_HIT_PX && best.is_none_or(|(_, bd)| dist < bd) {
                            best = Some((axis, dist));
                        }
                    }
                }
                best.map(|(axis, _)| GizmoHit::Axis(axis))
            }
            FormTool::Extrude => {
                let (origin, normal) = self.selected_faces_center_and_normal()?;
                let scale = proj.mm_per_px(origin)? * GIZMO_ARROW_LEN_PX;
                let tip = add3(origin, scale3(normal, scale));
                let (sa, _) = proj.project(origin)?;
                let (sb, _) = proj.project(tip)?;
                let (dist, _) = seg_dist_param(pointer, sa, sb);
                (dist <= GIZMO_AXIS_HIT_PX + 2.0).then_some(GizmoHit::ExtrudeNormal)
            }
            _ => None,
        }
    }

    // ---------------------------------------------------------------------
    // Transform drags & direct operations
    // ---------------------------------------------------------------------

    fn start_grab_drag(
        &mut self,
        pointer: Pos2,
        proj: &FormProj,
        axis_lock: Option<AxisLock>,
        clicked_already_selected: bool,
    ) {
        let seeds = self.active_seed_vertices();
        let Some(centroid) = self.cage.selection_centroid(&seeds) else { return };
        let weights = self.compute_soft_weights(&seeds);
        let view_normal = proj.view_dir();
        let start_plane_pt = proj.on_plane(pointer, centroid, view_normal).unwrap_or(centroid);
        let start_axis_t = [
            proj.along_axis(pointer, centroid, AxisLock::X.dir()),
            proj.along_axis(pointer, centroid, AxisLock::Y.dir()),
            proj.along_axis(pointer, centroid, AxisLock::Z.dir()),
        ];
        self.drag = Some(FormDrag::Grab {
            base_points: self.cage.points.clone(),
            weights,
            centroid,
            axis_lock,
            start_pointer: pointer,
            start_plane_pt,
            start_axis_t,
            view_normal,
            current_delta: [0.0; 3],
            moved: false,
            clicked_already_selected,
        });
    }

    fn start_scale_drag(&mut self, pointer: Pos2, proj: &FormProj) {
        let seeds = self.active_seed_vertices();
        let Some(centroid) = self.cage.selection_centroid(&seeds) else { return };
        let Some((centroid_screen, _)) = proj.project(centroid) else { return };
        let weights = self.compute_soft_weights(&seeds);
        self.drag = Some(FormDrag::Scale {
            base_points: self.cage.points.clone(),
            weights,
            centroid,
            centroid_screen,
            start_pointer: pointer,
            current_factor: 1.0,
            moved: false,
        });
    }

    fn start_rotate_drag(&mut self, pointer: Pos2, proj: &FormProj) {
        let seeds = self.active_seed_vertices();
        let Some(centroid) = self.cage.selection_centroid(&seeds) else { return };
        let Some((centroid_screen, _)) = proj.project(centroid) else { return };
        let weights = self.compute_soft_weights(&seeds);
        let init_angle = if pointer.distance(centroid_screen) > 4.0 {
            Some(f64::from((pointer.y - centroid_screen.y).atan2(pointer.x - centroid_screen.x)))
        } else {
            None
        };
        self.drag = Some(FormDrag::Rotate {
            base_points: self.cage.points.clone(),
            weights,
            centroid,
            centroid_screen,
            axis_lock: None,
            view_axis: proj.view_dir(),
            start_pointer: pointer,
            last_screen_angle: init_angle,
            accum_angle_rad: 0.0,
            moved: false,
        });
    }

    fn start_extrude_drag(&mut self, pointer: Pos2, proj: &FormProj) {
        let Some((origin, normal)) = self.selected_faces_center_and_normal() else { return };
        let base_faces: Vec<usize> = self.selected_faces.iter().copied().collect();
        let start_t = proj.along_axis(pointer, origin, normal);
        let mm_per_px = proj.mm_per_px(origin).unwrap_or(0.25);
        self.drag = Some(FormDrag::Extrude {
            base_cage: self.cage.clone(),
            base_faces,
            origin,
            normal,
            start_pointer: pointer,
            start_t,
            mm_per_px,
            current_distance: 0.0,
            moved: false,
        });
    }

    fn toggle_drag_axis(&mut self, axis: AxisLock) {
        match &mut self.drag {
            Some(FormDrag::Grab { axis_lock, .. }) | Some(FormDrag::Rotate { axis_lock, .. }) => {
                *axis_lock = if *axis_lock == Some(axis) { None } else { Some(axis) };
            }
            _ => {}
        }
    }

    fn update_drag(&mut self, pointer: Pos2, proj: &FormProj) {
        let Some(drag) = &mut self.drag else { return };
        match drag {
            FormDrag::Grab {
                base_points,
                weights,
                centroid,
                axis_lock,
                start_pointer,
                start_plane_pt,
                start_axis_t,
                view_normal,
                current_delta,
                moved,
                ..
            } => {
                if !*moved && pointer.distance(*start_pointer) < DRAG_THRESHOLD_PX {
                    return;
                }
                *moved = true;
                let delta = if let Some(axis) = *axis_lock {
                    let idx = axis_index(axis);
                    if let (Some(t0), Some(t1)) =
                        (start_axis_t[idx], proj.along_axis(pointer, *centroid, axis.dir()))
                    {
                        scale3(axis.dir(), t1 - t0)
                    } else if let Some(cur) = proj.on_plane(pointer, *centroid, *view_normal) {
                        let raw = sub3(cur, *start_plane_pt);
                        scale3(axis.dir(), dot3(raw, axis.dir()))
                    } else {
                        [0.0; 3]
                    }
                } else if let Some(cur) = proj.on_plane(pointer, *centroid, *view_normal) {
                    sub3(cur, *start_plane_pt)
                } else {
                    [0.0; 3]
                };
                *current_delta = delta;
                self.cage.apply_translation(base_points, weights, delta);
            }
            FormDrag::Scale {
                base_points,
                weights,
                centroid,
                centroid_screen,
                start_pointer,
                current_factor,
                moved,
            } => {
                if !*moved && pointer.distance(*start_pointer) < DRAG_THRESHOLD_PX {
                    return;
                }
                *moved = true;
                let start_dist = start_pointer.distance(*centroid_screen);
                let factor = if start_dist > 18.0 {
                    f64::from(pointer.distance(*centroid_screen) / start_dist).clamp(0.05, 10.0)
                } else {
                    (1.0 + f64::from(pointer.x - start_pointer.x) / 120.0).clamp(0.05, 10.0)
                };
                *current_factor = factor;
                self.cage.apply_scale(base_points, weights, *centroid, factor);
            }
            FormDrag::Rotate {
                base_points,
                weights,
                centroid,
                centroid_screen,
                axis_lock,
                view_axis,
                start_pointer,
                last_screen_angle,
                accum_angle_rad,
                moved,
            } => {
                if !*moved && pointer.distance(*start_pointer) < DRAG_THRESHOLD_PX {
                    return;
                }
                *moved = true;
                if pointer.distance(*centroid_screen) > 4.0 {
                    let cur = f64::from(
                        (pointer.y - centroid_screen.y).atan2(pointer.x - centroid_screen.x),
                    );
                    if let Some(prev) = *last_screen_angle {
                        let mut d = cur - prev;
                        while d > std::f64::consts::PI {
                            d -= std::f64::consts::TAU;
                        }
                        while d < -std::f64::consts::PI {
                            d += std::f64::consts::TAU;
                        }
                        *accum_angle_rad += d;
                    }
                    *last_screen_angle = Some(cur);
                } else {
                    *accum_angle_rad = f64::from(pointer.x - start_pointer.x) * 0.015;
                }
                let axis = axis_lock.map_or(*view_axis, AxisLock::dir);
                self.cage.apply_rotation(base_points, weights, *centroid, axis, *accum_angle_rad);
            }
            FormDrag::Extrude {
                base_cage,
                base_faces,
                origin,
                normal,
                start_pointer,
                start_t,
                mm_per_px,
                current_distance,
                moved,
            } => {
                if !*moved && pointer.distance(*start_pointer) < DRAG_THRESHOLD_PX {
                    return;
                }
                *moved = true;
                let dist = if let (Some(t0), Some(t1)) =
                    (*start_t, proj.along_axis(pointer, *origin, *normal))
                {
                    t1 - t0
                } else {
                    f64::from(start_pointer.y - pointer.y) * *mm_per_px
                };
                *current_distance = dist;
                if dist.abs() >= 0.05 {
                    let mut preview = base_cage.clone();
                    if let Ok(cap_faces) = preview.extrude_faces(base_faces, dist, Some(*normal)) {
                        self.cage = preview;
                        self.selected_faces = cap_faces.into_iter().collect();
                    }
                } else {
                    self.cage = base_cage.clone();
                    self.selected_faces = base_faces.iter().copied().collect();
                }
            }
        }
    }

    fn finish_drag(&mut self) -> Option<FormEditAction> {
        let drag = self.drag.take()?;
        match drag {
            FormDrag::Grab { moved, clicked_already_selected, .. } => {
                if !moved {
                    let _ = clicked_already_selected;
                    return None;
                }
                self.commit_cage()
            }
            FormDrag::Scale { moved, .. } | FormDrag::Rotate { moved, .. } => {
                if !moved {
                    return None;
                }
                self.commit_cage()
            }
            FormDrag::Extrude { base_cage, base_faces, current_distance, moved, .. } => {
                if !moved || current_distance.abs() < 0.05 {
                    self.cage = base_cage;
                    self.selected_faces = base_faces.into_iter().collect();
                    return None;
                }
                self.commit_cage()
            }
        }
    }

    fn cancel_drag(&mut self) {
        let Some(drag) = self.drag.take() else { return };
        match drag {
            FormDrag::Grab { base_points, .. }
            | FormDrag::Scale { base_points, .. }
            | FormDrag::Rotate { base_points, .. } => {
                self.cage.points = base_points;
            }
            FormDrag::Extrude { base_cage, base_faces, .. } => {
                self.cage = base_cage;
                self.selected_faces = base_faces.into_iter().collect();
            }
        }
    }

    fn handle_escape(&mut self) -> Option<FormEditAction> {
        if self.drag.is_some() {
            self.cancel_drag();
            return None;
        }
        if self.marquee.is_some() {
            self.marquee = None;
            return None;
        }
        if self.has_any_selection() {
            self.clear_selection();
            return None;
        }
        Some(FormEditAction::Exit)
    }

    /// Extrude currently selected faces along their average outward normal,
    /// leaving the newly extruded cap faces selected.
    pub fn extrude_selected_faces(&mut self, distance: f64) -> Option<FormEditAction> {
        if self.selected_faces.is_empty() || !distance.is_finite() || distance.abs() < 1.0e-4 {
            return None;
        }
        let face_ids: Vec<usize> = self.selected_faces.iter().copied().collect();
        let cap_faces = self.cage.extrude_faces(&face_ids, distance, None).ok()?;
        self.selected_faces = cap_faces.into_iter().collect();
        self.commit_cage()
    }

    /// Apply crease sharpness (`0.0` removes creases) to selected edges or the
    /// boundary edges of selected faces.
    pub fn apply_crease(&mut self, sharpness: f64) -> Option<FormEditAction> {
        let edges = self.selected_target_edges();
        if edges.is_empty() {
            return None;
        }
        self.cage.set_edge_creases(&edges, sharpness);
        self.commit_cage()
    }

    /// Apply one Catmull-Clark subdivision pass to the editable cage and commit.
    pub fn subdivide_cage(&mut self) -> Option<FormEditAction> {
        self.cage.subdivide().ok()?;
        self.clear_selection();
        self.commit_cage()
    }

    fn commit_cage(&mut self) -> Option<FormEditAction> {
        let value = serde_json::to_value(&self.cage).ok()?;
        self.synced_cage = self.cage.clone();
        Some(FormEditAction::SetCage(value))
    }

    // ---------------------------------------------------------------------
    // 3D Viewport rendering
    // ---------------------------------------------------------------------

    fn paint_cage_overlay(
        &self,
        ctx: &egui::Context,
        work_viewport: Rect,
        proj: &FormProj,
        theme: &crate::theme::Theme,
    ) {
        if self.cage.points.is_empty() {
            return;
        }
        let mut painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Middle,
            egui::Id::new("form-cage-overlay"),
        ));
        painter.set_clip_rect(work_viewport);

        let projected: Vec<Option<(Pos2, f64)>> =
            self.cage.points.iter().map(|&p| proj.project(p)).collect();

        // 1. Translucent quad cage faces sorted back-to-front by average depth.
        let mut sorted_faces: Vec<(usize, f64, Vec<Pos2>)> =
            Vec::with_capacity(self.cage.faces.len());
        for (fi, face) in self.cage.faces.iter().enumerate() {
            if face.len() < 3 {
                continue;
            }
            let mut pts = Vec::with_capacity(face.len());
            let mut depth_sum = 0.0;
            let mut valid = true;
            for &vid in face {
                if let Some((pos, d)) = projected.get(vid).copied().flatten() {
                    pts.push(pos);
                    depth_sum += d;
                } else {
                    valid = false;
                    break;
                }
            }
            if valid {
                sorted_faces.push((fi, depth_sum / pts.len() as f64, pts));
            }
        }
        sorted_faces.sort_by(|a, b| b.1.total_cmp(&a.1));

        let base_face_fill = Color32::from_rgba_unmultiplied(148, 163, 184, 22);
        let hover_face_fill = theme.with_alpha(theme.highlight, 48);
        let sel_face_fill = theme.with_alpha(theme.accent, 74);

        for (fi, _, pts) in &sorted_faces {
            let fill = if self.selected_faces.contains(fi) {
                sel_face_fill
            } else if self.hovered_face == Some(*fi) {
                hover_face_fill
            } else {
                base_face_fill
            };
            paint_filled_polygon(&painter, pts, fill);
        }

        // 2. Cage wireframe edges: muted smooth, bold magenta/cyan creased, accent blue selected.
        let smooth_edge_color = theme.with_alpha(theme.text, 128);
        let crease_magenta = Color32::from_rgb(232, 121, 249); // #e879f9
        let crease_cyan = Color32::from_rgb(34, 211, 238); // #22d3ee
        let sel_edge_color = theme.color(theme.accent);
        let hover_edge_color = theme.color(theme.highlight);

        let mut edges_to_draw: Vec<([usize; 2], Pos2, Pos2, f64, u8, Stroke)> = Vec::new();
        for edge in self.cage.edges() {
            let (Some((pa, da)), Some((pb, db))) = (
                projected.get(edge[0]).copied().flatten(),
                projected.get(edge[1]).copied().flatten(),
            ) else {
                continue;
            };
            let selected = self.selected_edges.contains(&edge);
            let hovered = self.hovered_edge == Some(edge);
            let sharpness = self.cage.edge_sharpness(edge);
            let (priority, stroke) = if selected {
                (3, Stroke::new(2.8, sel_edge_color))
            } else if hovered {
                (2, Stroke::new(2.4, hover_edge_color))
            } else if sharpness > 1.0e-6 {
                let width = (2.1 + (sharpness as f32 / 10.0) * 1.1).clamp(2.1, 3.2);
                let col = if sharpness >= 7.5 { crease_cyan } else { crease_magenta };
                (1, Stroke::new(width, col))
            } else {
                (0, Stroke::new(1.2, smooth_edge_color))
            };
            edges_to_draw.push((edge, pa, pb, (da + db) * 0.5, priority, stroke));
        }
        edges_to_draw.sort_by(|a, b| a.4.cmp(&b.4).then_with(|| b.3.total_cmp(&a.3)));
        for (_, pa, pb, _, _, stroke) in edges_to_draw {
            painter.line_segment([pa, pb], stroke);
        }

        // 3. Control vertices + Soft Selection heatmap on unselected neighbors.
        let seeds = self.active_seed_vertices();
        let seed_set: BTreeSet<usize> = seeds.iter().copied().collect();
        let soft_weights = if self.soft_select && !seeds.is_empty() {
            self.compute_soft_weights(&seeds)
        } else {
            BTreeMap::new()
        };

        let mut verts_to_draw: Vec<(usize, Pos2, f64)> = projected
            .iter()
            .enumerate()
            .filter_map(|(vid, item)| item.map(|(pos, d)| (vid, pos, d)))
            .collect();
        verts_to_draw.sort_by(|a, b| b.2.total_cmp(&a.2));

        let accent = theme.color(theme.accent);
        let highlight = theme.color(theme.highlight);
        let idle_vert = theme.with_alpha(theme.text, 200);
        let outline_dark = Color32::from_rgba_unmultiplied(15, 23, 42, 210);

        for (vid, pos, _) in verts_to_draw {
            let is_selected = seed_set.contains(&vid);
            let is_hovered = self.hovered_vert == Some(vid);
            if is_hovered {
                painter.circle_filled(pos, 5.4, highlight);
                painter.circle_stroke(pos, 5.4, Stroke::new(1.4, Color32::WHITE));
            } else if is_selected {
                painter.circle_filled(pos, 4.6, accent);
                painter.circle_stroke(pos, 4.6, Stroke::new(1.3, Color32::WHITE));
            } else if let Some(&w) = soft_weights.get(&vid)
                && w > 1.0e-4
            {
                let heat = soft_heatmap_color(w);
                let radius = 3.0 + 1.8 * (w as f32).clamp(0.0, 1.0);
                painter.circle_filled(pos, radius, heat);
                painter.circle_stroke(pos, radius, Stroke::new(1.0, outline_dark));
            } else {
                let radius = if self.sel_mode == FormSelMode::Vertex { 2.9 } else { 2.0 };
                painter.circle_filled(pos, radius, idle_vert);
            }
        }
    }

    fn paint_gizmo(
        &self,
        ctx: &egui::Context,
        work_viewport: Rect,
        proj: &FormProj,
        theme: &crate::theme::Theme,
    ) {
        let mut painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("form-gizmo-overlay"),
        ));
        painter.set_clip_rect(work_viewport);

        match self.tool {
            FormTool::Grab => {
                let seeds = self.active_seed_vertices();
                let Some(centroid) = self.cage.selection_centroid(&seeds) else { return };
                let Some((center_s, _)) = proj.project(centroid) else { return };
                let Some(mm_px) = proj.mm_per_px(centroid) else { return };
                let len = mm_px * GIZMO_ARROW_LEN_PX;

                let active_lock = match &self.drag {
                    Some(FormDrag::Grab { axis_lock, .. }) => *axis_lock,
                    _ => None,
                };

                // Draw X / Y / Z arrows (Red, Green, Blue).
                for axis in AxisLock::ALL {
                    let start = add3(centroid, scale3(axis.dir(), len * 0.16));
                    let tip = add3(centroid, scale3(axis.dir(), len));
                    let (Some((sa, _)), Some((sb, _))) = (proj.project(start), proj.project(tip))
                    else {
                        continue;
                    };
                    let highlighted = self.hovered_gizmo == Some(GizmoHit::Axis(axis))
                        || active_lock == Some(axis);
                    let dimmed = active_lock.is_some() && active_lock != Some(axis);
                    let mut col = axis.color(theme);
                    if dimmed {
                        col = col.gamma_multiply(0.32);
                    }
                    let width = if highlighted { 3.4 } else { 2.3 };
                    paint_arrow(&painter, sa, sb, col, width, if highlighted { 10.5 } else { 8.5 });

                    let dir_2d = (sb - sa).normalized();
                    let label_pos = sb + dir_2d * 11.0;
                    painter.text(
                        label_pos,
                        egui::Align2::CENTER_CENTER,
                        axis.label(),
                        egui::FontId::proportional(11.0),
                        col,
                    );
                }

                // White center free-move ring.
                let center_hot = self.hovered_gizmo == Some(GizmoHit::Center)
                    || matches!(self.drag, Some(FormDrag::Grab { axis_lock: None, .. }));
                painter.circle_filled(
                    center_s,
                    GIZMO_CENTER_RADIUS_PX,
                    Color32::from_rgba_unmultiplied(
                        255,
                        255,
                        255,
                        if center_hot { 58 } else { 26 },
                    ),
                );
                painter.circle_stroke(
                    center_s,
                    GIZMO_CENTER_RADIUS_PX,
                    Stroke::new(if center_hot { 2.4 } else { 1.7 }, Color32::WHITE),
                );
            }
            FormTool::Scale => {
                let seeds = self.active_seed_vertices();
                let Some(centroid) = self.cage.selection_centroid(&seeds) else { return };
                let Some((center_s, _)) = proj.project(centroid) else { return };
                painter.circle_stroke(center_s, 12.0, Stroke::new(1.8, theme.color(theme.accent)));
                painter.circle_filled(center_s, 3.0, Color32::WHITE);
                if let Some(FormDrag::Scale { .. }) = &self.drag
                    && let Some(pointer) = ctx.pointer_latest_pos()
                {
                    painter.line_segment(
                        [center_s, pointer],
                        Stroke::new(1.4, theme.with_alpha(theme.accent, 200)),
                    );
                }
            }
            FormTool::Rotate => {
                let seeds = self.active_seed_vertices();
                let Some(centroid) = self.cage.selection_centroid(&seeds) else { return };
                let Some((center_s, _)) = proj.project(centroid) else { return };
                let (axis, ring_color) = match &self.drag {
                    Some(FormDrag::Rotate { axis_lock: Some(ax), .. }) => {
                        (ax.dir(), ax.color(theme))
                    }
                    _ => (proj.view_dir(), Color32::from_rgba_unmultiplied(255, 255, 255, 210)),
                };
                if let Some(mm_px) = proj.mm_per_px(centroid) {
                    let r = mm_px * ROTATE_RING_RADIUS_PX;
                    let ax_v = Vec3::new(axis[0], axis[1], axis[2]);
                    if let Some(u) = ax_v.any_perp().normalized() {
                        let v = ax_v.cross(u).normalized().unwrap_or(Vec3::Y);
                        let mut ring_pts = Vec::with_capacity(49);
                        for k in 0..=48 {
                            let th = (k as f64 / 48.0) * std::f64::consts::TAU;
                            let off = u * (th.cos() * r) + v * (th.sin() * r);
                            if let Some((p, _)) = proj.project([
                                centroid[0] + off.x,
                                centroid[1] + off.y,
                                centroid[2] + off.z,
                            ]) {
                                ring_pts.push(p);
                            }
                        }
                        if ring_pts.len() >= 2 {
                            painter.add(egui::Shape::line(ring_pts, Stroke::new(1.8, ring_color)));
                        }
                    }
                }
                painter.circle_filled(center_s, 3.2, ring_color);
                if let Some(FormDrag::Rotate { .. }) = &self.drag
                    && let Some(pointer) = ctx.pointer_latest_pos()
                {
                    painter.line_segment([center_s, pointer], Stroke::new(1.4, ring_color));
                }
            }
            FormTool::Extrude => {
                let Some((origin, normal)) = self.selected_faces_center_and_normal() else {
                    return;
                };
                let Some(mm_px) = proj.mm_per_px(origin) else { return };
                let len = mm_px * GIZMO_ARROW_LEN_PX;
                let tip = add3(origin, scale3(normal, len));
                if let (Some((sa, _)), Some((sb, _))) = (proj.project(origin), proj.project(tip)) {
                    let hot = self.hovered_gizmo == Some(GizmoHit::ExtrudeNormal)
                        || matches!(self.drag, Some(FormDrag::Extrude { .. }));
                    let col = Color32::from_rgb(34, 211, 238);
                    paint_arrow(&painter, sa, sb, col, if hot { 3.6 } else { 2.6 }, 11.0);
                    painter.circle_filled(sa, 3.6, col);
                }
            }
            FormTool::Crease => {}
        }
    }

    fn paint_marquee(&self, ctx: &egui::Context, work_viewport: Rect, theme: &crate::theme::Theme) {
        let Some((a, b)) = self.marquee else { return };
        if a.distance(b) < DRAG_THRESHOLD_PX {
            return;
        }
        let mut painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("form-marquee-overlay"),
        ));
        painter.set_clip_rect(work_viewport);
        let rect = Rect::from_two_pos(a, b);
        painter.rect_filled(rect, 3.0, theme.with_alpha(theme.accent, 34));
        painter.rect_stroke(
            rect,
            3.0,
            Stroke::new(1.2, theme.with_alpha(theme.accent, 220)),
            egui::StrokeKind::Inside,
        );
    }

    fn paint_hint_pill(
        &self,
        ctx: &egui::Context,
        work_viewport: Rect,
        theme: &crate::theme::Theme,
    ) {
        let status = format!(
            "Form · {} · {} · {} sel",
            self.sel_mode.short_label(),
            self.tool.short_label(),
            self.selection_count(),
        );
        let keys = "1/2/3 Sel · G/S/R Transform · E Extrude · C Crease · Esc Clear/Exit";
        let full = format!("{status}   |   {keys}");

        let mut painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("form-hint-pill"),
        ));
        painter.set_clip_rect(work_viewport);
        let font = egui::FontId::proportional(11.5);
        let galley = painter.layout_no_wrap(full, font, theme.color(theme.text));
        let pad = EVec2::new(14.0, 6.0);
        let size = galley.size() + pad * 2.0;
        let center = Pos2::new(work_viewport.center().x, work_viewport.top() + 20.0);
        let pill = Rect::from_center_size(center, size);
        if pill.width() > work_viewport.width() - 24.0 {
            return;
        }
        painter.rect_filled(pill, pill.height() * 0.5, theme.with_alpha(theme.dock, 228));
        painter.rect_stroke(
            pill,
            pill.height() * 0.5,
            Stroke::new(1.0, theme.with_alpha(theme.dock_border, 220)),
            egui::StrokeKind::Inside,
        );
        painter.galley(pill.min + pad, galley, theme.color(theme.text));
    }

    fn paint_drag_hud(
        &self,
        ctx: &egui::Context,
        work_viewport: Rect,
        theme: &crate::theme::Theme,
    ) {
        let Some(drag) = &self.drag else { return };
        let Some(pointer) = ctx.pointer_latest_pos() else { return };

        let (text, accent_col) = match drag {
            FormDrag::Grab { moved, current_delta, axis_lock, .. } => {
                if !*moved {
                    return;
                }
                match axis_lock {
                    Some(axis) => {
                        let v = current_delta[axis_index(*axis)];
                        (format!("{}  {:+.1} mm", axis.label(), v), axis.color(theme))
                    }
                    None => (
                        format!(
                            "ΔX {:+.1}  ΔY {:+.1}  ΔZ {:+.1} mm",
                            current_delta[0], current_delta[1], current_delta[2]
                        ),
                        theme.color(theme.accent),
                    ),
                }
            }
            FormDrag::Scale { moved, current_factor, .. } => {
                if !*moved {
                    return;
                }
                (format!("Scale  {current_factor:.2}×"), theme.color(theme.accent))
            }
            FormDrag::Rotate { moved, accum_angle_rad, axis_lock, .. } => {
                if !*moved {
                    return;
                }
                let deg = accum_angle_rad.to_degrees();
                match axis_lock {
                    Some(axis) => {
                        (format!("Rotate {}  {deg:+.1}°", axis.label()), axis.color(theme))
                    }
                    None => (format!("Rotate  {deg:+.1}°"), theme.color(theme.accent)),
                }
            }
            FormDrag::Extrude { moved, current_distance, .. } => {
                if !*moved {
                    return;
                }
                (format!("Extrude  {current_distance:+.1} mm"), Color32::from_rgb(34, 211, 238))
            }
        };

        let mut painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Tooltip,
            egui::Id::new("form-drag-hud"),
        ));
        painter.set_clip_rect(work_viewport);
        let font = egui::FontId::monospace(11.5);
        let galley = painter.layout_no_wrap(text, font, theme.color(theme.text));
        let pad = EVec2::new(10.0, 5.0);
        let size = galley.size() + pad * 2.0;
        let desired_min = Pos2::new(pointer.x + 16.0, pointer.y - size.y - 12.0);
        let clamped_min = Pos2::new(
            desired_min.x.clamp(
                work_viewport.left() + 8.0,
                (work_viewport.right() - size.x - 8.0).max(work_viewport.left() + 8.0),
            ),
            desired_min.y.clamp(
                work_viewport.top() + 8.0,
                (work_viewport.bottom() - size.y - 8.0).max(work_viewport.top() + 8.0),
            ),
        );
        let rect = Rect::from_min_size(clamped_min, size);
        painter.rect_filled(rect, 6.0, theme.with_alpha(theme.popup, 240));
        painter.rect_stroke(rect, 6.0, Stroke::new(1.2, accent_col), egui::StrokeKind::Inside);
        painter.galley(rect.min + pad, galley, theme.color(theme.text));
    }
}

// -------------------------------------------------------------------------
// Pure math & drawing helpers
// -------------------------------------------------------------------------

fn canonical_edge(a: usize, b: usize) -> [usize; 2] {
    if a <= b { [a, b] } else { [b, a] }
}

fn axis_index(axis: AxisLock) -> usize {
    match axis {
        AxisLock::X => 0,
        AxisLock::Y => 1,
        AxisLock::Z => 2,
    }
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize3(a: [f64; 3]) -> Option<[f64; 3]> {
    let len = dot3(a, a).sqrt();
    (len > 1.0e-9).then_some([a[0] / len, a[1] / len, a[2] / len])
}

/// Distance from `p` to segment `a..b` plus parameter `t` in `[0, 1]`.
fn seg_dist_param(p: Pos2, a: Pos2, b: Pos2) -> (f32, f32) {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq <= 1.0e-6 {
        return (p.distance(a), 0.0);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a + ab * t;
    (proj.distance(p), t)
}

/// Soft-selection heatmap: warm yellow (`w -> 0.0`) through orange (`0.5`) to
/// red (`w -> 1.0`).
fn soft_heatmap_color(weight: f64) -> Color32 {
    let w = weight.clamp(0.0, 1.0) as f32;
    let yellow = Color32::from_rgb(250, 204, 21);
    let orange = Color32::from_rgb(249, 115, 22);
    let red = Color32::from_rgb(239, 68, 68);
    if w < 0.5 {
        yellow.lerp_to_gamma(orange, w * 2.0)
    } else {
        orange.lerp_to_gamma(red, (w - 0.5) * 2.0)
    }
}

fn paint_filled_polygon(painter: &egui::Painter, pts: &[Pos2], fill: Color32) {
    if pts.len() < 3 {
        return;
    }
    let mut mesh = egui::Mesh::default();
    for (i, &p) in pts.iter().enumerate() {
        mesh.colored_vertex(p, fill);
        if i >= 2 {
            mesh.add_triangle(0, i as u32 - 1, i as u32);
        }
    }
    painter.add(egui::Shape::mesh(mesh));
}

fn paint_arrow(
    painter: &egui::Painter,
    from: Pos2,
    to: Pos2,
    color: Color32,
    width: f32,
    head_len: f32,
) {
    let delta = to - from;
    let len = delta.length();
    if len < 2.0 {
        return;
    }
    let dir = delta / len;
    let perp = EVec2::new(-dir.y, dir.x);
    let base = to - dir * head_len.min(len * 0.45);
    painter.line_segment([from, base], Stroke::new(width, color));
    let half_w = head_len * 0.42;
    let tri = [to, base + perp * half_w, base - perp * half_w];
    paint_filled_polygon(painter, &tri, color);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn test_camera() -> Camera {
        let mut cam = Camera::default();
        cam.target = Vec3::ZERO;
        cam.distance = 140.0;
        cam
    }

    fn test_viewport() -> Rect {
        Rect::from_min_size(Pos2::ZERO, EVec2::new(800.0, 600.0))
    }

    fn test_proj() -> FormProj {
        FormProj::new(test_viewport(), &test_camera(), [0.0, 0.0])
    }

    fn box_values(spans: usize, symmetry: &str) -> serde_json::Value {
        json!({
            "primitive": "box",
            "width": 40.0,
            "depth": 40.0,
            "height": 40.0,
            "spansU": spans as f64,
            "spansV": spans as f64,
            "spansW": spans as f64,
            "symmetry": symmetry,
        })
    }

    #[test]
    fn sync_loads_primitive_and_preserves_active_drag() {
        let mut gui = FormGui::default();
        let vals = box_values(2, "none");
        gui.sync("form1", &vals);
        assert_eq!(gui.active_node.as_deref(), Some("form1"));
        assert!(!gui.cage.points.is_empty());
        assert!(!gui.cage.faces.is_empty());

        // Select vertex 0 and start a drag.
        let proj = test_proj();
        gui.select_vertex(0, false);
        let (p0_screen, _) = proj.project(gui.cage.points[0]).expect("p0 projects");
        gui.start_grab_drag(p0_screen, &proj, Some(AxisLock::X), false);
        gui.update_drag(p0_screen + EVec2::new(25.0, 0.0), &proj);
        let moved_pos = gui.cage.points[0];

        // Calling sync during an active drag must not clobber drag state or points.
        let other_vals = box_values(1, "none");
        gui.sync("form1", &other_vals);
        assert!(gui.drag.is_some(), "active drag must survive sync");
        assert_eq!(gui.cage.points[0], moved_pos);

        // Finishing drag emits SetCage; syncing back our own cage preserves selection!
        let action = gui.finish_drag().expect("drag commit must return SetCage");
        let FormEditAction::SetCage(cage_json) = action else {
            panic!("expected SetCage");
        };
        let mut updated = vals.clone();
        updated["cage"] = cage_json;
        gui.sync("form1", &updated);
        assert!(gui.selected_verts.contains(&0), "own commit bounce-back must keep selection");

        // Switching to a different node resets selection and reloads.
        gui.sync("form2", &other_vals);
        assert_eq!(gui.active_node.as_deref(), Some("form2"));
        assert!(gui.selected_verts.is_empty());
        assert_eq!(gui.cage.points.len(), 8);
    }

    #[test]
    fn vertex_edge_face_selection_and_edge_loop() {
        let mut gui = FormGui::default();
        gui.sync("form1", &box_values(2, "none"));
        let proj = test_proj();

        // Vertex selection: find the front-most projected vertex and click it.
        let (front_vid, front_pos, _) = gui
            .cage
            .points
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| proj.project(p).map(|(s, d)| (i, s, d)))
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .expect("front vertex");
        let picked = gui.pick_vertex(front_pos, &proj);
        assert_eq!(picked, Some(front_vid));
        gui.select_vertex(front_vid, false);
        assert_eq!(gui.selected_verts.len(), 1);

        // Marquee box selection covering the whole viewport selects every vertex.
        gui.apply_marquee_selection(test_viewport(), &proj, false);
        assert_eq!(gui.selected_verts.len(), gui.cage.points.len());

        // Edge selection & edge loop (pick an equatorial valence-4 ring edge at z = 0).
        gui.set_sel_mode(FormSelMode::Edge);
        assert!(gui.selected_verts.is_empty(), "switching mode clears previous selection");
        let seed_edge = gui
            .cage
            .edges()
            .into_iter()
            .find(|&[a, b]| {
                gui.cage.points[a][2].abs() < 1.0e-3 && gui.cage.points[b][2].abs() < 1.0e-3
            })
            .expect("equator edge at z=0");
        gui.select_edge(seed_edge, false);
        assert_eq!(gui.selected_edges.len(), 1);
        gui.select_edge_loop_from(seed_edge, false);
        assert_eq!(
            gui.selected_edges.len(),
            8,
            "equator edge loop on 2x2x2 box should select all 8 ring edges",
        );

        // Face selection via exact ray hit at viewport center (looking at origin).
        gui.set_sel_mode(FormSelMode::Face);
        let center_face = gui.pick_face(test_viewport().center(), &proj);
        assert!(center_face.is_some(), "center ray must hit a cage face");
        let fi = center_face.unwrap();
        gui.select_face(fi, false);
        assert!(gui.selected_faces.contains(&fi));
        // Shift-click toggles face off.
        gui.select_face(fi, true);
        assert!(gui.selected_faces.is_empty());
    }

    #[test]
    fn grab_with_soft_selection_and_mirror_x_symmetry() {
        let mut gui = FormGui::default();
        gui.sync("form1", &box_values(2, "mirror_x"));
        gui.soft_select = true;
        gui.soft_radius = 25.0;
        gui.soft_falloff = SoftFalloff::Smooth;

        // Pick a vertex strictly on the +X side (x > 15, y > 15, z > 15).
        let pos_vid = gui
            .cage
            .points
            .iter()
            .position(|p| p[0] > 15.0 && p[1] > 15.0 && p[2] > 15.0)
            .expect("+X corner");
        let neg_vid = gui
            .cage
            .points
            .iter()
            .position(|p| p[0] < -15.0 && p[1] > 15.0 && p[2] > 15.0)
            .expect("-X mirror partner");
        let neighbor_vid = gui
            .cage
            .points
            .iter()
            .enumerate()
            .filter(|&(i, p)| i != pos_vid && p[0] > 15.0)
            .min_by(|a, b| {
                let da = sub3(*a.1, gui.cage.points[pos_vid]);
                let db = sub3(*b.1, gui.cage.points[pos_vid]);
                dot3(da, da).total_cmp(&dot3(db, db))
            })
            .map(|(i, _)| i)
            .expect("nearby +X neighbor");

        let before = gui.cage.points.clone();
        gui.select_vertex(pos_vid, false);
        let weights = gui.compute_soft_weights(&[pos_vid]);
        assert!(
            weights.get(&neighbor_vid).copied().unwrap_or(0.0) > 0.0,
            "soft selection should include neighbor within radius 25mm"
        );
        gui.cage.apply_translation(&before, &weights, [10.0, 0.0, 0.0]);
        let action = gui.commit_cage().expect("commit returns SetCage");
        let FormEditAction::SetCage(cage_json) = action else {
            panic!("expected SetCage");
        };

        // Primary vertex moved +10mm along X.
        assert!((gui.cage.points[pos_vid][0] - (before[pos_vid][0] + 10.0)).abs() < 1.0e-5);
        // Neighbor moved partially due to soft falloff.
        let nb_dx = gui.cage.points[neighbor_vid][0] - before[neighbor_vid][0];
        assert!(nb_dx > 0.1 && nb_dx < 9.9, "expected partial soft shift, got {nb_dx}");
        // Mirror X partner moved symmetrically by -10mm along X!
        assert!((gui.cage.points[neg_vid][0] - (before[neg_vid][0] - 10.0)).abs() < 1.0e-5);

        // Round-trips cleanly back through build_base_cage_from_values.
        let mut node_vals = box_values(2, "mirror_x");
        node_vals["cage"] = cage_json;
        let (reloaded, _) = build_base_cage_from_values(&node_vals, &[]).expect("reloads");
        assert!((reloaded.points[pos_vid][0] - gui.cage.points[pos_vid][0]).abs() < 1.0e-6);
    }

    #[test]
    fn scale_and_rotate_transforms() {
        let mut gui = FormGui::default();
        gui.sync("form1", &box_values(1, "none"));
        gui.soft_select = false;
        gui.set_sel_mode(FormSelMode::Face);

        // Select the top (+Z) face.
        let top_fi = (0..gui.cage.faces.len())
            .find(|&fi| gui.cage.face_normal(fi).is_some_and(|n| n[2] > 0.9))
            .expect("top face");
        gui.select_face(top_fi, false);
        let seeds = gui.active_seed_vertices();
        let centroid = gui.cage.selection_centroid(&seeds).expect("centroid");
        let weights = gui.compute_soft_weights(&seeds);
        let base_pts = gui.cage.points.clone();

        // Scale by 1.5x around centroid.
        gui.cage.apply_scale(&base_pts, &weights, centroid, 1.5);
        for &vid in &seeds {
            let before_dx = base_pts[vid][0] - centroid[0];
            let after_dx = gui.cage.points[vid][0] - centroid[0];
            assert!((after_dx - before_dx * 1.5).abs() < 1.0e-5);
        }

        // Rotate +90 deg around Z about centroid from base_pts.
        gui.cage.apply_rotation(
            &base_pts,
            &weights,
            centroid,
            [0.0, 0.0, 1.0],
            std::f64::consts::FRAC_PI_2,
        );
        for &vid in &seeds {
            let rx = base_pts[vid][0] - centroid[0];
            let ry = base_pts[vid][1] - centroid[1];
            let expected_x = centroid[0] - ry;
            let expected_y = centroid[1] + rx;
            assert!((gui.cage.points[vid][0] - expected_x).abs() < 1.0e-5);
            assert!((gui.cage.points[vid][1] - expected_y).abs() < 1.0e-5);
        }
    }

    #[test]
    fn extrude_faces_updates_topology_and_selects_new_cap() {
        let mut gui = FormGui::default();
        gui.sync("form1", &box_values(1, "none"));
        let verts_before = gui.cage.points.len();
        let faces_before = gui.cage.faces.len();

        gui.set_sel_mode(FormSelMode::Face);
        let top_fi = (0..gui.cage.faces.len())
            .find(|&fi| gui.cage.face_normal(fi).is_some_and(|n| n[2] > 0.9))
            .expect("top face");
        let old_center = gui.cage.face_center(top_fi).expect("center");
        gui.select_face(top_fi, false);

        let action = gui.extrude_selected_faces(12.0).expect("extrude emits SetCage");
        assert!(matches!(action, FormEditAction::SetCage(_)));
        assert!(gui.cage.points.len() > verts_before);
        assert!(gui.cage.faces.len() > faces_before);
        assert_eq!(gui.selected_faces.len(), 1);
        let new_cap = *gui.selected_faces.iter().next().unwrap();
        let new_center = gui.cage.face_center(new_cap).expect("new cap center");
        assert!(
            (new_center[2] - (old_center[2] + 12.0)).abs() < 1.0e-4,
            "extruded cap must advance by 12mm along +Z: old={old_center:?} new={new_center:?}"
        );
    }

    #[test]
    fn crease_uncrease_subdivide_and_escape_lifecycle() {
        let mut gui = FormGui::default();
        gui.sync("form1", &box_values(1, "none"));
        gui.set_sel_mode(FormSelMode::Edge);
        let edge = gui.cage.edges()[0];
        gui.select_edge(edge, false);

        // Apply crease.
        let act = gui.apply_crease(6.5).expect("crease emits SetCage");
        assert!(matches!(act, FormEditAction::SetCage(_)));
        assert!((gui.cage.edge_sharpness(edge) - 6.5).abs() < 1.0e-6);

        // Uncrease.
        let act = gui.apply_crease(0.0).expect("uncrease emits SetCage");
        assert!(matches!(act, FormEditAction::SetCage(_)));
        assert_eq!(gui.cage.edge_sharpness(edge), 0.0);

        // Boundary edges of selected face can also be creased directly.
        gui.set_sel_mode(FormSelMode::Face);
        gui.select_face(0, false);
        let face_edges = gui.selected_target_edges();
        assert_eq!(face_edges.len(), 4);
        assert!(gui.apply_crease(4.0).is_some());
        assert_eq!(gui.cage.creases.len(), 4);

        // Subdivide quadruples quad face count (6 -> 24).
        let faces_before = gui.cage.faces.len();
        let sub_act = gui.subdivide_cage().expect("subdivide emits SetCage");
        assert!(matches!(sub_act, FormEditAction::SetCage(_)));
        assert_eq!(gui.cage.faces.len(), faces_before * 4);
        assert!(gui.selected_faces.is_empty());

        // Escape clears selection first, then exits on empty selection.
        gui.set_sel_mode(FormSelMode::Vertex);
        gui.select_vertex(0, false);
        assert_eq!(gui.handle_escape(), None);
        assert!(gui.selected_verts.is_empty());
        assert_eq!(gui.handle_escape(), Some(FormEditAction::Exit));
    }

    #[test]
    fn grab_gizmo_axis_drag_and_palette_reset_in_egui_frames() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let viewport = test_viewport();
        let cam = test_camera();
        let proj = FormProj::new(viewport, &cam, [0.0, 0.0]);

        let mut gui = FormGui::default();
        gui.sync("form1", &box_values(1, "none"));
        gui.soft_select = false;
        gui.select_vertex(0, false);
        let before = gui.cage.points[0];

        // Compute the X-axis gizmo arrow midpoint in screen space.
        let mm_px = proj.mm_per_px(before).expect("mm_px");
        let mid_world = add3(before, scale3(AxisLock::X.dir(), mm_px * GIZMO_ARROW_LEN_PX * 0.6));
        let (x_mid, _) = proj.project(mid_world).expect("x arrow projects");
        let tip_world = add3(before, scale3(AxisLock::X.dir(), mm_px * GIZMO_ARROW_LEN_PX * 1.1));
        let (x_drag_to, _) = proj.project(tip_world).expect("x drag target projects");

        let run_frame = |gui: &mut FormGui, events: Vec<egui::Event>| -> Option<FormEditAction> {
            let mut action = None;
            let raw = egui::RawInput { screen_rect: Some(viewport), events, ..Default::default() };
            let mut frame = ctx.run_ui(raw, |ui| {
                action = gui.show(ui.ctx(), viewport, viewport, &cam, [0.0, 0.0], &[]);
            });
            frame.textures_delta.clear();
            action
        };

        // Press on X arrow, drag along X, release -> commits X-only translation.
        let _ = run_frame(
            &mut gui,
            vec![
                egui::Event::PointerMoved(x_mid),
                egui::Event::PointerButton {
                    pos: x_mid,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        assert!(gui.drag.is_some(), "pressing X gizmo arrow must start Grab drag");

        let _ = run_frame(&mut gui, vec![egui::Event::PointerMoved(x_drag_to)]);
        let commit = run_frame(
            &mut gui,
            vec![
                egui::Event::PointerMoved(x_drag_to),
                egui::Event::PointerButton {
                    pos: x_drag_to,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        assert!(matches!(commit, Some(FormEditAction::SetCage(_))));
        let after = gui.cage.points[0];
        assert!((after[0] - before[0]).abs() > 1.0, "vertex must move along X");
        assert!((after[1] - before[1]).abs() < 1.0e-5, "Y must stay locked");
        assert!((after[2] - before[2]).abs() < 1.0e-5, "Z must stay locked");

        // Verify heatmap gradient endpoints.
        assert_eq!(soft_heatmap_color(0.0), Color32::from_rgb(250, 204, 21));
        assert_eq!(soft_heatmap_color(1.0), Color32::from_rgb(239, 68, 68));
    }

    #[test]
    fn palette_reset_and_selection_preview_and_blockers() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let viewport = test_viewport();
        let cam = test_camera();
        let mut gui = FormGui::default();
        gui.sync("form1", &box_values(1, "none"));
        gui.select_vertex(0, false);

        // Selection preview outside edit mode paints cleanly without panicking.
        let mut preview_frame = ctx.run_ui(
            egui::RawInput { screen_rect: Some(viewport), ..Default::default() },
            |ui| {
                gui.show_selection_preview(ui.ctx(), viewport, viewport, &cam, [0.0, 0.0]);
            },
        );
        preview_frame.textures_delta.clear();

        // Blocker prevents primary press from clearing/starting marquee over blocked area.
        let blocked = [viewport];
        let mut blocked_frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(viewport),
                events: vec![
                    egui::Event::PointerMoved(viewport.center()),
                    egui::Event::PointerButton {
                        pos: viewport.center(),
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                let _ = gui.show(ui.ctx(), viewport, viewport, &cam, [0.0, 0.0], &blocked);
            },
        );
        blocked_frame.textures_delta.clear();
        assert!(gui.marquee.is_none(), "click over blocker must not start marquee");
        assert!(gui.selected_verts.contains(&0));

        // Clicking "Reset to Primitive" in show_palette emits FormEditAction::ResetCage.
        let panel_rect = Rect::from_min_size(Pos2::ZERO, EVec2::new(260.0, 500.0));
        let mut reset_center = Pos2::ZERO;
        let run_palette = |gui: &mut FormGui, events: Vec<egui::Event>, reset_center: &mut Pos2| {
            let mut action = None;
            let mut frame = ctx.run_ui(
                egui::RawInput { screen_rect: Some(panel_rect), events, ..Default::default() },
                |ui| {
                    ui.set_width(240.0);
                    action = gui.show_palette(ui);
                    let bottom = ui.min_rect().bottom();
                    *reset_center = Pos2::new(120.0, bottom - 14.0);
                },
            );
            frame.textures_delta.clear();
            action
        };

        let _ = run_palette(&mut gui, vec![], &mut reset_center);
        let reset_act = run_palette(
            &mut gui,
            vec![
                egui::Event::PointerMoved(reset_center),
                egui::Event::PointerButton {
                    pos: reset_center,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::PointerButton {
                    pos: reset_center,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            &mut reset_center,
        );
        assert_eq!(reset_act, Some(FormEditAction::ResetCage));
        assert!(gui.selected_verts.is_empty());
    }
}
