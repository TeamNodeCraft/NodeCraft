//! First-pass sketch editor GUI. The sketch plane is world XY at Z = 0; the
//! upstream SolidCraft sketch crate owns points, curves, constraints and solving.
//! This module owns only the viewport interaction and projection.

use std::collections::HashSet;

use crate::hover::HoverMap;
use crate::ui_shape;
use egui::{Pos2, Rect, Stroke, Vec2 as EVec2};
use nodecraft_dock::{DockItem, DockMetrics, paint_background};
use nodecraft_engine::sketch::{
    ConstraintKind, CurveKind, Sketch, SolveReport, Vec2, solve, trim_curve,
};
use solidcore_record::Vec3;
use solidcraft_viewport::Camera;

#[derive(Clone, Copy, PartialEq, Eq)]
enum RectMode {
    Corner,
    Center,
    ThreePoint,
}

impl RectMode {
    const ALL: [Self; 3] = [Self::Corner, Self::Center, Self::ThreePoint];
    fn label(self) -> &'static str {
        match self {
            Self::Corner => "Corner",
            Self::Center => "Center",
            Self::ThreePoint => "3-Point",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CircleMode {
    Center,
    TwoPoint,
    ThreePoint,
}

impl CircleMode {
    const ALL: [Self; 3] = [Self::Center, Self::TwoPoint, Self::ThreePoint];
    fn label(self) -> &'static str {
        match self {
            Self::Center => "Center",
            Self::TwoPoint => "2-Point",
            Self::ThreePoint => "3-Point",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArcMode {
    ThreePoint,
    CenterStartEnd,
}

impl ArcMode {
    const ALL: [Self; 2] = [Self::ThreePoint, Self::CenterStartEnd];
    fn label(self) -> &'static str {
        match self {
            Self::ThreePoint => "3-Point",
            Self::CenterStartEnd => "Center",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tool {
    Select,
    Line,
    Rectangle,
    Circle,
    Arc,
    Polyline,
    Ellipse,
    Polygon,
    Fillet,
    Trim,
}

impl Tool {
    const TOOLS: [Self; 10] = [
        Self::Select,
        Self::Line,
        Self::Rectangle,
        Self::Circle,
        Self::Arc,
        Self::Polyline,
        Self::Ellipse,
        Self::Polygon,
        Self::Fillet,
        Self::Trim,
    ];

    fn icon(self) -> (&'static str, &'static [u8]) {
        match self {
            Self::Select => {
                ("select", include_bytes!("../../../../vendor/iconify-design/sketch/select.svg"))
            }
            Self::Line => {
                ("line", include_bytes!("../../../../vendor/iconify-design/sketch/line.svg"))
            }
            Self::Rectangle => (
                "rectangle",
                include_bytes!("../../../../vendor/iconify-design/sketch/rectangle.svg"),
            ),
            Self::Circle => {
                ("circle", include_bytes!("../../../../vendor/iconify-design/sketch/circle.svg"))
            }
            Self::Arc => {
                ("arc", include_bytes!("../../../../vendor/iconify-design/sketch/arc.svg"))
            }
            Self::Polyline => (
                "polyline",
                include_bytes!("../../../../vendor/iconify-design/sketch/polyline.svg"),
            ),
            Self::Ellipse => {
                ("ellipse", include_bytes!("../../../../vendor/iconify-design/sketch/ellipse.svg"))
            }
            Self::Polygon => {
                ("polygon", include_bytes!("../../../../vendor/iconify-design/sketch/polygon.svg"))
            }
            Self::Fillet => {
                ("fillet", include_bytes!("../../../../vendor/iconify-design/sketch/fillet.svg"))
            }
            Self::Trim => {
                ("trim", include_bytes!("../../../../vendor/iconify-design/sketch/trim.svg"))
            }
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Select => "Select",
            Self::Line => "Line",
            Self::Rectangle => "Rectangle",
            Self::Circle => "Circle",
            Self::Arc => "Arc",
            Self::Polyline => "Polyline",
            Self::Ellipse => "Ellipse",
            Self::Polygon => "Polygon",
            Self::Fillet => "Fillet",
            Self::Trim => "Trim",
        }
    }

    fn has_options(self) -> bool {
        matches!(
            self,
            Self::Rectangle
                | Self::Circle
                | Self::Arc
                | Self::Polyline
                | Self::Ellipse
                | Self::Polygon
                | Self::Fillet
                | Self::Trim
        )
    }

    fn uses_drag(self, rect_mode: RectMode, circle_mode: CircleMode) -> bool {
        match self {
            Self::Line | Self::Polygon => true,
            Self::Rectangle => matches!(rect_mode, RectMode::Corner | RectMode::Center),
            Self::Circle => matches!(circle_mode, CircleMode::Center | CircleMode::TwoPoint),
            _ => false,
        }
    }
}

/// Additional gap above the horizontal constraints dock.
///
/// The 3D interaction rect is already inset from the workspace by the panel
/// margin, so this stays zero unless the viewport inset policy changes. This is
/// the single place to adjust that gap.
const CONSTRAINT_DOCK_TOP_GAP: f32 = 0.0;

struct SketchDockLayout {
    tools: Rect,
    constraints: Rect,
}

fn sketch_dock_layout(
    interaction: Rect,
    tool_height: f32,
    constraint_rows: usize,
) -> SketchDockLayout {
    let metrics = DockMetrics::DEFAULT;
    let edge = metrics.edge_offset;
    let tool_top = (interaction.center().y - tool_height * 0.5).clamp(
        interaction.top() + edge,
        (interaction.bottom() - tool_height - edge).max(interaction.top() + edge),
    );
    let tools = Rect::from_min_size(
        Pos2::new(interaction.left(), tool_top),
        EVec2::new(metrics.width, tool_height),
    );

    let constraint_metrics = metrics.with_orientation(nodecraft_dock::DockOrientation::Horizontal);
    let constraint_size = constraint_metrics.dock_size(constraint_rows);
    let constraint_x = (interaction.center().x - constraint_size.x * 0.5).clamp(
        interaction.left(),
        (interaction.right() - constraint_size.x).max(interaction.left()),
    );
    let constraints = Rect::from_min_size(
        Pos2::new(constraint_x, interaction.top() + CONSTRAINT_DOCK_TOP_GAP),
        constraint_size,
    );
    SketchDockLayout { tools, constraints }
}

struct Constraint {
    label: &'static str,
    icon_name: &'static str,
    icon: &'static [u8],
}

const CONSTRAINTS: [Constraint; 12] = [
    Constraint {
        label: "Horizontal",
        icon_name: "horizontal",
        icon: include_bytes!("../../../../vendor/iconify-design/constraints/horizontal.svg"),
    },
    Constraint {
        label: "Vertical",
        icon_name: "vertical",
        icon: include_bytes!("../../../../vendor/iconify-design/constraints/vertical.svg"),
    },
    Constraint {
        label: "Coincident",
        icon_name: "coincident",
        icon: include_bytes!("../../../../vendor/iconify-design/constraints/coincident.svg"),
    },
    Constraint {
        label: "Equal",
        icon_name: "equal",
        icon: include_bytes!("../../../../vendor/iconify-design/constraints/equal.svg"),
    },
    Constraint {
        label: "Parallel",
        icon_name: "parallel",
        icon: include_bytes!("../../../../vendor/iconify-design/constraints/parallel.svg"),
    },
    Constraint {
        label: "Perpendicular",
        icon_name: "perpendicular",
        icon: include_bytes!("../../../../vendor/iconify-design/constraints/perpendicular.svg"),
    },
    Constraint {
        label: "Tangent",
        icon_name: "tangent",
        icon: include_bytes!("../../../../vendor/iconify-design/constraints/tangent.svg"),
    },
    Constraint {
        label: "Concentric",
        icon_name: "concentric",
        icon: include_bytes!("../../../../vendor/iconify-design/constraints/concentric.svg"),
    },
    Constraint {
        label: "Collinear",
        icon_name: "collinear",
        icon: include_bytes!("../../../../vendor/iconify-design/constraints/collinear.svg"),
    },
    Constraint {
        label: "Length",
        icon_name: "length",
        icon: include_bytes!("../../../../vendor/iconify-design/constraints/length.svg"),
    },
    Constraint {
        label: "Radius",
        icon_name: "radius",
        icon: include_bytes!("../../../../vendor/iconify-design/constraints/radius.svg"),
    },
    Constraint {
        label: "Fix",
        icon_name: "fix",
        icon: include_bytes!("../../../../vendor/iconify-design/constraints/fix.svg"),
    },
];

struct Draft {
    tool: Tool,
    start: Vec2,
    current: Vec2,
}

enum SketchDragKind {
    MovePoints(Vec<(usize, Vec2)>),
    ResizeCircle { curve: usize, center: Vec2, start_radius: f64 },
    ResizeArc { a: usize, b: usize, center: Vec2, dir_a: Vec2, dir_b: Vec2, start_radius: f64 },
    ResizeEllipse { curve: usize, center: Vec2, minor_axis: Vec2, start_radius: f64 },
}

struct SketchDrag {
    start: Vec2,
    start_screen: Pos2,
    moved: bool,
    kind: SketchDragKind,
}

struct ThreePointArc {
    center: Vec2,
    start: Vec2,
    end: Vec2,
}

impl ThreePointArc {
    fn sample(&self, segments: usize) -> Vec<Vec2> {
        let start_angle = (self.start.y - self.center.y).atan2(self.start.x - self.center.x);
        let end_angle = (self.end.y - self.center.y).atan2(self.end.x - self.center.x);
        let mut sweep = end_angle - start_angle;
        while sweep < 0.0 {
            sweep += std::f64::consts::TAU;
        }
        let radius = self.center.dist(self.start);
        (0..=segments)
            .map(|index| {
                let angle = start_angle + sweep * index as f64 / segments as f64;
                self.center + Vec2::new(radius * angle.cos(), radius * angle.sin())
            })
            .collect()
    }
}

fn arc_through_three_points(start: Vec2, end: Vec2, through: Vec2) -> Option<ThreePointArc> {
    let d = 2.0
        * (start.x * (end.y - through.y)
            + end.x * (through.y - start.y)
            + through.x * (start.y - end.y));
    if d.abs() <= 1.0e-9 {
        return None;
    }
    let start_sq = start.x * start.x + start.y * start.y;
    let end_sq = end.x * end.x + end.y * end.y;
    let through_sq = through.x * through.x + through.y * through.y;
    let center = Vec2::new(
        (start_sq * (end.y - through.y)
            + end_sq * (through.y - start.y)
            + through_sq * (start.y - end.y))
            / d,
        (start_sq * (through.x - end.x)
            + end_sq * (start.x - through.x)
            + through_sq * (end.x - start.x))
            / d,
    );
    let radius = center.dist(start);
    if !(radius.is_finite() && radius > 1.0e-9) {
        return None;
    }
    let start_angle = (start.y - center.y).atan2(start.x - center.x);
    let end_angle = (end.y - center.y).atan2(end.x - center.x);
    let through_angle = (through.y - center.y).atan2(through.x - center.x);
    let ccw = |from: f64, to: f64| {
        let mut delta = to - from;
        while delta < 0.0 {
            delta += std::f64::consts::TAU;
        }
        delta
    };
    // Sketch arcs are counter-clockwise. Order the endpoints so the third
    // point lies on the CCW sweep from start to end.
    if ccw(start_angle, through_angle) < ccw(start_angle, end_angle) {
        Some(ThreePointArc { center, start, end })
    } else {
        Some(ThreePointArc { center, start: end, end: start })
    }
}

struct ArcDraft {
    start: Vec2,
    end: Option<Vec2>,
    current: Vec2,
}

#[derive(Clone, Debug)]
struct MultiClickDraft {
    points: Vec<Vec2>,
    current: Vec2,
}

pub struct SketchGui {
    tool: Tool,
    rect_mode: RectMode,
    circle_mode: CircleMode,
    arc_mode: ArcMode,
    polygon_sides: usize,
    active_node: Option<String>,
    sketch: Sketch,
    /// Last sketch snapshot synced with the document node, so per-frame `sync`
    /// only reloads on external changes (undo/redo or switching nodes) and
    /// never clobbers an in-progress drag or selection.
    synced_sketch: Sketch,
    draft: Option<Draft>,
    arc_draft: Option<ArcDraft>,
    multi_draft: Option<MultiClickDraft>,
    selected_point: Option<usize>,
    selected_curves: HashSet<usize>,
    drag: Option<SketchDrag>,
    /// Line type for new curves: 0 normal, 1 construction, 2 centerline, 3 infinite.
    draw_type: u8,
    clear_sketch_armed: bool,
    solve_report: Option<SolveReport>,
    fillet_radius: f64,
    dirty: bool,
    dock_measured_height: f32,
    plane: nodecraft_exact::DatumPlane,
}

impl Default for SketchGui {
    fn default() -> Self {
        Self {
            tool: Tool::Select,
            rect_mode: RectMode::Corner,
            circle_mode: CircleMode::Center,
            arc_mode: ArcMode::ThreePoint,
            polygon_sides: 6,
            active_node: None,
            sketch: Sketch::new(),
            synced_sketch: Sketch::new(),
            draft: None,
            arc_draft: None,
            multi_draft: None,
            selected_point: None,
            selected_curves: HashSet::new(),
            drag: None,
            draw_type: 0,
            clear_sketch_armed: false,
            solve_report: None,
            fillet_radius: 5.0,
            dirty: false,
            dock_measured_height: 0.0,
            plane: nodecraft_exact::DatumPlane::world("xy", 0.0).expect("world xy"),
        }
    }
}

impl SketchGui {
    /// Set the 3D construction plane this sketch overlay projects onto and
    /// unprojects pointer rays against. `None` resets to the world XY plane.
    pub fn set_plane(&mut self, plane: Option<nodecraft_exact::DatumPlane>) {
        self.plane =
            plane.unwrap_or_else(|| nodecraft_exact::DatumPlane::world("xy", 0.0).expect("xy"));
    }

    fn project(
        &self,
        viewport: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        point: Vec2,
    ) -> Option<Pos2> {
        project_on_plane(viewport, camera, lens_shift, self.plane, point)
    }

    fn unproject(
        &self,
        viewport: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        pointer: Pos2,
    ) -> Option<Vec2> {
        unproject_on_plane(viewport, camera, lens_shift, self.plane, pointer)
    }

    fn draw_polyline(
        &self,
        painter: &egui::Painter,
        viewport: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        points: &[Vec2],
        stroke: Stroke,
    ) {
        draw_polyline_on_plane(painter, viewport, camera, lens_shift, self.plane, points, stroke);
    }
    /// Load the sketch from the selected node when the selection changes or
    /// the document updates externally (for example Undo/Redo).
    pub fn sync(&mut self, node_id: &str, values: &serde_json::Value) {
        let loaded: Sketch = values
            .get("sketch")
            .and_then(|value| serde_json::from_value(value.clone()).ok())
            .unwrap_or_default();
        if self.active_node.as_deref() == Some(node_id)
            && (self.synced_sketch == loaded || self.sketch == loaded)
        {
            return;
        }
        self.active_node = Some(node_id.to_owned());
        self.synced_sketch = loaded.clone();
        self.sketch = loaded;
        self.draft = None;
        self.arc_draft = None;
        self.multi_draft = None;
        self.selected_point = None;
        self.selected_curves.clear();
        self.drag = None;
        self.clear_sketch_armed = false;
        self.solve_report = None;
        self.dirty = false;
    }

    fn add_three_point_arc(&mut self, start: Vec2, end: Vec2, through: Vec2) {
        let Some(arc) = arc_through_three_points(start, end, through) else { return };
        let first_new = self.sketch.curves.len();
        if self.sketch.add_arc(arc.center, arc.start, arc.end, [None; 3], None).is_err() {
            return;
        }
        self.style_curve(first_new);
        self.resolve();
        self.selected_curves.clear();
        self.dirty = true;
    }

    fn add_center_arc(&mut self, center: Vec2, start: Vec2, toward_end: Vec2) {
        let radius = center.dist(start);
        if radius <= 1.0e-6 {
            return;
        }
        let dir = toward_end - center;
        let Some(u) = dir.normalized() else { return };
        let end = center + u * radius;
        if start.dist(end) <= 1.0e-6 {
            return;
        }
        let first_new = self.sketch.curves.len();
        if self.sketch.add_arc(center, start, end, [None; 3], None).is_err() {
            return;
        }
        self.style_curve(first_new);
        self.resolve();
        self.selected_curves.clear();
        self.dirty = true;
    }

    fn add_three_point_circle(&mut self, a: Vec2, b: Vec2, c: Vec2) {
        let Some(arc) = arc_through_three_points(a, b, c) else { return };
        let radius = arc.center.dist(a);
        if radius <= 1.0e-6 {
            return;
        }
        let first_new = self.sketch.curves.len();
        if self.sketch.add_circle(arc.center, radius, None, None).is_err() {
            return;
        }
        self.style_curve(first_new);
        self.resolve();
        self.selected_curves.clear();
        self.dirty = true;
    }

    fn add_three_point_rect(&mut self, p0: Vec2, p1: Vec2, p2: Vec2) {
        let base = p1 - p0;
        let Some(u) = base.normalized() else { return };
        let perp = Vec2::new(-u.y, u.x);
        let height = (p2 - p1).dot(perp);
        if height.abs() <= 1.0e-6 {
            return;
        }
        let offset = perp * height;
        let corners = [p0, p1, p1 + offset, p0 + offset];
        let first_new = self.sketch.curves.len();
        let mut ids = Vec::with_capacity(4);
        for corner in corners {
            let Ok(id) = self.sketch.add_point(corner, None) else { return };
            ids.push(id);
        }
        for i in 0..4 {
            let _ = self.sketch.add_line_pts(ids[i], ids[(i + 1) % 4], None);
        }
        for idx in first_new..self.sketch.curves.len() {
            self.style_curve(idx);
        }
        self.resolve();
        self.selected_curves.clear();
        self.selected_point = None;
        self.dirty = true;
    }

    fn add_ellipse(&mut self, center: Vec2, major_end: Vec2, minor_pt: Vec2) {
        let major = major_end - center;
        let Some(u) = major.normalized() else { return };
        let perp = Vec2::new(-u.y, u.x);
        let minor_r = (minor_pt - center).dot(perp).abs();
        if major.length() <= 1.0e-6 || minor_r <= 1.0e-6 {
            return;
        }
        let first_new = self.sketch.curves.len();
        if self.sketch.add_ellipse(center, major_end, minor_r, None).is_err() {
            return;
        }
        self.style_curve(first_new);
        self.resolve();
        self.selected_curves.clear();
        self.selected_point = None;
        self.dirty = true;
    }

    fn finish_polyline(&mut self, close: bool) {
        let Some(draft) = self.multi_draft.take() else { return };
        if draft.points.len() < 2 {
            return;
        }
        let first_new = self.sketch.curves.len();
        let mut ids = Vec::with_capacity(draft.points.len());
        for pt in &draft.points {
            let Ok(id) = self.sketch.add_or_snap_point(*pt, 1.0e-4) else { return };
            ids.push(id);
        }
        for pair in ids.windows(2) {
            if pair[0] != pair[1] {
                let _ = self.sketch.add_line_pts(pair[0], pair[1], None);
            }
        }
        if close && ids.len() >= 3 && ids[0] != *ids.last().unwrap() {
            let _ = self.sketch.add_line_pts(*ids.last().unwrap(), ids[0], None);
        }
        for idx in first_new..self.sketch.curves.len() {
            self.style_curve(idx);
        }
        self.resolve();
        self.selected_curves.clear();
        self.selected_point = None;
        self.dirty = true;
    }

    fn apply_trim_at(&mut self, curve_idx: usize, click: Vec2) {
        if let Ok(true) = trim_curve(&mut self.sketch, curve_idx, click) {
            self.resolve();
            self.selected_curves.clear();
            self.selected_point = None;
            self.dirty = true;
        }
    }

    pub fn take_value(&mut self) -> Option<serde_json::Value> {
        if !self.dirty {
            return None;
        }
        self.dirty = false;
        self.synced_sketch = self.sketch.clone();
        serde_json::to_value(&self.sketch).ok()
    }

    /// Draw the sketch chrome and handle canvas input.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        viewport: Rect,
        interaction: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        blockers: &[Rect],
    ) -> Option<serde_json::Value> {
        if interaction.width() < 280.0 || interaction.height() < 220.0 {
            return None;
        }
        let theme = crate::theme::get();
        let mut palette_rects = blockers.to_vec();
        // The first rect is the whole workspace; interaction is the visible 3D
        // viewport after the node editor's width is subtracted.
        let metrics = DockMetrics::DEFAULT;
        let style = crate::app::tool_dock_style(&theme);
        let estimated_height = Tool::TOOLS.len() as f32 * metrics.row_size()
            + (Tool::TOOLS.len() as f32 - 1.0) * metrics.gap
            + metrics.padding * 2.0;
        let height = if self.dock_measured_height > 0.0 {
            self.dock_measured_height
        } else {
            estimated_height
        };
        let layout = sketch_dock_layout(interaction, height, CONSTRAINTS.len());
        let mut dock = layout.tools;
        let dock_content = egui::Area::new(egui::Id::new("sketch-tool-dock"))
            .order(egui::Order::Tooltip)
            .fixed_pos(dock.min + metrics.content_offset())
            .show(ctx, |ui| {
                ui.set_width(metrics.width);
                ui.spacing_mut().item_spacing = EVec2::ZERO;
                for (index, tool) in Tool::TOOLS.iter().enumerate() {
                    let active = self.tool == *tool;
                    let (name, source) = tool.icon();
                    let response = nodecraft_dock::icon_button(
                        ui,
                        metrics,
                        style,
                        DockItem::new(tool.label(), name, source).active(active),
                    );
                    if response.clicked() {
                        self.tool = *tool;
                        self.draft = None;
                        self.arc_draft = None;
                        self.multi_draft = None;
                    }
                    if index + 1 < Tool::TOOLS.len() {
                        ui.add_space(metrics.gap);
                    }
                }
            });
        dock = nodecraft_dock::background_rect(dock_content.response.rect, metrics);
        let dock_painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("sketch-tool-dock-background"),
        ));
        paint_background(&dock_painter, dock, metrics, style);
        if (self.dock_measured_height - dock.height()).abs() > 0.5 {
            self.dock_measured_height = dock.height();
            ctx.request_repaint();
        }
        palette_rects.push(dock);

        if self.tool.has_options() {
            let options_pos = Pos2::new(dock.max.x + 8.0, dock.center().y - 54.0);
            let options_response = egui::Area::new(egui::Id::new("sketch-tool-options"))
                .order(egui::Order::Tooltip)
                .fixed_pos(options_pos)
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(theme.color(theme.popup))
                        .stroke(Stroke::new(1.0, theme.color(theme.border_strong)))
                        .corner_radius(egui::CornerRadius::same(12))
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_width(164.0);
                            let mode_button = |ui: &mut egui::Ui, label: &str, active: bool| {
                                ui_shape::button(
                                    ui,
                                    label,
                                    148.0,
                                    22.0,
                                    if active {
                                        theme.color(theme.accent)
                                    } else {
                                        theme.with_alpha(theme.control, 180)
                                    },
                                    Stroke::new(1.0, theme.color(theme.border)),
                                    theme.color(if active { theme.text } else { theme.muted }),
                                )
                            };
                            match self.tool {
                                Tool::Rectangle => {
                                    ui.label(
                                        egui::RichText::new("RECTANGLE")
                                            .size(9.0)
                                            .color(theme.with_alpha(theme.muted, 190)),
                                    );
                                    for mode in RectMode::ALL {
                                        if mode_button(ui, mode.label(), self.rect_mode == mode)
                                            .clicked()
                                        {
                                            self.rect_mode = mode;
                                            self.draft = None;
                                            self.multi_draft = None;
                                        }
                                    }
                                }
                                Tool::Circle => {
                                    ui.label(
                                        egui::RichText::new("CIRCLE")
                                            .size(9.0)
                                            .color(theme.with_alpha(theme.muted, 190)),
                                    );
                                    for mode in CircleMode::ALL {
                                        if mode_button(ui, mode.label(), self.circle_mode == mode)
                                            .clicked()
                                        {
                                            self.circle_mode = mode;
                                            self.draft = None;
                                            self.multi_draft = None;
                                        }
                                    }
                                }
                                Tool::Arc => {
                                    ui.label(
                                        egui::RichText::new("ARC")
                                            .size(9.0)
                                            .color(theme.with_alpha(theme.muted, 190)),
                                    );
                                    for mode in ArcMode::ALL {
                                        if mode_button(ui, mode.label(), self.arc_mode == mode)
                                            .clicked()
                                        {
                                            self.arc_mode = mode;
                                            self.arc_draft = None;
                                            self.multi_draft = None;
                                        }
                                    }
                                    let hint = match self.arc_mode {
                                        ArcMode::ThreePoint => {
                                            "Click start, end, then a point on the arc"
                                        }
                                        ArcMode::CenterStartEnd => {
                                            "Click center, start point, then end angle"
                                        }
                                    };
                                    ui.label(
                                        egui::RichText::new(hint)
                                            .size(10.0)
                                            .color(theme.color(theme.muted)),
                                    );
                                }
                                Tool::Polygon => {
                                    ui.label(
                                        egui::RichText::new("POLYGON SIDES")
                                            .size(9.0)
                                            .color(theme.with_alpha(theme.muted, 190)),
                                    );
                                    ui.horizontal(|ui| {
                                        for sides in [3usize, 4, 5, 6, 8] {
                                            let active = self.polygon_sides == sides;
                                            if ui_shape::button(
                                                ui,
                                                &sides.to_string(),
                                                26.0,
                                                22.0,
                                                if active {
                                                    theme.color(theme.accent)
                                                } else {
                                                    theme.with_alpha(theme.control, 180)
                                                },
                                                Stroke::new(1.0, theme.color(theme.border)),
                                                theme.color(if active {
                                                    theme.text
                                                } else {
                                                    theme.muted
                                                }),
                                            )
                                            .clicked()
                                            {
                                                self.polygon_sides = sides;
                                            }
                                        }
                                    });
                                    let mut sides_f = self.polygon_sides as f64;
                                    let sides_id = egui::Id::new("sketch-polygon-sides");
                                    let mut resp = ui.add(
                                        crate::expression_input::number_drag(
                                            ui,
                                            &mut sides_f,
                                            nodecraft_node_contract::NumberKind::Unitless,
                                            1.0,
                                            0,
                                            sides_id,
                                            None,
                                        )
                                        .range(3.0..=64.0),
                                    );
                                    crate::widgets::locked_number_drag(
                                        ui,
                                        &mut resp,
                                        &mut sides_f,
                                        1.0,
                                        0,
                                        Some(3.0),
                                        Some(64.0),
                                    );
                                    crate::expression_input::remember_rect(sides_id, resp.rect);
                                    self.polygon_sides = (sides_f.round() as usize).clamp(3, 64);
                                }
                                Tool::Polyline => {
                                    ui.label(
                                        egui::RichText::new("POLYLINE")
                                            .size(9.0)
                                            .color(theme.with_alpha(theme.muted, 190)),
                                    );
                                    ui.label(
                                        egui::RichText::new(
                                            "Click points; click start to close, Enter or right-click to finish",
                                        )
                                        .size(10.0)
                                        .color(theme.color(theme.muted)),
                                    );
                                    let can_finish = self
                                        .multi_draft
                                        .as_ref()
                                        .is_some_and(|d| d.points.len() >= 2);
                                    if can_finish && mode_button(ui, "Finish Polyline", true).clicked()
                                    {
                                        self.finish_polyline(false);
                                    }
                                }
                                Tool::Ellipse => {
                                    ui.label(
                                        egui::RichText::new("ELLIPSE")
                                            .size(9.0)
                                            .color(theme.with_alpha(theme.muted, 190)),
                                    );
                                    ui.label(
                                        egui::RichText::new(
                                            "Click center, major axis end, then minor radius",
                                        )
                                        .size(10.0)
                                        .color(theme.color(theme.muted)),
                                    );
                                }
                                Tool::Trim => {
                                    ui.label(
                                        egui::RichText::new("TRIM")
                                            .size(9.0)
                                            .color(theme.with_alpha(theme.muted, 190)),
                                    );
                                    ui.label(
                                        egui::RichText::new(
                                            "Click a curve segment to trim between intersections",
                                        )
                                        .size(10.0)
                                        .color(theme.color(theme.muted)),
                                    );
                                }
                                Tool::Fillet => {
                                    ui.label(
                                        egui::RichText::new("FILLET RADIUS")
                                            .size(9.0)
                                            .color(theme.with_alpha(theme.muted, 190)),
                                    );
                                    let radius_id = egui::Id::new("sketch-fillet-radius");
                                    let mut response = ui.add(
                                        crate::expression_input::number_drag(
                                            ui,
                                            &mut self.fillet_radius,
                                            nodecraft_node_contract::NumberKind::Length,
                                            0.1,
                                            2,
                                            radius_id,
                                            None,
                                        )
                                        .range(0.01..=10_000.0),
                                    );
                                    crate::widgets::locked_number_drag(
                                        ui,
                                        &mut response,
                                        &mut self.fillet_radius,
                                        0.1,
                                        2,
                                        Some(0.01),
                                        Some(10_000.0),
                                    );
                                    crate::expression_input::remember_rect(radius_id, response.rect);
                                    let ready = self.selected_curves.len() == 2;
                                    let response = mode_button(
                                        ui,
                                        if ready { "Apply Fillet" } else { "Click 2 lines" },
                                        ready,
                                    );
                                    if ready && response.clicked() {
                                        self.apply_fillet();
                                    }
                                }
                                _ => {}
                            }
                        });
                });
            palette_rects.push(options_response.response.rect);
        }

        let constraint_metrics =
            DockMetrics::DEFAULT.with_orientation(nodecraft_dock::DockOrientation::Horizontal);
        let mut constraint_dock = layout.constraints;
        let mut constraint_to_apply = None;
        let constraint_content = egui::Area::new(egui::Id::new("sketch-constraints"))
            .order(egui::Order::Tooltip)
            .fixed_pos(constraint_dock.min + constraint_metrics.content_offset())
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = EVec2::ZERO;
                ui.horizontal(|ui| {
                    for (index, constraint) in CONSTRAINTS.iter().enumerate() {
                        let response = nodecraft_dock::icon_button(
                            ui,
                            constraint_metrics,
                            style,
                            DockItem::new(constraint.label, constraint.icon_name, constraint.icon),
                        );
                        if response.clicked() {
                            self.tool = Tool::Select;
                            self.draft = None;
                            self.arc_draft = None;
                            constraint_to_apply = Some(index);
                        }
                        if index + 1 < CONSTRAINTS.len() {
                            ui.add_space(constraint_metrics.gap);
                        }
                    }
                });
            });
        constraint_dock =
            nodecraft_dock::background_rect(constraint_content.response.rect, constraint_metrics);
        let constraint_painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("sketch-constraints-background"),
        ));
        paint_background(&constraint_painter, constraint_dock, constraint_metrics, style);
        palette_rects.push(constraint_dock);
        if let Some(index) = constraint_to_apply {
            self.apply_constraint(index);
        }

        self.handle_input(ctx, viewport, interaction, camera, lens_shift, &palette_rects);

        let mut painter = ctx
            .layer_painter(egui::LayerId::new(egui::Order::Middle, egui::Id::new("sketch-canvas")));
        painter.set_clip_rect(interaction);
        let line_colour = theme.color(theme.accent);
        let point_colour = theme.color(theme.text);
        for index in 0..self.sketch.curves.len() {
            if !self.curve_visible(index) {
                continue;
            }
            let points = self.sketch.polyline(index);
            let selected = self.selected_curves.contains(&index);
            self.draw_polyline(
                &painter,
                viewport,
                camera,
                lens_shift,
                &points,
                Stroke::new(
                    if selected { 3.2 } else { 2.0 },
                    if selected { theme.color(theme.highlight) } else { line_colour },
                ),
            );
        }
        for (index, point) in self.sketch.points.iter().enumerate() {
            if point.id == "origin" || self.sketch.view.hide_points {
                continue;
            }
            if let Some(screen) = self.project(viewport, camera, lens_shift, point.pos) {
                let selected = self.selected_point == Some(index);
                painter.circle_filled(
                    screen,
                    if selected { 5.0 } else { 3.0 },
                    if selected { theme.color(theme.highlight) } else { point_colour },
                );
            }
        }
        // Highlight only the real defining points of selected curves (center
        // points and endpoints) — no extra decorative perimeter handles.
        if self.tool == Tool::Select && self.selected_point.is_none() {
            let handle_fill = theme.color(theme.highlight);
            let handle_stroke = Stroke::new(1.5, theme.color(theme.text));
            let draw_point_handle = |p: Vec2| {
                if let Some(s) = self.project(viewport, camera, lens_shift, p) {
                    painter.circle_filled(s, 4.5, handle_fill);
                    painter.circle_stroke(s, 4.5, handle_stroke);
                }
            };
            for &curve_idx in &self.selected_curves {
                let Some(curve) = self.sketch.curves.get(curve_idx) else { continue };
                for pid in curve.kind.point_ids() {
                    if let Some(pos) = self.sketch.point(pid) {
                        draw_point_handle(pos);
                    }
                }
            }
        }
        if let Some(draft) = &self.draft {
            for points in draft_paths(draft, self.rect_mode, self.circle_mode, self.polygon_sides) {
                self.draw_polyline(
                    &painter,
                    viewport,
                    camera,
                    lens_shift,
                    &points,
                    Stroke::new(1.5, theme.with_alpha(theme.accent, 180)),
                );
            }
        }
        if let Some(multi) = &self.multi_draft {
            for points in
                multi_draft_paths(self.tool, self.rect_mode, self.circle_mode, self.arc_mode, multi)
            {
                self.draw_polyline(
                    &painter,
                    viewport,
                    camera,
                    lens_shift,
                    &points,
                    Stroke::new(1.5, theme.with_alpha(theme.accent, 180)),
                );
            }
        }
        if let Some(arc) = &self.arc_draft {
            let points = match arc.end {
                Some(end) => arc_through_three_points(arc.start, end, arc.current)
                    .map(|arc| arc.sample(48))
                    .unwrap_or_else(|| vec![arc.start, arc.current]),
                None => vec![arc.start, arc.current],
            };
            self.draw_polyline(
                &painter,
                viewport,
                camera,
                lens_shift,
                &points,
                Stroke::new(1.5, theme.with_alpha(theme.accent, 180)),
            );
        }

        self.take_value()
    }

    /// SolidCraft-style Escape / right-click finish:
    /// 1. If a shape/chain is in progress, finish Polyline (keeping segments) or
    ///    cancel the active draft while staying in the tool.
    /// 2. If idle in any drawing/editing tool, return to pointer (`Tool::Select`) mode.
    /// 3. If already in pointer mode, clear the current selection.
    fn handle_escape(&mut self) {
        if self.tool == Tool::Polyline && self.multi_draft.is_some() {
            self.finish_polyline(false);
            return;
        }
        if self.draft.is_some() || self.arc_draft.is_some() || self.multi_draft.is_some() {
            self.draft = None;
            self.arc_draft = None;
            self.multi_draft = None;
            return;
        }
        if self.tool != Tool::Select {
            self.tool = Tool::Select;
            self.selected_curves.clear();
            self.selected_point = None;
            return;
        }
        self.selected_curves.clear();
        self.selected_point = None;
    }

    fn handle_input(
        &mut self,
        ctx: &egui::Context,
        viewport: Rect,
        interaction: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        palettes: &[Rect],
    ) {
        let pointer_position = ctx.pointer_latest_pos();
        let hover = HoverMap::new(interaction, palettes, pointer_position);
        let typing = ctx.egui_wants_keyboard_input();
        if !typing
            && ctx.input(|input| {
                input.key_pressed(egui::Key::Delete) || input.key_pressed(egui::Key::Backspace)
            })
        {
            self.delete_selection();
        }
        if !typing && ctx.input(|input| input.key_pressed(egui::Key::Escape)) {
            self.handle_escape();
            return;
        }
        if !typing
            && ctx.input(|input| input.key_pressed(egui::Key::Enter))
            && self.tool == Tool::Polyline
            && self.multi_draft.is_some()
        {
            self.finish_polyline(false);
            return;
        }
        if hover.over_viewport()
            && ctx.input(|input| input.pointer.secondary_clicked())
            && (self.draft.is_some()
                || self.arc_draft.is_some()
                || self.multi_draft.is_some()
                || self.tool != Tool::Select)
        {
            self.handle_escape();
            return;
        }
        let Some(pointer) = pointer_position else { return };
        if self.tool == Tool::Arc && self.arc_mode == ArcMode::ThreePoint {
            let current =
                self.unproject(viewport, camera, lens_shift, pointer).map(|point| self.snap(point));
            if let (Some(draft), Some(current)) = (&mut self.arc_draft, current) {
                draft.current = current;
            }
            if ctx.input(|input| input.pointer.primary_clicked()) && hover.over_viewport() {
                let Some(point) = self
                    .unproject(viewport, camera, lens_shift, pointer)
                    .map(|point| self.snap(point))
                else {
                    return;
                };
                match &mut self.arc_draft {
                    None => {
                        self.arc_draft = Some(ArcDraft { start: point, end: None, current: point });
                    }
                    Some(draft) if draft.end.is_none() => {
                        if draft.start.dist(point) > 1.0e-6 {
                            draft.end = Some(point);
                            draft.current = point;
                        }
                    }
                    Some(draft) => {
                        let (start, end) = (draft.start, draft.end.expect("arc end checked"));
                        self.arc_draft = None;
                        self.add_three_point_arc(start, end, point);
                    }
                }
            }
            return;
        }
        if matches!(self.tool, Tool::Polyline | Tool::Ellipse)
            || (self.tool == Tool::Arc && self.arc_mode == ArcMode::CenterStartEnd)
            || (self.tool == Tool::Circle && self.circle_mode == CircleMode::ThreePoint)
            || (self.tool == Tool::Rectangle && self.rect_mode == RectMode::ThreePoint)
        {
            let current =
                self.unproject(viewport, camera, lens_shift, pointer).map(|point| self.snap(point));
            if let (Some(draft), Some(current)) = (&mut self.multi_draft, current) {
                draft.current = current;
            }
            if self.tool == Tool::Polyline
                && ctx.input(|input| input.pointer.secondary_clicked())
                && self.multi_draft.is_some()
            {
                self.finish_polyline(false);
                return;
            }
            if ctx.input(|input| input.pointer.primary_clicked()) && hover.over_viewport() {
                let Some(point) = current else { return };
                match self.tool {
                    Tool::Polyline => {
                        if let Some(draft) = &mut self.multi_draft {
                            if draft.points.len() >= 3 && draft.points[0].dist(point) <= 1.5 {
                                self.finish_polyline(true);
                            } else if draft
                                .points
                                .last()
                                .is_none_or(|last| last.dist(point) > 1.0e-6)
                            {
                                draft.points.push(point);
                                draft.current = point;
                            }
                        } else {
                            self.multi_draft =
                                Some(MultiClickDraft { points: vec![point], current: point });
                        }
                    }
                    _ => {
                        if let Some(draft) = &mut self.multi_draft {
                            if draft.points.len() == 1 {
                                if draft.points[0].dist(point) > 1.0e-6 {
                                    draft.points.push(point);
                                    draft.current = point;
                                }
                            } else {
                                let p0 = draft.points[0];
                                let p1 = draft.points[1];
                                self.multi_draft = None;
                                match self.tool {
                                    Tool::Arc => self.add_center_arc(p0, p1, point),
                                    Tool::Circle => self.add_three_point_circle(p0, p1, point),
                                    Tool::Rectangle => self.add_three_point_rect(p0, p1, point),
                                    Tool::Ellipse => self.add_ellipse(p0, p1, point),
                                    _ => {}
                                }
                            }
                        } else {
                            self.multi_draft =
                                Some(MultiClickDraft { points: vec![point], current: point });
                        }
                    }
                }
            }
            return;
        }
        if self.tool == Tool::Trim {
            if ctx.input(|input| input.pointer.primary_clicked()) && hover.over_viewport() {
                if let (Some(curve_idx), Some(world)) = (
                    self.pick_curve_at(viewport, interaction, camera, lens_shift, pointer),
                    self.unproject(viewport, camera, lens_shift, pointer),
                ) {
                    self.apply_trim_at(curve_idx, world);
                }
            }
            return;
        }
        if self.tool == Tool::Fillet {
            if ctx.input(|input| input.pointer.primary_clicked()) && hover.over_viewport() {
                if let Some(curve_idx) =
                    self.pick_curve_at(viewport, interaction, camera, lens_shift, pointer)
                {
                    if self.selected_curves.len() >= 2 {
                        self.selected_curves.clear();
                    }
                    self.selected_curves.insert(curve_idx);
                    if self.selected_curves.len() == 2 {
                        self.apply_fillet();
                    }
                }
            }
            return;
        }
        if !self.tool.uses_drag(self.rect_mode, self.circle_mode) {
            self.draft = None;
            if self.tool == Tool::Select {
                let pressed = ctx.input(|input| input.pointer.primary_pressed());
                let down = ctx.input(|input| input.pointer.primary_down());
                let released = ctx.input(|input| input.pointer.primary_released());
                if pressed && hover.over_viewport() {
                    let additive =
                        ctx.input(|input| input.modifiers.shift || input.modifiers.command);
                    self.select_at(viewport, interaction, camera, lens_shift, pointer, additive);
                    self.begin_drag(viewport, camera, lens_shift, pointer);
                } else if down
                    && let Some(drag) = &mut self.drag
                    && (drag.moved || pointer.distance(drag.start_screen) > 3.0)
                    && let Some(point) =
                        unproject_on_plane(viewport, camera, lens_shift, self.plane, pointer)
                {
                    drag.moved = true;
                    self.drag_to(point);
                }
                if released {
                    if let Some(drag) = self.drag.take()
                        && drag.moved
                    {
                        self.resolve();
                        self.dirty = true;
                    }
                }
            }
            return;
        }
        // Support both SolidCraft-style click-move-click AND click-drag-release.
        let world_pos =
            self.unproject(viewport, camera, lens_shift, pointer).map(|point| self.snap(point));
        if let (Some(draft), Some(current)) = (&mut self.draft, world_pos) {
            draft.current = current;
        }
        if ctx.input(|input| input.pointer.primary_pressed()) && hover.over_viewport() {
            if let Some(point) = world_pos {
                if let Some(mut draft) = self.draft.take() {
                    draft.current = point;
                    self.commit(draft);
                } else {
                    self.draft = Some(Draft { tool: self.tool, start: point, current: point });
                }
            }
        } else if ctx.input(|input| input.pointer.primary_released())
            && let Some(draft) = &self.draft
            && draft.start.dist(draft.current) > 0.5
        {
            let draft = self.draft.take().expect("draft was just read");
            self.commit(draft);
        }
    }

    fn resolve(&mut self) {
        self.solve_report = Some(solve(&mut self.sketch));
    }

    fn snap(&self, point: Vec2) -> Vec2 {
        if self.sketch.view.no_snap {
            return point;
        }
        const STEP: f64 = 1.0;
        Vec2::new((point.x / STEP).round() * STEP, (point.y / STEP).round() * STEP)
    }

    fn curve_visible(&self, index: usize) -> bool {
        let Some(curve) = self.sketch.curves.get(index) else { return false };
        if curve.construction && self.sketch.view.hide_construction {
            return false;
        }
        if curve.link.is_some() && self.sketch.view.hide_projected {
            return false;
        }
        true
    }

    fn style_curve(&mut self, index: usize) {
        let style = self.draw_type;
        if let Some(curve) = self.sketch.curves.get_mut(index) {
            curve.construction = style >= 1;
            curve.centerline = style == 2;
            curve.infinite = style == 3 && matches!(curve.kind, CurveKind::Line { .. });
        }
    }

    fn set_line_type(&mut self, style: u8) {
        self.draw_type = style;
        if self.selected_curves.is_empty() {
            return;
        }
        let indices: Vec<usize> = self.selected_curves.iter().copied().collect();
        for index in indices {
            self.style_curve(index);
        }
        self.resolve();
        self.dirty = true;
    }

    fn line_type_icon(style: u8, active: bool) -> (egui::Image<'static>, &'static str) {
        let (bytes, name) = match style {
            0 => (
                include_bytes!("../../../../vendor/iconify-design/sketch/line-normal.svg")
                    .as_slice(),
                "normal",
            ),
            1 => (
                include_bytes!("../../../../vendor/iconify-design/sketch/line-construction.svg")
                    .as_slice(),
                "construction",
            ),
            2 => (
                include_bytes!("../../../../vendor/iconify-design/sketch/line-centerline.svg")
                    .as_slice(),
                "centerline",
            ),
            _ => (
                include_bytes!("../../../../vendor/iconify-design/sketch/line-infinite.svg")
                    .as_slice(),
                "infinite",
            ),
        };
        let theme = crate::theme::get();
        let colour =
            crate::theme::Theme::hex(if active { [255, 255, 255, 255] } else { theme.icon });
        let svg = crate::app::tint_svg(bytes, &colour);
        // Distinguish the tinted variants so egui's image cache cannot keep the
        // inactive colour on a segment that becomes active.
        let uri: &'static str = match (style, active) {
            (0, false) => "bytes://sketch-line-normal.svg",
            (1, false) => "bytes://sketch-line-construction.svg",
            (2, false) => "bytes://sketch-line-centerline.svg",
            (3, false) => "bytes://sketch-line-infinite.svg",
            (0, true) => "bytes://sketch-line-normal-active.svg",
            (1, true) => "bytes://sketch-line-construction-active.svg",
            (2, true) => "bytes://sketch-line-centerline-active.svg",
            _ => "bytes://sketch-line-infinite-active.svg",
        };
        (
            egui::Image::from_bytes(uri, svg.into_bytes())
                .fit_to_exact_size(egui::vec2(20.0, 20.0)),
            name,
        )
    }

    /// One connected squircle segmented control for the four line types.
    fn line_type_selector(&mut self, ui: &mut egui::Ui) -> Option<u8> {
        let theme = crate::theme::get();
        let width = ui.available_width().min(4.0 * 44.0);
        let (rect, response) =
            ui.allocate_exact_size(egui::vec2(width, 30.0), egui::Sense::click());
        if !ui.is_rect_visible(rect) {
            return None;
        }
        let painter = ui.painter();
        painter.add(nodecraft_node_canvas::squircle::shape(
            rect,
            7.0,
            theme.color(theme.control),
            egui::Stroke::new(1.0, theme.with_alpha(theme.border, 190)),
        ));
        let segment_w = rect.width() / 4.0;
        let hovered = response
            .hover_pos()
            .filter(|point| rect.contains(*point))
            .map(|point| (((point.x - rect.left()) / segment_w).floor() as usize).min(3));
        let selected = self.draw_type as usize;
        if let Some(index) = hovered.filter(|index| *index != selected) {
            let segment = egui::Rect::from_min_size(
                egui::pos2(rect.left() + segment_w * index as f32, rect.top()),
                egui::vec2(segment_w, rect.height()),
            );
            let mut corners = egui::CornerRadius::ZERO;
            if index == 0 {
                corners.nw = 7;
                corners.sw = 7;
            } else if index == 3 {
                corners.ne = 7;
                corners.se = 7;
            }
            painter.rect_filled(segment, corners, theme.with_alpha(theme.highlight, 24));
        }
        let selected_rect = egui::Rect::from_min_size(
            egui::pos2(rect.left() + segment_w * selected as f32, rect.top()),
            egui::vec2(segment_w, rect.height()),
        );
        let mut selected_corners = egui::CornerRadius::ZERO;
        if selected == 0 {
            selected_corners.nw = 7;
            selected_corners.sw = 7;
        } else if selected == 3 {
            selected_corners.ne = 7;
            selected_corners.se = 7;
        }
        painter.rect_filled(selected_rect, selected_corners, theme.color(theme.accent));
        for index in 1..4 {
            let x = rect.left() + segment_w * index as f32;
            painter.line_segment(
                [egui::pos2(x, rect.top() + 1.0), egui::pos2(x, rect.bottom() - 1.0)],
                egui::Stroke::new(1.0, theme.with_alpha(theme.border, 210)),
            );
        }
        for index in 0..4 {
            let (image, name) = Self::line_type_icon(index as u8, index == selected);
            let icon_rect = egui::Rect::from_center_size(
                egui::pos2(rect.left() + segment_w * (index as f32 + 0.5), rect.center().y),
                egui::vec2(20.0, 20.0),
            );
            image.paint_at(ui, icon_rect);
            let _ = name;
        }
        if response.clicked()
            && let Some(point) = response.interact_pointer_pos()
            && rect.contains(point)
        {
            return Some((((point.x - rect.left()) / segment_w).floor() as usize).min(3) as u8);
        }
        let name =
            ["Normal", "Construction", "Centerline", "Infinite"][hovered.unwrap_or(selected)];
        response.on_hover_text(name);
        None
    }

    /// Sketch palette controls for the inspector while editing a sketch node.
    pub fn show_palette(&mut self, ui: &mut egui::Ui) {
        let theme = crate::theme::get();
        if self.solve_report.is_none() {
            self.resolve();
        }
        if let Some(report) = &self.solve_report {
            let text = if report.status == nodecraft_engine::sketch::SolveStatus::Failed {
                "Constraints conflict".to_owned()
            } else if self.sketch.curves.is_empty() {
                "No geometry yet".to_owned()
            } else if report.dof == 0 {
                "Fully constrained".to_owned()
            } else if report.dof == 1 {
                "1 degree of freedom".to_owned()
            } else {
                format!("{} degrees of freedom", report.dof)
            };
            ui.label(egui::RichText::new(text).size(11.0).color(theme.color(theme.muted)));
        }
        self.show_selection_transform(ui, &theme);
        ui.add_space(8.0);
        ui.label(egui::RichText::new("Line Type").size(10.0).color(theme.color(theme.muted)));
        if let Some(style) = self.line_type_selector(ui) {
            self.set_line_type(style);
        }
        ui.add_space(6.0);
        let mut view = self.sketch.view.clone();
        let mut changed = false;
        for (label, hidden) in [
            ("Constraints", &mut view.hide_constraints),
            ("Dimensions", &mut view.hide_dimensions),
            ("Points", &mut view.hide_points),
            ("Snap", &mut view.no_snap),
        ] {
            let mut shown = !*hidden;
            if crate::widgets::switch_row(ui, label, &mut shown).changed() {
                *hidden = !shown;
                changed = true;
            }
        }
        let mut construction_mode = self.draw_type == 1;
        if crate::widgets::switch_row(ui, "Construction mode", &mut construction_mode).changed() {
            self.set_line_type(if construction_mode { 1 } else { 0 });
        }
        egui::CollapsingHeader::new("MORE").default_open(false).show(ui, |ui| {
            for (label, hidden) in [
                ("Projected Geometries", &mut view.hide_projected),
                ("Construction Geometries", &mut view.hide_construction),
            ] {
                let mut shown = !*hidden;
                if crate::widgets::switch_row(ui, label, &mut shown).changed() {
                    *hidden = !shown;
                    changed = true;
                }
            }
            for (label, on) in [("Slice", &mut view.slice), ("3D Sketch", &mut view.three_d)] {
                if crate::widgets::switch_row(ui, label, on).changed() {
                    changed = true;
                }
            }
        });
        if changed {
            self.sketch.view = view;
            self.dirty = true;
        }
        ui.add_space(12.0);
        let danger = egui::Color32::from_rgb(245, 132, 122);
        if self.clear_sketch_armed {
            ui.label(egui::RichText::new("Clear all sketch geometry?").size(11.0).color(danger));
            ui.horizontal(|ui| {
                if ui_shape::button(
                    ui,
                    "Cancel",
                    (ui.available_width() - 6.0) * 0.5,
                    28.0,
                    theme.with_alpha(theme.control, 220),
                    egui::Stroke::new(1.0, theme.with_alpha(theme.border, 210)),
                    theme.color(theme.text),
                )
                .clicked()
                {
                    self.clear_sketch_armed = false;
                }
                if ui_shape::button(
                    ui,
                    "Clear Sketch",
                    ui.available_width(),
                    28.0,
                    egui::Color32::from_rgba_unmultiplied(80, 28, 26, 140),
                    egui::Stroke::new(
                        1.0,
                        egui::Color32::from_rgba_unmultiplied(245, 132, 122, 180),
                    ),
                    danger,
                )
                .clicked()
                {
                    self.clear_sketch();
                }
            });
        } else if ui_shape::button(
            ui,
            "Clear Sketch",
            ui.available_width(),
            28.0,
            egui::Color32::from_rgba_unmultiplied(80, 28, 26, 90),
            egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(245, 132, 122, 120)),
            danger,
        )
        .clicked()
        {
            self.clear_sketch_armed = true;
        }
    }

    /// Non-interactive outline of the sketch while its node is selected but not
    /// being edited. Lifecycle and tool input stay with the node selection.
    pub fn show_selection_preview(
        &self,
        ctx: &egui::Context,
        viewport: Rect,
        interaction: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
    ) {
        if interaction.width() < 40.0 || interaction.height() < 40.0 {
            return;
        }
        let theme = crate::theme::get();
        let mut painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Middle,
            egui::Id::new("sketch-selection-preview"),
        ));
        painter.set_clip_rect(interaction);
        let colour = theme.color(theme.highlight);
        for index in 0..self.sketch.curves.len() {
            if !self.curve_visible(index) {
                continue;
            }
            let points = self.sketch.polyline(index);
            self.draw_polyline(
                &painter,
                viewport,
                camera,
                lens_shift,
                &points,
                Stroke::new(2.0, colour),
            );
        }
        if !self.sketch.view.hide_points {
            for (index, point) in self.sketch.points.iter().enumerate() {
                if index == 0 {
                    continue;
                }
                if let Some(screen) = self.project(viewport, camera, lens_shift, point.pos) {
                    painter.circle_filled(screen, 2.5, colour);
                }
            }
        }
    }

    /// Exact position & size inputs in the inspector for the currently selected
    /// sketch point or curve.
    fn show_selection_transform(&mut self, ui: &mut egui::Ui, theme: &crate::theme::Theme) {
        let mut num_row =
            |ui: &mut egui::Ui, id_salt: &str, label: &str, value: &mut f64, min: Option<f64>| {
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(label).size(10.0).color(theme.color(theme.muted)));
                    let id = egui::Id::new(("sketch-sel-edit", id_salt));
                    let mut drag = crate::expression_input::number_drag(
                        ui,
                        value,
                        nodecraft_node_contract::NumberKind::Length,
                        0.1,
                        2,
                        id,
                        None,
                    );
                    if let Some(lo) = min {
                        drag = drag.range(lo..=1.0e6);
                    }
                    let mut resp = ui.add(drag);
                    crate::widgets::locked_number_drag(
                        ui,
                        &mut resp,
                        value,
                        0.1,
                        2,
                        min,
                        min.map(|_| 1.0e6),
                    );
                    crate::expression_input::remember_rect(id, resp.rect);
                    if resp.changed() {
                        changed = true;
                    }
                });
                changed
            };

        if let Some(p_idx) = self.selected_point
            && let Some(pt) = self.sketch.points.get(p_idx)
            && !pt.fixed
        {
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new("SELECTED POINT")
                    .size(9.0)
                    .color(theme.with_alpha(theme.muted, 190)),
            );
            let mut x = pt.pos.x;
            let mut y = pt.pos.y;
            let cx = num_row(ui, "pt-x", "X", &mut x, None);
            let cy = num_row(ui, "pt-y", "Y", &mut y, None);
            if cx || cy {
                let delta = Vec2::new(x, y) - self.sketch.points[p_idx].pos;
                self.move_point_or_owner(p_idx, delta);
                self.resolve();
                self.dirty = true;
            }
            return;
        }

        if self.selected_curves.len() != 1 {
            return;
        }
        let curve_idx = *self.selected_curves.iter().next().unwrap();
        let Some(kind) = self.sketch.curves.get(curve_idx).map(|c| c.kind.clone()) else {
            return;
        };
        ui.add_space(6.0);
        match kind {
            CurveKind::Circle { c, r } => {
                let Some(center) = self.sketch.point(c) else { return };
                ui.label(
                    egui::RichText::new("SELECTED CIRCLE")
                        .size(9.0)
                        .color(theme.with_alpha(theme.muted, 190)),
                );
                let (mut x, mut y, mut radius) = (center.x, center.y, r);
                let cx = num_row(ui, "circ-x", "Center X", &mut x, None);
                let cy = num_row(ui, "circ-y", "Center Y", &mut y, None);
                let cr = num_row(ui, "circ-r", "Radius", &mut radius, Some(0.01));
                if cx || cy {
                    if let Some(pt) = self.sketch.points.get_mut(c)
                        && !pt.fixed
                    {
                        pt.pos = Vec2::new(x, y);
                    }
                }
                if cr
                    && let Some(CurveKind::Circle { r: cur_r, .. }) =
                        self.sketch.curves.get_mut(curve_idx).map(|c| &mut c.kind)
                {
                    *cur_r = radius.max(0.01);
                }
                if cx || cy || cr {
                    self.resolve();
                    self.dirty = true;
                }
            }
            CurveKind::Arc { c, a, b } => {
                let (Some(pc), Some(pa), Some(pb)) =
                    (self.sketch.point(c), self.sketch.point(a), self.sketch.point(b))
                else {
                    return;
                };
                ui.label(
                    egui::RichText::new("SELECTED ARC")
                        .size(9.0)
                        .color(theme.with_alpha(theme.muted, 190)),
                );
                let (mut x, mut y, mut radius) = (pc.x, pc.y, pc.dist(pa));
                let cx = num_row(ui, "arc-x", "Center X", &mut x, None);
                let cy = num_row(ui, "arc-y", "Center Y", &mut y, None);
                let cr = num_row(ui, "arc-r", "Radius", &mut radius, Some(0.01));
                if cx || cy {
                    let delta = Vec2::new(x, y) - pc;
                    for pid in [c, a, b] {
                        if let Some(pt) = self.sketch.points.get_mut(pid)
                            && !pt.fixed
                        {
                            pt.pos += delta;
                        }
                    }
                }
                if cr && let (Some(da), Some(db)) = ((pa - pc).normalized(), (pb - pc).normalized())
                {
                    let new_c = self.sketch.point(c).unwrap_or(pc);
                    let r_new = radius.max(0.01);
                    if let Some(pt) = self.sketch.points.get_mut(a)
                        && !pt.fixed
                    {
                        pt.pos = new_c + da * r_new;
                    }
                    if let Some(pt) = self.sketch.points.get_mut(b)
                        && !pt.fixed
                    {
                        pt.pos = new_c + db * r_new;
                    }
                }
                if cx || cy || cr {
                    self.resolve();
                    self.dirty = true;
                }
            }
            CurveKind::Ellipse { c, m, r } => {
                let (Some(pc), Some(pm)) = (self.sketch.point(c), self.sketch.point(m)) else {
                    return;
                };
                ui.label(
                    egui::RichText::new("SELECTED ELLIPSE")
                        .size(9.0)
                        .color(theme.with_alpha(theme.muted, 190)),
                );
                let (mut x, mut y, mut major_r, mut minor_r) = (pc.x, pc.y, pc.dist(pm), r);
                let cx = num_row(ui, "ell-x", "Center X", &mut x, None);
                let cy = num_row(ui, "ell-y", "Center Y", &mut y, None);
                let cmaj = num_row(ui, "ell-maj", "Major R", &mut major_r, Some(0.01));
                let cmin = num_row(ui, "ell-min", "Minor R", &mut minor_r, Some(0.01));
                if cx || cy {
                    let delta = Vec2::new(x, y) - pc;
                    for pid in [c, m] {
                        if let Some(pt) = self.sketch.points.get_mut(pid)
                            && !pt.fixed
                        {
                            pt.pos += delta;
                        }
                    }
                }
                if cmaj && let Some(dir) = (pm - pc).normalized() {
                    let new_c = self.sketch.point(c).unwrap_or(pc);
                    if let Some(pt) = self.sketch.points.get_mut(m)
                        && !pt.fixed
                    {
                        pt.pos = new_c + dir * major_r.max(0.01);
                    }
                }
                if cmin
                    && let Some(CurveKind::Ellipse { r: cur_r, .. }) =
                        self.sketch.curves.get_mut(curve_idx).map(|c| &mut c.kind)
                {
                    *cur_r = minor_r.max(0.01);
                }
                if cx || cy || cmaj || cmin {
                    self.resolve();
                    self.dirty = true;
                }
            }
            CurveKind::Line { a, b } => {
                let (Some(pa), Some(pb)) = (self.sketch.point(a), self.sketch.point(b)) else {
                    return;
                };
                ui.label(
                    egui::RichText::new("SELECTED LINE")
                        .size(9.0)
                        .color(theme.with_alpha(theme.muted, 190)),
                );
                let mid = (pa + pb) * 0.5;
                let (mut mx, mut my, mut len) = (mid.x, mid.y, pa.dist(pb));
                let cx = num_row(ui, "line-x", "Center X", &mut mx, None);
                let cy = num_row(ui, "line-y", "Center Y", &mut my, None);
                let cl = num_row(ui, "line-l", "Length", &mut len, Some(0.01));
                if cx || cy {
                    let delta = Vec2::new(mx, my) - mid;
                    for pid in [a, b] {
                        if let Some(pt) = self.sketch.points.get_mut(pid)
                            && !pt.fixed
                        {
                            pt.pos += delta;
                        }
                    }
                }
                if cl && let Some(dir) = (pb - pa).normalized() {
                    let cur_a = self.sketch.point(a).unwrap_or(pa);
                    let cur_b = self.sketch.point(b).unwrap_or(pb);
                    let cur_mid = (cur_a + cur_b) * 0.5;
                    let half = dir * (len.max(0.01) * 0.5);
                    if let Some(pt) = self.sketch.points.get_mut(a)
                        && !pt.fixed
                    {
                        pt.pos = cur_mid - half;
                    }
                    if let Some(pt) = self.sketch.points.get_mut(b)
                        && !pt.fixed
                    {
                        pt.pos = cur_mid + half;
                    }
                }
                if cx || cy || cl {
                    self.resolve();
                    self.dirty = true;
                }
            }
            CurveKind::Spline { .. } => {}
        }
    }

    fn move_point_or_owner(&mut self, point_idx: usize, delta: Vec2) {
        let mut to_move = vec![point_idx];
        // Moving an Arc's or Ellipse's center point moves the whole shape.
        for curve in &self.sketch.curves {
            match curve.kind {
                CurveKind::Arc { c, a, b } if c == point_idx => {
                    to_move.push(a);
                    to_move.push(b);
                }
                CurveKind::Ellipse { c, m, .. } if c == point_idx => {
                    to_move.push(m);
                }
                _ => {}
            }
        }
        to_move.sort_unstable();
        to_move.dedup();
        for pid in to_move {
            if let Some(pt) = self.sketch.points.get_mut(pid)
                && !pt.fixed
            {
                pt.pos += delta;
            }
        }
    }

    /// Start a point/curve drag from the current selection.
    /// - Dragging a point moves it (and if it is an arc/ellipse center, moves the whole shape).
    /// - Dragging a single Circle, Arc, or Ellipse perimeter resizes its radius.
    /// - Dragging a line or multi-selection translates all of their non-fixed points.
    fn begin_drag(&mut self, viewport: Rect, camera: &Camera, lens_shift: [f32; 2], pointer: Pos2) {
        let Some(start) = self.unproject(viewport, camera, lens_shift, pointer) else { return };
        if self.selected_point.is_none() && self.selected_curves.len() == 1 {
            let curve_idx = *self.selected_curves.iter().next().unwrap();
            if let Some(curve) = self.sketch.curves.get(curve_idx) {
                match curve.kind {
                    CurveKind::Circle { c, r } => {
                        if let Some(center) = self.sketch.point(c) {
                            self.drag = Some(SketchDrag {
                                start,
                                start_screen: pointer,
                                moved: false,
                                kind: SketchDragKind::ResizeCircle {
                                    curve: curve_idx,
                                    center,
                                    start_radius: r,
                                },
                            });
                            return;
                        }
                    }
                    CurveKind::Arc { c, a, b } => {
                        if let (Some(center), Some(pa), Some(pb)) =
                            (self.sketch.point(c), self.sketch.point(a), self.sketch.point(b))
                            && let (Some(dir_a), Some(dir_b)) =
                                ((pa - center).normalized(), (pb - center).normalized())
                        {
                            let start_radius = center.dist(pa);
                            self.drag = Some(SketchDrag {
                                start,
                                start_screen: pointer,
                                moved: false,
                                kind: SketchDragKind::ResizeArc {
                                    a,
                                    b,
                                    center,
                                    dir_a,
                                    dir_b,
                                    start_radius,
                                },
                            });
                            return;
                        }
                    }
                    CurveKind::Ellipse { c, m, r } => {
                        if let (Some(center), Some(pm)) =
                            (self.sketch.point(c), self.sketch.point(m))
                            && let Some(u) = (pm - center).normalized()
                        {
                            let minor_axis = Vec2::new(-u.y, u.x);
                            self.drag = Some(SketchDrag {
                                start,
                                start_screen: pointer,
                                moved: false,
                                kind: SketchDragKind::ResizeEllipse {
                                    curve: curve_idx,
                                    center,
                                    minor_axis,
                                    start_radius: r,
                                },
                            });
                            return;
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut indices = Vec::new();
        if let Some(point) = self.selected_point {
            indices.push(point);
            for curve in &self.sketch.curves {
                match curve.kind {
                    CurveKind::Arc { c, a, b } if c == point => {
                        indices.push(a);
                        indices.push(b);
                    }
                    CurveKind::Ellipse { c, m, .. } if c == point => {
                        indices.push(m);
                    }
                    _ => {}
                }
            }
        } else {
            for curve in &self.selected_curves {
                if let Some(curve) = self.sketch.curves.get(*curve) {
                    indices.extend(curve.kind.point_ids());
                }
            }
        }
        indices.sort_unstable();
        indices.dedup();
        let points = indices
            .into_iter()
            .filter_map(|index| {
                let point = self.sketch.points.get(index)?;
                (!point.fixed).then_some((index, point.pos))
            })
            .collect::<Vec<_>>();
        if !points.is_empty() {
            self.drag = Some(SketchDrag {
                start,
                start_screen: pointer,
                moved: false,
                kind: SketchDragKind::MovePoints(points),
            });
        }
    }

    fn drag_to(&mut self, pointer: Vec2) {
        let Some(drag) = &self.drag else { return };
        match &drag.kind {
            SketchDragKind::MovePoints(points) => {
                let delta = pointer - drag.start;
                for (index, origin) in points {
                    if let Some(point) = self.sketch.points.get_mut(*index) {
                        point.pos = *origin + delta;
                    }
                }
            }
            SketchDragKind::ResizeCircle { curve, center, start_radius } => {
                let delta_r = center.dist(pointer) - center.dist(drag.start);
                let new_r = (start_radius + delta_r).max(0.1);
                if let Some(CurveKind::Circle { r, .. }) =
                    self.sketch.curves.get_mut(*curve).map(|c| &mut c.kind)
                {
                    *r = new_r;
                }
            }
            SketchDragKind::ResizeArc { a, b, center, dir_a, dir_b, start_radius } => {
                let delta_r = center.dist(pointer) - center.dist(drag.start);
                let new_r = (start_radius + delta_r).max(0.1);
                if let Some(pt) = self.sketch.points.get_mut(*a)
                    && !pt.fixed
                {
                    pt.pos = *center + *dir_a * new_r;
                }
                if let Some(pt) = self.sketch.points.get_mut(*b)
                    && !pt.fixed
                {
                    pt.pos = *center + *dir_b * new_r;
                }
            }
            SketchDragKind::ResizeEllipse { curve, center, minor_axis, start_radius } => {
                let delta_r = (pointer - *center).dot(*minor_axis).abs()
                    - (drag.start - *center).dot(*minor_axis).abs();
                let new_r = (start_radius + delta_r).max(0.1);
                if let Some(CurveKind::Ellipse { r, .. }) =
                    self.sketch.curves.get_mut(*curve).map(|c| &mut c.kind)
                {
                    *r = new_r;
                }
            }
        }
        // Keep constraints authoritative while the pointer moves. Free points
        // are unchanged; a constrained point stays on its locus.
        self.resolve();
    }

    fn clear_sketch(&mut self) {
        let view = self.sketch.view.clone();
        self.sketch = Sketch::default();
        self.sketch.view = view;
        self.draft = None;
        self.arc_draft = None;
        self.multi_draft = None;
        self.selected_point = None;
        self.selected_curves.clear();
        self.drag = None;
        self.draw_type = 0;
        self.clear_sketch_armed = false;
        self.resolve();
        self.dirty = true;
    }

    fn delete_selection(&mut self) {
        let changed = if let Some(point) = self.selected_point {
            let removable = self.sketch.points.get(point).is_some_and(|point| point.id != "origin");
            if removable {
                self.sketch.remove_points(&[point]);
            }
            removable
        } else if !self.selected_curves.is_empty() {
            let curves: Vec<usize> = self.selected_curves.iter().copied().collect();
            self.sketch.remove_curves(&curves);
            true
        } else {
            false
        };
        if changed {
            self.selected_point = None;
            self.selected_curves.clear();
            self.resolve();
            self.dirty = true;
        }
    }

    /// Apply the constraint dock's button at `index` to the current selection.
    /// The dock is presentation; `solidcraft_sketch` owns validation and solving.
    fn apply_constraint(&mut self, index: usize) {
        let kind = match index {
            0 => self.selected_line().map(|l| ConstraintKind::Horizontal { l }),
            1 => self.selected_line().map(|l| ConstraintKind::Vertical { l }),
            2 => None, // Coincident needs two picked points; selection supports one for now.
            3 => self.selected_curve_pair().map(|(a, b)| ConstraintKind::Equal { a, b }),
            4 => self.selected_line_pair().map(|(a, b)| ConstraintKind::Parallel { a, b }),
            5 => self.selected_line_pair().map(|(a, b)| ConstraintKind::Perpendicular { a, b }),
            6 => self.selected_curve_pair().map(|(a, b)| ConstraintKind::Tangent { a, b }),
            7 => self.selected_round_pair().map(|(a, b)| ConstraintKind::Concentric { a, b }),
            8 => self.selected_line_pair().map(|(a, b)| ConstraintKind::Collinear { a, b }),
            9 => self.selected_line().and_then(|l| {
                let (a, b) = match self.sketch.curves.get(l)?.kind {
                    CurveKind::Line { a, b } => (a, b),
                    _ => return None,
                };
                let (pa, pb) = (self.sketch.point(a)?, self.sketch.point(b)?);
                Some(ConstraintKind::Length { l, value: pa.dist(pb) })
            }),
            10 => self.selected_round().map(|(c, value)| ConstraintKind::Radius { c, value }),
            11 => self.selected_point.map(|p| ConstraintKind::Fix { p }),
            _ => None,
        };
        let Some(kind) = kind else { return };
        if self.sketch.add_constraint(kind, None).is_ok() {
            self.resolve();
            self.dirty = true;
        }
    }

    fn selected_line(&self) -> Option<usize> {
        self.selected_curves.iter().copied().find(|index| {
            matches!(
                self.sketch.curves.get(*index).map(|curve| &curve.kind),
                Some(CurveKind::Line { .. })
            )
        })
    }

    fn selected_curve_pair(&self) -> Option<(usize, usize)> {
        let mut curves = self.selected_curves.iter().copied();
        let a = curves.next()?;
        let b = curves.next()?;
        (a != b).then_some((a, b))
    }

    fn selected_line_pair(&self) -> Option<(usize, usize)> {
        let mut lines = self.selected_curves.iter().copied().filter(|index| {
            matches!(
                self.sketch.curves.get(*index).map(|curve| &curve.kind),
                Some(CurveKind::Line { .. })
            )
        });
        let a = lines.next()?;
        let b = lines.next()?;
        (a != b).then_some((a, b))
    }

    fn selected_round(&self) -> Option<(usize, f64)> {
        self.selected_curves.iter().copied().find_map(|index| {
            match self.sketch.curves.get(index).map(|curve| &curve.kind) {
                Some(CurveKind::Circle { r, .. }) => Some((index, *r)),
                Some(CurveKind::Arc { c, a, .. }) => {
                    let center = self.sketch.point(*c)?;
                    Some((index, center.dist(self.sketch.point(*a)?)))
                }
                _ => None,
            }
        })
    }

    fn selected_round_pair(&self) -> Option<(usize, usize)> {
        let mut rounds = self.selected_curves.iter().copied().filter(|index| {
            matches!(
                self.sketch.curves.get(*index).map(|curve| &curve.kind),
                Some(CurveKind::Circle { .. } | CurveKind::Arc { .. })
            )
        });
        let a = rounds.next()?;
        let b = rounds.next()?;
        (a != b).then_some((a, b))
    }

    fn apply_fillet(&mut self) {
        if self.selected_curves.len() != 2 {
            return;
        }
        let mut indices: Vec<usize> = self.selected_curves.iter().copied().collect();
        indices.sort_unstable();
        let (first, second) = (indices[0], indices[1]);
        let (Some(kind1), Some(kind2)) = (
            self.sketch.curves.get(first).map(|curve| curve.kind.clone()),
            self.sketch.curves.get(second).map(|curve| curve.kind.clone()),
        ) else {
            return;
        };
        let (CurveKind::Line { a: a1, b: b1 }, CurveKind::Line { a: a2, b: b2 }) = (kind1, kind2)
        else {
            return;
        };
        let (Some(p1), Some(p2)) = (self.sketch.point(a1), self.sketch.point(b1)) else { return };
        let (Some(q1), Some(q2)) = (self.sketch.point(a2), self.sketch.point(b2)) else { return };
        let d1 = p2 - p1;
        let d2 = q2 - q1;
        let denominator = d1.x * d2.y - d1.y * d2.x;
        if denominator.abs() <= 1.0e-9 {
            return;
        }
        let offset = q1 - p1;
        let t = (offset.x * d2.y - offset.y * d2.x) / denominator;
        let s = (offset.x * d1.y - offset.y * d1.x) / denominator;
        let epsilon = 1.0e-4;
        if !(-epsilon..=1.0 + epsilon).contains(&t) || !(-epsilon..=1.0 + epsilon).contains(&s) {
            return;
        }
        let corner = p1 + d1 * t;
        let (shared1, other1, end1) =
            if p1.dist(corner) <= p2.dist(corner) { (a1, b1, p2) } else { (b1, a1, p1) };
        let (shared2, other2, end2) =
            if q1.dist(corner) <= q2.dist(corner) { (a2, b2, q2) } else { (b2, a2, q1) };
        let Some(u) = (end1 - corner).normalized() else { return };
        let Some(v) = (end2 - corner).normalized() else { return };
        let dot = u.dot(v).clamp(-1.0, 1.0);
        let angle = dot.acos();
        if angle <= 1.0e-3 || angle >= std::f64::consts::PI - 1.0e-3 {
            return;
        }
        let half = angle * 0.5;
        let length1 = corner.dist(end1);
        let length2 = corner.dist(end2);
        let max_radius = (length1.min(length2) * 0.49 * half.tan()).max(1.0e-6);
        let radius = self.fillet_radius.clamp(1.0e-6, max_radius);
        let tangent = radius / half.tan();
        if tangent <= 0.0 || tangent >= length1 || tangent >= length2 {
            return;
        }
        let Some(middle) = (u + v).normalized() else { return };
        let center = corner + middle * (radius / half.sin());
        let tangent1 = corner + u * tangent;
        let tangent2 = corner + v * tangent;
        let (Ok(point1), Ok(point2), Ok(center_point)) = (
            self.sketch.add_point(tangent1, None),
            self.sketch.add_point(tangent2, None),
            self.sketch.add_point(center, None),
        ) else {
            return;
        };
        if let Some(curve) = self.sketch.curves.get_mut(first) {
            curve.kind = if shared1 == a1 {
                CurveKind::Line { a: point1, b: other1 }
            } else {
                CurveKind::Line { a: other1, b: point1 }
            };
        }
        if let Some(curve) = self.sketch.curves.get_mut(second) {
            curve.kind = if shared2 == a2 {
                CurveKind::Line { a: point2, b: other2 }
            } else {
                CurveKind::Line { a: other2, b: point2 }
            };
        }
        let cross = u.x * v.y - u.y * v.x;
        let (start, end, start_point, end_point) = if cross >= 0.0 {
            (tangent2, tangent1, point2, point1)
        } else {
            (tangent1, tangent2, point1, point2)
        };
        let _ = self.sketch.add_arc(
            center,
            start,
            end,
            [Some(center_point), Some(start_point), Some(end_point)],
            None,
        );
        self.resolve();
        self.selected_curves.clear();
        self.dirty = true;
    }

    fn select_at(
        &mut self,
        viewport: Rect,
        interaction: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        pointer: Pos2,
        additive: bool,
    ) {
        let point_radius = 9.0_f32;
        let mut best_point: Option<(f32, usize)> = None;
        for (index, point) in self.sketch.points.iter().enumerate() {
            if self.sketch.view.hide_points {
                continue;
            }
            let Some(screen) = self.project(viewport, camera, lens_shift, point.pos) else {
                continue;
            };
            if !interaction.contains(screen) {
                continue;
            }
            let distance = screen.distance(pointer);
            if distance <= point_radius && best_point.is_none_or(|(best, _)| distance < best) {
                best_point = Some((distance, index));
            }
        }
        if let Some((_, index)) = best_point {
            self.selected_point = Some(index);
            self.selected_curves.clear();
            return;
        }
        let mut best_curve: Option<(f32, usize)> = None;
        for index in 0..self.sketch.curves.len() {
            if !self.curve_visible(index) {
                continue;
            }
            let projected: Vec<Pos2> = self
                .sketch
                .polyline(index)
                .into_iter()
                .filter_map(|point| self.project(viewport, camera, lens_shift, point))
                .collect();
            for pair in projected.windows(2) {
                let distance = point_segment_distance(pointer, pair[0], pair[1]);
                if !interaction.contains(pointer) {
                    continue;
                }
                if distance <= 7.0 && best_curve.is_none_or(|(best, _)| distance < best) {
                    best_curve = Some((distance, index));
                }
            }
        }
        if let Some((_, index)) = best_curve {
            self.selected_point = None;
            if additive {
                if !self.selected_curves.insert(index) {
                    self.selected_curves.remove(&index);
                }
            } else {
                self.selected_curves.clear();
                self.selected_curves.insert(index);
            }
        } else if !additive {
            self.selected_curves.clear();
            self.selected_point = None;
        }
    }

    fn pick_curve_at(
        &self,
        viewport: Rect,
        interaction: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        pointer: Pos2,
    ) -> Option<usize> {
        let mut best_curve: Option<(f32, usize)> = None;
        for index in 0..self.sketch.curves.len() {
            if !self.curve_visible(index) {
                continue;
            }
            let projected: Vec<Pos2> = self
                .sketch
                .polyline(index)
                .into_iter()
                .filter_map(|point| self.project(viewport, camera, lens_shift, point))
                .collect();
            for pair in projected.windows(2) {
                if !interaction.contains(pointer) {
                    continue;
                }
                let distance = point_segment_distance(pointer, pair[0], pair[1]);
                if distance <= 7.0 && best_curve.is_none_or(|(best, _)| distance < best) {
                    best_curve = Some((distance, index));
                }
            }
        }
        best_curve.map(|(_, idx)| idx)
    }

    fn commit(&mut self, draft: Draft) {
        if draft.start.dist(draft.current) <= 1.0e-6 {
            return;
        }
        let first_new = self.sketch.curves.len();
        match draft.tool {
            Tool::Line => add_line(&mut self.sketch, draft.start, draft.current),
            Tool::Rectangle => {
                let (p0, p1) = match self.rect_mode {
                    RectMode::Center => {
                        let half = draft.current - draft.start;
                        (draft.start - half, draft.start + half)
                    }
                    _ => (draft.start, draft.current),
                };
                let corners = [p0, Vec2::new(p1.x, p0.y), p1, Vec2::new(p0.x, p1.y)];
                let mut ids = Vec::with_capacity(4);
                for corner in corners {
                    if let Ok(id) = self.sketch.add_point(corner, None) {
                        ids.push(id);
                    }
                }
                if ids.len() == 4 {
                    for i in 0..4 {
                        let _ = self.sketch.add_line_pts(ids[i], ids[(i + 1) % 4], None);
                    }
                }
            }
            Tool::Circle => match self.circle_mode {
                CircleMode::TwoPoint => {
                    let center = (draft.start + draft.current) * 0.5;
                    let radius = draft.start.dist(draft.current) * 0.5;
                    let _ = self.sketch.add_circle(center, radius, None, None);
                }
                _ => {
                    let radius = draft.start.dist(draft.current);
                    let _ = self.sketch.add_circle(draft.start, radius, None, None);
                }
            },
            Tool::Polygon => {
                let _ = self.sketch.add_polygon(draft.start, draft.current, self.polygon_sides);
            }
            _ => {}
        }
        for index in first_new..self.sketch.curves.len() {
            self.style_curve(index);
        }
        self.resolve();
        // Newly drawn geometry must not inherit a stale curve selection; an old
        // index can otherwise land on one of the new edges and draw it thick.
        self.selected_curves.clear();
        self.selected_point = None;
        self.dirty = true;
    }
}

fn add_line(sketch: &mut Sketch, start: Vec2, end: Vec2) {
    let _ = sketch.add_line(start, end, None, None, None);
}

fn sample_circle_preview(center: Vec2, radius: f64) -> Vec<Vec2> {
    if radius <= 1.0e-6 {
        return Vec::new();
    }
    (0..=64)
        .map(|step| {
            let angle = std::f64::consts::TAU * step as f64 / 64.0;
            center + Vec2::new(radius * angle.cos(), radius * angle.sin())
        })
        .collect()
}

fn draft_paths(
    draft: &Draft,
    rect_mode: RectMode,
    circle_mode: CircleMode,
    polygon_sides: usize,
) -> Vec<Vec<Vec2>> {
    match draft.tool {
        Tool::Line => vec![vec![draft.start, draft.current]],
        Tool::Rectangle => {
            let (p0, p1) = match rect_mode {
                RectMode::Center => {
                    let half = draft.current - draft.start;
                    (draft.start - half, draft.start + half)
                }
                _ => (draft.start, draft.current),
            };
            let corners = [p0, Vec2::new(p1.x, p0.y), p1, Vec2::new(p0.x, p1.y), p0];
            vec![corners.to_vec()]
        }
        Tool::Circle => {
            let (center, radius) = match circle_mode {
                CircleMode::TwoPoint => {
                    ((draft.start + draft.current) * 0.5, draft.start.dist(draft.current) * 0.5)
                }
                _ => (draft.start, draft.start.dist(draft.current)),
            };
            let pts = sample_circle_preview(center, radius);
            if pts.is_empty() { Vec::new() } else { vec![pts] }
        }
        Tool::Polygon => {
            let r = draft.start.dist(draft.current);
            if r <= 1.0e-6 || polygon_sides < 3 {
                return Vec::new();
            }
            let base = (draft.current.y - draft.start.y).atan2(draft.current.x - draft.start.x);
            let pts: Vec<Vec2> = (0..=polygon_sides)
                .map(|i| {
                    let theta = base + std::f64::consts::TAU * (i as f64) / (polygon_sides as f64);
                    draft.start + Vec2::new(r * theta.cos(), r * theta.sin())
                })
                .collect();
            vec![pts]
        }
        _ => Vec::new(),
    }
}

fn multi_draft_paths(
    tool: Tool,
    rect_mode: RectMode,
    circle_mode: CircleMode,
    arc_mode: ArcMode,
    draft: &MultiClickDraft,
) -> Vec<Vec<Vec2>> {
    if draft.points.is_empty() {
        return Vec::new();
    }
    match tool {
        Tool::Polyline => {
            let mut pts = draft.points.clone();
            pts.push(draft.current);
            vec![pts]
        }
        Tool::Rectangle if rect_mode == RectMode::ThreePoint => {
            if draft.points.len() == 1 {
                return vec![vec![draft.points[0], draft.current]];
            }
            let (p0, p1) = (draft.points[0], draft.points[1]);
            let Some(u) = (p1 - p0).normalized() else { return Vec::new() };
            let perp = Vec2::new(-u.y, u.x);
            let offset = perp * (draft.current - p1).dot(perp);
            vec![vec![p0, p1, p1 + offset, p0 + offset, p0]]
        }
        Tool::Circle if circle_mode == CircleMode::ThreePoint => {
            if draft.points.len() == 1 {
                return vec![vec![draft.points[0], draft.current]];
            }
            arc_through_three_points(draft.points[0], draft.points[1], draft.current)
                .map(|arc| {
                    vec![sample_circle_preview(arc.center, arc.center.dist(draft.points[0]))]
                })
                .unwrap_or_else(|| vec![vec![draft.points[0], draft.points[1]]])
        }
        Tool::Arc if arc_mode == ArcMode::CenterStartEnd => {
            if draft.points.len() == 1 {
                return vec![vec![draft.points[0], draft.current]];
            }
            let (center, start) = (draft.points[0], draft.points[1]);
            let radius = center.dist(start);
            let Some(u) = (draft.current - center).normalized() else {
                return vec![vec![center, start]];
            };
            let end = center + u * radius;
            let preview = ThreePointArc { center, start, end };
            vec![preview.sample(48)]
        }
        Tool::Ellipse => {
            if draft.points.len() == 1 {
                return vec![vec![draft.points[0], draft.current]];
            }
            let (center, major_end) = (draft.points[0], draft.points[1]);
            let major = major_end - center;
            let a_len = major.length();
            let Some(ux) = major.normalized() else { return Vec::new() };
            let uy = Vec2::new(-ux.y, ux.x);
            let b_len = (draft.current - center).dot(uy).abs().max(0.5);
            let pts: Vec<Vec2> = (0..=64)
                .map(|i| {
                    let t = std::f64::consts::TAU * (i as f64) / 64.0;
                    center + ux * (a_len * t.cos()) + uy * (b_len * t.sin())
                })
                .collect();
            vec![pts]
        }
        _ => Vec::new(),
    }
}

fn project_on_plane(
    viewport: Rect,
    camera: &Camera,
    lens_shift: [f32; 2],
    plane: nodecraft_exact::DatumPlane,
    point: Vec2,
) -> Option<Pos2> {
    let world = Vec3::new(
        plane.origin[0] + plane.x[0] * point.x + plane.y[0] * point.y,
        plane.origin[1] + plane.x[1] * point.x + plane.y[1] * point.y,
        plane.origin[2] + plane.x[2] * point.x + plane.y[2] * point.y,
    );
    let (x, y, _) = camera.to_screen(
        world,
        f64::from(viewport.width()),
        f64::from(viewport.height()),
        camera.distance.max(1.0),
    )?;
    Some(
        viewport.min
            + EVec2::new(
                x as f32 + lens_shift[0] * viewport.width() * 0.5,
                y as f32 - lens_shift[1] * viewport.height() * 0.5,
            ),
    )
}

fn unproject_on_plane(
    viewport: Rect,
    camera: &Camera,
    lens_shift: [f32; 2],
    plane: nodecraft_exact::DatumPlane,
    pointer: Pos2,
) -> Option<Vec2> {
    let x = f64::from(pointer.x - viewport.min.x - lens_shift[0] * viewport.width() * 0.5);
    let y = f64::from(pointer.y - viewport.min.y + lens_shift[1] * viewport.height() * 0.5);
    let (origin, direction) =
        camera.ray(x, y, f64::from(viewport.width()), f64::from(viewport.height()));
    let n = plane.normal;
    let denom = direction.x * n[0] + direction.y * n[1] + direction.z * n[2];
    if denom.abs() <= 1.0e-9 {
        return None;
    }
    let plane_origin = Vec3::new(plane.origin[0], plane.origin[1], plane.origin[2]);
    let delta = plane_origin - origin;
    let t = (delta.x * n[0] + delta.y * n[1] + delta.z * n[2]) / denom;
    if t <= 0.0 {
        return None;
    }
    let rel = (origin + direction * t) - plane_origin;
    let u = rel.x * plane.x[0] + rel.y * plane.x[1] + rel.z * plane.x[2];
    let v = rel.x * plane.y[0] + rel.y * plane.y[1] + rel.z * plane.y[2];
    Some(Vec2::new(u, v))
}

#[cfg(test)]
fn project(viewport: Rect, camera: &Camera, lens_shift: [f32; 2], point: Vec2) -> Option<Pos2> {
    project_on_plane(
        viewport,
        camera,
        lens_shift,
        nodecraft_exact::DatumPlane::world("xy", 0.0).expect("xy"),
        point,
    )
}

#[cfg(test)]
fn unproject(viewport: Rect, camera: &Camera, lens_shift: [f32; 2], pointer: Pos2) -> Option<Vec2> {
    unproject_on_plane(
        viewport,
        camera,
        lens_shift,
        nodecraft_exact::DatumPlane::world("xy", 0.0).expect("xy"),
        pointer,
    )
}

fn draw_polyline_on_plane(
    painter: &egui::Painter,
    viewport: Rect,
    camera: &Camera,
    lens_shift: [f32; 2],
    plane: nodecraft_exact::DatumPlane,
    points: &[Vec2],
    stroke: Stroke,
) {
    let projected: Vec<Option<Pos2>> = points
        .iter()
        .map(|point| project_on_plane(viewport, camera, lens_shift, plane, *point))
        .collect();
    for pair in projected.windows(2) {
        if let (Some(a), Some(b)) = (pair[0], pair[1]) {
            painter.line_segment([a, b], stroke);
        }
    }
}

fn point_segment_distance(point: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let length_sq = ab.length_sq();
    if length_sq <= f32::EPSILON {
        return point.distance(a);
    }
    let t = ((point - a).dot(ab) / length_sq).clamp(0.0, 1.0);
    point.distance(a + ab * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_tool_adds_a_solved_sketch_curve() {
        let mut gui = SketchGui { tool: Tool::Line, ..SketchGui::default() };
        gui.commit(Draft {
            tool: Tool::Line,
            start: Vec2::new(0.0, 0.0),
            current: Vec2::new(20.0, 0.0),
        });
        assert_eq!(gui.sketch.curves.len(), 1);
        let value = gui.take_value().expect("sketch change");
        assert!(value.get("curves").is_some());
    }

    #[test]
    fn clear_sketch_keeps_view_options_and_removes_geometry() {
        let mut gui = SketchGui::default();
        let _ = gui.sketch.add_line(Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), None, None, None);
        gui.sketch.view.hide_points = true;
        gui.clear_sketch_armed = true;
        gui.clear_sketch();
        assert!(gui.sketch.curves.is_empty());
        assert_eq!(gui.sketch.points.len(), 1);
        assert!(gui.sketch.view.hide_points);
        assert!(!gui.clear_sketch_armed);
        assert!(gui.dirty);
    }

    #[test]
    fn delete_removes_the_selected_sketch_curve() {
        let mut gui = SketchGui::default();
        let line = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), None, None, None)
            .unwrap();
        gui.selected_curves.insert(line);
        gui.delete_selection();
        assert!(gui.sketch.curves.is_empty());
        assert!(gui.selected_curves.is_empty());
        assert!(gui.dirty);
    }

    #[test]
    fn drawn_curves_take_the_selected_line_type() {
        let mut gui = SketchGui { tool: Tool::Line, draw_type: 1, ..SketchGui::default() };
        gui.commit(Draft {
            tool: Tool::Line,
            start: Vec2::new(0.0, 0.0),
            current: Vec2::new(20.0, 0.0),
        });
        assert!(gui.sketch.curves[0].construction);
        assert!(!gui.sketch.curves[0].centerline);
    }

    #[test]
    fn select_tool_drag_moves_a_point() {
        let mut gui = SketchGui::default();
        let line = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), None, None, None)
            .unwrap();
        let point = match gui.sketch.curves[line].kind {
            CurveKind::Line { b, .. } => b,
            _ => unreachable!(),
        };
        gui.selected_point = Some(point);
        gui.drag = Some(SketchDrag {
            start: Vec2::ZERO,
            start_screen: Pos2::ZERO,
            moved: true,
            kind: SketchDragKind::MovePoints(vec![(point, gui.sketch.point(point).unwrap())]),
        });
        gui.drag_to(Vec2::new(3.0, 4.0));
        assert!(gui.sketch.point(point).unwrap().dist(Vec2::new(13.0, 4.0)) < 1.0e-9);
    }

    #[test]
    fn pointer_tool_resizes_circle_arc_and_ellipse_and_moves_shapes() {
        let mut gui = SketchGui::default();
        let circ = gui.sketch.add_circle(Vec2::new(5.0, 5.0), 10.0, None, None).unwrap();
        // Starting slightly off the exact radius (e.g. 11 mm from center) must
        // NOT jump when pointer == drag.start; dragging +10 mm outward adds +10 mm.
        gui.drag = Some(SketchDrag {
            start: Vec2::new(16.0, 5.0),
            start_screen: Pos2::ZERO,
            moved: true,
            kind: SketchDragKind::ResizeCircle {
                curve: circ,
                center: Vec2::new(5.0, 5.0),
                start_radius: 10.0,
            },
        });
        gui.drag_to(Vec2::new(16.0, 5.0));
        match gui.sketch.curves[circ].kind {
            CurveKind::Circle { r, .. } => assert!((r - 10.0).abs() < 1.0e-6, "no jump: {r}"),
            _ => panic!("expected circle"),
        }
        gui.drag_to(Vec2::new(26.0, 5.0));
        match gui.sketch.curves[circ].kind {
            CurveKind::Circle { r, .. } => assert!((r - 20.0).abs() < 1.0e-6, "delta +10: {r}"),
            _ => panic!("expected circle"),
        }

        let ell = gui.sketch.add_ellipse(Vec2::ZERO, Vec2::new(10.0, 0.0), 4.0, None).unwrap();
        gui.drag = Some(SketchDrag {
            start: Vec2::new(0.0, 4.0),
            start_screen: Pos2::ZERO,
            moved: true,
            kind: SketchDragKind::ResizeEllipse {
                curve: ell,
                center: Vec2::ZERO,
                minor_axis: Vec2::new(0.0, 1.0),
                start_radius: 4.0,
            },
        });
        gui.drag_to(Vec2::new(0.0, 8.0));
        match gui.sketch.curves[ell].kind {
            CurveKind::Ellipse { c, m, r } => {
                assert!((r - 8.0).abs() < 1.0e-6);
                // Moving the ellipse center moves both center and major handle.
                gui.move_point_or_owner(c, Vec2::new(3.0, 2.0));
                assert!(gui.sketch.point(c).unwrap().dist(Vec2::new(3.0, 2.0)) < 1.0e-6);
                assert!(gui.sketch.point(m).unwrap().dist(Vec2::new(13.0, 2.0)) < 1.0e-6);
            }
            _ => panic!("expected ellipse"),
        }
    }

    #[test]
    fn constraint_dock_applies_line_and_dimension_constraints() {
        let mut gui = SketchGui::default();
        let line = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(20.0, 3.0), None, None, None)
            .unwrap();
        gui.selected_curves.insert(line);
        gui.apply_constraint(0); // Horizontal
        assert!(matches!(
            gui.sketch.constraints.last().map(|constraint| &constraint.kind),
            Some(ConstraintKind::Horizontal { l }) if *l == line
        ));
        gui.apply_constraint(9); // Length
        assert!(matches!(
            gui.sketch.constraints.last().map(|constraint| &constraint.kind),
            Some(ConstraintKind::Length { l, .. }) if *l == line
        ));
        assert!(gui.take_value().is_some());
    }

    #[test]
    fn constraint_dock_uses_two_selected_lines() {
        let mut gui = SketchGui::default();
        let a = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), None, None, None)
            .unwrap();
        let b = gui
            .sketch
            .add_line(Vec2::new(0.0, 10.0), Vec2::new(10.0, 10.0), None, None, None)
            .unwrap();
        gui.selected_curves.insert(a);
        gui.selected_curves.insert(b);
        gui.apply_constraint(4); // Parallel
        assert!(matches!(
            gui.sketch.constraints.last().map(|constraint| &constraint.kind),
            Some(ConstraintKind::Parallel { .. })
        ));
    }

    #[test]
    fn fillet_joins_two_lines_with_a_tangent_arc() {
        let mut gui = SketchGui { tool: Tool::Fillet, ..SketchGui::default() };
        let a = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(20.0, 0.0), None, None, None)
            .unwrap();
        let b = gui
            .sketch
            .add_line(Vec2::new(20.0, 0.0), Vec2::new(20.0, 20.0), None, None, None)
            .unwrap();
        gui.selected_curves.insert(a);
        gui.selected_curves.insert(b);
        gui.apply_fillet();
        assert_eq!(gui.sketch.curves.len(), 3);
        assert!(matches!(gui.sketch.curves[2].kind, CurveKind::Arc { .. }));
        let arc = gui.sketch.polyline(2);
        let length: f64 = arc.windows(2).map(|pair| pair[0].dist(pair[1])).sum();
        assert!((length - std::f64::consts::FRAC_PI_2 * 5.0).abs() < 0.2, "arc length {length}");
        assert!(gui.take_value().is_some());
    }

    #[test]
    fn fillet_handles_lines_that_cross_at_ninety_degrees() {
        let mut gui = SketchGui { tool: Tool::Fillet, ..SketchGui::default() };
        let a = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(20.0, 0.0), None, None, None)
            .unwrap();
        let b = gui
            .sketch
            .add_line(Vec2::new(10.0, -10.0), Vec2::new(10.0, 10.0), None, None, None)
            .unwrap();
        gui.selected_curves.insert(a);
        gui.selected_curves.insert(b);
        gui.apply_fillet();
        assert_eq!(gui.sketch.curves.len(), 3);
        assert!(matches!(gui.sketch.curves[2].kind, CurveKind::Arc { .. }));
    }

    #[test]
    fn three_point_arc_passes_through_its_third_point() {
        let mut gui = SketchGui { tool: Tool::Arc, ..SketchGui::default() };
        gui.add_three_point_arc(Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), Vec2::new(5.0, 5.0));
        assert_eq!(gui.sketch.curves.len(), 1);
        assert!(matches!(gui.sketch.curves[0].kind, CurveKind::Arc { .. }));
        let polyline = gui.sketch.polyline(0);
        let max_y = polyline.iter().map(|point| point.y).fold(f64::NEG_INFINITY, f64::max);
        assert!(max_y > 4.9, "arc did not pass through the third point: max y {max_y}");
        assert!(gui.take_value().is_some());
    }

    #[test]
    fn screen_ray_and_projection_round_trip_on_xy() {
        let camera = Camera::default();
        let viewport = Rect::from_min_size(Pos2::new(100.0, 50.0), EVec2::new(800.0, 600.0));
        let point = Vec2::new(12.0, -8.0);
        let screen = project(viewport, &camera, [0.0; 2], point).expect("project");
        let back = unproject(viewport, &camera, [0.0; 2], screen).expect("unproject");
        assert!((back.x - point.x).abs() < 1.0e-6);
        assert!((back.y - point.y).abs() < 1.0e-6);
    }

    #[test]
    fn screen_ray_and_projection_round_trip_on_vertical_offset_plane() {
        let camera = Camera::default();
        let viewport = Rect::from_min_size(Pos2::new(100.0, 50.0), EVec2::new(800.0, 600.0));
        let plane = nodecraft_exact::DatumPlane::world("yz", 15.0).expect("yz offset");
        let point = Vec2::new(7.5, -4.25);
        let screen = project_on_plane(viewport, &camera, [0.0; 2], plane, point).expect("project");
        let xy_screen = project(viewport, &camera, [0.0; 2], point).expect("xy project");
        assert!(
            screen.distance(xy_screen) > 10.0,
            "offset vertical plane must project away from world XY"
        );
        let back =
            unproject_on_plane(viewport, &camera, [0.0; 2], plane, screen).expect("unproject");
        assert!((back.x - point.x).abs() < 1.0e-5, "u mismatch: {} vs {}", back.x, point.x);
        assert!((back.y - point.y).abs() < 1.0e-5, "v mismatch: {} vs {}", back.y, point.y);
    }

    #[test]
    fn drawing_a_rectangle_clears_stale_curve_selection() {
        let mut gui = SketchGui { tool: Tool::Rectangle, ..SketchGui::default() };
        gui.selected_curves.insert(0);
        gui.commit(Draft {
            tool: Tool::Rectangle,
            start: Vec2::new(0.0, 0.0),
            current: Vec2::new(20.0, 10.0),
        });
        assert_eq!(gui.sketch.curves.len(), 4);
        assert!(gui.selected_curves.is_empty());
        assert!(gui.selected_point.is_none());
    }

    #[test]
    fn constraint_dock_uses_the_viewport_top_without_double_margin() {
        let viewport = Rect::from_min_max(Pos2::new(100.0, 50.0), Pos2::new(900.0, 700.0));
        let layout = sketch_dock_layout(viewport, 300.0, CONSTRAINTS.len());
        assert_eq!(layout.constraints.top(), viewport.top() + CONSTRAINT_DOCK_TOP_GAP);
    }

    #[test]
    fn center_rectangle_and_three_point_rectangle_build_closed_profiles() {
        let mut gui = SketchGui {
            tool: Tool::Rectangle,
            rect_mode: RectMode::Center,
            ..SketchGui::default()
        };
        gui.commit(Draft {
            tool: Tool::Rectangle,
            start: Vec2::new(10.0, 10.0),
            current: Vec2::new(20.0, 15.0),
        });
        assert_eq!(gui.sketch.curves.len(), 4);
        let profiles = nodecraft_engine::sketch::find_profiles(&gui.sketch);
        assert_eq!(profiles.len(), 1);
        assert!((profiles[0].area - 200.0).abs() < 1.0e-3, "area {}", profiles[0].area);

        let mut gui3 = SketchGui {
            tool: Tool::Rectangle,
            rect_mode: RectMode::ThreePoint,
            ..SketchGui::default()
        };
        gui3.add_three_point_rect(Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), Vec2::new(10.0, 6.0));
        let p3 = nodecraft_engine::sketch::find_profiles(&gui3.sketch);
        assert_eq!(p3.len(), 1);
        assert!((p3[0].area - 60.0).abs() < 1.0e-3, "area {}", p3[0].area);
    }

    #[test]
    fn two_point_and_three_point_circle_variants_build_expected_circles() {
        let mut gui2 = SketchGui {
            tool: Tool::Circle,
            circle_mode: CircleMode::TwoPoint,
            ..SketchGui::default()
        };
        gui2.commit(Draft {
            tool: Tool::Circle,
            start: Vec2::new(0.0, 0.0),
            current: Vec2::new(20.0, 0.0),
        });
        match gui2.sketch.curves[0].kind {
            CurveKind::Circle { c, r } => {
                assert!(gui2.sketch.point(c).unwrap().dist(Vec2::new(10.0, 0.0)) < 1.0e-6);
                assert!((r - 10.0).abs() < 1.0e-6);
            }
            _ => panic!("expected circle"),
        }

        let mut gui3 = SketchGui {
            tool: Tool::Circle,
            circle_mode: CircleMode::ThreePoint,
            ..SketchGui::default()
        };
        gui3.add_three_point_circle(
            Vec2::new(10.0, 0.0),
            Vec2::new(0.0, 10.0),
            Vec2::new(-10.0, 0.0),
        );
        match gui3.sketch.curves[0].kind {
            CurveKind::Circle { c, r } => {
                assert!(gui3.sketch.point(c).unwrap().dist(Vec2::ZERO) < 1.0e-6);
                assert!((r - 10.0).abs() < 1.0e-6);
            }
            _ => panic!("expected circle"),
        }
    }

    #[test]
    fn center_arc_polyline_ellipse_polygon_and_trim_tools_work() {
        let mut gui = SketchGui::default();
        gui.add_center_arc(Vec2::ZERO, Vec2::new(10.0, 0.0), Vec2::new(0.0, 10.0));
        assert!(matches!(gui.sketch.curves[0].kind, CurveKind::Arc { .. }));

        let mut poly_gui = SketchGui { tool: Tool::Polyline, ..SketchGui::default() };
        poly_gui.multi_draft = Some(MultiClickDraft {
            points: vec![Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), Vec2::new(10.0, 10.0)],
            current: Vec2::new(0.0, 0.0),
        });
        poly_gui.finish_polyline(true);
        assert_eq!(poly_gui.sketch.curves.len(), 3);
        assert_eq!(nodecraft_engine::sketch::find_profiles(&poly_gui.sketch).len(), 1);

        let mut ell_gui = SketchGui { tool: Tool::Ellipse, ..SketchGui::default() };
        ell_gui.add_ellipse(Vec2::ZERO, Vec2::new(12.0, 0.0), Vec2::new(0.0, 6.0));
        assert!(matches!(ell_gui.sketch.curves[0].kind, CurveKind::Ellipse { .. }));
        assert_eq!(nodecraft_engine::sketch::find_profiles(&ell_gui.sketch).len(), 1);

        let mut hex_gui =
            SketchGui { tool: Tool::Polygon, polygon_sides: 6, ..SketchGui::default() };
        hex_gui.commit(Draft {
            tool: Tool::Polygon,
            start: Vec2::ZERO,
            current: Vec2::new(10.0, 0.0),
        });
        assert_eq!(hex_gui.sketch.curves.len(), 6);
        assert_eq!(nodecraft_engine::sketch::find_profiles(&hex_gui.sketch).len(), 1);

        let mut trim_gui = SketchGui { tool: Tool::Trim, ..SketchGui::default() };
        let l1 = trim_gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(20.0, 0.0), None, None, None)
            .unwrap();
        let _l2 = trim_gui
            .sketch
            .add_line(Vec2::new(10.0, -5.0), Vec2::new(10.0, 5.0), None, None, None)
            .unwrap();
        trim_gui.apply_trim_at(l1, Vec2::new(16.0, 0.0));
        assert_eq!(trim_gui.sketch.curves.len(), 2);
        assert!(trim_gui.take_value().is_some());
    }

    #[test]
    fn escape_cancels_active_draft_then_returns_to_pointer_mode() {
        let mut gui = SketchGui { tool: Tool::Circle, ..SketchGui::default() };
        gui.draft =
            Some(Draft { tool: Tool::Circle, start: Vec2::ZERO, current: Vec2::new(10.0, 0.0) });
        // First Escape cancels the active draft while staying in Circle tool.
        gui.handle_escape();
        assert!(gui.draft.is_none());
        assert!(gui.tool == Tool::Circle);
        // Second Escape (idle in tool) returns to pointer/Select mode.
        gui.handle_escape();
        assert!(gui.tool == Tool::Select);

        // Escape in Polyline finishes the chain first, then returns to Select.
        gui.tool = Tool::Polyline;
        gui.multi_draft = Some(MultiClickDraft {
            points: vec![Vec2::ZERO, Vec2::new(10.0, 0.0)],
            current: Vec2::new(10.0, 10.0),
        });
        gui.handle_escape();
        assert_eq!(gui.sketch.curves.len(), 1);
        assert!(gui.tool == Tool::Polyline);
        gui.handle_escape();
        assert!(gui.tool == Tool::Select);

        // Escape in Select clears selection.
        gui.selected_curves.insert(0);
        gui.handle_escape();
        assert!(gui.selected_curves.is_empty());
    }

    /// Regression: per-frame `sync()` with the unchanged pre-drag document
    /// values must NOT reset an in-progress drag or clear selection, while an
    /// external document change (e.g. Undo/Redo) still reloads cleanly.
    #[test]
    fn sync_during_active_drag_preserves_drag_and_selection() {
        let mut gui = SketchGui::default();
        let circ = gui.sketch.add_circle(Vec2::new(0.0, 0.0), 10.0, None, None).unwrap();
        let saved = serde_json::json!({ "sketch": serde_json::to_value(&gui.sketch).unwrap() });
        gui.sync("sketch-1", &saved);

        // Select and start dragging the circle's radius from 10 -> 18.
        gui.selected_curves.insert(circ);
        gui.drag = Some(SketchDrag {
            start: Vec2::new(10.0, 0.0),
            start_screen: Pos2::ZERO,
            moved: true,
            kind: SketchDragKind::ResizeCircle {
                curve: circ,
                center: Vec2::ZERO,
                start_radius: 10.0,
            },
        });
        gui.drag_to(Vec2::new(18.0, 0.0));

        // Next frame: app calls sync() with the still-uncommitted node values.
        gui.sync("sketch-1", &saved);
        assert!(gui.drag.is_some(), "sync must not cancel an active drag");
        assert!(gui.selected_curves.contains(&circ), "sync must not clear selection mid-drag");
        match gui.sketch.curves[circ].kind {
            CurveKind::Circle { r, .. } => {
                assert!((r - 18.0).abs() < 1.0e-6, "radius reverted: {r}")
            }
            _ => panic!("expected circle"),
        }

        // External document change (e.g. Undo) with different values DOES reload.
        let mut undone = Sketch::new();
        undone.add_circle(Vec2::ZERO, 5.0, None, None).unwrap();
        let undone_values = serde_json::json!({ "sketch": serde_json::to_value(&undone).unwrap() });
        gui.sync("sketch-1", &undone_values);
        assert!(gui.drag.is_none());
        match gui.sketch.curves[0].kind {
            CurveKind::Circle { r, .. } => assert!((r - 5.0).abs() < 1.0e-6),
            _ => panic!("expected circle"),
        }
    }
}
